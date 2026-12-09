import asyncio
import os
import rpyc
import time
import threading
import inspect
import functools
import queue
import setproctitle
from .metrics import Monitor
from prometheus_client import generate_latest
from lightllm.server.core.objs import StartArgs
from rpyc import SocketStream
from lightllm.utils.log_utils import init_logger
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name
from lightllm.utils.process_check import start_parent_check_thread
from lightllm.utils.shm_port_args import get_shm_port_args

logger = init_logger(__name__)


def connect_decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        kwargs.update({"timeout": 30})  # update the default timeout (3) to 30s
        return func(*args, **kwargs)

    return wrapper


SocketStream._connect = connect_decorator(SocketStream._connect)


class MetricServer(rpyc.Service):
    def __init__(self, args) -> None:
        super().__init__()
        self.monitor = Monitor(args)
        self.interval = args.push_interval

    def on_connect(self, conn):
        # code that runs when a connection is created
        # (to init the service, if needed)
        pass

    def on_disconnect(self, conn):
        # code that runs after the connection has already closed
        # (to finalize the service, if needed)
        pass

    def exposed_counter_inc(self, name: str, label: str = None) -> None:
        return self.monitor.counter_inc(name, label)

    def exposed_counter_inc_by(self, name: str, amount: float) -> None:
        return self.monitor.counter_inc_by(name, amount)

    def exposed_histogram_observe(self, name: str, value: float, label: str = None) -> None:
        return self.monitor.histogram_observe(name, value, label)

    def exposed_gauge_set(self, name: str, value: float) -> None:
        return self.monitor.gauge_set(name, value)

    def exposed_generate_latest(self) -> bytes:
        data = generate_latest(self.monitor.registry)
        return data

    def push_metrics(self):
        time_counter = 0
        while True:
            try:
                self.monitor.push_metrices()
                if time_counter >= 60:
                    logger.info("push metrices success")
                    time_counter = 0
            except:
                pass
            finally:
                time.sleep(self.interval)
                time_counter += self.interval


def _resolve_metric_server_host(args: StartArgs = None) -> str:
    env_host = os.getenv("LIGHTLLM_METRIC_SERVER_HOST", "").strip()
    if env_host:
        return env_host
    if args is None:
        try:
            args = get_env_start_args()
        except Exception:
            args = None
    internal_host = getattr(args, "internal_bind_host", None) if args is not None else None
    if isinstance(internal_host, str) and internal_host.strip():
        return internal_host.strip()
    return "127.0.0.1"


class MetricClient(threading.Thread):
    QUEUE_FULL_WARN_INTERVAL_S = 60.0

    def __init__(self, port, host: str = None, args: StartArgs = None):
        super().__init__()
        self.port = port
        self.host = host.strip() if isinstance(host, str) and host.strip() else _resolve_metric_server_host(args)
        self.conn = rpyc.connect(self.host, self.port)

        def async_wrap(f):
            f = rpyc.async_(f)

            async def _func(*args, **kwargs):
                ans = f(*args, **kwargs)
                await asyncio.to_thread(ans.wait)
                return ans.value

            return _func

        self._generate_latest = async_wrap(self.conn.root.generate_latest)

        self.task_queue = queue.Queue(maxsize=4096)
        self._queue_full_lock = threading.Lock()
        self._queue_full_dropped = 0
        self._queue_full_last_warn_ts = -float("inf")
        self.daemon = True
        self.start()

    async def generate_latest(self):
        ans = await self._generate_latest()
        return ans

    def counter_inc(self, *args, **kwargs):
        def inner_func():
            return self.conn.root.counter_inc(*args, **kwargs)

        self._append_task(inner_func)
        return

    def counter_inc_by(self, *args, **kwargs):
        def inner_func():
            return self.conn.root.counter_inc_by(*args, **kwargs)

        self._append_task(inner_func)
        return

    def histogram_observe(self, *args, **kwargs):
        def inner_func():
            return self.conn.root.histogram_observe(*args, **kwargs)

        self._append_task(inner_func)
        return

    def gauge_set(self, *args, **kwargs):
        def inner_func():
            return self.conn.root.gauge_set(*args, **kwargs)

        self._append_task(inner_func)
        return

    def _append_task(self, task_func):
        try:
            self.task_queue.put_nowait(task_func)
        except queue.Full:
            now = time.monotonic()
            dropped = 0
            with self._queue_full_lock:
                self._queue_full_dropped += 1
                if now - self._queue_full_last_warn_ts >= self.QUEUE_FULL_WARN_INTERVAL_S:
                    dropped = self._queue_full_dropped
                    self._queue_full_dropped = 0
                    self._queue_full_last_warn_ts = now
            if dropped:
                logger.warning(f"monitor task queue is full, dropped {dropped} metric updates")
        return

    def run(self):
        while True:
            task_func = self.task_queue.get()
            try:
                task_func()
            except Exception as e:
                logger.error(f"monitor error {str(e)}")


def start_metric_manager(args: StartArgs, pipe_writer):
    start_parent_check_thread()
    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::metric_manager")

    service = MetricServer(args)
    if args.metric_gateway is not None:
        push_thread = threading.Thread(target=service.push_metrics)
        push_thread.start()  # 启动推送任务线程

    from rpyc.utils.server import ThreadedServer

    metric_host = _resolve_metric_server_host(args)
    t = ThreadedServer(service, hostname=metric_host, port=get_shm_port_args().metric_port)
    pipe_writer.send("init ok")
    t.start()
