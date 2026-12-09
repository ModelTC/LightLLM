import sys
import uvloop
import asyncio
import setproctitle

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import os
import inspect
import requests
import time

from lightllm.utils.log_utils import init_logger
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.shm_port_args import get_shm_port_args

logger = init_logger(__name__)

consecutive_failures = 0


def _resolve_health_monitor_headers(args=None) -> dict:
    key = getattr(args, "api_key", None) if args is not None else None
    if isinstance(key, str) and key.strip():
        resolved = key.strip()
    else:
        resolved = os.getenv("LIGHTLLM_API_KEY", "").strip()
    return {"Authorization": f"Bearer {resolved}"} if resolved else {}


def health_monitor(url, all_process_ids, headers=None):
    global consecutive_failures
    try:
        all_processes_is_alive = all_is_alive(all_process_ids)
        if all_processes_is_alive:
            req_kwargs = {"headers": headers} if headers else {}
            response = requests.get(url, timeout=60, **req_kwargs)
            if response.status_code == 200:
                logger.info("Health check passed")
                consecutive_failures = 0
            else:
                raise Exception(f"Health check failed with status code: {response.status_code}")
        else:
            raise Exception("not all processes is alive")
    except asyncio.TimeoutError:
        logger.error("Health check request timed out")
        consecutive_failures += 1
    except Exception as e:
        logger.error(f"Health check failed with exception: {e}")
        consecutive_failures += 1

    if consecutive_failures >= 3:
        logger.error(f"kill all process consecutive_failures: {consecutive_failures}")
        import signal

        # 先kill父进程的子进程
        for pid in all_process_ids[1:]:
            try:
                os.kill(pid, signal.SIGKILL)
                logger.debug(f"Killing process with PID: {pid}")
            except ProcessLookupError:
                pass

        # 杀父进程
        try:
            os.kill(all_process_ids[0], signal.SIGKILL)
            logger.debug(f"Killing process with PID: {all_process_ids[0]}")
        except ProcessLookupError:
            pass

        # 自 kill
        sys.exit(-1)
    return


def is_process_active(pid):
    import psutil

    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def all_is_alive(all_process_ids):
    for pid in all_process_ids:
        if not is_process_active(pid):
            logger.error(f"error, pid {pid} is not alive")
            return False
    return True


def get_all_cared_pids():
    all_process_ids = []
    import psutil

    all_process_ids.append(os.getppid())
    parent = psutil.Process(os.getppid())
    children = parent.children(recursive=True)
    for child in children:
        if child.pid != os.getpid():
            all_process_ids.append(child.pid)
    return all_process_ids


def start_health_check_process(args, pipe_writer):
    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::health_monitor")
    pipe_writer.send("init ok")

    all_process_ids = get_all_cared_pids()
    logger.info(f"health monitor care process ids {all_process_ids}")

    global consecutive_failures
    host, port = args.host, get_shm_port_args().port
    url = f"http://{host}:{port}/health".format(host=host, port=port)
    interval_seconds = int(os.environ.get("HEALTH_CHECK_INTERVAL_SECONDS", 88))
    logger.info("Waiting for the server to start up.")
    logger.info(f"check interval seconds {interval_seconds}")
    time.sleep(6)
    logger.info("Server has started, starting the health check process.")

    headers = _resolve_health_monitor_headers(args)
    while True:
        health_monitor(url, all_process_ids, headers=headers)
        time.sleep(interval_seconds)
    return
