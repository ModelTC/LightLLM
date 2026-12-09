import asyncio
import rpyc
import inspect
import uuid
import os
import multiprocessing
import setproctitle
from lightllm.utils.retry_utils import retry
from rpyc.utils.factory import unix_connect
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name
from lightllm.utils.process_check import start_parent_check_thread
from .model_rpc_client import VisualModelRpcClient
from .model_rpc import VisualModelRpcServer
from ..objs import local_rpyc_config


def _configure_visual_mps_env() -> None:
    """Lower ViT MPS client priority and cap SMs so ViT bursts never preempt LLM kernels."""
    if os.getenv("LIGHTLLM_VISUAL_MPS_DISABLE", "0").strip().lower() in ("1", "true", "yes", "on"):
        return
    os.environ["CUDA_MPS_CLIENT_PRIORITY"] = os.getenv("LIGHTLLM_VISUAL_MPS_CLIENT_PRIORITY", "1").strip() or "1"
    sm_pct = os.getenv("LIGHTLLM_VISUAL_MPS_ACTIVE_THREAD_PERCENTAGE", "15").strip()
    if sm_pct and sm_pct != "0":
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = sm_pct


def _init_env(socket_path: str, success_event):
    # Must be set before the CUDA driver creates the first context in exposed_init_model().
    _configure_visual_mps_env()
    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::visual_model_infer")
    start_parent_check_thread()

    import lightllm.utils.rpyc_fix_utils as _

    t = ThreadedServer(VisualModelRpcServer(), socket_path=socket_path, protocol_config=local_rpyc_config)
    os.chmod(socket_path, 0o600)
    success_event.set()
    t.start()
    return


async def start_model_process():
    import lightllm.utils.rpyc_fix_utils as _

    socket_path = _generate_unix_socket_path()
    if os.path.exists(socket_path):
        os.remove(socket_path)

    success_event = multiprocessing.Event()
    proc = multiprocessing.Process(
        target=_init_env,
        args=(
            socket_path,
            success_event,
        ),
    )
    proc.start()
    await asyncio.to_thread(success_event.wait, timeout=40)
    assert proc.is_alive()

    conn = retry(max_attempts=20, wait_time=2)(unix_connect)(socket_path, config=local_rpyc_config)
    assert proc.is_alive()

    # 服务端需要调用客户端传入的event所以，客户端需要一个后台线程进行相关的处理。
    # Use a blocking poll serve_interval (default 50ms) so idle visual workers sleep in the
    # kernel instead of spinning at 1000 wakeups/s per DP rank (25%+ idle CPU), while waking
    # immediately (<50us) when the ViT worker sends an event.set() callback.
    serve_interval = max(0.001, float(os.getenv("LIGHTLLM_VISUAL_BG_SERVE_INTERVAL", "0.05")))
    conn._bg_thread = rpyc.BgServingThread(conn, serve_interval=serve_interval, sleep_interval=0.001)

    return VisualModelRpcClient(conn)


def _generate_unix_socket_path() -> str:
    """Generate a random Unix socket path"""
    unique_id = uuid.uuid4().hex[:8]
    return f"/tmp/lightllm_model_infer_{unique_id}.sock"
