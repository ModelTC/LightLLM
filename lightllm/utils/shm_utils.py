import contextlib
import fcntl
import os
import threading
try:
    import _posixshmem
except ImportError:
    _posixshmem = None
from multiprocessing import resource_tracker, shared_memory
from threading import RLock
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class ServiceSharedMemory(shared_memory.SharedMemory):
    """Shared memory reclaimed by the launcher's dedicated cleanup process."""

    # Mutating resource_tracker attributes is process-global. Share one lock across all
    # instances so concurrent ServiceSharedMemory calls cannot restore callbacks out of order.
    # Filtering by calling thread ID ensures concurrent ordinary SharedMemory calls on other
    # threads still reach the real resource_tracker.
    # RLock also allows the constructor to call unlink() if initialization fails.
    _tracking_lock = RLock()

    def __init__(self, name, create=False, size=0):
        # Python's resource_tracker registers shared memory even when this process
        # only attaches to a block created elsewhere (create=False). This can cause
        # premature unlinking or shutdown warnings when another process owns cleanup.
        # LightLLM reclaims service-owned blocks via its launcher cleanup process,
        # so skip tracking for both creation and attachment.
        # Workaround: https://stackoverflow.com/q/62748654/9191338
        tid = threading.get_ident()
        with self._tracking_lock:
            orig_register = resource_tracker.register

            def _filtered_register(*args, **kwargs):
                if threading.get_ident() == tid:
                    return None
                return orig_register(*args, **kwargs)

            resource_tracker.register = _filtered_register
            try:
                super().__init__(name=name, create=create, size=size)
            finally:
                resource_tracker.register = orig_register

    def unlink(self):
        # These blocks bypass registration, so suppress unregister as well.
        # Unregistering an unknown name would raise KeyError in the tracker process.
        tid = threading.get_ident()
        with self._tracking_lock:
            orig_unregister = resource_tracker.unregister

            def _filtered_unregister(*args, **kwargs):
                if threading.get_ident() == tid:
                    return None
                return orig_unregister(*args, **kwargs)

            resource_tracker.unregister = _filtered_unregister
            try:
                super().unlink()
            finally:
                resource_tracker.unregister = orig_unregister


def get_service_shm_name(name):
    """为内部共享内存统一添加当前服务（UUID + node rank）前缀。

    已带当前服务前缀的完整名称保持不变，便于底层包装函数安全复用。service name
    未初始化时直接报错，避免创建无法区分服务、也无法被 launcher 定向回收的裸名称。
    """
    name = str(name)
    service_name = get_unique_server_name()
    if not service_name:
        raise RuntimeError(
            "LIGHTLLM_UNIQUE_SERVICE_NAME_ID is unset; " "call set_unique_server_name(args) before using shared memory"
        )
    prefix = f"{service_name}_"
    return name if name.startswith(prefix) else f"{prefix}{name}"


@contextlib.contextmanager
def _flock_shm(lock_name: str, shared: bool = False):
    """Kernel-blocking flock with 0ms wakeup and shared-reader concurrency for links."""
    fd = os.open(lock_name, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def create_or_link_shm(name, expected_size, force_mode=None, init_fn=None):
    """
    Args:
        name: logical name of the shared memory; the current service prefix is added here
        expected_size: expected size of the shared memory, if expected_size == -1, no check for size linked.
        force_mode: force mode
            - 'create': force create new shared memory, if exists, delete and create
            - 'link': force link to existing shared memory, if not exists, raise exception
            - None (default): smart mode, link to existing, if not exists, create
        init_fn: optional callable(shm) invoked inside the per-name flock only when a
            new shared memory block is created (never when linking to an existing block).

    Returns:
        shared_memory.SharedMemory: shared memory object

    Raises:
        FileNotFoundError: when force_mode='link' but shared memory not exists
        ValueError: when force_mode='link' but size mismatch
    """
    name = get_service_shm_name(name)
    lock_name = f"/tmp/{name}.lock"

    if force_mode == "create":
        with _flock_shm(lock_name, shared=False):
            shm = _force_create_shm(name, expected_size)
            _run_init_fn(shm, init_fn)
            return shm
    elif force_mode == "link":
        with _flock_shm(lock_name, shared=True):
            return _force_link_shm(name, expected_size)
    else:
        with _flock_shm(lock_name, shared=False):
            return _smart_create_or_link_shm(name, expected_size, init_fn=init_fn)


def _run_init_fn(shm, init_fn):
    if init_fn is None:
        return
    try:
        init_fn(shm)
    except BaseException:
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        raise


def _force_create_shm(name, expected_size):
    """强制创建新的共享内存"""
    try:
        existing_shm = ServiceSharedMemory(name=name)
        existing_shm.close()
        existing_shm.unlink()
    except:
        pass

    # 创建新的共享内存
    shm = ServiceSharedMemory(name=name, create=True, size=expected_size)
    return shm


def _force_link_shm(name, expected_size):
    """强制连接到已存在的共享内存,
    如果 expected_size 为 -1, 则不进行link的size校验比对"""
    try:
        shm = ServiceSharedMemory(name=name)
        # 验证大小
        if expected_size != -1 and shm.size != expected_size:
            shm.close()
            raise ValueError(f"Shared memory {name} size mismatch: expected {expected_size}, got {shm.size}")
        # logger.info(f"Force linked to existing shared memory: {name} (size={expected_size})")
        return shm
    except Exception as e:
        raise e


def _smart_create_or_link_shm(name, expected_size, init_fn=None):
    """优先连接，不存在或大小不匹配则重建（如动态扩容的 shm_logprobs_<idx>）。"""
    try:
        shm = _force_link_shm(name=name, expected_size=expected_size)
        return shm
    except (FileNotFoundError, ValueError):
        pass

    shm = _force_create_shm(name=name, expected_size=expected_size)
    _run_init_fn(shm, init_fn)
    return shm


def create_or_link_shm_strict_size(name, expected_size, init_fn=None):
    """Link an existing service shm or create it if absent, failing closed on live size mismatch.

    Unlike create_or_link_shm (which unlinks and recreates on size mismatch for resizable buffers),
    this never unlinks a live segment whose size disagrees with expected_size.
    """
    phys_name = get_service_shm_name(name)
    lock_name = f"/tmp/{phys_name}.lock"
    with _flock_shm(lock_name, shared=False):
        try:
            return _force_link_shm(name=phys_name, expected_size=expected_size)
        except FileNotFoundError:
            pass
        shm = ServiceSharedMemory(name=phys_name, create=True, size=expected_size)
        _run_init_fn(shm, init_fn)
        return shm


def unlink_shm_if_exists(name: str) -> bool:
    """Unlink a service-scoped POSIX shared memory segment if present without mmap overhead."""
    phys_name = get_service_shm_name(name)
    dev_shm_path = f"/dev/shm/{phys_name}"
    if os.path.isdir("/dev/shm") and not os.path.exists(dev_shm_path):
        return False
    lock_name = f"/tmp/{phys_name}.lock"
    with _flock_shm(lock_name, shared=False):
        try:
            if _posixshmem is not None:
                _posixshmem.shm_unlink(f"/{phys_name}")
            else:
                os.unlink(dev_shm_path)
            return True
        except FileNotFoundError:
            return False
