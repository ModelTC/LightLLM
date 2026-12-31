import asyncio
import threading
import atomics
from multiprocessing import shared_memory
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import create_or_link_shm

logger = init_logger(__name__)


class AtomicShmArrayLock:
    def __init__(self, lock_name: str, lock_num: int):
        self.lock_name = lock_name
        self.dest_size = 4 * lock_num
        self.lock_num = lock_num

        def _init_locks(shm):
            int_view = shm.buf.cast("i")
            for index in range(self.lock_num):
                int_view[index] = 0

        self.shm = create_or_link_shm(self.lock_name, self.dest_size, init_fn=_init_locks)
        return

    def get_lock_context(self, lock_index: int) -> "AtomicLockItem":
        assert lock_index < self.lock_num
        return AtomicLockItem(self, lock_index)


class AtomicLockItem:
    def __init__(self, context: AtomicShmArrayLock, index: int):
        self.context = context
        self.index = index
        self._buf = context.shm.buf[index * 4 : (index + 1) * 4]
        self._thread_local = threading.local()

    def try_acquire(self) -> bool:
        with atomics.atomicview(self._buf, atype=atomics.INT) as a:
            return a.cmpxchg_weak(0, 1)

    def release(self):
        with atomics.atomicview(self._buf, atype=atomics.INT) as a:
            a.store(0)

    def __enter__(self):
        context = atomics.atomicview(buffer=self._buf, atype=atomics.INT)
        atomic = context.__enter__()
        self._thread_local.context = context
        self._thread_local.atomic = atomic
        try:
            while not atomic.cmpxchg_weak(0, 1):
                pass
        except Exception:
            self._thread_local.atomic = None
            self._thread_local.context = None
            atomic = None
            context.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        context = self._thread_local.context
        atomic = self._thread_local.atomic
        try:
            while not atomic.cmpxchg_weak(1, 0):
                pass
        finally:
            self._thread_local.atomic = None
            self._thread_local.context = None
            atomic = None
            context.__exit__(None, None, None)
        return False


class AsyncLock:
    def __init__(self, lock_item, base_delay=0.01):
        self._item = lock_item
        self._base = base_delay

    async def __aenter__(self):
        delay = self._base
        while True:
            if self._item.try_acquire():  # 尝试拿锁；成功立即返回
                return
            await asyncio.sleep(delay)

    async def __aexit__(self, exc_t, exc, tb):
        self._item.release()
        return False
