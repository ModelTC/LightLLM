import asyncio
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

    def try_acquire(self) -> bool:
        with atomics.atomicview(self._buf, atype=atomics.INT) as a:
            return a.cmpxchg_weak(0, 1)

    def release(self):
        with atomics.atomicview(self._buf, atype=atomics.INT) as a:
            prev = a.exchange(0)
        if prev != 1:
            logger.error(
                f"AtomicLockItem {self.context.lock_name}[{self.index}] "
                f"released in unexpected state {prev} (expected 1)"
            )

    def __enter__(self):
        with atomics.atomicview(buffer=self._buf, atype=atomics.INT) as a:
            while not a.cmpxchg_weak(0, 1):
                pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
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
