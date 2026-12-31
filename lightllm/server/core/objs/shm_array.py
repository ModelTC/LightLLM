import numpy as np
from multiprocessing import shared_memory
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import create_or_link_shm

logger = init_logger(__name__)


class ShmArray:
    def __init__(self, name, shape, dtype):
        self.shm = None
        self.arr = None
        self.name = name
        self.dtype_byte_num = np.dtype(dtype=dtype).itemsize
        self.dest_size = np.prod(shape) * self.dtype_byte_num
        self.shape = shape
        self.dtype = dtype

    def create_shm(self):
        try:
            # Reused request slots only need to attach; avoid the file lock on this hot path.
            self.shm = create_or_link_shm(self.name, self.dest_size, force_mode="link")
        except (FileNotFoundError, ValueError):
            # Keep creation and size-changing recreation serialized by the original file lock.
            self.shm = create_or_link_shm(self.name, self.dest_size)
        self.arr = np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf)

    def link_shm(self):
        self.shm = create_or_link_shm(self.name, self.dest_size, force_mode="link")
        assert self.shm.size == self.dest_size
        self.arr = np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf)
        return

    def detach_shm(self):
        """Close handle without unlinking (SHM persists for reuse)."""
        if self.shm is not None:
            self.shm.close()
            self.shm = None
            self.arr = None

    def close_shm(self):
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
            self.shm = None
            self.arr = None
