import errno
import mmap
import os
from threading import Lock

import numpy as np
import torch
from filelock import FileLock

from lightllm.platform import HardwareBackend, get_hardware_backend
from lightllm.utils.cuda_host_memory import register_cpu_tensor_storage
from lightllm.utils.shm_utils import create_or_link_shm


class EngramHostStorage:
    """Back all table tensors for a TP shard with a single host buffer."""

    def __init__(
        self,
        rows: int,
        tensor_layout: tuple[tuple[int, torch.dtype], ...],
        load_flag_count: int,
        shared_name: str | None,
    ):
        row_sizes = tuple(width * dtype.itemsize for width, dtype in tensor_layout)
        size_bytes = rows * sum(row_sizes)
        self.shared = shared_name is not None
        self.buffer = self._allocate_buffer(size_bytes, load_flag_count, shared_name)

        tensors = []
        offset = 0
        for (width, dtype), row_bytes in zip(tensor_layout, row_sizes):
            end = offset + rows * row_bytes
            tensors.append(self.buffer[offset:end].view(dtype).view(rows, width))
            offset = end
        self.tensors = tuple(tensors)

    def _allocate_buffer(self, size_bytes: int, load_flag_count: int, shared_name: str | None) -> torch.Tensor:
        if self.shared:
            # TODO(engram-shm-capacity): 当前按 (layer, tp_rank) 分别创建稀疏 SHM 段并各自检查 f_bavail，
            # 后续可改为在节点内统一申请一个总 SHM 段（覆盖多 Engram 层与多 TP 分片），再由各 rank 按页对齐偏移
            # 用独立 torch.frombuffer(mapping, offset=..., count=...) 切出自身分片（避免 cudaHostRegister 锁住
            # 其他分片），以一次总量校验解决多分片漏检问题；若还需防其他非 Engram 写入方抢占空间，再配合 posix_fallocate。
            def _check_shm_capacity(shm) -> None:
                try:
                    stats = os.fstatvfs(shm._fd)
                    available = stats.f_bavail * stats.f_frsize
                    if available < shm.size:
                        raise OSError(
                            errno.ENOSPC,
                            f"Engram {shm.name} needs {shm.size} bytes in /dev/shm, {available} available",
                        )
                except BaseException:
                    # _force_create_shm only logs and re-raises on init_fn failure without reclaiming the segment.
                    try:
                        shm.close()
                    finally:
                        shm.unlink()
                    raise

            shm = create_or_link_shm(shared_name, size_bytes + load_flag_count, init_fn=_check_shm_capacity)
            mapping = shm._mmap
            self.load_flags = np.ndarray((load_flag_count,), dtype=np.uint8, buffer=mapping, offset=size_bytes)
            self.load_lock = FileLock(f"/tmp/{shm.name}.load.lock")
        else:
            self.load_lock = Lock()
            self.load_flags = np.zeros(load_flag_count, dtype=np.uint8)
            mapping = mmap.mmap(-1, size_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        mapping.madvise(mmap.MADV_HUGEPAGE)
        buffer = torch.frombuffer(mapping, dtype=torch.uint8, count=size_bytes)
        if self.shared:
            buffer.untyped_storage()._shared_memory_owner = shm
        return buffer

    def register(self) -> None:
        backend: HardwareBackend = get_hardware_backend()
        assert (
            backend.capabilities.supports_host_memory_register
        ), f"{backend.platform_name} backend does not support host memory registration."
        # TODO(cudaHostRegister-fragmentation): 临时启用 chunked=True 规避权重加载造成的内存碎片失败；
        # 详见 lightllm/utils/cuda_host_memory.py 中的 TODO，解决加载碎片问题后恢复整块注册。
        # Thanks to @Doublrest for PR #1843 (chunked CUDA host registration); already included in refactor PR #1834.
        register_cpu_tensor_storage(self.buffer, chunked=True)
