"""注册已分配的主机内存，供 CUDA 内核直接访问。"""

import mmap
from weakref import finalize

import torch

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

# Portable 允许同一进程中的多个 CUDA 上下文使用已注册的内存。
# 多个进程共享同一块内存时，各进程仍需分别注册自己的地址映射。
CUDA_HOST_REGISTER_PORTABLE = 1
CUDA_HOST_REGISTER_MAPPED = 2
HOST_REGISTER_CHUNK_BYTES = 128 * 1024 * 1024


def register_host_memory(address: int, size_bytes: int) -> None:
    """在当前进程中注册指定的主机内存地址范围。"""
    flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED
    torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(address, size_bytes, flags))


def unregister_host_memory(address: int) -> None:
    """使用注册时的起始地址注销对应的主机内存区域。"""
    torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(address))


def register_cpu_tensor_storage(tensor: torch.Tensor, *, chunked: bool = False) -> None:
    """锁定张量的底层存储，直到共享该存储的最后一个张量视图被释放。

    默认整块注册，chunked=True 时直接分块注册。失败时不切换模式。
    单次 CUDA 内存拷贝不能跨越多个独立注册的主机内存区域。
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0 or tensor.is_pinned():
        return

    storage = tensor.untyped_storage()
    address = storage.data_ptr()
    device_id = torch.cuda.current_device()
    end = address + storage.nbytes()
    registered = []
    try:
        while address < end:
            size = end - address
            if chunked:
                # 将块间边界对齐到主机内存页，避免相邻两块重复注册同一页。
                size = min(size, HOST_REGISTER_CHUNK_BYTES - address % mmap.PAGESIZE)
            register_host_memory(address, size)
            registered.append(address)
            address += size
        cleanup = finalize(storage, _unregister_cpu_storage, registered, device_id)
    except BaseException as exc:
        if address < end and isinstance(exc, RuntimeError):
            logger.error(
                f"cudaHostRegister failed for {size} bytes on CUDA device {device_id}: {exc}. "
                "If host memory is fragmented, try running 'echo 1 | sudo tee /proc/sys/vm/compact_memory' "
                "on the Linux host, then restart the service."
            )
        for address in reversed(registered):
            try:
                unregister_host_memory(address)
            except RuntimeError:
                logger.exception("Failed to unregister host memory at %#x", address)
        raise
    # 解释器退出时可能仍有张量在使用这块内存，留给进程退出时统一解除注册。
    cleanup.atexit = False


def _unregister_cpu_storage(addresses: list[int], device_id: int) -> None:
    with torch.cuda.device(device_id):
        torch.cuda.synchronize(device=device_id)
        for address in reversed(addresses):
            try:
                unregister_host_memory(address)
            except RuntimeError:
                logger.exception("Failed to unregister host memory at %#x", address)
