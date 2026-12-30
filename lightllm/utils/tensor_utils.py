import torch

from lightllm.platform import get_device


def ptr_to_tensor(device_ptr: int, nbytes: int) -> torch.Tensor:
    import cupy as cp

    mem = cp.cuda.UnownedMemory(device_ptr, nbytes, owner=None)
    memptr = cp.cuda.MemoryPointer(mem, offset=0)
    arr = cp.ndarray((nbytes,), dtype=cp.uint8, memptr=memptr)
    return torch.as_tensor(data=arr, dtype=torch.uint8, device=get_device())


def tensor_to_no_ref_tensor(origin_tensor: torch.Tensor) -> torch.Tensor:
    """将tensor转换为无引用计数的tensor，避免cuda graph捕获时的引用计数问题,
    导致 prefill cuda graph 的中间 tensor 无法释放和共享
    Args:
        origin_tensor (torch.Tensor): 输入tensor
    Returns:
        torch.Tensor: 无引用计数的tensor
    """
    if origin_tensor.numel() == 0:
        # Empty graph outputs have no address for CuPy to wrap.
        return origin_tensor.new_empty(origin_tensor.shape)
    device_ptr = origin_tensor.data_ptr()
    if origin_tensor.is_contiguous():
        nbytes = origin_tensor.numel() * origin_tensor.element_size()
        return ptr_to_tensor(device_ptr, nbytes).view(dtype=origin_tensor.dtype).view(size=origin_tensor.shape)
    max_elem_offset = sum((size - 1) * stride for size, stride in zip(origin_tensor.shape, origin_tensor.stride()))
    span_bytes = (max_elem_offset + 1) * origin_tensor.element_size()
    return (
        ptr_to_tensor(device_ptr, span_bytes)
        .view(dtype=origin_tensor.dtype)
        .as_strided(size=origin_tensor.shape, stride=origin_tensor.stride())
    )
