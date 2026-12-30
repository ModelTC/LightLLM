from __future__ import annotations

from typing import Optional

import torch

from lightllm.platform import DeviceLike, get_device


def ptr_to_tensor(device_ptr: int, nbytes: int, device: Optional[DeviceLike] = None) -> torch.Tensor:
    """将裸设备地址包装为无所有权（不接管释放）的 1D ``uint8`` 张量。

    - 底层使用 PyTorch 内置设备无关存储构造接口，支持 CUDA / MUSA / Ascend NPU / CPU，无 ``cupy`` 依赖；
    - 调用方须自行保证 ``[device_ptr, device_ptr + nbytes)`` 在返回张量存活期间持续有效。

    Args:
        device_ptr: 目标设备上的原始字节地址。
        nbytes: 可访问字节长度。
        device: 目标设备（默认 ``None``，解析为当前激活硬件平台的活动设备）。

    Returns:
        形状为 ``(nbytes,)``、``dtype=torch.uint8`` 且不持有原内存所有权的张量。
    """
    resolved_device: torch.device = get_device(device=device)
    storage: torch.UntypedStorage = torch._C._construct_storage_from_data_pointer(device_ptr, resolved_device, nbytes)
    out: torch.Tensor = torch.empty(0, dtype=torch.uint8, device=resolved_device)
    return out.set_(source=storage)


def tensor_to_no_ref_tensor(origin_tensor: torch.Tensor) -> torch.Tensor:
    """将tensor转换为无引用计数的tensor，避免cuda graph捕获时的引用计数问题,
    导致 prefill cuda graph 的中间 tensor 无法释放和共享
    Args:
        origin_tensor (torch.Tensor): 输入tensor
    Returns:
        torch.Tensor: 无引用计数的tensor
    """
    if origin_tensor.numel() == 0:
        # Empty graph outputs have no backing address to wrap.
        return origin_tensor.new_empty(origin_tensor.shape)
    device_ptr = origin_tensor.data_ptr()
    if origin_tensor.is_contiguous():
        nbytes = origin_tensor.numel() * origin_tensor.element_size()
        return (
            ptr_to_tensor(device_ptr=device_ptr, nbytes=nbytes, device=origin_tensor.device)
            .view(dtype=origin_tensor.dtype)
            .view(size=origin_tensor.shape)
        )
    max_elem_offset = sum((size - 1) * stride for size, stride in zip(origin_tensor.shape, origin_tensor.stride()))
    span_bytes = (max_elem_offset + 1) * origin_tensor.element_size()
    return (
        ptr_to_tensor(device_ptr=device_ptr, nbytes=span_bytes, device=origin_tensor.device)
        .view(dtype=origin_tensor.dtype)
        .as_strided(size=origin_tensor.shape, stride=origin_tensor.stride())
    )
