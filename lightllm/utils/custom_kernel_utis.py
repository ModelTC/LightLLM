import torch
import triton
import triton.language as tl
from functools import lru_cache
from typing import List


@lru_cache(maxsize=None)
def get_pdl_launch_kwargs(device):
    """按设备能力同时启用 Triton kernel 的 PDL 分支和依赖启动。"""
    from lightllm.utils.device_utils import is_nvidia

    enabled = is_nvidia() and torch.cuda.get_device_capability(device)[0] >= 9
    return {"USE_PDL": True, "launch_pdl": True} if enabled else {"USE_PDL": False}


def torch_cat_3(tensors: List[torch.Tensor], dim=0):
    if not tensors:
        raise ValueError("at least one tensor")

    ref = tensors[0]
    assert ref.ndim == 3
    dim = dim % ref.ndim

    out = torch.empty(
        [sum(t.size(dim) for t in tensors) if i == dim else ref.size(i) for i in range(ref.ndim)],
        dtype=ref.dtype,
        device=ref.device,
    )

    pos = 0
    for t in tensors:
        if (size := t.size(dim)) > 0:
            slices = [slice(None)] * ref.ndim
            slices[dim] = slice(pos, pos + size)
            tensor_copy_3dim(out[tuple(slices)], t)
            # out[tuple(slices)].copy_(t, non_blocking=True)
            pos += size

    return out


@triton.jit
def _tensor_copy_3dim(
    in_ptr,
    in_stride_0,
    in_stride_1,
    in_stride_2,
    out_ptr,
    out_stride_0,
    out_stride_1,
    out_stride_2,
    head_num,
    head_dim,
    total_len,
    BLOCK_N: tl.constexpr,
):
    start_index = tl.program_id(0)
    grid_num = tl.num_programs(0)

    offs_d = tl.arange(0, BLOCK_N)
    for cur_index in range(start_index, total_len, step=grid_num):
        for cur_head in tl.range(head_num, num_stages=3):
            in_tensor = tl.load(
                in_ptr + in_stride_0 * cur_index + in_stride_1 * cur_head + offs_d, mask=offs_d < head_dim, other=0
            )
            tl.store(
                out_ptr + out_stride_0 * cur_index + out_stride_1 * cur_head + offs_d, in_tensor, mask=offs_d < head_dim
            )
    return


@torch.no_grad()
def tensor_copy_3dim(dest_tensor: torch.Tensor, source_tensor: torch.Tensor):
    assert dest_tensor.shape == source_tensor.shape
    assert dest_tensor.ndim == 3
    assert source_tensor.stride(2) == 1 and dest_tensor.stride(2) == 1
    seq_len, head_num, head_dim = source_tensor.shape
    BLOCK_N = triton.next_power_of_2(head_dim)

    if BLOCK_N <= 256:
        num_warps = 1
    elif BLOCK_N <= 1024:
        num_warps = 4
    else:
        num_warps = 8

    if seq_len <= 16 * 1024:
        grid = (seq_len,)
    else:
        grid = (16 * 1024,)

    _tensor_copy_3dim[grid](
        source_tensor,
        *source_tensor.stride(),
        dest_tensor,
        *dest_tensor.stride(),
        head_num,
        head_dim,
        seq_len,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
        num_stages=3,
    )
    return


def pad2dim_tensor_to_new_batch(input: torch.Tensor, new_batch_size: int):
    assert input.ndim == 2
    origin_batch_size = input.shape[0]
    hidden = input.shape[1]

    if origin_batch_size == 0:
        return torch.zeros(
            (new_batch_size, hidden),
            dtype=input.dtype,
            device=input.device,
            requires_grad=False,
        )

    out = torch.empty((new_batch_size, hidden), dtype=input.dtype, device=input.device, requires_grad=False)
    out[0:origin_batch_size, :] = input
    out[origin_batch_size:, :] = input[0:1, :]
    return out
