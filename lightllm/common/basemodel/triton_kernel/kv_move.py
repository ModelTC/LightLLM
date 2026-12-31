import torch
import triton
import triton.language as tl


@triton.jit
def _copy_kv_buffer_to_kv_buffer(
    mem_num,
    slot_num,
    src_mem_index,
    dst_mem_index,
    src_index_stride: tl.constexpr,
    dst_index_stride: tl.constexpr,
    kv_buffer,
    kv_buffer_stride_l,
    kv_buffer_stride_s,
    kv_buffer_stride_d,
    kv_buffer_tail_dim,
    BLOCK: tl.constexpr,
):
    layer_index = tl.program_id(0).to(tl.int64)
    start_index = tl.program_id(1).to(tl.int64)
    grid_num = tl.num_programs(1).to(tl.int64)

    kv_buffer_stride_l = tl.cast(kv_buffer_stride_l, dtype=tl.int64)
    kv_buffer_stride_s = tl.cast(kv_buffer_stride_s, dtype=tl.int64)
    kv_buffer_stride_d = tl.cast(kv_buffer_stride_d, dtype=tl.int64)

    for i in range(start_index, mem_num, grid_num):
        src_mem = tl.load(src_mem_index + i * src_index_stride).to(tl.int64)
        dst_mem = tl.load(dst_mem_index + i * dst_index_stride).to(tl.int64)
        valid_pair = (src_mem >= 0) & (src_mem < slot_num) & (dst_mem >= 0) & (dst_mem < slot_num)
        if valid_pair:
            for j in range(tl.cdiv(kv_buffer_tail_dim, BLOCK)):
                offs = j * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
                mask = offs < kv_buffer_tail_dim
                kv_buffer_data = tl.load(
                    kv_buffer
                    + layer_index * kv_buffer_stride_l
                    + src_mem * kv_buffer_stride_s
                    + offs * kv_buffer_stride_d,
                    mask=mask,
                )
                tl.store(
                    kv_buffer
                    + layer_index * kv_buffer_stride_l
                    + dst_mem * kv_buffer_stride_s
                    + offs * kv_buffer_stride_d,
                    kv_buffer_data,
                    mask=mask,
                )
    return


def copy_kv_buffer_to_kv_buffer(
    src_mem_index: torch.Tensor,
    dst_mem_index: torch.Tensor,
    kv_buffer: torch.Tensor,
):
    assert src_mem_index.dim() == 1 and dst_mem_index.dim() == 1
    assert len(src_mem_index) == len(dst_mem_index)
    assert src_mem_index.is_cuda and dst_mem_index.is_cuda and kv_buffer.is_cuda
    assert kv_buffer.dim() >= 3, "kv_buffer must have at least 3 dimensions [layer, slot, ...]"
    if len(src_mem_index) == 0 or kv_buffer.numel() == 0:
        return
    kv_buffer = kv_buffer.view(kv_buffer.shape[0], kv_buffer.shape[1], -1).view(dtype=torch.uint8)
    BLOCK = 4096
    layer_num = kv_buffer.shape[0]
    slot_num = kv_buffer.shape[1]
    grid = (
        layer_num,
        min(1024, len(src_mem_index)),
    )
    _copy_kv_buffer_to_kv_buffer[grid](
        mem_num=len(src_mem_index),
        slot_num=slot_num,
        src_mem_index=src_mem_index,
        dst_mem_index=dst_mem_index,
        src_index_stride=src_mem_index.stride(0),
        dst_index_stride=dst_mem_index.stride(0),
        kv_buffer=kv_buffer,
        kv_buffer_stride_l=kv_buffer.stride(0),
        kv_buffer_stride_s=kv_buffer.stride(1),
        kv_buffer_stride_d=kv_buffer.stride(2),
        kv_buffer_tail_dim=kv_buffer.shape[-1],
        BLOCK=BLOCK,
    )
    return
