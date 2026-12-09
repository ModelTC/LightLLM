import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import _ceil_to_ue8m0
from lightllm.utils.config_utils import ffn_use_tanh_approximate_gelu


@triton.jit(do_not_specialize=["CHUNK_START", "ROWS"])
def _ep_aligned_expert_offsets_kernel(
    ENDS,
    OFFSETS,
    EXPERTS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    CHUNK_START,
    ROWS,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    end = tl.load(ENDS + i - 1, (i > 0) & (i <= EXPERTS), 0)
    start = tl.cdiv(end, ALIGNMENT) * ALIGNMENT
    offset = tl.minimum(tl.maximum(start - CHUNK_START, 0), ROWS)
    tl.store(OFFSETS + i, offset, i <= EXPERTS)


def ep_aligned_expert_offsets(expert_ends, alignment, rows, chunk_start=0):
    """Convert DeepEP's unpadded ends to Humming's padded CSR offsets."""
    experts = expert_ends.numel()
    offsets = torch.empty(experts + 1, device=expert_ends.device, dtype=torch.int32)
    _ep_aligned_expert_offsets_kernel[(1,)](
        expert_ends, offsets, experts, alignment, chunk_start, rows, triton.next_power_of_2(experts + 1)
    )
    return offsets


@triton.jit
def _ep_expanded_to_masked_kernel(
    X,
    S,
    PSUM,
    Y,
    YS,
    COUNTS,
    S0: tl.constexpr,
    S1: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
    WORKERS: tl.constexpr,
):
    expert, worker = tl.program_id(0), tl.program_id(1)
    previous = tl.load(PSUM + expert - 1, expert > 0, 0)
    start = tl.cdiv(previous, ALIGN) * ALIGN
    count = tl.load(PSUM + expert) - start
    if worker == 0:
        tl.store(COUNTS + expert, count)
    columns = tl.arange(0, BLOCK)
    scale_columns = tl.arange(0, triton.next_power_of_2(H // 128))
    for row in tl.range(worker, count, WORKERS):
        source = (start + row).to(tl.int64)
        destination = (expert * M + row).to(tl.int64)
        value = tl.load(X + source * H + columns, columns < H)
        tl.store(Y + destination * H + columns, value, columns < H)
        scale = tl.load(S + source * S0 + scale_columns * S1, scale_columns < H // 128)
        tl.store(YS + expert * M * (H // 128) + scale_columns * M + row, scale, scale_columns < H // 128)


def ep_expanded_to_masked(recv_x, psum, max_m, expert_alignment=128, alloc_func=torch.empty):
    """Copy only real expanded rows into the existing masked-GEMM layout."""
    x, scales = recv_x
    experts, hidden = psum.numel(), x.shape[1]
    output = alloc_func((experts, max_m, hidden), dtype=x.dtype, device=x.device)
    output_scales = alloc_func((experts, hidden // 128, max_m), dtype=scales.dtype, device=x.device).transpose(1, 2)
    counts = alloc_func((experts,), dtype=torch.int32, device=x.device)
    workers = min(max_m, 32)
    _ep_expanded_to_masked_kernel[(experts, workers)](
        x,
        scales,
        psum,
        output,
        output_scales,
        counts,
        *scales.stride(),
        max_m,
        hidden,
        expert_alignment,
        triton.next_power_of_2(hidden),
        workers,
    )
    return (output, output_scales), counts


@triton.jit
def _ep_masked_to_expanded_kernel(
    X,
    PSUM,
    W,
    Y,
    M: tl.constexpr,
    H: tl.constexpr,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
    WORKERS: tl.constexpr,
):
    expert, worker = tl.program_id(0), tl.program_id(1)
    previous = tl.load(PSUM + expert - 1, expert > 0, 0)
    start = tl.cdiv(previous, ALIGN) * ALIGN
    count = tl.load(PSUM + expert) - start
    columns = tl.arange(0, BLOCK)
    for row in tl.range(worker, count, WORKERS):
        source = (expert * M + row).to(tl.int64)
        destination = (start + row).to(tl.int64)
        value = tl.load(X + source * H + columns, columns < H).to(tl.float32)
        weight = tl.load(W + destination)
        tl.store(Y + destination * H + columns, value * weight, columns < H)


def ep_masked_to_expanded(output, psum, weights, expert_alignment=128, alloc_func=torch.empty):
    """Restore expanded order and apply each expert's router weight once."""
    experts, max_m, hidden = output.shape
    expanded = alloc_func((weights.numel(), hidden), dtype=output.dtype, device=output.device)
    workers = min(max_m, 32)
    _ep_masked_to_expanded_kernel[(experts, workers)](
        output,
        psum,
        weights,
        expanded,
        max_m,
        hidden,
        expert_alignment,
        triton.next_power_of_2(hidden),
        workers,
    )
    return expanded


@triton.jit
def _ep_build_m_indices_kernel(
    num_unaligned_recv_tokens_per_expert,
    m_indices,
    padding_mask,
    num_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
    WRITE_MASK: tl.constexpr = True,
):
    cur_expert = tl.program_id(0)

    offset_cumsum = tl.arange(0, BLOCK_EXPERT_NUM)
    tokens_per_expert = tl.load(
        num_unaligned_recv_tokens_per_expert + offset_cumsum,
        mask=offset_cumsum < num_experts,
        other=0,
    )
    tokens_per_expert = tl.cdiv(tokens_per_expert, BLOCK_E) * BLOCK_E
    cur_expert_start = tl.sum(tl.where(offset_cumsum < cur_expert, tokens_per_expert, 0))
    cur_expert_token_num = tl.load(num_unaligned_recv_tokens_per_expert + cur_expert)
    cur_expert_aligned_token_num = tl.cdiv(cur_expert_token_num, BLOCK_E) * BLOCK_E

    m_indices_start_ptr = m_indices + cur_expert_start
    off_expert = tl.arange(0, BLOCK_E)

    for start_m in tl.range(0, cur_expert_aligned_token_num, BLOCK_E, num_stages=4):
        tl.store(
            m_indices_start_ptr + start_m + off_expert,
            cur_expert,
        )
        if WRITE_MASK:
            tl.store(
                padding_mask + cur_expert_start + start_m + off_expert,
                tl.where(start_m + off_expert >= cur_expert_token_num, 1, 0),
            )


@torch.no_grad()
def ep_build_m_indices(
    num_unaligned_recv_tokens_per_expert: torch.Tensor,  # [num_local_experts]
    m_indices: torch.Tensor,  # [num_expanded_tokens]
    padding_mask: torch.Tensor | None,  # [num_expanded_tokens] for the dense zero-padding path
    expert_alignment: int,
):
    """Build the aligned expert layout used by contiguous grouped GEMM.

    Each expert's actual token count is rounded up to ``expert_alignment``.
    ``m_indices`` is filled in-place with the owning expert ID for every real
    and padding row. The alignment must match the value used by DeepEP
    dispatch.

    ``padding_mask`` is filled in-place with ``1`` for alignment-padding rows
    and ``0`` for real token rows when supplied.
    """
    assert expert_alignment >= 8, "expert_alignment must be at least the zero-padding BLOCK_M (8)"
    assert triton.next_power_of_2(expert_alignment) == expert_alignment, "expert_alignment must be a power of two"
    num_experts = num_unaligned_recv_tokens_per_expert.shape[0]
    assert m_indices.shape[0] % expert_alignment == 0
    if padding_mask is not None:
        assert padding_mask.dtype == torch.int32 and padding_mask.shape == m_indices.shape

    _ep_build_m_indices_kernel[(num_experts,)](
        num_unaligned_recv_tokens_per_expert,
        m_indices,
        padding_mask,
        num_experts=num_experts,
        num_warps=8,
        BLOCK_E=expert_alignment,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
        WRITE_MASK=padding_mask is not None,
    )


@triton.jit
def _ep_zero_padding_kernel(
    recv_x,
    recv_x_stride_m,
    recv_x_stride_k,
    recv_x_scale,
    recv_x_scale_stride_m,
    recv_x_scale_stride_k,
    recv_topk_weights,
    padding_info,
    hidden_size: tl.constexpr,
    scale_hidden_size: tl.constexpr,
    EXPERT_ALIGNMENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SCALE_K: tl.constexpr,
):
    row_block_id = tl.program_id(0)
    hidden_block_id = tl.program_id(1)
    row_offsets = row_block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    if EXPERT_ALIGNMENT:
        # DeepEP records the exclusive end of real rows in each aligned expert segment.
        end = tl.load(padding_info + tl.program_id(2))
        aligned_end = tl.cdiv(end, EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT
        if end + row_block_id * BLOCK_M >= aligned_end:
            return
        row_offsets = end + row_offsets
        row_mask = row_offsets < aligned_end
    else:
        row_mask = tl.load(padding_info + row_offsets) == 1
    row_offsets = row_offsets.to(tl.int64)

    hidden_offsets = hidden_block_id * BLOCK_K + tl.arange(0, BLOCK_K)
    hidden_mask = hidden_offsets < hidden_size
    x_ptrs = recv_x + row_offsets[:, None] * recv_x_stride_m + hidden_offsets[None, :] * recv_x_stride_k
    tl.store(x_ptrs, 0.0, mask=row_mask[:, None] & hidden_mask[None, :])
    if hidden_block_id == 0:
        scale_offsets = tl.arange(0, BLOCK_SCALE_K)
        scale_mask = scale_offsets < scale_hidden_size
        scale_ptrs = (
            recv_x_scale + row_offsets[:, None] * recv_x_scale_stride_m + scale_offsets[None, :] * recv_x_scale_stride_k
        )
        tl.store(scale_ptrs, 0.0, mask=row_mask[:, None] & scale_mask[None, :])
        tl.store(recv_topk_weights + row_offsets, 0.0, mask=row_mask)


@torch.no_grad()
def ep_zero_padding(
    recv_x: torch.Tensor,  # [num_expanded_tokens, hidden_size]
    recv_x_scale: torch.Tensor,  # [num_expanded_tokens, scale_hidden_size]
    recv_topk_weights: torch.Tensor,  # [num_expanded_tokens]
    padding_mask: torch.Tensor | None,  # [num_expanded_tokens], 1 for padding rows
    *,
    expert_ends: torch.Tensor | None = None,
    expert_alignment: int = 0,
):
    """Zero the alignment-padding rows in DeepEP's expanded receive layout.

    Rows marked by ``padding_mask`` are cleared in-place in the FP8
    activations, activation scales, and routing weights. ``recv_x_scale`` may
    use a column-major physical layout. With expert ends, visit only the last
    partial alignment block of each expert. The scale tensor shape remains
    ``[num_expanded_tokens, scale_hidden_size]``.
    """
    block_m = 8
    block_k = 256
    hidden_blocks = triton.cdiv(recv_x.shape[1], block_k)
    if expert_ends is None:
        assert padding_mask is not None
        assert padding_mask.dtype == torch.int32 and padding_mask.shape == recv_topk_weights.shape
        assert padding_mask.shape[0] % block_m == 0, "padding_mask rows must be divisible by BLOCK_M (8)"
        padding_info = padding_mask
        grid = (triton.cdiv(padding_mask.shape[0], block_m), hidden_blocks)
        expert_alignment = 0
    else:
        assert expert_alignment >= block_m and triton.next_power_of_2(expert_alignment) == expert_alignment
        assert expert_ends.dtype == torch.int32 and expert_ends.ndim == 1
        padding_info = expert_ends
        grid = (triton.cdiv(expert_alignment - 1, block_m), hidden_blocks, expert_ends.numel())
    scale_hidden_size = recv_x_scale.shape[1]
    _ep_zero_padding_kernel[grid](
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale,
        recv_x_scale.stride(0),
        recv_x_scale.stride(1),
        recv_topk_weights,
        padding_info,
        hidden_size=recv_x.shape[1],
        scale_hidden_size=scale_hidden_size,
        EXPERT_ALIGNMENT=expert_alignment,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_SCALE_K=triton.next_power_of_2(scale_hidden_size),
        num_warps=4,
    )


# TODO: 当前实现会为每个 chunk 重新遍历所有接收 token 的 top-k metadata，并反复
# 读取、累加和写回长期保留的 gather_out，仍有较大的性能提升空间。后续可以考虑
# 预先构建 chunk-local 的路由映射，减少无效 metadata 扫描和全局内存读写。
@triton.jit(do_not_specialize=["total_recv_tokens"])
def _ep_gather_chunk_kernel(
    total_recv_tokens,
    chunk,
    chunk_stride_m,
    chunk_stride_k,
    chunk_start,
    chunk_end,
    weights,
    recv_src_metadata,
    metadata_stride_m,
    metadata_stride_k,
    output,
    output_stride_m,
    output_stride_k,
    hidden_size,
    TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_HIDDEN_MASK: tl.constexpr,
    INIT_OUTPUT: tl.constexpr = False,
):
    hidden_block_id = tl.program_id(0)
    start_recv_token_id = tl.program_id(1)
    recv_token_grid_size = tl.num_programs(1)
    hidden_offsets = hidden_block_id * BLOCK_D + tl.arange(0, BLOCK_D)
    if NEED_HIDDEN_MASK:
        hidden_mask = hidden_offsets < hidden_size

    for recv_token_id in range(start_recv_token_id, total_recv_tokens, recv_token_grid_size):
        output_ptrs = output + recv_token_id * output_stride_m + hidden_offsets * output_stride_k
        if INIT_OUTPUT:
            accumulator = tl.full((BLOCK_D,), 0.0, tl.float32)
        elif NEED_HIDDEN_MASK:
            accumulator = tl.load(output_ptrs, mask=hidden_mask, other=0.0).to(tl.float32)
        else:
            accumulator = tl.load(output_ptrs).to(tl.float32)
        for topk_id in range(TOPK):
            slot = tl.load(recv_src_metadata + recv_token_id * metadata_stride_m + (topk_id + 2) * metadata_stride_k)
            if slot >= chunk_start and slot < chunk_end:
                local_row = (slot - chunk_start).to(tl.int64)
                chunk_ptrs = chunk + local_row * chunk_stride_m + hidden_offsets * chunk_stride_k
                if NEED_HIDDEN_MASK:
                    value = tl.load(chunk_ptrs, mask=hidden_mask, other=0.0)
                else:
                    value = tl.load(chunk_ptrs)
                weight = tl.load(weights + slot)
                accumulator += value.to(tl.float32) * weight
        if NEED_HIDDEN_MASK:
            tl.store(output_ptrs, accumulator, mask=hidden_mask)
        else:
            tl.store(output_ptrs, accumulator)


@torch.no_grad()
def ep_gather_chunk(
    chunk: torch.Tensor,  # [chunk_rows, hidden_size]
    chunk_start: int,  # scalar expanded-row offset
    weights: torch.Tensor,  # [num_expanded_tokens]
    recv_src_metadata: torch.Tensor,  # [num_recv_tokens, topk + 2]
    output: torch.Tensor,  # [num_recv_tokens, hidden_size]
    *,
    init_output: bool = False,
):
    """Accumulate one expanded W2-output chunk into dense receive-token rows.

    The last ``topk`` columns of ``recv_src_metadata`` map each dense receive
    token to global expanded-row IDs. Entries covered by this chunk are read,
    multiplied by ``weights``, and accumulated in-place into ``output``. This
    allows multiple chunks to contribute to the same dense output tensor.
    With ``init_output`` the first chunk writes all rows, including rows with
    no contribution, from a zero accumulator without reading ``output``.
    """
    topk = recv_src_metadata.shape[1] - 2
    block_d = 1024
    hidden_size = output.shape[1]
    assert chunk.shape[1] == hidden_size
    grid = (triton.cdiv(output.shape[1], block_d), min(output.shape[0], 1024))
    _ep_gather_chunk_kernel[grid](
        total_recv_tokens=output.shape[0],
        chunk=chunk,
        chunk_stride_m=chunk.stride(0),
        chunk_stride_k=chunk.stride(1),
        chunk_start=chunk_start,
        chunk_end=chunk_start + chunk.shape[0],
        weights=weights,
        recv_src_metadata=recv_src_metadata,
        metadata_stride_m=recv_src_metadata.stride(0),
        metadata_stride_k=recv_src_metadata.stride(1),
        output=output,
        output_stride_m=output.stride(0),
        output_stride_k=output.stride(1),
        hidden_size=hidden_size,
        TOPK=topk,
        BLOCK_D=block_d,
        # 常见整块 hidden size 保持原来的无 mask kernel；仅尾块不完整时启用边界保护。
        NEED_HIDDEN_MASK=hidden_size % block_d != 0,
        INIT_OUTPUT=init_output,
        num_warps=2,
    )


@triton.jit
def _ep_reduce_decode_output_kernel(
    expert_output,
    expert_output_stride_m,
    expert_output_stride_k,
    route_weights,
    recv_src_metadata,
    metadata_stride_m,
    metadata_stride_k,
    num_valid_recv_tokens_ptr,
    dense_output,
    dense_output_stride_m,
    dense_output_stride_k,
    compact_metadata,
    compact_metadata_stride_m,
    compact_metadata_stride_k,
    hidden_size,
    TOPK: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_METADATA: tl.constexpr,
    NEED_HIDDEN_MASK: tl.constexpr,
):
    hidden_block_id = tl.program_id(0)
    first_recv_token_id = tl.program_id(1)
    recv_token_step = tl.num_programs(1)
    num_valid_recv_tokens = tl.load(num_valid_recv_tokens_ptr)

    # 行号可能乘以较大的 hidden-size stride。先将行 stride 和后续使用的
    # 行索引提升为 int64，避免地址偏移在 int32 乘法阶段溢出；列偏移只在
    # 单行的 hidden/top-k 范围内变化，不需要额外提升。
    expert_output_stride_m = expert_output_stride_m.to(tl.int64)
    metadata_stride_m = metadata_stride_m.to(tl.int64)
    dense_output_stride_m = dense_output_stride_m.to(tl.int64)
    compact_metadata_stride_m = compact_metadata_stride_m.to(tl.int64)

    hidden_offsets = hidden_block_id * BLOCK_D + tl.arange(0, BLOCK_D)
    if NEED_HIDDEN_MASK:
        hidden_mask = hidden_offsets < hidden_size
        other = 0.0
    else:
        hidden_mask = None
        other = None

    for recv_token_id in range(first_recv_token_id, num_valid_recv_tokens, recv_token_step):
        recv_token_row = recv_token_id.to(tl.int64)
        accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for topk_id in tl.range(0, TOPK, num_stages=NUM_STAGE):
            expert_row = tl.load(
                recv_src_metadata + recv_token_row * metadata_stride_m + (topk_id + 2) * metadata_stride_k
            )
            # -1 表示该 token 的这个 top-k expert 不在当前接收 rank。
            # 只为有效的本地 expert 行读取输出和权重。
            if expert_row >= 0:
                expert_output_ptrs = (
                    expert_output
                    + expert_row.to(tl.int64) * expert_output_stride_m
                    + hidden_offsets * expert_output_stride_k
                )
                value = tl.load(expert_output_ptrs, mask=hidden_mask, other=other)
                weight = tl.load(route_weights + expert_row)
                accumulator += value.to(tl.float32) * weight

        dense_output_ptrs = (
            dense_output + recv_token_row * dense_output_stride_m + hidden_offsets * dense_output_stride_k
        )
        tl.store(dense_output_ptrs, accumulator, mask=hidden_mask)

        if hidden_block_id == 0:
            metadata_offsets = tl.arange(0, BLOCK_METADATA)
            source_header = tl.load(
                recv_src_metadata + recv_token_row * metadata_stride_m + metadata_offsets * metadata_stride_k,
                mask=metadata_offsets < 2,
                other=0,
            )
            compact_values = tl.where(
                metadata_offsets < 2,
                source_header,
                tl.where(metadata_offsets == 2, recv_token_id, -1),
            )
            tl.store(
                compact_metadata
                + recv_token_row * compact_metadata_stride_m
                + metadata_offsets * compact_metadata_stride_k,
                compact_values,
                mask=metadata_offsets < TOPK + 2,
            )


@torch.no_grad()
def ep_reduce_decode_output(
    expert_output: torch.Tensor,  # [num_expanded_rows, hidden_size]
    route_weights: torch.Tensor,  # [num_expanded_rows]
    recv_src_metadata: torch.Tensor,  # [num_recv_tokens, topk + 2]
    num_valid_recv_tokens: torch.Tensor,  # GPU scalar
) -> tuple[torch.Tensor, torch.Tensor]:
    """将 expanded expert 行加权归约，并构造 dense combine metadata。"""
    num_recv_tokens = recv_src_metadata.shape[0]
    hidden_size = expert_output.shape[1]
    dense_output = torch.empty(
        (num_recv_tokens, hidden_size),
        dtype=expert_output.dtype,
        device=expert_output.device,
    )
    compact_metadata = torch.empty_like(recv_src_metadata)

    block_d = 1024
    # TODO: 联合搜索 NUM_STAGE、BLOCK_D 和 token program 数量。
    num_stage = 1
    # num_recv_tokens 是接收缓冲区容量，可能大于实际有效 token 数。1024 在
    # 大并发下能提供更充分的行并行度，小并发下额外空 program 的开销很小。
    token_programs = min(num_recv_tokens, 1024)
    grid = (triton.cdiv(hidden_size, block_d), token_programs)
    _ep_reduce_decode_output_kernel[grid](
        expert_output=expert_output,
        expert_output_stride_m=expert_output.stride(0),
        expert_output_stride_k=expert_output.stride(1),
        route_weights=route_weights,
        recv_src_metadata=recv_src_metadata,
        metadata_stride_m=recv_src_metadata.stride(0),
        metadata_stride_k=recv_src_metadata.stride(1),
        num_valid_recv_tokens_ptr=num_valid_recv_tokens,
        dense_output=dense_output,
        dense_output_stride_m=dense_output.stride(0),
        dense_output_stride_k=dense_output.stride(1),
        compact_metadata=compact_metadata,
        compact_metadata_stride_m=compact_metadata.stride(0),
        compact_metadata_stride_k=compact_metadata.stride(1),
        hidden_size=hidden_size,
        TOPK=recv_src_metadata.shape[1] - 2,
        NUM_STAGE=num_stage,
        BLOCK_D=block_d,
        BLOCK_METADATA=triton.next_power_of_2(recv_src_metadata.shape[1]),
        NEED_HIDDEN_MASK=hidden_size % block_d != 0,
        num_warps=2,
    )
    return dense_output, compact_metadata


@triton.jit(do_not_specialize=["num_recv_tokens"])
def _ep_compact_metadata_kernel(
    recv_src_metadata,
    metadata_stride_m,
    metadata_stride_k,
    num_recv_tokens,
    TOPK: tl.constexpr,
    BLOCK_TOKEN: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    token_offsets = tl.program_id(0) * BLOCK_TOKEN + tl.arange(0, BLOCK_TOKEN)
    topk_offsets = tl.arange(0, BLOCK_TOPK)
    metadata_offsets = token_offsets[:, None] * metadata_stride_m + (topk_offsets[None, :] + 2) * metadata_stride_k
    valid_token_mask = token_offsets < num_recv_tokens
    valid_topk_mask = topk_offsets < TOPK
    metadata_mask = valid_token_mask[:, None] & valid_topk_mask[None, :]

    # 每个 token 只保留其在稠密输出中的同序行号，其余 top-k 位置全部置为无效。
    slots = tl.where(topk_offsets[None, :] == 0, token_offsets[:, None], -1)
    tl.store(recv_src_metadata + metadata_offsets, slots, mask=metadata_mask)


@torch.no_grad()
def ep_compact_metadata(
    recv_src_metadata: torch.Tensor,  # [num_recv_tokens, topk + 2]
):
    """Rewrite expanded routing metadata for a pre-reduced dense tensor.

    The operation preserves the first two metadata columns and updates the
    final ``topk`` columns in-place to ``[recv_token_id, -1, ...]``. DeepEP
    combine can then read each already-reduced dense row exactly once.
    """
    topk = recv_src_metadata.shape[1] - 2
    if recv_src_metadata.shape[0] == 0:
        return
    block_token = 128
    grid = (triton.cdiv(recv_src_metadata.shape[0], block_token),)
    _ep_compact_metadata_kernel[grid](
        recv_src_metadata=recv_src_metadata,
        metadata_stride_m=recv_src_metadata.stride(0),
        metadata_stride_k=recv_src_metadata.stride(1),
        num_recv_tokens=recv_src_metadata.shape[0],
        TOPK=topk,
        BLOCK_TOKEN=block_token,
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=4,
    )


@triton.jit(do_not_specialize=["max_chunk_rows", "all_capacity_rows"])
def _ep_build_chunk_psum_ends_kernel(
    expert_ends_ptr,
    chunk_ends_out_ptr,
    max_chunk_rows,
    all_capacity_rows,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    chunk_idx = tl.program_id(0)
    chunk_start = chunk_idx * max_chunk_rows
    chunk_end = tl.minimum(chunk_start + max_chunk_rows, all_capacity_rows)
    chunk_rows = chunk_end - chunk_start

    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_EXPERTS
    ends = tl.load(expert_ends_ptr + e, mask=mask, other=0)
    local_ends = tl.minimum(tl.maximum(ends - chunk_start, 0), chunk_rows)
    out_offset = chunk_idx.to(tl.int64) * NUM_EXPERTS + e.to(tl.int64)
    tl.store(chunk_ends_out_ptr + out_offset, local_ends.to(tl.int32), mask=mask)


@torch.no_grad()
def ep_build_chunk_psum_ends(
    expert_ends: torch.Tensor,  # [num_local_experts], int32 exclusive ends
    max_chunk_rows: int,
    all_capacity_rows: int,
) -> torch.Tensor:
    """Compute per-chunk clamped exclusive psum ends [num_chunks, num_local_experts] in one launch."""
    assert expert_ends.ndim == 1 and expert_ends.dtype == torch.int32
    assert max_chunk_rows > 0 and all_capacity_rows > 0
    num_experts = expert_ends.numel()
    num_chunks = triton.cdiv(all_capacity_rows, max_chunk_rows)
    out = torch.empty((num_chunks, num_experts), dtype=torch.int32, device=expert_ends.device)
    _ep_build_chunk_psum_ends_kernel[(num_chunks,)](
        expert_ends,
        out,
        max_chunk_rows,
        all_capacity_rows,
        NUM_EXPERTS=num_experts,
        BLOCK_E=triton.next_power_of_2(num_experts),
        num_warps=1,
    )
    return out


@triton.jit(do_not_specialize=["chunk_start", "chunk_rows"])
def _ep_copy_chunk_sf_async_kernel(
    src_sf_ptr,
    src_stride_m,
    src_stride_k,
    dst_sf_ptr,
    dst_stride_m,
    dst_stride_k,
    total_expanded_end_ptr,
    chunk_start,
    chunk_rows,
    EXPERT_ALIGNMENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SKIP_IF_EMPTY: tl.constexpr,
):
    total_end = tl.load(total_expanded_end_ptr)
    if SKIP_IF_EMPTY and chunk_start >= total_end:
        return

    raw_valid = tl.maximum(total_end - chunk_start, 0)
    valid_aligned = tl.minimum(tl.cdiv(raw_valid, EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT, chunk_rows)
    if valid_aligned <= 0:
        return

    col = tl.program_id(0).to(tl.int64)
    row_block_start = tl.program_id(1)
    row_block_step = tl.num_programs(1)
    src_stride_m_i64 = tl.cast(src_stride_m, tl.int64)
    src_stride_k_i64 = tl.cast(src_stride_k, tl.int64)
    dst_stride_m_i64 = tl.cast(dst_stride_m, tl.int64)
    dst_stride_k_i64 = tl.cast(dst_stride_k, tl.int64)
    chunk_start_i64 = tl.cast(chunk_start, tl.int64)

    num_row_blocks = tl.cdiv(valid_aligned, BLOCK_M)
    for rb in range(row_block_start, num_row_blocks, row_block_step):
        local_rows = rb * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = local_rows < valid_aligned
        local_rows_i64 = local_rows.to(tl.int64)
        src_ptrs = src_sf_ptr + (chunk_start_i64 + local_rows_i64) * src_stride_m_i64 + col * src_stride_k_i64
        dst_ptrs = dst_sf_ptr + local_rows_i64 * dst_stride_m_i64 + col * dst_stride_k_i64
        vals = tl.load(src_ptrs, mask=mask, other=0.0)
        tl.store(dst_ptrs, vals, mask=mask)


@torch.no_grad()
def ep_copy_chunk_sf_async(
    src_sf: torch.Tensor,  # [all_capacity_rows, num_sf_cols]
    dst_sf: torch.Tensor,  # [chunk_rows, num_sf_cols], exact TMA-aligned col-major pitch
    chunk_start: int,
    chunk_rows: int,
    total_expanded_end: torch.Tensor,  # GPU int32 1-element scalar
    *,
    expert_alignment: int = 128,
    skip_if_empty: bool = False,
):
    """Copy active aligned rows of a full-capacity col-major SF tensor into an exact-pitch chunk SF buffer."""
    assert src_sf.ndim == 2 and dst_sf.ndim == 2
    assert src_sf.shape[1] == dst_sf.shape[1] and dst_sf.shape[0] == chunk_rows
    assert chunk_rows % expert_alignment == 0
    num_sf_cols = src_sf.shape[1]
    block_m = 256
    row_programs = min(triton.cdiv(chunk_rows, block_m), 256)
    _ep_copy_chunk_sf_async_kernel[(num_sf_cols, row_programs)](
        src_sf,
        src_sf.stride(0),
        src_sf.stride(1),
        dst_sf,
        dst_sf.stride(0),
        dst_sf.stride(1),
        total_expanded_end,
        chunk_start,
        chunk_rows,
        EXPERT_ALIGNMENT=expert_alignment,
        BLOCK_M=block_m,
        SKIP_IF_EMPTY=skip_if_empty,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["chunk_start"])
def _ep_silu_and_mul_psum_quant_fp8_kernel(
    input_ptr,
    input_stride_m,
    output_ptr,
    output_stride_m,
    output_scale_ptr,
    output_scale_stride_m,
    output_scale_stride_k,
    expert_ends_ptr,
    total_expanded_end_ptr,
    chunk_start,
    size_n: tl.constexpr,
    limit,
    alpha,
    eps: tl.constexpr,
    fp8_max: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    EXPERT_ALIGNMENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_LIMIT: tl.constexpr,
    USE_ALPHA: tl.constexpr,
    CLAMP_UP_ADD_ONE: tl.constexpr,
    USE_GELU: tl.constexpr,
    USE_UE8M0_SCALE: tl.constexpr,
    SKIP_IF_EMPTY: tl.constexpr,
):
    if SKIP_IF_EMPTY:
        total_end = tl.load(total_expanded_end_ptr)
        if chunk_start >= total_end:
            return

    group_id = tl.program_id(0)
    row_pid = tl.program_id(1)
    row_step = tl.num_programs(1)
    expert_id = tl.program_id(2)

    expert_end = tl.load(expert_ends_ptr + expert_id)
    prev_end = tl.load(expert_ends_ptr + expert_id - 1, mask=expert_id > 0, other=0)
    expert_start = tl.cdiv(prev_end, EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT
    if expert_end <= expert_start:
        return

    aligned_end = tl.cdiv(expert_end, EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT
    input_stride_m_i64 = tl.cast(input_stride_m, tl.int64)
    output_stride_m_i64 = tl.cast(output_stride_m, tl.int64)
    output_scale_stride_m_i64 = tl.cast(output_scale_stride_m, tl.int64)
    output_scale_stride_k_i64 = tl.cast(output_scale_stride_k, tl.int64)

    cols = group_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    group_id_i64 = tl.cast(group_id, tl.int64)
    zero_q = tl.zeros((BLOCK_M, GROUP_SIZE), dtype=output_ptr.dtype.element_ty)
    zero_s = tl.zeros((BLOCK_M,), dtype=output_scale_ptr.dtype.element_ty)

    for first in tl.range(expert_start + row_pid * BLOCK_M, aligned_end, row_step * BLOCK_M, num_stages=3):
        rows = first + tl.arange(0, BLOCK_M)
        in_aligned = rows < aligned_end
        valid_row = rows < expert_end
        rows_i64 = rows.to(tl.int64)

        in_offsets = rows_i64[:, None] * input_stride_m_i64 + cols[None, :]
        gate = tl.load(input_ptr + in_offsets, mask=valid_row[:, None], other=0.0).to(tl.float32)
        up = tl.load(input_ptr + in_offsets + size_n, mask=valid_row[:, None], other=0.0).to(tl.float32)

        if USE_LIMIT:
            gate = tl.minimum(gate, limit)
            up = tl.minimum(tl.maximum(up, -limit), limit)
        if USE_ALPHA:
            gate = (1.0 / (1.0 + tl.exp(-gate * alpha))) * gate
            if CLAMP_UP_ADD_ONE:
                up = up + 1.0
        elif USE_GELU:
            cubed = gate * gate * gate
            arg = 0.7978845608028654 * (gate + 0.044715 * cubed)
            gate = 0.5 * gate * (1.0 + (2.0 / (1.0 + tl.exp(-2.0 * arg)) - 1.0))
        else:
            gate = gate / (1.0 + tl.exp(-gate))

        # Match moe_silu_and_mul._silu_and_mul_quant_fp8 rounding boundaries bit-for-bit.
        gate = gate.to(input_ptr.dtype.element_ty)
        value = (up * gate.to(tl.float32)).to(input_ptr.dtype.element_ty).to(tl.float32)
        absmax = tl.max(tl.abs(value), axis=1)
        scale = tl.maximum(absmax, eps) / fp8_max
        if USE_UE8M0_SCALE:
            scale = _ceil_to_ue8m0(scale)
        quant = tl.clamp(value / scale[:, None], -fp8_max, fp8_max).to(output_ptr.dtype.element_ty)

        quant_out = tl.where(valid_row[:, None], quant, zero_q)
        scale_out = tl.where(valid_row, scale.to(output_scale_ptr.dtype.element_ty), zero_s)

        out_offsets = rows_i64[:, None] * output_stride_m_i64 + cols[None, :]
        tl.store(output_ptr + out_offsets, quant_out, mask=in_aligned[:, None])
        scale_offsets = rows_i64 * output_scale_stride_m_i64 + group_id_i64 * output_scale_stride_k_i64
        tl.store(output_scale_ptr + scale_offsets, scale_out, mask=in_aligned)


@torch.no_grad()
def ep_silu_and_mul_psum_quant_fp8(
    input: torch.Tensor,  # [chunk_rows, 2 * intermediate_size] contiguous bf16/fp16
    output: torch.Tensor,  # [chunk_rows, intermediate_size] contiguous fp8
    output_scale: torch.Tensor,  # [chunk_rows, intermediate_size // group_size] fp32
    expert_ends: torch.Tensor,  # [num_local_experts] int32 exclusive ends in this chunk
    expert_alignment: int,
    group_size: int,
    *,
    total_expanded_end: torch.Tensor | None = None,
    chunk_start: int = 0,
    skip_if_empty: bool = False,
    alpha: float | None = None,
    limit: float | None = None,
    clamp_up_add_one: bool = True,
    use_ue8m0_scales: bool = True,
    eps: float = 1e-10,
):
    """Psum-bounded SwiGLU + FP8 quantization matching silu_and_mul_quant_fp8 bit-for-bit on valid rows."""
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)
    assert input.ndim == 2 and input.is_contiguous()
    assert output.ndim == 2 and output.is_contiguous()
    assert output_scale.ndim == 2
    assert input.shape[0] == output.shape[0] == output_scale.shape[0]
    assert input.shape[1] == output.shape[1] * 2
    assert input.shape[0] % expert_alignment == 0
    assert expert_ends.ndim == 1 and expert_ends.numel() > 0 and expert_ends.dtype == torch.int32
    size_n = output.shape[1]
    assert size_n % group_size == 0 and group_size == triton.next_power_of_2(group_size)
    assert output_scale.shape[1] == size_n // group_size
    if skip_if_empty:
        assert total_expanded_end is not None

    num_groups = size_n // group_size
    num_experts = expert_ends.numel()
    # Provide enough row workers per expert so even a single hot expert saturates all SMs.
    row_programs = 16 if num_experts >= 16 else 32
    grid = (num_groups, row_programs, num_experts)
    fp8_max = torch.finfo(output.dtype).max
    _ep_silu_and_mul_psum_quant_fp8_kernel[grid](
        input,
        input.stride(0),
        output,
        output.stride(0),
        output_scale,
        output_scale.stride(0),
        output_scale.stride(1),
        expert_ends,
        total_expanded_end if total_expanded_end is not None else expert_ends,
        chunk_start,
        size_n=size_n,
        limit=0.0 if limit is None else float(limit),
        alpha=1.0 if alpha is None else float(alpha),
        eps=eps,
        fp8_max=fp8_max,
        GROUP_SIZE=group_size,
        EXPERT_ALIGNMENT=expert_alignment,
        BLOCK_M=4,
        USE_LIMIT=limit is not None,
        USE_ALPHA=alpha is not None,
        CLAMP_UP_ADD_ONE=clamp_up_add_one,
        USE_GELU=ffn_use_tanh_approximate_gelu() and limit is None,
        USE_UE8M0_SCALE=use_ue8m0_scales,
        SKIP_IF_EMPTY=skip_if_empty,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["chunk_start", "chunk_end"])
def _ep_gather_chunk_async_kernel(
    chunk,
    chunk_stride_m,
    chunk_stride_k,
    chunk_start,
    chunk_end,
    weights,
    recv_src_metadata,
    metadata_stride_m,
    metadata_stride_k,
    num_valid_recv_tokens_ptr,
    total_expanded_end_ptr,
    output,
    output_stride_m,
    output_stride_k,
    compact_metadata,
    compact_metadata_stride_m,
    compact_metadata_stride_k,
    hidden_size,
    TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_METADATA: tl.constexpr,
    NEED_HIDDEN_MASK: tl.constexpr,
    INIT_OUTPUT: tl.constexpr,
):
    if not INIT_OUTPUT:
        total_expanded_end = tl.load(total_expanded_end_ptr)
        if chunk_start >= total_expanded_end:
            return

    num_valid_recv_tokens = tl.load(num_valid_recv_tokens_ptr)
    if num_valid_recv_tokens <= 0:
        return

    hidden_block_id = tl.program_id(0)
    first_recv_token_id = tl.program_id(1)
    recv_token_step = tl.num_programs(1)

    chunk_stride_m_i64 = tl.cast(chunk_stride_m, tl.int64)
    metadata_stride_m_i64 = tl.cast(metadata_stride_m, tl.int64)
    output_stride_m_i64 = tl.cast(output_stride_m, tl.int64)
    compact_metadata_stride_m_i64 = tl.cast(compact_metadata_stride_m, tl.int64)

    hidden_offsets = hidden_block_id * BLOCK_D + tl.arange(0, BLOCK_D)
    if NEED_HIDDEN_MASK:
        hidden_mask = hidden_offsets < hidden_size
        other = 0.0
    else:
        hidden_mask = None
        other = None

    for recv_token_id in range(first_recv_token_id, num_valid_recv_tokens, recv_token_step):
        recv_row = recv_token_id.to(tl.int64)
        out_ptrs = output + recv_row * output_stride_m_i64 + hidden_offsets * output_stride_k
        if INIT_OUTPUT:
            accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for topk_id in range(TOPK):
                slot = tl.load(
                    recv_src_metadata + recv_row * metadata_stride_m_i64 + (topk_id + 2) * metadata_stride_k
                )
                if slot >= chunk_start and slot < chunk_end:
                    local_row = (slot - chunk_start).to(tl.int64)
                    chunk_ptrs = chunk + local_row * chunk_stride_m_i64 + hidden_offsets * chunk_stride_k
                    value = tl.load(chunk_ptrs, mask=hidden_mask, other=other)
                    weight = tl.load(weights + slot.to(tl.int64))
                    accumulator += value.to(tl.float32) * weight
            tl.store(out_ptrs, accumulator, mask=hidden_mask)

            if hidden_block_id == 0:
                meta_offsets = tl.arange(0, BLOCK_METADATA)
                source_header = tl.load(
                    recv_src_metadata + recv_row * metadata_stride_m_i64 + meta_offsets * metadata_stride_k,
                    mask=meta_offsets < 2,
                    other=0,
                )
                compact_values = tl.where(
                    meta_offsets < 2,
                    source_header,
                    tl.where(meta_offsets == 2, recv_token_id, -1),
                )
                tl.store(
                    compact_metadata
                    + recv_row * compact_metadata_stride_m_i64
                    + meta_offsets * compact_metadata_stride_k,
                    compact_values,
                    mask=meta_offsets < TOPK + 2,
                )
        else:
            match_count = tl.zeros((), dtype=tl.int32)
            for topk_id in range(TOPK):
                slot = tl.load(
                    recv_src_metadata + recv_row * metadata_stride_m_i64 + (topk_id + 2) * metadata_stride_k
                )
                match_count += ((slot >= chunk_start) & (slot < chunk_end)).to(tl.int32)
            if match_count > 0:
                accumulator = tl.load(out_ptrs, mask=hidden_mask, other=other).to(tl.float32)
                for topk_id in range(TOPK):
                    slot = tl.load(
                        recv_src_metadata + recv_row * metadata_stride_m_i64 + (topk_id + 2) * metadata_stride_k
                    )
                    if slot >= chunk_start and slot < chunk_end:
                        local_row = (slot - chunk_start).to(tl.int64)
                        chunk_ptrs = chunk + local_row * chunk_stride_m_i64 + hidden_offsets * chunk_stride_k
                        value = tl.load(chunk_ptrs, mask=hidden_mask, other=other)
                        weight = tl.load(weights + slot.to(tl.int64))
                        accumulator += value.to(tl.float32) * weight
                tl.store(out_ptrs, accumulator, mask=hidden_mask)


@torch.no_grad()
def ep_gather_chunk_async(
    chunk: torch.Tensor,  # [chunk_rows, hidden_size]
    chunk_start: int,
    weights: torch.Tensor,  # [max_expanded_rows]
    recv_src_metadata: torch.Tensor,  # [max_recv_tokens, topk + 2]
    num_valid_recv_tokens: torch.Tensor,  # GPU int32 1-element scalar
    total_expanded_end: torch.Tensor,  # GPU int32 1-element scalar
    output: torch.Tensor,  # [max_recv_tokens, hidden_size]
    compact_metadata: torch.Tensor | None = None,  # [max_recv_tokens, topk + 2], written when init_output=True
    *,
    init_output: bool = False,
):
    """GPU-count-bounded chunk gather with fused compact metadata generation on chunk 0.

    Never reads ``recv_src_metadata`` rows at or beyond ``num_valid_recv_tokens``.
    For chunks with ``init_output=False``, exits immediately when ``chunk_start >= total_expanded_end``
    and only touches ``output`` rows that have at least one top-k slot in ``[chunk_start, chunk_end)``.
    """
    max_recv_tokens = recv_src_metadata.shape[0]
    if max_recv_tokens == 0:
        return
    topk = recv_src_metadata.shape[1] - 2
    hidden_size = output.shape[1]
    assert chunk.shape[1] == hidden_size
    assert output.shape[0] == max_recv_tokens
    if init_output:
        assert compact_metadata is not None and compact_metadata.shape == recv_src_metadata.shape
    else:
        compact_metadata = recv_src_metadata

    block_d = 1024
    token_programs = min(max_recv_tokens, 2048)
    grid = (triton.cdiv(hidden_size, block_d), token_programs)
    _ep_gather_chunk_async_kernel[grid](
        chunk=chunk,
        chunk_stride_m=chunk.stride(0),
        chunk_stride_k=chunk.stride(1),
        chunk_start=chunk_start,
        chunk_end=chunk_start + chunk.shape[0],
        weights=weights,
        recv_src_metadata=recv_src_metadata,
        metadata_stride_m=recv_src_metadata.stride(0),
        metadata_stride_k=recv_src_metadata.stride(1),
        num_valid_recv_tokens_ptr=num_valid_recv_tokens,
        total_expanded_end_ptr=total_expanded_end,
        output=output,
        output_stride_m=output.stride(0),
        output_stride_k=output.stride(1),
        compact_metadata=compact_metadata,
        compact_metadata_stride_m=compact_metadata.stride(0),
        compact_metadata_stride_k=compact_metadata.stride(1),
        hidden_size=hidden_size,
        TOPK=topk,
        BLOCK_D=block_d,
        BLOCK_METADATA=triton.next_power_of_2(topk + 2),
        NEED_HIDDEN_MASK=hidden_size % block_d != 0,
        INIT_OUTPUT=init_output,
        num_warps=2,
    )
