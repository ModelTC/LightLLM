"""Bounded selected-KV staging for packed NVFP4 shared-KV attention.

The two independently paged sources may have different page sizes/strides.
Sparse indices and lengths describe visibility; an optional attention sink
adds a zero-valued entry to the same softmax denominator.
"""

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4 import decode_e2m1


def stage_selected_kv(
    first: torch.Tensor,
    extra: torch.Tensor | None,
    indices: torch.Tensor,
    extra_indices: torch.Tensor | None,
    lengths: torch.Tensor,
    extra_lengths: torch.Tensor | None,
    selected: torch.Tensor | None,
    counts: torch.Tensor,
    staged: torch.Tensor,
    begin: int,
    count: int,
    first_page: int,
    extra_page: int,
    rope_dim: int,
):
    width = indices.shape[1]
    extra_width = extra_indices.shape[1] if extra is not None else 0
    total_width = width + extra_width
    dim = staged.shape[-1]
    if selected is not None:
        _compact_two_sources[(count,)](
            Indices=indices,
            ExtraIndices=extra_indices,
            Lengths=lengths,
            ExtraLengths=extra_lengths,
            Selected=selected,
            Counts=counts,
            begin=begin,
            index_row_stride=indices.stride(0),
            extra_row_stride=extra_indices.stride(0) if extra is not None else 0,
            INDEX_COL_STRIDE=indices.stride(1),
            EXTRA_COL_STRIDE=extra_indices.stride(1) if extra is not None else 0,
            width=width,
            extra_width=extra_width,
            HAS_EXTRA=extra is not None,
            FIRST_TOKENS=first.shape[0] * first_page,
            EXTRA_TOKENS=extra.shape[0] * extra_page if extra is not None else 0,
            BLOCK=triton.next_power_of_2(total_width),
        )
    _gather_packed_nvfp4[(count, triton.cdiv(total_width, 4))](
        First=first,
        Indices=indices,
        ExtraIndices=extra_indices,
        WindowLengths=lengths,
        begin=begin,
        stride=indices.stride(0),
        extra_stride=extra_indices.stride(0) if extra_indices is not None else 0,
        Extra=extra,
        Selected=selected,
        Counts=counts,
        Out=staged,
        width=total_width,
        FIRST_TOKENS=first.shape[0] * first_page,
        FIRST_PAGE=first_page,
        EXTRA_PAGE=extra_page,
        FIRST_STRIDE=first.stride(0),
        EXTRA_STRIDE=extra.stride(0) if extra is not None else 0,
        DIM=dim,
        ROPE=rope_dim,
        HAS_EXTRA=extra is not None,
        BLOCK=4,
        num_warps=4,
    )


def apply_sink(
    result: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor | None,
    counts: torch.Tensor,
    out: torch.Tensor,
    begin: int,
):
    count, heads, dim = result.shape
    _apply_sink[(count, heads)](
        Native=result,
        Lse=lse,
        Sink=sink,
        Counts=counts,
        Out=out,
        begin=begin,
        NS=result.stride(),
        lse_head_stride=lse.stride(0),
        lse_row_stride=lse.stride(1),
        OS=out.stride(),
        HEADS=heads,
        DIM=dim,
        HAS_SINK=sink is not None,
        BLOCK=triton.next_power_of_2(dim),
        num_warps=4,
    )


@triton.jit(do_not_specialize=["begin", "index_row_stride", "extra_row_stride", "width", "extra_width"])
def _compact_two_sources(
    Indices: tl.tensor,
    ExtraIndices: tl.tensor,
    Lengths: tl.tensor,
    ExtraLengths: tl.tensor,
    Selected: tl.tensor,
    Counts: tl.tensor,
    begin: tl.tensor,
    index_row_stride: tl.tensor,
    extra_row_stride: tl.tensor,
    INDEX_COL_STRIDE: tl.constexpr,
    EXTRA_COL_STRIDE: tl.constexpr,
    width: tl.tensor,
    extra_width: tl.tensor,
    HAS_EXTRA: tl.constexpr,
    FIRST_TOKENS: tl.constexpr,
    EXTRA_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    first = tl.load(Indices + (row + begin).to(tl.int64) * index_row_stride + lane * INDEX_COL_STRIDE, lane < width, -1)
    length = tl.load(Lengths + row + begin)
    valid = (lane < width) & (lane < length) & (first >= 0) & (first < FIRST_TOKENS)
    index = first
    if HAS_EXTRA:
        extra_lane = lane - width
        extra = tl.load(
            ExtraIndices + (row + begin).to(tl.int64) * extra_row_stride + extra_lane * EXTRA_COL_STRIDE,
            (extra_lane >= 0) & (extra_lane < extra_width),
            -1,
        )
        extra_length = tl.load(ExtraLengths + row + begin)
        extra_valid = (
            (extra_lane >= 0)
            & (extra_lane < extra_width)
            & (extra_lane < extra_length)
            & (extra >= 0)
            & (extra < EXTRA_TOKENS)
        )
        valid |= extra_valid
        index = tl.where(lane < width, first, extra + FIRST_TOKENS)
    compact = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(Selected + row * (width + extra_width) + compact, index, valid)
    tl.store(Counts + row, tl.sum(valid.to(tl.int32)))


@triton.jit(do_not_specialize=["width", "begin", "stride", "extra_stride"])
def _gather_packed_nvfp4(
    First: tl.tensor,
    Indices: tl.tensor,
    ExtraIndices: tl.tensor,
    WindowLengths: tl.tensor,
    begin: tl.tensor,
    stride: tl.tensor,
    extra_stride: tl.tensor,
    Extra: tl.tensor,
    Selected: tl.tensor,
    Counts: tl.tensor,
    Out: tl.tensor,
    width: tl.tensor,
    FIRST_TOKENS: tl.constexpr,
    FIRST_PAGE: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    FIRST_STRIDE: tl.constexpr,
    EXTRA_STRIDE: tl.constexpr,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    token = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dim = tl.arange(0, triton.next_power_of_2(DIM))
    NOPE: tl.constexpr = DIM - ROPE
    DATA: tl.constexpr = NOPE // 2 + ROPE * 2
    SCALES: tl.constexpr = triton.cdiv(NOPE // 16, 8) * 8
    length = tl.load(Counts + query)
    if tl.program_id(1) * BLOCK >= length:
        return
    valid = token < length
    if Selected is not None:
        index = tl.load(Selected + query * width + token, valid, 0).to(tl.int64)
    else:
        # SWA and C128 builders guarantee a contiguous prefix of valid slots.
        source_row = query + begin
        window = tl.load(WindowLengths + source_row)
        index = tl.load(Indices + source_row * stride + token, valid & (token < window), 0).to(tl.int64)
        if HAS_EXTRA:
            c128 = tl.load(ExtraIndices + source_row * extra_stride + token - window, valid & (token >= window), 0).to(
                tl.int64
            )
            index = tl.where(token < window, index, c128 + FIRST_TOKENS)
    data = First + index // FIRST_PAGE * FIRST_STRIDE + index % FIRST_PAGE * DATA
    scales = First + index // FIRST_PAGE * FIRST_STRIDE + FIRST_PAGE * DATA + index % FIRST_PAGE * SCALES
    if HAS_EXTRA:
        extra = index - FIRST_TOKENS
        extra_data = Extra + extra // EXTRA_PAGE * EXTRA_STRIDE + extra % EXTRA_PAGE * DATA
        extra_scales = Extra + extra // EXTRA_PAGE * EXTRA_STRIDE + EXTRA_PAGE * DATA + extra % EXTRA_PAGE * SCALES
        data = tl.where(index >= FIRST_TOKENS, extra_data, data)
        scales = tl.where(index >= FIRST_TOKENS, extra_scales, scales)
    packed = tl.load(data[:, None] + dim[None, :] // 2, valid[:, None] & (dim[None, :] < NOPE), 0)
    scale = tl.load(scales[:, None] + dim[None, :] // 16, valid[:, None] & (dim[None, :] < NOPE), 0)
    values = decode_e2m1(packed=packed, feature_offsets=dim[None, :]).to(tl.float32) * scale.to(
        tl.float8e4nv, bitcast=True
    ).to(tl.float32)
    tail = (data + NOPE // 2).to(tl.pointer_type(tl.bfloat16))
    rope = tl.load(
        tail[:, None] + dim[None, :] - NOPE, valid[:, None] & (dim[None, :] >= NOPE) & (dim[None, :] < DIM), 0
    )
    values = tl.where(dim[None, :] < NOPE, values, rope)
    tl.store(
        Out + (query * width + token[:, None]) * DIM + dim[None, :],
        values,
        valid[:, None] & (dim[None, :] < DIM),
    )


@triton.jit(do_not_specialize=["begin", "lse_head_stride", "lse_row_stride"])
def _apply_sink(
    Native: tl.tensor,
    Lse: tl.tensor,
    Sink: tl.tensor,
    Counts: tl.tensor,
    Out: tl.tensor,
    begin: tl.tensor,
    NS: tl.constexpr,
    lse_head_stride: tl.tensor,
    lse_row_stride: tl.tensor,
    OS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, BLOCK)
    value = tl.load(Native + row * NS[0] + head * NS[1] + d * NS[2], d < DIM, 0).to(tl.float32)
    if HAS_SINK:
        lse = tl.load(Lse + head * lse_head_stride + row * lse_row_stride)
        sink = tl.load(Sink + head).to(tl.float32)
        value *= tl.sigmoid(lse - sink)
    nonempty = tl.load(Counts + row) > 0
    tl.store(
        Out + (row + begin).to(tl.int64) * OS[0] + head * OS[1] + d * OS[2], tl.where(nonempty, value, 0.0), d < DIM
    )
