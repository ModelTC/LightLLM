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
) -> None:
    width = indices.shape[1]
    extra_width = extra_indices.shape[1] if extra is not None else 0
    total_width = width + extra_width
    dim = staged.shape[-1]
    first_tokens = first.shape[0] * first_page
    extra_tokens = extra.shape[0] * extra_page if extra is not None else 0
    assert indices.stride(1) == 1, "indices must be contiguous along the selection axis"
    assert counts.stride(0) == 1, "counts must be contiguous"
    if extra is not None:
        assert extra_indices.stride(1) == 1, "extra_indices must be contiguous along the selection axis"
    if selected is not None:
        _compact_two_sources[(count,)](
            indices=indices,
            indices_stride_r=indices.stride(0),
            indices_stride_c=indices.stride(1),
            extra_indices=extra_indices,
            extra_indices_stride_r=extra_indices.stride(0) if extra is not None else 0,
            extra_indices_stride_c=extra_indices.stride(1) if extra is not None else 1,
            lengths=lengths,
            extra_lengths=extra_lengths,
            selected=selected,
            counts=counts,
            begin=begin,
            width=width,
            extra_width=extra_width,
            first_tokens=first_tokens,
            extra_tokens=extra_tokens,
            HAS_EXTRA=extra is not None,
            BLOCK=triton.next_power_of_2(total_width),
            num_warps=4,
        )
    _gather_packed_nvfp4[(count, triton.cdiv(total_width, 4))](
        first=first,
        first_stride_p=first.stride(0),
        extra=extra,
        extra_stride_p=extra.stride(0) if extra is not None else 0,
        indices=indices,
        indices_stride_r=indices.stride(0),
        extra_indices=extra_indices,
        extra_indices_stride_r=extra_indices.stride(0) if extra_indices is not None else 0,
        window_lengths=lengths,
        selected=selected,
        counts=counts,
        out=staged,
        begin=begin,
        width=total_width,
        first_tokens=first_tokens,
        FIRST_PAGE=first_page,
        EXTRA_PAGE=extra_page,
        DIM=dim,
        ROPE=rope_dim,
        HAS_EXTRA=extra is not None,
        BLOCK=4,
        num_warps=4,
    )


def apply_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor | None,
    counts: torch.Tensor,
) -> None:
    count, heads, dim = out.shape
    _apply_sink[(count, heads)](
        out=out,
        out_stride_r=out.stride(0),
        out_stride_h=out.stride(1),
        out_stride_d=out.stride(2),
        lse=lse,
        lse_stride_h=lse.stride(0),
        lse_stride_r=lse.stride(1),
        sink=sink,
        counts=counts,
        DIM=dim,
        HAS_SINK=sink is not None,
        BLOCK=triton.next_power_of_2(dim),
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "indices_stride_r",
        "extra_indices_stride_r",
        "begin",
        "width",
        "extra_width",
        "first_tokens",
        "extra_tokens",
    ]
)
def _compact_two_sources(
    indices: tl.tensor,
    indices_stride_r: int,
    indices_stride_c: tl.constexpr,
    extra_indices: tl.tensor,
    extra_indices_stride_r: int,
    extra_indices_stride_c: tl.constexpr,
    lengths: tl.tensor,
    extra_lengths: tl.tensor,
    selected: tl.tensor,
    counts: tl.tensor,
    begin: int,
    width: int,
    extra_width: int,
    first_tokens: int,
    extra_tokens: int,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source_row = (row + begin).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    first = tl.load(indices + source_row * indices_stride_r + lane * indices_stride_c, lane < width, -1)
    length = tl.load(lengths + source_row)
    valid = (lane < width) & (lane < length) & (first >= 0) & (first < first_tokens)
    index = first
    if HAS_EXTRA:
        extra_lane = lane - width
        extra = tl.load(
            extra_indices + source_row * extra_indices_stride_r + extra_lane * extra_indices_stride_c,
            (extra_lane >= 0) & (extra_lane < extra_width),
            -1,
        )
        extra_length = tl.load(extra_lengths + source_row)
        extra_valid = (
            (extra_lane >= 0)
            & (extra_lane < extra_width)
            & (extra_lane < extra_length)
            & (extra >= 0)
            & (extra < extra_tokens)
        )
        valid |= extra_valid
        index = tl.where(lane < width, first, extra + first_tokens)
    compact = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(selected + row * (width + extra_width) + compact, index, valid)
    tl.store(counts + row, tl.sum(valid.to(tl.int32)))


@triton.jit(do_not_specialize=["indices_stride_r", "extra_indices_stride_r", "begin", "width", "first_tokens"])
def _gather_packed_nvfp4(
    first: tl.tensor,
    first_stride_p: tl.constexpr,
    extra: tl.tensor,
    extra_stride_p: tl.constexpr,
    indices: tl.tensor,
    indices_stride_r: int,
    extra_indices: tl.tensor,
    extra_indices_stride_r: int,
    window_lengths: tl.tensor,
    selected: tl.tensor,
    counts: tl.tensor,
    out: tl.tensor,
    begin: int,
    width: int,
    first_tokens: int,
    FIRST_PAGE: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0)
    token = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dim = tl.arange(0, triton.next_power_of_2(DIM))
    NOPE: tl.constexpr = DIM - ROPE
    DATA: tl.constexpr = NOPE // 2 + ROPE * 2
    SCALES: tl.constexpr = triton.cdiv(NOPE // 16, 8) * 8
    length = tl.load(counts + query)
    if tl.program_id(1) * BLOCK >= length:
        return
    valid = token < length
    if selected is not None:
        index = tl.load(selected + query * width + token, valid, 0)
    else:
        # SWA and C128 builders guarantee a contiguous prefix of valid slots.
        source_row = (query + begin).to(tl.int64)
        window = tl.load(window_lengths + source_row)
        index = tl.load(indices + source_row * indices_stride_r + token, valid & (token < window), 0)
        if HAS_EXTRA:
            c128 = tl.load(
                extra_indices + source_row * extra_indices_stride_r + token - window,
                valid & (token >= window),
                0,
            )
            index = tl.where(token < window, index, c128 + first_tokens)
    first_stride_i64 = tl.cast(first_stride_p, tl.int64)
    first_page_base = (index // FIRST_PAGE) * first_stride_i64
    first_token_in_page = index % FIRST_PAGE
    data = first + first_page_base + first_token_in_page * DATA
    scales = first + first_page_base + FIRST_PAGE * DATA + first_token_in_page * SCALES
    if HAS_EXTRA:
        extra_stride_i64 = tl.cast(extra_stride_p, tl.int64)
        extra_index = index - first_tokens
        extra_page_base = (extra_index // EXTRA_PAGE) * extra_stride_i64
        extra_token_in_page = extra_index % EXTRA_PAGE
        extra_data = extra + extra_page_base + extra_token_in_page * DATA
        extra_scales = extra + extra_page_base + EXTRA_PAGE * DATA + extra_token_in_page * SCALES
        is_extra = index >= first_tokens
        data = tl.where(is_extra, extra_data, data)
        scales = tl.where(is_extra, extra_scales, scales)
    packed = tl.load(data[:, None] + dim[None, :] // 2, valid[:, None] & (dim[None, :] < NOPE), 0)
    scale = tl.load(scales[:, None] + dim[None, :] // 16, valid[:, None] & (dim[None, :] < NOPE), 0)
    values = decode_e2m1(packed=packed, feature_offsets=dim[None, :]).to(tl.float32) * scale.to(
        tl.float8e4nv, bitcast=True
    ).to(tl.float32)
    tail = (data + NOPE // 2).to(tl.pointer_type(tl.bfloat16))
    rope = tl.load(
        tail[:, None] + dim[None, :] - NOPE,
        valid[:, None] & (dim[None, :] >= NOPE) & (dim[None, :] < DIM),
        0,
    )
    values = tl.where(dim[None, :] < NOPE, values, rope)
    tl.store(
        out + (query * width + token[:, None]) * DIM + dim[None, :],
        values,
        valid[:, None] & (dim[None, :] < DIM),
    )


@triton.jit(do_not_specialize=["lse_stride_h", "lse_stride_r"])
def _apply_sink(
    out: tl.tensor,
    out_stride_r: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    lse: tl.tensor,
    lse_stride_h: int,
    lse_stride_r: int,
    sink: tl.tensor,
    counts: tl.tensor,
    DIM: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, BLOCK)
    out_offset = row * tl.cast(out_stride_r, tl.int64) + head * tl.cast(out_stride_h, tl.int64) + d * out_stride_d
    value = tl.load(out + out_offset, d < DIM, 0).to(tl.float32)
    if HAS_SINK:
        lse_value = tl.load(lse + head * lse_stride_h + row * lse_stride_r)
        sink_value = tl.load(sink + head).to(tl.float32)
        value *= tl.sigmoid(lse_value - sink_value)
    nonempty = tl.load(counts + row) > 0
    tl.store(out + out_offset, tl.where(nonempty, value, 0.0), d < DIM)
