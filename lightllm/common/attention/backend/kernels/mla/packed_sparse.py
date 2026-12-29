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
    if selected is not None:
        compact_indices(
            indices=indices,
            extra_indices=extra_indices,
            lengths=lengths,
            extra_lengths=extra_lengths,
            selected=selected,
            counts=counts[:count],
            begin=begin,
            first_tokens=first_tokens,
            extra_tokens=extra_tokens,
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


def stage_shared_pages(
    source: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    staged: torch.Tensor,
    offsets: torch.Tensor,
    scratch: torch.Tensor,
    base: int,
    rope_dim: int,
) -> None:
    """只反量化本层实际命中的物理页。页号分配和反向映射都留在 GPU 上。"""
    pages, page_size = source.shape[:2]
    capacity = staged.shape[0] // page_size
    # 同一流内的下一次调用可复用这段 scratch。未分配的页不读取 packed KV。
    counter = scratch[:1]
    visited = scratch[1 : 1 + pages]
    physical = scratch[1 + pages : 1 + pages + capacity]
    scratch[: 1 + pages].zero_()
    physical.fill_(-1)
    _assign_pages[(indices.shape[0], triton.cdiv(indices.shape[1], 256))](
        indices=indices,
        indices_stride_r=indices.stride(0),
        indices_stride_c=indices.stride(1),
        lengths=lengths,
        visited=visited,
        counter=counter,
        physical=physical,
        offsets=offsets,
        width=indices.shape[1],
        tokens=pages * page_size,
        capacity=capacity,
        base=base,
        PAGE_SIZE=page_size,
        BLOCK=256,
        num_warps=4,
    )
    _gather_packed_nvfp4[(capacity, triton.cdiv(page_size, 4))](
        first=source,
        first_stride_p=source.stride(0),
        extra=None,
        extra_stride_p=0,
        indices=physical,
        indices_stride_r=1,
        extra_indices=None,
        extra_indices_stride_r=0,
        window_lengths=None,
        selected=None,
        counts=None,
        out=staged,
        begin=0,
        width=page_size,
        first_tokens=pages * page_size,
        FIRST_PAGE=page_size,
        EXTRA_PAGE=1,
        DIM=staged.shape[-1],
        ROPE=rope_dim,
        HAS_EXTRA=False,
        BLOCK=4,
        num_warps=4,
    )


def compact_indices(
    indices: torch.Tensor,
    extra_indices: torch.Tensor | None,
    lengths: torch.Tensor,
    extra_lengths: torch.Tensor | None,
    selected: torch.Tensor,
    counts: torch.Tensor,
    begin: int,
    first_tokens: int,
    extra_tokens: int,
    first_offsets: torch.Tensor | None = None,
    extra_offsets: torch.Tensor | None = None,
    first_page: int = 1,
    extra_page: int = 1,
    contiguous_prefix: bool = False,
) -> None:
    """移除无效索引，保留重复项与原顺序。有页映射时直接生成 FA3 页表。"""
    width = indices.shape[1]
    extra_width = extra_indices.shape[1] if extra_indices is not None else 0
    # SWA 和全量历史已有每行有效长度，可按列并行。避免长上下文编译整行的扫描。
    block = 256 if contiguous_prefix else triton.next_power_of_2(width + extra_width)
    _compact_two_sources[(counts.numel(), triton.cdiv(width + extra_width, block))](
        indices=indices,
        indices_stride_r=indices.stride(0),
        indices_stride_c=indices.stride(1),
        extra_indices=extra_indices,
        extra_indices_stride_r=extra_indices.stride(0) if extra_indices is not None else 0,
        extra_indices_stride_c=extra_indices.stride(1) if extra_indices is not None else 1,
        lengths=lengths,
        extra_lengths=extra_lengths,
        first_offsets=first_offsets,
        extra_offsets=extra_offsets,
        selected=selected,
        counts=counts,
        begin=begin,
        width=width,
        extra_width=extra_width,
        first_tokens=first_tokens,
        extra_tokens=extra_tokens,
        FIRST_PAGE=first_page,
        EXTRA_PAGE=extra_page,
        HAS_EXTRA=extra_indices is not None,
        CONTIGUOUS_PREFIX=contiguous_prefix,
        BLOCK=block,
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


@triton.jit(do_not_specialize=["indices_stride_r", "width", "tokens", "capacity", "base"])
def _assign_pages(
    indices: tl.tensor,
    indices_stride_r: int,
    indices_stride_c: tl.constexpr,
    lengths: tl.tensor,
    visited: tl.tensor,
    counter: tl.tensor,
    physical: tl.tensor,
    offsets: tl.tensor,
    width: int,
    tokens: int,
    capacity: int,
    base: int,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < tl.minimum(width, tl.load(lengths + row))
    index = tl.load(indices + row * indices_stride_r + col * indices_stride_c, valid, -1)
    page = index // PAGE_SIZE
    valid = (index >= 0) & (index < tokens)
    # 每个页只有第一次访问的线程分配一个槽，多请求共享前缀也只解码一次。
    # 同一轮标记只会从 0 变到 1。读到旧的 0 也由交换操作重新判定归属。
    pending = tl.load(visited + page, valid, 1, volatile=True) == 0
    old = tl.atomic_xchg(visited + page, 1, mask=pending, sem="relaxed")
    owner = pending & (old == 0)
    slot = tl.atomic_add(counter + tl.full((BLOCK,), 0, tl.int32), 1, mask=owner, sem="relaxed")
    tl.device_assert(~owner | (slot < capacity), "NVFP4 prefill page capacity exceeded")
    tl.store(physical + slot, page, owner & (slot < capacity))
    tl.store(offsets + page, tl.where(slot < capacity, base + slot * PAGE_SIZE, -1), owner)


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
    first_offsets: tl.tensor,
    extra_offsets: tl.tensor,
    selected: tl.tensor,
    counts: tl.tensor,
    begin: int,
    width: int,
    extra_width: int,
    first_tokens: int,
    extra_tokens: int,
    FIRST_PAGE: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    CONTIGUOUS_PREFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source_row = (row + begin).to(tl.int64)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(indices + source_row * indices_stride_r + lane * indices_stride_c, lane < width, -1)
    length = tl.load(lengths + source_row)
    valid = (lane < width) & (lane < length) & (first >= 0) & (first < first_tokens)
    index = first
    if first_offsets is not None:
        first_base = tl.load(first_offsets + first // FIRST_PAGE, valid, -1)
        valid &= first_base >= 0
        index = first_base + first % FIRST_PAGE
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
        if extra_offsets is not None:
            extra_base = tl.load(extra_offsets + extra // EXTRA_PAGE, extra_valid, -1)
            extra_valid &= extra_base >= 0
            extra = extra_base + extra % EXTRA_PAGE
        else:
            extra += first_tokens
        valid |= extra_valid
        index = tl.where(lane < width, index, extra)
    if CONTIGUOUS_PREFIX:
        # 压缩历史紧接滑窗有效段，首列 -1 的空历史不写入。
        compact = tl.where(lane < width, lane, length + lane - width)
    else:
        compact = tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(counts + row, tl.sum(valid.to(tl.int32)))
    tl.store(selected + row * (width + extra_width) + compact, index, valid)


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
    if counts is None:
        page = tl.load(indices + query)
        if page < 0:
            return
        valid = token < FIRST_PAGE
        index = page * FIRST_PAGE + token
    else:
        length = tl.load(counts + query)
        if tl.program_id(1) * BLOCK >= length:
            return
        valid = token < length
    if selected is not None:
        index = tl.load(selected + query * width + token, valid, 0)
    elif counts is not None:
        # SWA and full-history builders guarantee a contiguous prefix of valid slots.
        source_row = (query + begin).to(tl.int64)
        window = tl.load(window_lengths + source_row)
        index = tl.load(indices + source_row * indices_stride_r + token, valid & (token < window), 0)
        if HAS_EXTRA:
            extra_slot = tl.load(
                extra_indices + source_row * extra_indices_stride_r + token - window,
                valid & (token >= window),
                0,
            )
            index = tl.where(token < window, index, extra_slot + first_tokens)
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
