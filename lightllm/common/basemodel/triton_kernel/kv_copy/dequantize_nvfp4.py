"""Gather visible NVFP4 KV once into a request-packed, temporary compute buffer."""

import torch
import triton
import triton.language as tl

from .nvfp4 import decode_e2m1


def plan_dequant_tiles(cu_seqlens: torch.Tensor, total: int, max_length: int) -> torch.Tensor | None:
    """Bound skewed grids to one tile per 16 tokens plus at most one extra per request."""
    batch = cu_seqlens.numel() - 1
    tiles = total // 16 + batch
    if triton.cdiv(max_length, 16) * batch <= 2 * tiles:
        return None
    # floor(cu[i]/16) + i leaves at least ceil(length[i]/16) tiles per request.
    ends = cu_seqlens[1:] // 16 + torch.arange(1, batch + 1, dtype=torch.int32, device=cu_seqlens.device)
    ids = torch.arange(tiles, dtype=torch.int32, device=cu_seqlens.device)
    return torch.searchsorted(ends, ids, right=True, out_int32=True)


def dequantize_nvfp4_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    lengths: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    max_length: int,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    tile_requests: torch.Tensor | None,
):
    """Decode each request’s visible suffix, including the quantized current chunk.

    The caller supplies CPU-known bounds; this operation never reads lengths back
    to the host. Output rows are concatenated in request order for varlen FA3.
    """
    assert k.dtype == v.dtype == torch.uint8
    assert k_out.shape == v_out.shape and k_out.is_contiguous() and v_out.is_contiguous()
    heads, dim = k_out.shape[1:]
    assert k.shape[1:] == v.shape[1:] == (heads, dim // 2 + dim // 16)
    if requests.numel() and max_length:
        grid = (
            (triton.cdiv(max_length, 16), requests.numel(), heads)
            if tile_requests is None
            else (tile_requests.numel(), 1, heads)
        )
        _dequantize[grid](
            tiles=tile_requests,
            batch_size=requests.numel(),
            k=k,
            k_stride_t=k.stride(0),
            k_stride_h=k.stride(1),
            k_stride_d=k.stride(2),
            v=v,
            v_stride_t=v.stride(0),
            v_stride_h=v.stride(1),
            v_stride_d=v.stride(2),
            ko=k_out,
            vo=v_out,
            table=table,
            table_stride_r=table.stride(0),
            table_stride_t=table.stride(1),
            req=requests,
            length_ptr=lengths,
            cu=cu_seqlens,
            capacity=k_out.shape[0],
            HEADS=heads,
            DIM=dim,
            BT=16,
            num_warps=4,
        )


@triton.jit(do_not_specialize=["capacity", "batch_size"])
def _dequantize(
    tiles: tl.tensor,
    batch_size: int,
    k: tl.tensor,
    k_stride_t: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_d: tl.constexpr,
    v: tl.tensor,
    v_stride_t: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_d: tl.constexpr,
    ko: tl.tensor,
    vo: tl.tensor,
    table: tl.tensor,
    table_stride_r: tl.constexpr,
    table_stride_t: tl.constexpr,
    req: tl.tensor,
    length_ptr: tl.tensor,
    cu: tl.tensor,
    capacity: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BT: tl.constexpr,
):
    tile, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if length_ptr is not None:
        # Mixed prefixes may leave a tail in the host-sized staging buffer.
        # FA3 can load masked lanes in a final tile. Never let 0 * NaN reach V.
        if batch_size > 1:
            used = tl.load(cu + batch_size).to(tl.int64)
            tail = used + (batch.to(tl.int64) * tl.num_programs(0) + tile) * BT
            if tail < capacity:
                rows = tail + tl.arange(0, BT)
                dst = (rows[:, None] * HEADS + head) * DIM + tl.arange(0, DIM)[None, :]
                tl.store(ko + dst, 0, rows[:, None] < capacity)
                tl.store(vo + dst, 0, rows[:, None] < capacity)
    if tiles is not None:
        batch = tl.load(tiles + tile)
        if batch >= batch_size:
            return
    start = tl.load(cu + batch).to(tl.int64)
    if tiles is not None:
        tile = tile - batch - start // BT
    length = tl.load(cu + batch + 1) - start
    prefix = tl.load(length_ptr + batch) - length if length_ptr is not None else 0
    if tile * BT >= length:
        return
    token = tile * BT + tl.arange(0, BT)
    dim = tl.arange(0, DIM)
    request = tl.load(req + batch).to(tl.int64)
    ks0 = tl.cast(k_stride_t, tl.int64)
    vs0 = tl.cast(v_stride_t, tl.int64)
    slot = tl.load(table + request * table_stride_r + (prefix + token) * table_stride_t, token < length, other=0)
    km = slot[:, None] * ks0 + head * k_stride_h
    vm = slot[:, None] * vs0 + head * v_stride_h
    mask = token[:, None] < length
    kd = decode_e2m1(
        packed=tl.load(k + km + (dim[None, :] // 2) * k_stride_d, mask, other=0), feature_offsets=dim[None, :]
    )
    vd = decode_e2m1(
        packed=tl.load(v + vm + (dim[None, :] // 2) * v_stride_d, mask, other=0), feature_offsets=dim[None, :]
    )
    ks = tl.load(k + km + (DIM // 2 + dim[None, :] // 16) * k_stride_d, mask, other=0)
    vs = tl.load(v + vm + (DIM // 2 + dim[None, :] // 16) * v_stride_d, mask, other=0)
    dst = ((start + token[:, None]) * HEADS + head) * DIM + dim[None, :]
    tl.store(ko + dst, kd.to(tl.float32) * ks.to(tl.float8e4nv, bitcast=True).to(tl.float32), mask)
    tl.store(vo + dst, vd.to(tl.float32) * vs.to(tl.float8e4nv, bitcast=True).to(tl.float32), mask)
