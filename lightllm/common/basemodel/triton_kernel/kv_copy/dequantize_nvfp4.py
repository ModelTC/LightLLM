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
            Tiles=tile_requests,
            Batch=requests.numel(),
            K=k,
            V=v,
            KO=k_out,
            VO=v_out,
            TABLE=table,
            REQ=requests,
            LENGTH=lengths,
            CU=cu_seqlens,
            Capacity=k_out.shape[0],
            KS=k.stride(),
            VS=v.stride(),
            TS=table.stride(),
            HEADS=heads,
            DIM=dim,
            BT=16,
            num_warps=4,
        )


@triton.jit(do_not_specialize=["Capacity", "Batch"])
def _dequantize(
    Tiles: tl.tensor,
    Batch: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    KO: tl.tensor,
    VO: tl.tensor,
    TABLE: tl.tensor,
    REQ: tl.tensor,
    LENGTH: tl.tensor,
    CU: tl.tensor,
    Capacity: tl.tensor,
    KS: tl.constexpr,
    VS: tl.constexpr,
    TS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BT: tl.constexpr,
):
    tile, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if LENGTH is not None:
        # Mixed prefixes may leave a tail in the host-sized staging buffer.
        # FA3 can load masked lanes in a final tile. Never let 0 * NaN reach V.
        if Batch > 1:
            used = tl.load(CU + Batch).to(tl.int64)
            tail = used + (batch.to(tl.int64) * tl.num_programs(0) + tile) * BT
            if tail < Capacity:
                rows = tail + tl.arange(0, BT)
                dst = (rows[:, None] * HEADS + head) * DIM + tl.arange(0, DIM)[None, :]
                tl.store(KO + dst, 0, rows[:, None] < Capacity)
                tl.store(VO + dst, 0, rows[:, None] < Capacity)
    if Tiles is not None:
        batch = tl.load(Tiles + tile)
        if batch >= Batch:
            return
    start = tl.load(CU + batch).to(tl.int64)
    if Tiles is not None:
        tile = tile - batch - start // BT
    length = tl.load(CU + batch + 1) - start
    prefix = tl.load(LENGTH + batch) - length if LENGTH is not None else 0
    if tile * BT >= length:
        return
    token = tile * BT + tl.arange(0, BT)
    dim = tl.arange(0, DIM)
    request = tl.load(REQ + batch).to(tl.int64)
    ks0 = tl.cast(KS[0], tl.int64)
    vs0 = tl.cast(VS[0], tl.int64)
    slot = tl.load(TABLE + request * TS[0] + (prefix + token) * TS[1], token < length, other=0)
    km = slot[:, None] * ks0 + head * KS[1]
    vm = slot[:, None] * vs0 + head * VS[1]
    mask = token[:, None] < length
    kd = decode_e2m1(packed=tl.load(K + km + (dim[None, :] // 2) * KS[2], mask, other=0), feature_offsets=dim[None, :])
    vd = decode_e2m1(packed=tl.load(V + vm + (dim[None, :] // 2) * VS[2], mask, other=0), feature_offsets=dim[None, :])
    ks = tl.load(K + km + (DIM // 2 + dim[None, :] // 16) * KS[2], mask, other=0)
    vs = tl.load(V + vm + (DIM // 2 + dim[None, :] // 16) * VS[2], mask, other=0)
    dst = ((start + token[:, None]) * HEADS + head) * DIM + dim[None, :]
    tl.store(KO + dst, kd.to(tl.float32) * ks.to(tl.float8e4nv, bitcast=True).to(tl.float32), mask)
    tl.store(VO + dst, vd.to(tl.float32) * vs.to(tl.float8e4nv, bitcast=True).to(tl.float32), mask)
