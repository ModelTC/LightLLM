# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_kda_state(
    pool,
    packed,
    indices,
    indices_stride,
    cu_seqlens,
    cu_seqlens_stride,
    pool_slots: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    stride_slot: tl.constexpr,
    stride_head: tl.constexpr,
    stride_key: tl.constexpr,
    stride_value: tl.constexpr,
    STORE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seq = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)
    slot = tl.load(indices + seq * tl.cast(indices_stride, tl.int64)).to(tl.int64)
    slot = tl.where(slot < 0, slot + pool_slots, slot)
    valid_slot = (slot >= 0) & (slot < pool_slots)
    active = valid_slot
    if STORE:
        cu_stride = tl.cast(cu_seqlens_stride, tl.int64)
        active = valid_slot & (tl.load(cu_seqlens + (seq + 1) * cu_stride) > tl.load(cu_seqlens + seq * cu_stride))
    if active:
        key = ((tile // tl.cdiv(dim, BLOCK)) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        value = ((tile % tl.cdiv(dim, BLOCK)) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        mask = (key[:, None] < dim) & (value[None, :] < dim)
        canonical = (
            pool + slot * stride_slot + head * stride_head + key[:, None] * stride_key + value[None, :] * stride_value
        )
        transposed = packed + ((seq * heads + head) * dim + value[None, :]) * dim + key[:, None]
        if STORE:
            tl.store(canonical, tl.load(transposed, mask, 0), mask)
        else:
            tl.store(transposed, tl.load(canonical, mask, 0), mask)


def gather_kda_state(states, indices):
    assert states.ndim == 4, f"states must be 4D, got {states.shape}"
    assert indices.ndim == 1, f"indices must be 1D, got {indices.shape}"
    pool_slots, heads, key_dim, value_dim = states.shape
    assert key_dim == value_dim == 128
    packed = torch.zeros(
        (indices.numel(), heads, value_dim, key_dim),
        device=states.device,
        dtype=states.dtype,
    )
    if indices.numel() and pool_slots > 0:
        _copy_kda_state[(indices.numel(), heads, 16)](
            states,
            packed,
            indices,
            indices.stride(0),
            None,
            0,
            pool_slots,
            heads,
            key_dim,
            *states.stride(),
            STORE=False,
            BLOCK=32,
        )
    return packed


def scatter_kda_state(packed, states, indices, cu_seqlens):
    assert states.ndim == 4 and packed.ndim == 4, f"states/packed must be 4D, got {states.shape} / {packed.shape}"
    assert (
        indices.ndim == 1 and cu_seqlens.ndim == 1
    ), f"indices/cu_seqlens must be 1D, got {indices.shape} / {cu_seqlens.shape}"
    pool_slots, heads, key_dim, value_dim = states.shape
    assert key_dim == value_dim == 128
    assert (
        cu_seqlens.numel() == indices.numel() + 1
    ), f"cu_seqlens length ({cu_seqlens.numel()}) must equal indices length + 1 ({indices.numel() + 1})"
    if indices.numel() and pool_slots > 0:
        assert packed.shape == (
            indices.numel(),
            heads,
            value_dim,
            key_dim,
        ), f"packed shape {packed.shape} != {(indices.numel(), heads, value_dim, key_dim)}"
        if not packed.is_contiguous():
            packed = packed.contiguous()
        _copy_kda_state[(indices.numel(), heads, 16)](
            states,
            packed,
            indices,
            indices.stride(0),
            cu_seqlens,
            cu_seqlens.stride(0),
            pool_slots,
            heads,
            key_dim,
            *states.stride(),
            STORE=True,
            BLOCK=32,
        )
