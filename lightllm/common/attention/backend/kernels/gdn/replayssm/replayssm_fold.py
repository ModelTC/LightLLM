# SPDX-License-Identifier: Apache-2.0
"""Fold an accepted prefix into the canonical SSM."""

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .replayssm_delta import _apply_accepted_prefix

if TYPE_CHECKING:
    from lightllm.common.attention.state.bounded_att.gdn.replay_gdn_state import ReplayGDNState
    from lightllm.common.attention.state.bounded_att.kda.replay_kda_state import ReplayKDAState


@triton.jit
def _fold_prefix(
    State,
    RawKeys,
    RawValues,
    Gates,
    Betas,
    Cursors,
    Reqs,
    SLOTS: tl.constexpr,
    HV: tl.constexpr,
    KH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    HOLD: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    KDA: tl.constexpr,
    STRIDE_LAYER: tl.constexpr,
    STRIDE_SLOT: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_K: tl.constexpr,
    STRIDE_V: tl.constexpr,
    Cu=None,
):
    # 将 cursor 指向的 accepted history 写回 canonical state。
    iv, row, lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    req = tl.load(Reqs + row).to(tl.int64)
    if req == HOLD:
        return
    prefix_len = tl.load(Cursors + req)
    if prefix_len == 0:
        return
    if Cu is not None:
        width = tl.load(Cu + row + 1) - tl.load(Cu + row)
        if (width == 0) | (prefix_len + width <= L):
            return
    linear_layer_idx, head = lh // HV, lh % HV
    # history 是连续分配的。canonical SSM 可能带大于 int32 的层距，地址必须用真实 stride 的 int64。
    layer64 = linear_layer_idx.to(tl.int64)
    head64 = head.to(tl.int64)
    slot = (linear_layer_idx * SLOTS + req) * HV + head
    key_slot = (linear_layer_idx * SLOTS + req) * KH + head // (HV // KH)
    kk = tl.arange(0, BK)
    vv = iv * BV + tl.arange(0, BV)
    sp = (
        State
        + layer64 * STRIDE_LAYER
        + req * STRIDE_SLOT
        + head64 * STRIDE_HEAD
        + kk[:, None].to(tl.int64) * STRIDE_K
        + vv[None, :].to(tl.int64) * STRIDE_V
    )
    state = tl.load(sp, (kk[:, None] < K) & (vv[None, :] < V), 0).to(tl.float32)
    # cursor 可能暂时超过容量。循环只走容量内的槽，越界步不读 history，也不更新 state。
    state = _apply_accepted_prefix(
        state, RawKeys, RawValues, Gates, Betas, key_slot, slot, kk, vv, prefix_len, K, V, L, KDA
    )
    tl.store(sp, state, (kk[:, None] < K) & (vv[None, :] < V))
    # cursor 不在这里清。和折回并行的其他线程块还要读原来的长度，清零放到 kernel 结束之后。


def fold_prefix(
    state: "ReplayGDNState | ReplayKDAState",
    reqs: torch.Tensor,
    run_config: dict[str, int] | None = None,
    *,
    linear_layer_idx: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> None:
    """把 cursor 覆盖的已接受前缀折进 canonical SSM。

    decode 可传入当前层和窗口边界，只在历史容纳不下本轮 token 时折回。
    """

    if run_config is None:
        run_config = {"BV": 32, "num_warps": 4, "num_stages": 3}
    bv = run_config["BV"]
    num_warps = run_config["num_warps"]
    num_stages = run_config["num_stages"]
    selected = slice(None) if linear_layer_idx is None else slice(linear_layer_idx, linear_layer_idx + 1)
    ssm = state.ssm_state[selected]
    layers, slots, hv, k, v = ssm.shape
    layer_stride, slot_stride, head_stride, key_stride, value_stride = ssm.stride()
    _fold_prefix[(triton.cdiv(v, bv), reqs.numel(), layers * hv)](
        State=ssm,
        RawKeys=state.raw_keys[selected],
        RawValues=state.raw_values[selected],
        Gates=state.gates[selected],
        Betas=state.betas[selected],
        Cursors=state.cursors,
        Reqs=reqs,
        SLOTS=slots,
        HV=hv,
        KH=state.num_key_heads,
        K=k,
        V=v,
        L=state.capacity,
        HOLD=state.hold_req_id,
        BK=triton.next_power_of_2(k),
        BV=bv,
        KDA=state.kda,
        STRIDE_LAYER=layer_stride,
        STRIDE_SLOT=slot_stride,
        STRIDE_HEAD=head_stride,
        STRIDE_K=key_stride,
        STRIDE_V=value_stride,
        Cu=cu_seqlens,
        num_warps=num_warps,
        num_stages=num_stages,
    )
