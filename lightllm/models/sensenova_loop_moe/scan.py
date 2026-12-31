"""变长 StateLoop 扫描，按请求隔离前缀和当前批次的逐 token 状态。"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _compose(a_left, q_left, a_right, q_right):
    # 接续两个仿射更新，先执行左段，再执行右段。
    return a_right * a_left, a_right * q_left + q_right


@triton.jit
def _state_loop_kernel(
    candidate_ptr,
    delta_ptr,
    a_log_ptr,
    p_diag_ptr,
    gamma_ptr,
    previous_ptr,
    carry_ptr,
    pending_ptr,
    cu_seqlens_ptr,
    requests_ptr,
    lengths_ptr,
    out_ptr,
    stride_carry: tl.constexpr,
    VERIFY_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    segment = tl.program_id(1)
    req = tl.load(requests_ptr + segment)
    if req < 0:
        return
    start = tl.load(cu_seqlens_ptr + segment)
    end = tl.load(cu_seqlens_ptr + segment + 1)
    if end <= start:
        return
    length = tl.load(lengths_ptr + segment)
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    valid = d < DIM
    cache = carry_ptr + req.to(tl.int64) * stride_carry + d
    # 新请求可能复用旧槽。空前缀始终从零开始。
    carry = tl.load(cache, mask=valid & (length > end - start), other=0.0)
    decay = -tl.exp(tl.load(a_log_ptr + d, mask=valid, other=0.0))
    if previous_ptr is not None:
        projection = tl.load(p_diag_ptr + d, mask=valid, other=0.0)
        gamma = tl.load(gamma_ptr)
    t = tl.arange(0, BLOCK_T)
    for base in range(start, end, BLOCK_T):
        row = base + t
        offset = row[:, None].to(tl.int64) * DIM + d[None, :]
        mask = (row[:, None] < end) & valid[None, :]
        u = tl.load(candidate_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(delta_ptr + offset, mask=mask, other=0.0)
        delta = tl.maximum(delta, 0.0) + libdevice.log1p(tl.exp(-tl.abs(delta)))
        z = decay[None, :] * delta
        if previous_ptr is not None:
            s1 = tl.load(previous_ptr + offset, mask=mask, other=0.0)
            u -= projection[None, :] * s1
        a = tl.exp(z)
        q = -libdevice.expm1(z) * u
        if BLOCK_T > 1:
            a, q = tl.associative_scan((a, q), 0, _compose)
        state = a * carry[None, :] + q
        last = tl.minimum(end - base, BLOCK_T) - 1
        carry = tl.sum(tl.where(t[:, None] == last, state, 0.0), 0)
        if pending_ptr is not None:
            # 每个位置保存读出前的递推值，验证结束后只会提交一个位置。
            index = req.to(tl.int64) * VERIFY_WIDTH + row - start
            dest = index[:, None] * stride_carry + d[None, :]
            tl.store(pending_ptr + dest, state, mask=mask & (row[:, None] - start < VERIFY_WIDTH))
        if previous_ptr is not None:
            # 读出使用 S1 + gamma * M，跨 token 的 carry 仍为 M。
            state = s1 + gamma * state
        tl.store(out_ptr + offset, state, mask=mask)
    if pending_ptr is None:
        tl.store(cache, carry, mask=valid)


def state_loop_scan(
    candidate: torch.Tensor,
    delta: torch.Tensor,
    a_log: torch.Tensor,
    p_diag: torch.Tensor,
    gamma: torch.Tensor,
    previous: torch.Tensor | None,
    carry: torch.Tensor,
    cu_seqlens: torch.Tensor,
    requests: torch.Tensor,
    lengths: torch.Tensor,
    is_prefill: bool,
    pending: torch.Tensor | None = None,
) -> torch.Tensor:
    """按打包请求扫描 FP32 状态，仅在投机验证时暂缓提交。"""
    dim = candidate.shape[-1]
    # 少量长请求沿特征轴增加并行度。多请求共享 SM 时减少每段的 program 数。
    if is_prefill:
        block_d, block_t = (4 if requests.numel() <= 2 else 16), 64
    else:
        block_d, block_t = (32 if requests.numel() <= 4 else 128), 1
    # HOLD 和填充行没有活动请求，不参与任何状态写入。
    out = torch.zeros_like(delta)
    _state_loop_kernel[(triton.cdiv(dim, block_d), requests.numel())](
        candidate_ptr=candidate,
        delta_ptr=delta,
        a_log_ptr=a_log,
        p_diag_ptr=p_diag,
        gamma_ptr=gamma,
        previous_ptr=previous,
        carry_ptr=carry,
        pending_ptr=pending,
        cu_seqlens_ptr=cu_seqlens,
        requests_ptr=requests,
        lengths_ptr=lengths,
        out_ptr=out,
        stride_carry=carry.stride(0),
        VERIFY_WIDTH=pending.shape[1] if pending is not None else 0,
        DIM=dim,
        BLOCK_D=block_d,
        BLOCK_T=block_t,
        num_warps=1,
    )
    return out
