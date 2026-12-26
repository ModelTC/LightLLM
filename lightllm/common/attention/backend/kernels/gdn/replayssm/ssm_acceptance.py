from __future__ import annotations

import torch
import triton
import triton.language as tl


def commit_ssm_prefix(
    mtp_state_index: torch.Tensor,
    reqs: torch.Tensor,
    accepted_lengths: torch.Tensor,
    req_verify_width: torch.Tensor,
    replay_cursors: torch.Tensor,
) -> None:
    """写入 MTP 索引，并从已按验证宽度全接受推进的 cursor 上剪掉未接受尾部。

    accepted_lengths 含基准 token。req_verify_width 与 reqs 逐行对齐，是每个请求这次送去验证的 token 数。
    """

    assert reqs.is_cuda, "commit_ssm_prefix requires CUDA requests"
    assert reqs.ndim == 1 and accepted_lengths.ndim == 1 and req_verify_width.ndim == 1
    assert mtp_state_index.ndim == 1 and replay_cursors.ndim == 1
    assert accepted_lengths.numel() >= reqs.numel() and req_verify_width.numel() >= reqs.numel()
    if reqs.numel() and mtp_state_index.numel():
        _commit_prefix[(triton.cdiv(reqs.numel(), 256),)](
            mtp_state_index,
            reqs,
            accepted_lengths,
            replay_cursors,
            req_verify_width,
            mtp_state_index.numel(),
            replay_cursors.numel(),
            mtp_state_index.stride(0),
            replay_cursors.stride(0),
            reqs.numel(),
            mtp_state_index.numel() - 1,
            reqs.stride(0),
            accepted_lengths.stride(0),
            req_verify_width.stride(0),
            256,
            num_warps=4,
        )


@triton.jit(do_not_specialize=["N"])
def _commit_prefix(
    MtpIndex,
    Reqs,
    Accepted,
    Cursors,
    ReqVerifyWidth,
    mtp_num,
    cursors_num,
    mtp_stride,
    cursors_stride,
    N,
    HOLD: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    ACCEPTED_STRIDE: tl.constexpr,
    VERIFY_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    mtp_num = tl.cast(mtp_num, dtype=tl.int64)
    cursors_num = tl.cast(cursors_num, dtype=tl.int64)
    mtp_stride = tl.cast(mtp_stride, dtype=tl.int64)
    cursors_stride = tl.cast(cursors_stride, dtype=tl.int64)

    row = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    in_batch = row < N
    req = tl.load(Reqs + row * REQ_STRIDE, in_batch, -1).to(tl.int64)
    accepted = tl.load(Accepted + row * ACCEPTED_STRIDE, in_batch, 0)
    mtp_valid = in_batch & (req >= 0) & (req < mtp_num)
    safe_mtp_req = tl.where(mtp_valid, req, 0)
    tl.store(MtpIndex + safe_mtp_req * mtp_stride, accepted - 1, mtp_valid)

    cursor_valid = in_batch & (req != HOLD) & (req >= 0) & (req < cursors_num)
    safe_cursor_req = tl.where(cursor_valid, req, 0)
    verify_tokens = tl.load(ReqVerifyWidth + row * VERIFY_STRIDE, cursor_valid, 0)
    cursor = tl.load(Cursors + safe_cursor_req * cursors_stride, cursor_valid, 0)
    tl.store(Cursors + safe_cursor_req * cursors_stride, cursor - (verify_tokens - accepted), cursor_valid)
