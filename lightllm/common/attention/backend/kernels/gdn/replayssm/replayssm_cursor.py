# SPDX-License-Identifier: Apache-2.0
"""Update the accepted-prefix cursor after replay has returned.

Replay itself does not touch the cursor: every layer must still see the length
from the start of this step. After the last layer returns, advance the cursor
over the replayed window. MTP verify then trims the rejected tail.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _advance_cursor(
    cursors,
    reqs,
    cu,
    cursors_stride,
    reqs_stride,
    cu_stride,
    cursors_num,
    N,
    HOLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # 先按整窗全接受。放不下时新 token 占 [0, window)，cursor 记为 window；否则加上 window。
    cursors_stride = tl.cast(cursors_stride, dtype=tl.int64)
    reqs_stride = tl.cast(reqs_stride, dtype=tl.int64)
    cu_stride = tl.cast(cu_stride, dtype=tl.int64)
    cursors_num = tl.cast(cursors_num, dtype=tl.int64)

    row = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    in_batch = row < N
    req = tl.load(reqs + row * reqs_stride, in_batch, HOLD).to(tl.int64)
    valid = in_batch & (req != HOLD) & (req >= 0) & (req < cursors_num)
    safe_req = tl.where(valid, req, 0)
    cursor = tl.load(cursors + safe_req * cursors_stride, valid, 0)
    window = tl.load(cu + (row + 1) * cu_stride, valid, 0) - tl.load(cu + row * cu_stride, valid, 0)
    updated = tl.where(cursor + window > CAPACITY, window, cursor + window)
    tl.store(cursors + safe_req * cursors_stride, updated, valid)


def advance_cursor(state, reqs, cu_seqlens) -> None:
    """最后一层返回后，把 cursor 推进到整窗都被接受的位置。

    cu_seqlens 与 reqs 逐行对齐，长度是请求数加一。窗口长度为 0 时 cursor 保持不变。HOLD 请求跳过。
    """

    if reqs.numel() == 0:
        return
    assert reqs.is_cuda and cu_seqlens.is_cuda, "advance_cursor requires CUDA inputs"
    assert reqs.ndim == 1 and cu_seqlens.ndim == 1 and state.cursors.ndim == 1
    assert cu_seqlens.numel() == reqs.numel() + 1, "cu_seqlens must cover every request"
    _advance_cursor[(triton.cdiv(reqs.numel(), 256),)](
        state.cursors,
        reqs,
        cu_seqlens,
        state.cursors.stride(0),
        reqs.stride(0),
        cu_seqlens.stride(0),
        state.cursors.numel(),
        reqs.numel(),
        state.hold_req_id,
        state.capacity,
        256,
        num_warps=4,
    )
