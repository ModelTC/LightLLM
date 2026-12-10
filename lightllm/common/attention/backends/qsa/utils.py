"""QSA 通用基础设施：按通用 InferStateInfo 生成步级 q_att_seq_len 及运行时检查。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import gen_same_req_mark

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


def build_qsa_prefill_att_seq_len(
    infer_state: InferStateInfo,
    *,
    compress_ratio: int,
    token_budget: int,
) -> torch.Tensor:
    """为 prefill 阶段每个 query token 计算经 QSA 预算裁剪后的 KV 长度。"""
    requests = infer_state.b_req_idx
    lengths = infer_state.b_seq_len
    query_lengths = infer_state.b_q_seq_len
    token_count = infer_state.input_ids.numel()
    hold_request = infer_state.req_manager.HOLD_REQUEST_ID

    q_att_seq_len = torch.zeros((token_count,), dtype=torch.int32, device=requests.device)
    batch = requests.numel()
    if token_count == 0 or batch == 0:
        return q_att_seq_len

    cu_q_seq_len = torch.zeros((batch + 1,), dtype=torch.int32, device=requests.device)
    marks = gen_same_req_mark(requests, hold_req_idx=hold_request)
    counts = torch.where(marks > 0, query_lengths + marks - 1, 0)
    torch.cumsum(counts, dim=0, dtype=torch.int32, out=cu_q_seq_len[1:])
    _build_prefill_att_seq_len_kernel[(batch,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        b1_cu_q_seq_len_ptr=cu_q_seq_len,
        q_att_seq_len_ptr=q_att_seq_len,
        HOLD_REQUEST_ID=hold_request,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_BUDGET=token_budget,
        BLOCK_TOKENS=256,
    )
    return q_att_seq_len


def build_qsa_decode_att_seq_len(
    infer_state: InferStateInfo,
    *,
    compress_ratio: int,
    token_budget: int,
) -> torch.Tensor:
    """为 decode 阶段每个 query token 计算经 QSA 预算裁剪后的 KV 长度（兼容 MTP 多行请求）。"""
    requests = infer_state.b_req_idx
    lengths = infer_state.b_seq_len
    hold_request = infer_state.req_manager.HOLD_REQUEST_ID
    batch = requests.numel()
    if batch == 0:
        return torch.empty((0,), dtype=torch.int32, device=requests.device)

    q_att_seq_len = torch.empty((batch,), dtype=torch.int32, device=requests.device)
    _build_decode_att_seq_len_kernel[(1,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        q_att_seq_len_ptr=q_att_seq_len,
        BATCH_SIZE=batch,
        HOLD_REQUEST_ID=hold_request,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_BUDGET=token_budget,
        BLOCK_TOKENS=triton.next_power_of_2(batch),
    )
    return q_att_seq_len


def check_qsa_fa3_config_supported(*, head_dim: int) -> None:
    """检查 QSA FA3 对头维度的约束。"""
    if head_dim > 256 or head_dim % 8 != 0:
        raise NotImplementedError(f"QSA FA3 requires head_dim <= 256 and divisible by 8, got {head_dim}")


def check_qsa_fa3_available(*, head_dim: int) -> None:
    """Hopper 上要有 FlashAttention-3。"""
    from lightllm.utils.device_utils import is_hopper
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    check_qsa_fa3_config_supported(head_dim=head_dim)
    if flash_attn_with_kvcache is None or not is_hopper():
        raise NotImplementedError("Qwen4 QSA requires FlashAttention-3 on a Hopper GPU")


@triton.jit
def _minimum(a, b):
    return tl.minimum(a, b)


@triton.jit
def _build_decode_att_seq_len_kernel(
    b_req_idx_ptr,
    b_seq_len_ptr,
    q_att_seq_len_ptr,
    BATCH_SIZE: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_BUDGET: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.arange(0, BLOCK_TOKENS)
    valid = row < BATCH_SIZE
    request = tl.load(b_req_idx_ptr + row, valid, -1)
    following = tl.load(b_req_idx_ptr + row + 1, row + 1 < BATCH_SIZE, -1)
    last = (row == BATCH_SIZE - 1) | (request != following) | (request == HOLD_REQUEST_ID)
    end = tl.associative_scan(tl.where(last, row, BATCH_SIZE), 0, _minimum, reverse=True)
    last_length = tl.load(b_seq_len_ptr + end, valid & (end < BATCH_SIZE), 0)
    visible = tl.where(request != HOLD_REQUEST_ID, last_length - end + row, 0)
    tail = visible % COMPRESS_RATIO
    att_seq_len = tl.minimum(visible - tail, TOKEN_BUDGET) + tail
    tl.store(q_att_seq_len_ptr + row, att_seq_len, valid)


@triton.jit
def _build_prefill_att_seq_len_kernel(
    b_req_idx_ptr,
    b_seq_len_ptr,
    b1_cu_q_seq_len_ptr,
    q_att_seq_len_ptr,
    HOLD_REQUEST_ID: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_BUDGET: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(b_req_idx_ptr + row)
    start = tl.load(b1_cu_q_seq_len_ptr + row)
    end = tl.load(b1_cu_q_seq_len_ptr + row + 1)
    count = end - start
    if (request != HOLD_REQUEST_ID) & (count > 0):
        length = tl.load(b_seq_len_ptr + row)
        for first in range(0, tl.cdiv(count, BLOCK_TOKENS)):
            offset = first * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
            mask = offset < count
            visible = length - count + offset + 1
            tail = visible % COMPRESS_RATIO
            att_seq_len = tl.minimum(visible - tail, TOKEN_BUDGET) + tail
            tl.store(q_att_seq_len_ptr + start + offset, att_seq_len, mask)
