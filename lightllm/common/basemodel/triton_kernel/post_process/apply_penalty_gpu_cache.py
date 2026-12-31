from typing import Optional

import torch
import triton
import triton.language as tl
import torch.nn.functional as F
import numpy as np
from lightllm.common.req_manager import ReqSamplingParamsManager


@triton.jit
def _fwd_kernel_apply_penalty_cache(
    Logits,
    stride_logit_b,
    stride_logit_s,
    b_req_idx,
    req_to_presence_penalty,
    req_to_frequency_penalty,
    req_to_repetition_penalty,
    req_to_out_token_id_counter,
    stride_counter_r,
    stride_counter_s,
    b_mtp_index,
    req_to_next_token_ids,
    stride_next_token_r,
    stride_next_token_s,
    vocab_size,
    BLOCK_P: tl.constexpr,
    MAX_DRAFT_NUM: tl.constexpr,
    HAS_MTP: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_req_idx = tl.load(b_req_idx + cur_batch)
    block_idx = tl.program_id(1)
    cur_freqency = tl.load(req_to_frequency_penalty + cur_req_idx)
    cur_presence = tl.load(req_to_presence_penalty + cur_req_idx)
    cur_repetition = tl.load(req_to_repetition_penalty + cur_req_idx)

    token_ids = BLOCK_P * block_idx + tl.arange(0, BLOCK_P)
    mask = token_ids < vocab_size
    token_ids_count = tl.load(
        req_to_out_token_id_counter + cur_req_idx * stride_counter_r + token_ids,
        mask=mask,
        other=0,
    )
    if HAS_MTP:
        # MTP 验证行 j 的上文包含 draft 1..j，它们尚未提交到计数器，这里按出现次数补上。
        cur_mtp_index = tl.load(b_mtp_index + cur_batch)
        for draft_index in tl.static_range(1, MAX_DRAFT_NUM + 1):
            draft_token_id = tl.load(
                req_to_next_token_ids + cur_req_idx * stride_next_token_r + draft_index * stride_next_token_s
            )
            token_ids_count += tl.where((draft_index <= cur_mtp_index) & (token_ids == draft_token_id), 1, 0)
    row_start_ptr = Logits + cur_batch * stride_logit_b
    cur_offset = row_start_ptr + token_ids
    origin_logits = tl.load(cur_offset, mask=mask, other=0.0)
    p_logits = tl.where(origin_logits > 0, origin_logits / cur_repetition, origin_logits * cur_repetition)
    p_logits = tl.where(token_ids_count > 0, p_logits, origin_logits)
    p_logits = p_logits - token_ids_count * cur_freqency
    p_logits = p_logits - tl.where(token_ids_count > 0, cur_presence, 0.0)
    output_ptr = Logits + cur_batch * stride_logit_b + token_ids
    tl.store(output_ptr, p_logits, mask=mask)
    return


@triton.jit(do_not_specialize=["batch_size"])
def _eos_penalty(
    Logits,
    stride_logit_b,
    stride_logit_s,
    b_req_idx,
    req_to_exponential_decay_length_penalty,
    b_length_penalty_param,
    eos_ids,
    b_mask_eos_reqs,
    batch_size,
    BLOCK: tl.constexpr,
    EOS_ID_NUM: tl.constexpr,
):
    block_index = tl.program_id(0)
    offs = block_index * BLOCK + tl.arange(0, BLOCK)
    mask = offs < batch_size
    req_idxes = tl.load(b_req_idx + offs, mask=mask, other=0)
    exponential_decay_length_penalty = tl.load(
        req_to_exponential_decay_length_penalty + req_idxes, mask=mask, other=1.0
    )
    length_penalty = tl.load(b_length_penalty_param + offs, mask=mask, other=0)
    penalty_scale = tl.exp2(tl.log2(exponential_decay_length_penalty) * length_penalty) - 1
    mask_eos = tl.load(b_mask_eos_reqs + offs, mask=mask, other=True)
    for eos_index in range(EOS_ID_NUM):
        eos_id = tl.load(eos_ids + eos_index)
        cur_eos_logit_ptr = Logits + offs * stride_logit_b + eos_id
        cur_eos_logit = tl.load(cur_eos_logit_ptr, mask=mask, other=0.0)
        # Preserve masked EOS and zero logits; neutral/overflowed scales must not create NaNs.
        apply_length_penalty = (penalty_scale != 0.0) & (cur_eos_logit != 0.0) & (cur_eos_logit != -float("inf"))
        cur_eos_logit = tl.where(
            apply_length_penalty, cur_eos_logit + tl.abs(cur_eos_logit) * penalty_scale, cur_eos_logit
        )
        cur_eos_logit = tl.where(mask_eos != 0, -10000000.0, cur_eos_logit)
        tl.store(cur_eos_logit_ptr, cur_eos_logit, mask=mask)
    return


@torch.no_grad()
def apply_penalty_gpu_cache(
    Logits: torch.Tensor,
    b_req_idx: torch.Tensor,
    b_length_penalty_param: torch.Tensor,
    b_mask_eos_reqs: torch.Tensor,
    eos_ids: torch.Tensor,
    sampling_params_manager: ReqSamplingParamsManager,
    b_mtp_index: Optional[torch.Tensor] = None,
):
    assert Logits.is_contiguous()
    BLOCK_P = 2048
    num_warps = 8
    vocab_size = sampling_params_manager.vocab_size
    req_to_out_token_id_counter = sampling_params_manager.req_to_out_token_id_counter
    # MTP 验证行 j 需要补上 draft 1..j 的计数；非 MTP 调用不读取 draft 表，传 b_req_idx 作占位指针。
    # 每个进程最多两个编译变体：HAS_MTP=False（MAX_DRAFT_NUM=0）和 HAS_MTP=True（MAX_DRAFT_NUM=mtp_step）。
    has_mtp = b_mtp_index is not None and sampling_params_manager.req_to_next_token_ids.shape[1] > 1
    if has_mtp:
        req_to_next_token_ids = sampling_params_manager.req_to_next_token_ids
        max_draft_num = req_to_next_token_ids.shape[1] - 1
        stride_next_token_r, stride_next_token_s = req_to_next_token_ids.stride()
    else:
        req_to_next_token_ids, b_mtp_index = b_req_idx, b_req_idx
        max_draft_num, stride_next_token_r, stride_next_token_s = 0, 0, 0
    _fwd_kernel_apply_penalty_cache[(Logits.shape[0], triton.cdiv(vocab_size, BLOCK_P))](
        Logits=Logits,
        stride_logit_b=Logits.stride(0),
        stride_logit_s=Logits.stride(1),
        b_req_idx=b_req_idx,
        req_to_presence_penalty=sampling_params_manager.req_to_presence_penalty,
        req_to_frequency_penalty=sampling_params_manager.req_to_frequency_penalty,
        req_to_repetition_penalty=sampling_params_manager.req_to_repetition_penalty,
        req_to_out_token_id_counter=req_to_out_token_id_counter,
        stride_counter_r=req_to_out_token_id_counter.stride(0),
        stride_counter_s=req_to_out_token_id_counter.stride(1),
        b_mtp_index=b_mtp_index,
        req_to_next_token_ids=req_to_next_token_ids,
        stride_next_token_r=stride_next_token_r,
        stride_next_token_s=stride_next_token_s,
        vocab_size=vocab_size,
        BLOCK_P=BLOCK_P,
        MAX_DRAFT_NUM=max_draft_num,
        HAS_MTP=has_mtp,
        num_warps=num_warps,
    )

    BLOCK = 128
    grid = (triton.cdiv(Logits.shape[0], BLOCK),)
    _eos_penalty[grid](
        Logits=Logits,
        stride_logit_b=Logits.stride(0),
        stride_logit_s=Logits.stride(1),
        b_req_idx=b_req_idx,
        req_to_exponential_decay_length_penalty=sampling_params_manager.req_to_exponential_decay_length_penalty,
        b_length_penalty_param=b_length_penalty_param,
        eos_ids=eos_ids,
        b_mask_eos_reqs=b_mask_eos_reqs,
        batch_size=Logits.shape[0],
        BLOCK=BLOCK,
        EOS_ID_NUM=eos_ids.shape[0],
        num_warps=1,
    )
    return
