"""仅动态 MTP verify 使用的选行与 ModelInput 压缩算子。"""

from typing import Optional

import triton
import triton.language as tl
import torch

from lightllm.common.basemodel.batch_objs import ModelInput
from lightllm.common.basemodel.mtp_manager import MtpManager


# 动态 verify 行选择。
@triton.jit
def _fwd_kernel_cumprod_scores(
    req_to_next_token_scores,
    req_to_next_token_scores_stride,
    b_req_idx,
    max_draft_step,
    BLOCK_SIZE: tl.constexpr,
    packed_scores=None,
    PACKED_WIDTH: tl.constexpr = 0,
    HOLD_REQ_ID: tl.constexpr = -1,
):
    cur_index = tl.program_id(0)
    cur_req_idx = tl.load(b_req_idx + cur_index * (max_draft_step + 1))
    offset = tl.arange(0, BLOCK_SIZE)
    store_mask = offset < (max_draft_step + 1)

    is_hold = (HOLD_REQ_ID >= 0) & (cur_req_idx == HOLD_REQ_ID)
    if is_hold:
        # Keep the base row (offset 0) at 1.0 so each request slot retains its
        # base row, while assigning strictly decreasing sub-floor scores to
        # draft positions so finished/HOLD rows never steal slots from live
        # requests and still preserve prefix monotonicity if selected.
        cumulative_scores = tl.where(
            offset == 0,
            1.0,
            1e-20 * (max_draft_step + 1 - offset).to(tl.float32),
        )
    else:
        base_ptr = req_to_next_token_scores + cur_req_idx * req_to_next_token_scores_stride
        scores = tl.load(base_ptr + offset, mask=store_mask, other=0.0)
        # offset 0 是 target sample，本轮恒接受；只有 draft 条件接受概率需要 clamp。
        scores = tl.where(offset == 0, 1.0, scores)
        # Clamp draft scheduling scores before converting them to prefix-survival scores.
        # This makes each request's cumulative acceptance probabilities monotonic,
        # so global top-k selection cannot pick a later draft row without its prefix.
        scores = tl.where((offset != 0) & (scores >= 0.99), 0.99, scores)
        scores = tl.where((offset != 0) & (scores <= 0.01), 0.01, scores)

        cumulative_scores = tl.cumprod(scores, axis=0)
        tl.store(base_ptr + offset, cumulative_scores, mask=store_mask)

    if packed_scores is not None:
        tl.store(packed_scores + cur_index * PACKED_WIDTH + offset, cumulative_scores, offset < PACKED_WIDTH)
    return


@triton.jit
def _mark_selected_rows(
    COMPACT_IDS, SELECTED, size, PACKED_WIDTH: tl.constexpr, ROW_WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < size
    index = tl.load(COMPACT_IDS + lane, valid, 0).to(tl.int32)
    dst = index // PACKED_WIDTH * ROW_WIDTH + index % PACKED_WIDTH
    tl.store(SELECTED + dst, 1, valid)


def sample_dynamic_mtp_row_mask(
    dynamic_batch_size: int,
    b_req_idx: torch.Tensor,
    req_to_next_token_scores: torch.Tensor,
    max_draft_step: int,
    pre_draft_step: int = None,
    hold_req_id: Optional[int] = -1,
) -> torch.Tensor:
    dynamic_batch_size = int(dynamic_batch_size)
    max_draft_step = int(max_draft_step)
    pre_draft_step = max_draft_step if pre_draft_step is None else int(pre_draft_step)
    hold_req_id = -1 if hold_req_id is None else int(hold_req_id)
    assert 0 <= pre_draft_step <= max_draft_step
    assert b_req_idx.shape[0] % (max_draft_step + 1) == 0
    assert req_to_next_token_scores.is_cuda
    assert dynamic_batch_size <= b_req_idx.shape[0]
    req_num = len(b_req_idx) // (max_draft_step + 1)
    valid_row_num = req_num * (pre_draft_step + 1)
    assert dynamic_batch_size <= valid_row_num

    # Convert each request's conditional scheduling scores to prefix survival scores.
    scores = torch.empty((valid_row_num,), dtype=req_to_next_token_scores.dtype, device=b_req_idx.device)
    _fwd_kernel_cumprod_scores[(req_num,)](
        req_to_next_token_scores=req_to_next_token_scores,
        req_to_next_token_scores_stride=req_to_next_token_scores.stride(0),
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
        BLOCK_SIZE=triton.next_power_of_2(max_draft_step + 1),
        packed_scores=scores,
        PACKED_WIDTH=pre_draft_step + 1,
        HOLD_REQ_ID=int(hold_req_id),
        num_warps=1,
        num_stages=1,
    )

    compact_ids = torch.topk(scores, k=dynamic_batch_size, sorted=False).indices

    selected_row_mask = torch.zeros((len(b_req_idx),), dtype=torch.int32, device=b_req_idx.device)
    if pre_draft_step == max_draft_step:
        selected_row_mask.scatter_(0, compact_ids, 1)
    elif dynamic_batch_size:
        _mark_selected_rows[(triton.cdiv(dynamic_batch_size, 128),)](
            compact_ids, selected_row_mask, dynamic_batch_size, pre_draft_step + 1, max_draft_step + 1, 128
        )
    return selected_row_mask


# 动态 ModelInput 行压缩。
@triton.jit
def _fwd_kernel_compact_dynamic_mtp_model_input(
    input_ids,
    out_input_ids,
    b_req_idx,
    out_b_req_idx,
    b_mtp_index,
    out_b_mtp_index,
    b_seq_len,
    out_b_seq_len,
    b_position_delta,
    out_b_position_delta,
    b_shared_seq_len,
    out_b_shared_seq_len,
    b_shared_radix_node_id,
    out_b_shared_radix_node_id,
    selected_mask,
    selected_dst_pos,
    batch_size,
    HAS_INPUT_IDS: tl.constexpr,
    HAS_B_POSITION_DELTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < batch_size
    selected_i32 = tl.load(selected_mask + offsets, mask=mask, other=0)
    selected = selected_i32 != 0
    dst_pos = tl.cumsum(selected_i32, axis=0) - 1
    write_mask = mask & selected

    cur_b_req_idx = tl.load(b_req_idx + offsets, mask=mask, other=0)
    cur_b_mtp_index = tl.load(b_mtp_index + offsets, mask=mask, other=0)
    cur_b_seq_len = tl.load(b_seq_len + offsets, mask=mask, other=0)

    tl.store(selected_dst_pos + offsets, dst_pos, mask=mask)
    tl.store(out_b_req_idx + dst_pos, cur_b_req_idx, mask=write_mask)
    tl.store(out_b_mtp_index + dst_pos, cur_b_mtp_index, mask=write_mask)
    tl.store(out_b_seq_len + dst_pos, cur_b_seq_len, mask=write_mask)

    if HAS_INPUT_IDS:
        input_id = tl.load(input_ids + offsets, mask=mask, other=0)
        tl.store(out_input_ids + dst_pos, input_id, mask=write_mask)

    if HAS_B_POSITION_DELTA:
        position_delta = tl.load(b_position_delta + offsets, mask=mask, other=0)
        tl.store(out_b_position_delta + dst_pos, position_delta, mask=write_mask)

    shared_seq_len = tl.load(b_shared_seq_len + offsets, mask=mask, other=0)
    shared_radix_node_id = tl.load(b_shared_radix_node_id + offsets, mask=mask, other=-1)
    tl.store(out_b_shared_seq_len + dst_pos, shared_seq_len, mask=write_mask)
    tl.store(out_b_shared_radix_node_id + dst_pos, shared_radix_node_id, mask=write_mask)

    return


@triton.jit
def _fwd_kernel_pack_selected_rows_2d(
    src,
    src_stride_0,
    src_stride_1,
    dst,
    dst_stride_0,
    dst_stride_1,
    selected_mask,
    selected_dst_pos,
    batch_size,
    hidden_size,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_block_id = tl.program_id(1)
    col_offsets = col_block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row_id < batch_size

    selected_val = tl.load(selected_mask + row_id, mask=row_mask, other=0)
    dst_row = tl.load(selected_dst_pos + row_id, mask=row_mask, other=0)
    write_row = row_mask & (selected_val != 0)
    col_mask = col_offsets < hidden_size
    src_ptrs = src + row_id * src_stride_0 + col_offsets * src_stride_1
    dst_ptrs = dst + dst_row * dst_stride_0 + col_offsets * dst_stride_1
    vals = tl.load(src_ptrs, mask=write_row & col_mask, other=0)
    tl.store(dst_ptrs, vals, mask=write_row & col_mask)


def _pack_selected_hidden(
    hidden: torch.Tensor,
    selected_row_mask: torch.Tensor,
    selected_dst_pos: torch.Tensor,
    dynamic_batch_size: int,
):
    assert hidden.is_cuda
    assert hidden.ndim == 2
    assert selected_row_mask.is_cuda
    assert selected_dst_pos.is_cuda
    assert hidden.shape[0] == selected_row_mask.shape[0]

    selected_row_mask = selected_row_mask.to(torch.int32)
    hidden_size = hidden.shape[1]
    dst = torch.empty((dynamic_batch_size, hidden_size), dtype=hidden.dtype, device=hidden.device)
    grid = (hidden.shape[0], triton.cdiv(hidden_size, 128))
    _fwd_kernel_pack_selected_rows_2d[grid](
        src=hidden,
        src_stride_0=hidden.stride(0),
        src_stride_1=hidden.stride(1),
        dst=dst,
        dst_stride_0=dst.stride(0),
        dst_stride_1=dst.stride(1),
        selected_mask=selected_row_mask,
        selected_dst_pos=selected_dst_pos,
        batch_size=hidden.shape[0],
        hidden_size=hidden_size,
        BLOCK_N=128,
        num_warps=4,
        num_stages=1,
    )
    return dst


def _compact_decode_model_input(
    model_input: ModelInput,
    selected_row_mask: torch.Tensor,
    dynamic_batch_size: int,
) -> ModelInput:
    assert not model_input.is_prefill
    assert selected_row_mask.is_cuda
    assert model_input.b_req_idx.is_cuda
    assert model_input.b_mtp_index.is_cuda
    assert model_input.b_seq_len.is_cuda
    assert model_input.b_shared_seq_len.is_cuda
    assert model_input.b_shared_radix_node_id.is_cuda

    # Dynamic scheduling guarantees exactly dynamic_batch_size selected rows.
    selected_row_mask = selected_row_mask.to(torch.int32)
    old_batch_size = model_input.b_req_idx.shape[0]
    selected_dst_pos = torch.empty((old_batch_size,), dtype=torch.int32, device=model_input.b_req_idx.device)

    out_input_ids = None
    if model_input.input_ids is not None:
        assert model_input.input_ids.is_cuda
        out_input_ids = torch.empty(
            (dynamic_batch_size,), dtype=model_input.input_ids.dtype, device=model_input.input_ids.device
        )

    out_b_shared_seq_len = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_shared_seq_len.dtype, device=model_input.b_shared_seq_len.device
    )
    out_b_shared_radix_node_id = torch.empty(
        (dynamic_batch_size,),
        dtype=model_input.b_shared_radix_node_id.dtype,
        device=model_input.b_shared_radix_node_id.device,
    )

    out_b_req_idx = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_req_idx.dtype, device=model_input.b_req_idx.device
    )
    out_b_mtp_index = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_mtp_index.dtype, device=model_input.b_mtp_index.device
    )
    out_b_seq_len = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_seq_len.dtype, device=model_input.b_seq_len.device
    )
    out_b_position_delta = None
    if model_input.b_position_delta is not None:
        assert model_input.b_position_delta.is_cuda
        out_b_position_delta = torch.empty(
            (dynamic_batch_size,),
            dtype=model_input.b_position_delta.dtype,
            device=model_input.b_position_delta.device,
        )

    dummy_1d = model_input.b_req_idx
    BLOCK_SIZE = triton.next_power_of_2(old_batch_size)
    grid = (1,)
    _fwd_kernel_compact_dynamic_mtp_model_input[grid](
        input_ids=model_input.input_ids if model_input.input_ids is not None else dummy_1d,
        out_input_ids=out_input_ids if out_input_ids is not None else dummy_1d,
        b_req_idx=model_input.b_req_idx,
        out_b_req_idx=out_b_req_idx,
        b_mtp_index=model_input.b_mtp_index,
        out_b_mtp_index=out_b_mtp_index,
        b_seq_len=model_input.b_seq_len,
        out_b_seq_len=out_b_seq_len,
        b_position_delta=model_input.b_position_delta if model_input.b_position_delta is not None else dummy_1d,
        out_b_position_delta=out_b_position_delta if out_b_position_delta is not None else dummy_1d,
        b_shared_seq_len=model_input.b_shared_seq_len,
        out_b_shared_seq_len=out_b_shared_seq_len,
        b_shared_radix_node_id=model_input.b_shared_radix_node_id,
        out_b_shared_radix_node_id=out_b_shared_radix_node_id,
        selected_mask=selected_row_mask,
        selected_dst_pos=selected_dst_pos,
        batch_size=old_batch_size,
        HAS_INPUT_IDS=model_input.input_ids is not None,
        HAS_B_POSITION_DELTA=model_input.b_position_delta is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,
        num_stages=1,
    )

    model_input.input_ids = out_input_ids
    model_input.b_req_idx = out_b_req_idx
    model_input.b_mtp_index = out_b_mtp_index
    model_input.b_seq_len = out_b_seq_len
    model_input.b_position_delta = out_b_position_delta
    model_input.b_shared_seq_len = out_b_shared_seq_len
    model_input.b_shared_radix_node_id = out_b_shared_radix_node_id

    if model_input.mtp_draft_input_hiddens is not None:
        assert model_input.mtp_draft_input_hiddens.is_cuda
        model_input.mtp_draft_input_hiddens = _pack_selected_hidden(
            model_input.mtp_draft_input_hiddens,
            selected_row_mask,
            selected_dst_pos,
            dynamic_batch_size,
        )
    model_input.batch_size = dynamic_batch_size

    return model_input


def prepare_dynamic_mtp_model_input(
    model_input: ModelInput,
    req_num: int,
    dynamic_batch_size: int,
    req_to_next_token_scores: torch.Tensor,
    pre_draft_step: Optional[int] = None,
    hold_req_id: Optional[int] = -1,
):
    req_num = int(req_num)
    dynamic_batch_size = int(dynamic_batch_size)
    hold_req_id = -1 if hold_req_id is None else int(hold_req_id)
    assert not model_input.is_prefill, "prepare_dynamic_mtp_model_input only supports decode inputs"
    assert req_to_next_token_scores is not None
    assert dynamic_batch_size >= req_num
    assert dynamic_batch_size <= model_input.batch_size
    max_draft_step = MtpManager.get_instance().get_decode_draft_step(is_draft_model=False)
    pre_draft_step = max_draft_step if pre_draft_step is None else int(pre_draft_step)
    assert 0 <= pre_draft_step <= max_draft_step
    assert model_input.batch_size == req_num * (max_draft_step + 1)
    assert dynamic_batch_size <= req_num * (pre_draft_step + 1)

    # All compaction work stays on the current CUDA stream and needs no host sync.
    model_input.to_cuda()

    selected_row_mask = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=dynamic_batch_size,
        b_req_idx=model_input.b_req_idx,
        req_to_next_token_scores=req_to_next_token_scores,
        max_draft_step=max_draft_step,
        pre_draft_step=pre_draft_step,
        hold_req_id=hold_req_id,
    )

    model_input = _compact_decode_model_input(
        model_input=model_input,
        selected_row_mask=selected_row_mask,
        dynamic_batch_size=dynamic_batch_size,
    )
    # Decode and draft-cache commit use the compacted b_position_delta, so
    # placeholder multimodal metadata only needs to keep ModelInput shapes
    # consistent.
    if model_input.multimodal_params is not None:
        # Read-only placeholders: avoid rebuilding hundreds of nested Python
        # objects on every compacted decode iteration.
        empty_multimodal_params = {"images": [], "audios": []}
        model_input.multimodal_params = [empty_multimodal_params] * dynamic_batch_size

    model_input.max_q_seq_len = 1
    return model_input, selected_row_mask


@triton.jit
def _stage_next_dspark_target_rows_dynamic_kernel(
    req,
    seq,
    mtp,
    delta,
    shared,
    radix,
    source_groups,
    source_start_loc,
    accepted,
    sampled,
    remaining,
    eos_enabled,
    eos_ids,
    token_table,
    token_table_stride,
    next_req,
    next_seq,
    next_mtp,
    next_delta,
    next_shared,
    next_radix,
    next_ids,
    WIDTH: tl.constexpr,
    HOLD: tl.constexpr,
    EOS_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    REMAP: tl.constexpr,
    HAS_START_LOC: tl.constexpr,
):
    group = tl.program_id(0)
    pos = tl.arange(0, BLOCK)
    row = group * WIDTH + pos
    in_group = pos < WIDTH
    source = tl.load(source_groups + group) if REMAP else group
    continuing = source >= 0
    accepted_count = tl.load(accepted + source, continuing, 0)
    if HAS_START_LOC:
        src_start = tl.load(source_start_loc + source, continuing, 0)
        # Compacted sampled tensors only have accepted_count <= verified_len rows for source.
        tokens = tl.load(sampled + src_start + pos, continuing & (pos < accepted_count), -1)
    else:
        tokens = tl.load(sampled + source * WIDTH + pos, in_group & continuing, -1)
    is_eos = tl.full((BLOCK,), False, tl.int1)
    for i in tl.static_range(EOS_COUNT):
        is_eos |= tokens == tl.load(eos_ids + i)
    stopped = (tl.sum((is_eos & (pos < accepted_count)).to(tl.int32), 0) > 0) & (tl.load(eos_enabled + group) != 0)
    finished = continuing & (stopped | (accepted_count >= tl.load(remaining + group)))

    req_id = tl.load(req + row, in_group, HOLD)
    tl.store(next_req + row, tl.where(finished, HOLD, req_id), in_group)
    tl.store(next_seq + row, tl.where(finished, 2, tl.load(seq + row, in_group, 0) + accepted_count), in_group)
    tl.store(next_mtp + row, tl.where(finished, 0, tl.load(mtp + row, in_group, 0)), in_group)
    tl.store(next_delta + row, tl.where(finished, 0, tl.load(delta + row, in_group, 0)), in_group)
    tl.store(next_shared + row, tl.where(finished, 0, tl.load(shared + row, in_group, 0)), in_group)
    tl.store(next_radix + row, tl.where(finished, -1, tl.load(radix + row, in_group, -1)), in_group)
    token_id = tl.load(token_table + req_id * token_table_stride + pos, in_group & ~finished, 1)
    tl.store(next_ids + row, token_id, in_group)


def stage_next_dspark_target_rows_dynamic(
    row_metadata: tuple[torch.Tensor, ...],
    accepted: torch.Tensor,
    sampled: torch.Tensor,
    remaining: torch.Tensor,
    eos_enabled: torch.Tensor,
    eos_ids: torch.Tensor,
    token_table: torch.Tensor,
    width: int,
    hold_req_id: int,
    source_groups: Optional[torch.Tensor] = None,
    source_start_loc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """Stage next-step DSpark target rows supporting dynamically compacted previous ``sampled``.

    When ``source_start_loc`` is provided, each continuing request's accepted tokens
    are read from ``sampled[source_start_loc[source] + pos]`` for ``pos < accepted[source]``,
    allowing queued target overlap to interoperate with ``--mtp_dynamic_verify``.
    """
    rows = row_metadata[0].numel()
    if not rows:
        return (*row_metadata, sampled.new_empty((0,), dtype=torch.int64))
    int32_rows = row_metadata[0].new_empty((5, rows))
    int64_rows = sampled.new_empty((2, rows), dtype=torch.int64)
    outputs = (*int32_rows.unbind(0), *int64_rows.unbind(0))
    dummy_ptr = row_metadata[0]
    _stage_next_dspark_target_rows_dynamic_kernel[(rows // width,)](
        *row_metadata,
        source_groups if source_groups is not None else dummy_ptr,
        source_start_loc if source_start_loc is not None else dummy_ptr,
        accepted,
        sampled,
        remaining,
        eos_enabled,
        eos_ids,
        token_table,
        token_table.stride(0),
        *outputs,
        width,
        hold_req_id,
        eos_ids.numel(),
        triton.next_power_of_2(width),
        source_groups is not None,
        source_start_loc is not None,
        num_warps=1,
    )
    return outputs


@triton.jit
def _copy_and_pad_kv_commit_meta_kernel(
    src_req_idx,
    src_seq_len,
    dst_req_idx,
    dst_seq_len,
    live_rows,
    padded_rows,
    hold_req_id,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_padded = offsets < padded_rows
    in_live = offsets < live_rows
    req_val = tl.load(src_req_idx + offsets, mask=in_live, other=hold_req_id)
    seq_val = tl.load(src_seq_len + offsets, mask=in_live, other=2)
    tl.store(dst_req_idx + offsets, req_val, mask=in_padded)
    tl.store(dst_seq_len + offsets, seq_val, mask=in_padded)


def copy_and_pad_kv_commit_meta(
    src_req_idx: torch.Tensor,
    src_seq_len: torch.Tensor,
    dst_req_idx: torch.Tensor,
    dst_seq_len: torch.Tensor,
    live_rows: int,
    padded_rows: int,
    hold_req_id: int,
) -> None:
    """Copy live decode KV-commit metadata into static CUDA Graph buffers and pad the tail in one launch."""
    if padded_rows <= 0:
        return
    block = 128
    _copy_and_pad_kv_commit_meta_kernel[(triton.cdiv(padded_rows, block),)](
        src_req_idx,
        src_seq_len,
        dst_req_idx,
        dst_seq_len,
        live_rows,
        padded_rows,
        hold_req_id,
        BLOCK=block,
        num_warps=4,
    )
