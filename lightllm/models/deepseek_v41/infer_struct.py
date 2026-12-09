from copy import copy
import dataclasses
import os

import torch
import triton
import triton.language as tl

from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo
from lightllm.models.deepseek_v4.triton_kernel.build_c4_indexer_page_table import build_c4_indexer_page_table
from lightllm.models.deepseek_v4.triton_kernel.build_swa_indices import build_swa_indices
from .triton_kernel.attention import bound_swa_replay, build_decoder_lengths, build_decoder_tail_rows
from .prefill_cp import PrefillCPPlan

INDEXER_PREFILL_LOGITS_BUDGET_BYTES = 512 * 1024 * 1024
INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
INDEXER_DECODE_LOGITS_BUDGET_BYTES = 256 * 1024 * 1024


def _prefill_indexer_wave_align_enabled() -> bool:
    raw = os.getenv("LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN", "1").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO"):
        return False
    if raw in ("1", "TRUE", "ON", "YES", ""):
        return True
    raise ValueError(f"LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN must be boolean, got {raw!r}")


def _resolve_prefill_indexer_rows_per_chunk(
    num_rows: int,
    capacity: int,
    num_sms: int,
    *,
    wave_align: bool = True,
    index_n_heads: int = 32,
    budget_bytes: int = INDEXER_PREFILL_LOGITS_BUDGET_BYTES,
) -> int:
    """Resolve prefill indexer chunk size for DeepGEMM dense fp8_mqa_logits.

    DeepGEMM SM90 dense MQA derives BLOCK_Q = max(1, 128 // num_heads) (4 for 32 heads,
    2 for 64 heads) and pads logits width to a multiple of 256. When ``wave_align=True``,
    minimizes SM wave-tail quantization across chunks while strictly respecting the
    logits memory ceiling (512 MiB normal budget, up to 2 GiB to form one full SM wave
    at >512K contexts).
    """
    num_rows = max(1, int(num_rows))
    aligned_capacity = ((max(1, int(capacity)) + 255) // 256) * 256
    block_q = max(1, 128 // max(1, int(index_n_heads)))
    clamped_budget_bytes = min(max(1, int(budget_bytes)), INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES)
    max_cap_bytes = INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES
    raw_max_rows = max_cap_bytes // (aligned_capacity * 4)
    # Round down to a multiple of block_q so DeepGEMM row padding cannot exceed max_cap_bytes.
    max_safe_rows = max(1, (raw_max_rows // block_q) * block_q) if raw_max_rows >= block_q else max(1, raw_max_rows)
    budget_rows = min(max(1, clamped_budget_bytes // (aligned_capacity * 4)), max_safe_rows)
    if not wave_align or not _prefill_indexer_wave_align_enabled() or num_sms <= 0:
        return min(num_rows, budget_rows)

    def _aligned_logits_bytes(rows: int) -> int:
        aligned_rows = ((rows + block_q - 1) // block_q) * block_q
        return aligned_rows * aligned_capacity * 4

    if budget_rows >= num_rows:
        return num_rows

    wave_rows = int(num_sms) * block_q
    eff_budget = min(num_rows, max(budget_rows, min(wave_rows, max_safe_rows)))
    while eff_budget > 1 and _aligned_logits_bytes(eff_budget) > max_cap_bytes:
        eff_budget -= 1
    if eff_budget >= num_rows:
        return num_rows

    def _score_rpc(rpc: int) -> tuple[int, int, int]:
        n_full, rem = divmod(num_rows, rpc)
        ctas_full = (rpc + block_q - 1) // block_q
        waves_full = (ctas_full + num_sms - 1) // num_sms
        total_waves = n_full * waves_full
        n_chunks = n_full
        if rem > 0:
            ctas_rem = (rem + block_q - 1) // block_q
            total_waves += (ctas_rem + num_sms - 1) // num_sms
            n_chunks += 1
        return (total_waves, n_chunks, rpc)

    candidates = {eff_budget}
    # Only emit full-wave multiples that strictly fit inside eff_budget.
    for w in range(1, eff_budget // wave_rows + 1):
        candidates.add(min(num_rows, w * wave_rows))
    min_chunks = (num_rows + eff_budget - 1) // eff_budget
    max_chunks = min(num_rows, max(min_chunks, (num_rows + wave_rows - 1) // wave_rows + 1))
    for chunks in range(min_chunks, min(max_chunks + 1, min_chunks + 32)):
        balanced = (((num_rows + chunks - 1) // chunks) + block_q - 1) // block_q * block_q
        if 0 < balanced <= eff_budget:
            candidates.add(min(num_rows, balanced))
    # Enforce hard physical allocation cap on every candidate (accounting for row & col alignment).
    hard_limit = max(max_cap_bytes, _aligned_logits_bytes(1))
    valid_candidates = [c for c in candidates if 0 < c <= eff_budget and _aligned_logits_bytes(c) <= hard_limit]
    if not valid_candidates:
        return eff_budget
    return min(valid_candidates, key=_score_rpc)


def _decode_indexer_group_next_n_enabled() -> bool:
    raw = os.getenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", "1").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO"):
        return False
    if raw in ("1", "2", "TRUE", "ON", "YES", ""):
        return True
    raise ValueError(f"LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N must be boolean or 2, got {raw!r}")


def _resolve_decode_indexer_rows_per_chunk(num_rows: int, capacity: int, next_n: int) -> int:
    num_rows = max(1, int(num_rows))
    raw = os.getenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", "").strip()
    if raw:
        val = int(raw)
        if val <= 0:
            return num_rows
        return min(num_rows, val)
    aligned_capacity = ((max(1, int(capacity)) + 255) // 256) * 256
    budget_rows = max(1, INDEXER_DECODE_LOGITS_BUDGET_BYTES // (aligned_capacity * 4 * max(1, int(next_n))))
    return min(num_rows, budget_rows)


@triton.jit
def _pack_decode_next2_groups_kernel(
    req_idx_ptr,
    valid_len_ptr,
    group_req_idx_ptr,
    group_max_len_ptr,
    group_context_lens_ptr,
    gather_indices_ptr,
    grouped_valid_len_ptr,
    row_to_grouped_slot_ptr,
    row_to_global_group_ptr,
    num_rows,
    rows_per_chunk,
    hold_req_id,
):
    chunk_id = tl.program_id(0)
    start = chunk_id * rows_per_chunk
    chunk_len = tl.minimum(rows_per_chunk, num_rows - start)
    if chunk_id == 0:
        # DeepGEMM's PagedMQALogitsScheduler constructor reads context_lens[batch_size]
        # on idle SMs before checking fetch_next_task() == false; keep one mapped guard row.
        tl.store(group_context_lens_ptr + num_rows * 2, 1)
        tl.store(group_context_lens_ptr + num_rows * 2 + 1, 1)
    if chunk_len <= 0:
        return
    last_group = chunk_len - 1
    unused_slot = 2 * chunk_len - 1

    r = 0
    g = 0
    while r < chunk_len:
        req0 = tl.load(req_idx_ptr + start + r)
        if req0 == hold_req_id:
            tl.store(row_to_grouped_slot_ptr + start + r, unused_slot)
            tl.store(row_to_global_group_ptr + start + r, start + last_group)
            r += 1
        else:
            len0 = tl.load(valid_len_ptr + start + r)
            paired = False
            len1 = 0
            if r + 1 < chunk_len:
                req1 = tl.load(req_idx_ptr + start + r + 1)
                if req1 == req0:
                    paired = True
                    len1 = tl.load(valid_len_ptr + start + r + 1)
            if paired:
                max_len = tl.maximum(len0, len1)
                ctx_len = tl.maximum(max_len, 1)
                tl.store(group_req_idx_ptr + start + g, req0)
                tl.store(group_max_len_ptr + start + g, max_len)
                tl.store(group_context_lens_ptr + (start + g) * 2, ctx_len)
                tl.store(group_context_lens_ptr + (start + g) * 2 + 1, ctx_len)
                tl.store(gather_indices_ptr + (start + g) * 2, r)
                tl.store(gather_indices_ptr + (start + g) * 2 + 1, r + 1)
                tl.store(grouped_valid_len_ptr + (start + g) * 2, len0)
                tl.store(grouped_valid_len_ptr + (start + g) * 2 + 1, len1)
                tl.store(row_to_grouped_slot_ptr + start + r, 2 * g)
                tl.store(row_to_grouped_slot_ptr + start + r + 1, 2 * g + 1)
                tl.store(row_to_global_group_ptr + start + r, start + g)
                tl.store(row_to_global_group_ptr + start + r + 1, start + g)
                r += 2
                g += 1
            else:
                ctx_len = tl.maximum(len0, 1)
                tl.store(group_req_idx_ptr + start + g, req0)
                tl.store(group_max_len_ptr + start + g, len0)
                tl.store(group_context_lens_ptr + (start + g) * 2, ctx_len)
                tl.store(group_context_lens_ptr + (start + g) * 2 + 1, ctx_len)
                tl.store(gather_indices_ptr + (start + g) * 2, r)
                tl.store(gather_indices_ptr + (start + g) * 2 + 1, r)
                tl.store(grouped_valid_len_ptr + (start + g) * 2, len0)
                tl.store(grouped_valid_len_ptr + (start + g) * 2 + 1, 0)
                tl.store(row_to_grouped_slot_ptr + start + r, 2 * g)
                tl.store(row_to_global_group_ptr + start + r, start + g)
                r += 1
                g += 1

    while g < chunk_len:
        tl.store(group_req_idx_ptr + start + g, hold_req_id)
        tl.store(group_max_len_ptr + start + g, 0)
        # Clamp scheduler context length >= 1 (matching next_n=1) so DeepGEMM's
        # SM90 paged MQA scheduler never hits an all-zero prefix sum or zero-page task.
        # Page 0 is always populated with sentinel 0 by build_c4_indexer_page_table,
        # and grouped_valid_len remains 0 so downstream top-k ignores unused slots.
        tl.store(group_context_lens_ptr + (start + g) * 2, 1)
        tl.store(group_context_lens_ptr + (start + g) * 2 + 1, 1)
        tl.store(gather_indices_ptr + (start + g) * 2, 0)
        tl.store(gather_indices_ptr + (start + g) * 2 + 1, 0)
        tl.store(grouped_valid_len_ptr + (start + g) * 2, 0)
        tl.store(grouped_valid_len_ptr + (start + g) * 2 + 1, 0)
        g += 1


@torch.no_grad()
def pack_decode_next2_groups(
    req_idx: torch.Tensor,
    valid_lengths: torch.Tensor,
    rows_per_chunk: int,
    hold_req_id: int,
):
    """Pack adjacent decode MTP rows of the same request into static-shape next_n=2 groups per chunk.

    Every chunk of length C produces C group slots (unused tail groups have context_lens=[0, 0]
    so DeepGEMM skips them with zero KV reads) and 2*C grouped output slots. Fully CUDA-graph safe.
    """
    num_rows = int(req_idx.numel())
    device = req_idx.device
    group_req_idx = torch.empty((num_rows,), dtype=req_idx.dtype, device=device)
    group_max_len = torch.empty((num_rows,), dtype=torch.int32, device=device)
    # Allocate one trailing sentinel row in the backing storage so DeepGEMM's
    # PagedMQALogitsScheduler idle-SM read at context_lens[batch_size] stays in bounds.
    group_context_lens_backing = torch.empty((num_rows + (1 if num_rows > 0 else 0), 2), dtype=torch.int32, device=device)
    group_context_lens = group_context_lens_backing[:num_rows]
    gather_indices = torch.empty((2 * num_rows,), dtype=torch.int64, device=device)
    grouped_valid_lengths = torch.empty((2 * num_rows,), dtype=torch.int32, device=device)
    row_to_grouped_slot = torch.empty((num_rows,), dtype=torch.int64, device=device)
    row_to_global_group = torch.empty((num_rows,), dtype=torch.int32, device=device)
    if num_rows == 0:
        return (
            group_req_idx,
            group_max_len,
            group_context_lens,
            gather_indices,
            grouped_valid_lengths,
            row_to_grouped_slot,
            row_to_global_group,
        )
    if not req_idx.is_cuda:
        req_list = req_idx.tolist()
        len_list = valid_lengths.tolist()
        for start in range(0, num_rows, rows_per_chunk):
            chunk_len = min(rows_per_chunk, num_rows - start)
            last_group = chunk_len - 1
            unused_slot = 2 * chunk_len - 1
            r = 0
            g = 0
            while r < chunk_len:
                req0 = req_list[start + r]
                if req0 == hold_req_id:
                    row_to_grouped_slot[start + r] = unused_slot
                    row_to_global_group[start + r] = start + last_group
                    r += 1
                    continue
                len0 = len_list[start + r]
                if r + 1 < chunk_len and req_list[start + r + 1] == req0:
                    len1 = len_list[start + r + 1]
                    max_len = max(len0, len1)
                    ctx_len = max(max_len, 1)
                    group_req_idx[start + g] = req0
                    group_max_len[start + g] = max_len
                    group_context_lens[start + g, 0] = ctx_len
                    group_context_lens[start + g, 1] = ctx_len
                    gather_indices[2 * (start + g)] = r
                    gather_indices[2 * (start + g) + 1] = r + 1
                    grouped_valid_lengths[2 * (start + g)] = len0
                    grouped_valid_lengths[2 * (start + g) + 1] = len1
                    row_to_grouped_slot[start + r] = 2 * g
                    row_to_grouped_slot[start + r + 1] = 2 * g + 1
                    row_to_global_group[start + r] = start + g
                    row_to_global_group[start + r + 1] = start + g
                    r += 2
                    g += 1
                else:
                    ctx_len = max(len0, 1)
                    group_req_idx[start + g] = req0
                    group_max_len[start + g] = len0
                    group_context_lens[start + g, 0] = ctx_len
                    group_context_lens[start + g, 1] = ctx_len
                    gather_indices[2 * (start + g)] = r
                    gather_indices[2 * (start + g) + 1] = r
                    grouped_valid_lengths[2 * (start + g)] = len0
                    grouped_valid_lengths[2 * (start + g) + 1] = 0
                    row_to_grouped_slot[start + r] = 2 * g
                    row_to_global_group[start + r] = start + g
                    r += 1
                    g += 1
            while g < chunk_len:
                group_req_idx[start + g] = hold_req_id
                group_max_len[start + g] = 0
                group_context_lens[start + g, 0] = 1
                group_context_lens[start + g, 1] = 1
                gather_indices[2 * (start + g)] = 0
                gather_indices[2 * (start + g) + 1] = 0
                grouped_valid_lengths[2 * (start + g)] = 0
                grouped_valid_lengths[2 * (start + g) + 1] = 0
                g += 1
        group_context_lens_backing[num_rows, 0] = 1
        group_context_lens_backing[num_rows, 1] = 1
        return (
            group_req_idx,
            group_max_len,
            group_context_lens,
            gather_indices,
            grouped_valid_lengths,
            row_to_grouped_slot,
            row_to_global_group,
        )

    num_chunks = triton.cdiv(num_rows, rows_per_chunk)
    _pack_decode_next2_groups_kernel[(num_chunks,)](
        req_idx,
        valid_lengths,
        group_req_idx,
        group_max_len,
        group_context_lens_backing,
        gather_indices,
        grouped_valid_lengths,
        row_to_grouped_slot,
        row_to_global_group,
        num_rows,
        rows_per_chunk,
        int(hold_req_id),
        num_warps=1,
    )
    return (
        group_req_idx,
        group_max_len,
        group_context_lens,
        gather_indices,
        grouped_valid_lengths,
        row_to_grouped_slot,
        row_to_global_group,
    )


def _slice_v41_sparse_selection(selection, rows):
    if selection is None:
        return None
    if isinstance(selection, dict):
        return {name: None if value is None else value[rows] for name, value in selection.items()}
    return tuple(None if value is None else value[rows] for value in selection)


@dataclasses.dataclass
class PagedIndexerMetadata:
    compress_ratio: int
    row_page_table: torch.Tensor
    valid_lengths: torch.Tensor
    context_lengths: torch.Tensor
    rows_per_chunk: int
    schedulers: tuple[torch.Tensor, ...]
    page_rows: torch.Tensor | None
    request_pages: bool = False
    dense_mqa: bool = False
    next_n: int = 1
    gather_indices: torch.Tensor | None = None
    grouped_valid_lengths: torch.Tensor | None = None
    row_to_grouped_slot: torch.Tensor | None = None
    grouped_page_rows: tuple[torch.Tensor, ...] = ()


class DeepseekV41InferStateInfo(DeepseekV4InferStateInfo):
    prefill_tail_token_num: int | None = None
    prefill_active_max_kv_seq_len: int | None = None
    prefill_active_total_token_num: int | None = None
    b_prefill_orig_ready_cache_len_cpu: list[int] | None = None
    b_orig_ready_cache_len: torch.Tensor | None = None
    dsv4_prefill_replay_mask: torch.Tensor | None = None
    dsv4_encoder_swa_runtime_write_slots: torch.Tensor | None = None
    prefill_q_len_mod4_aligned: bool | None = None
    prefill_active_q_len_mod4_aligned: bool | None = None
    b_prefill_has_output_cpu: list[bool] | None = None
    yoco_decoder_tail_slice: bool = False
    skip_decoder: bool = False
    decoder_is_dummy: bool = False
    decoder_state: object | None = None
    decoder_token_indices: object | None = None
    decoder_active_req_indices: torch.Tensor | None = None
    decoder_active_cu_q_lens: torch.Tensor | None = None
    indexer_b_req_idx: torch.Tensor | None = None
    indexer_b_seq_len: torch.Tensor | None = None
    indexer_token_to_batch_idx: torch.Tensor | None = None
    cp_plan: PrefillCPPlan | None = None
    cp_global_input_ids: torch.Tensor | None = None
    cp_global_mem_index: torch.Tensor | None = None
    cp_global_position_ids: torch.Tensor | None = None
    cp_global_dsv4_sparse_req_idx: torch.Tensor | None = None
    cp_global_token_to_batch_idx: torch.Tensor | None = None
    cp_global_swa_indices: torch.Tensor | None = None
    cp_global_swa_lengths: torch.Tensor | None = None
    cp_global_swa_write_slots: torch.Tensor | None = None
    cp_global_swa_runtime_write_slots: torch.Tensor | None = None
    cp_global_encoder_swa_runtime_write_slots: torch.Tensor | None = None
    cp_global_prefill_replay_mask: torch.Tensor | None = None
    cp_global_pos_cos_sliding: torch.Tensor | None = None
    cp_global_pos_sin_sliding: torch.Tensor | None = None
    cp_global_pos_cos_compress: torch.Tensor | None = None
    cp_global_pos_sin_compress: torch.Tensor | None = None
    cp_global_engram_embedding_row_ids: torch.Tensor | None = None
    cp_global_image_left: torch.Tensor | None = None
    cp_global_image_right: torch.Tensor | None = None

    def __init__(self):
        super().__init__()
        self.engram_stream = None
        self.engram_prefetch = None
        self.indexer_metadata: PagedIndexerMetadata | None = None
        self.prefill_tail_token_num = None
        self.prefill_active_max_kv_seq_len = None
        self.prefill_active_total_token_num = None
        self.b_prefill_orig_ready_cache_len_cpu = None
        self.b_orig_ready_cache_len = None
        self.dsv4_prefill_replay_mask = None
        self.dsv4_encoder_swa_runtime_write_slots = None
        self.prefill_q_len_mod4_aligned = None
        self.prefill_active_q_len_mod4_aligned = None
        self.b_prefill_has_output_cpu = None
        self.yoco_decoder_tail_slice = False
        self.skip_decoder = False
        self.decoder_is_dummy = False
        self.decoder_state = None
        self.decoder_token_indices = None
        self.decoder_active_req_indices = None
        self.decoder_active_cu_q_lens = None
        self.indexer_b_req_idx = None
        self.indexer_b_seq_len = None
        self.indexer_token_to_batch_idx = None
        self.cp_plan = None
        self._clear_cp_global_fields()

    def _clear_cp_global_fields(self):
        self.cp_global_input_ids = None
        self.cp_global_mem_index = None
        self.cp_global_position_ids = None
        self.cp_global_dsv4_sparse_req_idx = None
        self.cp_global_token_to_batch_idx = None
        self.cp_global_swa_indices = None
        self.cp_global_swa_lengths = None
        self.cp_global_swa_write_slots = None
        self.cp_global_swa_runtime_write_slots = None
        self.cp_global_encoder_swa_runtime_write_slots = None
        self.cp_global_prefill_replay_mask = None
        self.cp_global_pos_cos_sliding = None
        self.cp_global_pos_sin_sliding = None
        self.cp_global_pos_cos_compress = None
        self.cp_global_pos_sin_compress = None
        self.cp_global_engram_embedding_row_ids = None
        self.cp_global_image_left = None
        self.cp_global_image_right = None

    def _apply_cp_plan_to_state(self, cp_plan: PrefillCPPlan):
        """Store global write-path metadata and replace active query-path tensors with local CP shards."""
        hold_req_id = self.req_manager.HOLD_REQUEST_ID
        hold_swa_slot = self.prefill_att_state.HOLD_SWA_SLOT
        hold_mem_slot = self.req_manager.req_to_token_indexs[hold_req_id, 0]

        self.cp_plan = cp_plan
        self.cp_global_input_ids = self.input_ids
        self.cp_global_mem_index = self.mem_index
        self.cp_global_position_ids = self.position_ids
        self.cp_global_dsv4_sparse_req_idx = self.dsv4_sparse_req_idx
        self.cp_global_token_to_batch_idx = self._dsv4_token_to_batch_idx
        self.cp_global_swa_indices = self.dsv4_swa_indices
        self.cp_global_swa_lengths = self.dsv4_swa_lengths
        self.cp_global_swa_write_slots = self.dsv4_swa_write_slots
        self.cp_global_swa_runtime_write_slots = self.dsv4_swa_runtime_write_slots
        self.cp_global_encoder_swa_runtime_write_slots = self.dsv4_encoder_swa_runtime_write_slots
        self.cp_global_prefill_replay_mask = self.dsv4_prefill_replay_mask
        self.cp_global_pos_cos_sliding = self.position_cos_sliding
        self.cp_global_pos_sin_sliding = self.position_sin_sliding
        self.cp_global_pos_cos_compress = self.position_cos_compress
        self.cp_global_pos_sin_compress = self.position_sin_compress
        self.cp_global_engram_embedding_row_ids = self.engram_embedding_row_ids
        self.cp_global_image_left = self.dsv4_image_left
        self.cp_global_image_right = self.dsv4_image_right

        self.input_ids = cp_plan.slice_global_tensor(self.cp_global_input_ids, pad_value=0)
        self.position_ids = cp_plan.slice_global_tensor(self.cp_global_position_ids, pad_value=0)
        local_mem_index = cp_plan.slice_global_tensor(self.cp_global_mem_index, pad_value=0)
        if cp_plan.pad_tokens > 0:
            local_mem_index[cp_plan.local_real_tokens :] = hold_mem_slot
        self.mem_index = local_mem_index
        self.dsv4_sparse_req_idx = cp_plan.slice_global_tensor(self.cp_global_dsv4_sparse_req_idx, pad_value=hold_req_id)
        self._dsv4_token_to_batch_idx = cp_plan.slice_global_tensor(self.cp_global_token_to_batch_idx, pad_value=0)
        self.dsv4_moe_valid_rows = cp_plan.local_valid_mask & (self.dsv4_sparse_req_idx != hold_req_id)
        self.dsv4_swa_indices = cp_plan.slice_swa_indices(self.cp_global_swa_indices, hold_swa_slot)
        self.dsv4_swa_lengths = cp_plan.slice_global_tensor(self.cp_global_swa_lengths, pad_value=1)
        self.dsv4_swa_write_slots = cp_plan.slice_global_tensor(self.cp_global_swa_write_slots, pad_value=hold_swa_slot)
        if self.cp_global_swa_runtime_write_slots is not None:
            self.dsv4_swa_runtime_write_slots = cp_plan.slice_global_tensor(
                self.cp_global_swa_runtime_write_slots, pad_value=hold_swa_slot
            )
        if self.cp_global_encoder_swa_runtime_write_slots is not None:
            self.dsv4_encoder_swa_runtime_write_slots = cp_plan.slice_global_tensor(
                self.cp_global_encoder_swa_runtime_write_slots, pad_value=-1
            )
        if self.cp_global_prefill_replay_mask is not None:
            self.dsv4_prefill_replay_mask = cp_plan.slice_global_tensor(
                self.cp_global_prefill_replay_mask, pad_value=False
            )
        self.position_cos_sliding = cp_plan.slice_global_tensor(self.cp_global_pos_cos_sliding, pad_value=1.0)
        self.position_sin_sliding = cp_plan.slice_global_tensor(self.cp_global_pos_sin_sliding, pad_value=0.0)
        self.position_cos_compress = cp_plan.slice_global_tensor(self.cp_global_pos_cos_compress, pad_value=1.0)
        self.position_sin_compress = cp_plan.slice_global_tensor(self.cp_global_pos_sin_compress, pad_value=0.0)
        if self.cp_global_engram_embedding_row_ids is not None:
            self.engram_embedding_row_ids = cp_plan.slice_global_tensor(
                self.cp_global_engram_embedding_row_ids, pad_value=0
            )
        if self.cp_global_image_left is not None:
            self.dsv4_image_left = cp_plan.slice_global_tensor(self.cp_global_image_left, pad_value=0)
        if self.cp_global_image_right is not None:
            self.dsv4_image_right = cp_plan.slice_global_tensor(self.cp_global_image_right, pad_value=0)

    def init_some_extra_state(self, model):
        self.indexer_metadata = None
        self.b_orig_ready_cache_len = None
        self.dsv4_prefill_replay_mask = None
        self.dsv4_encoder_swa_runtime_write_slots = None
        if self.is_prefill and self.b_prefill_orig_ready_cache_len_cpu is not None:
            orig_list = list(self.b_prefill_orig_ready_cache_len_cpu)
            if len(orig_list) < self.b_req_idx.numel():
                orig_list.extend([0] * (self.b_req_idx.numel() - len(orig_list)))
            elif len(orig_list) > self.b_req_idx.numel():
                orig_list = orig_list[: self.b_req_idx.numel()]
            dev = self.b_ready_cache_len.device
            if dev.type == "cuda":
                self.b_orig_ready_cache_len = torch.tensor(
                    orig_list, dtype=self.b_ready_cache_len.dtype, pin_memory=True
                ).to(device=dev, non_blocking=True)
            else:
                self.b_orig_ready_cache_len = torch.tensor(
                    orig_list, dtype=self.b_ready_cache_len.dtype, device=dev
                )
        super().init_some_extra_state(model)
        self.v41_sparse_selection = None
        self.candidate_block_indices = None
        self.engram_embedding_row_ids = model.engram_hasher.compute_embedding_row_ids(self)
        self.engram_prefetch = None
        self.decoder_state = None
        self.decoder_token_indices = None
        self.decoder_active_req_indices = None
        self.decoder_active_cu_q_lens = None
        self.indexer_b_req_idx = None
        self.indexer_b_seq_len = None
        self.indexer_token_to_batch_idx = None
        self.cp_plan = None
        self._clear_cp_global_fields()
        if getattr(model, "enable_prefill_cp", False) and self.is_prefill:
            cp_plan = PrefillCPPlan.create_interleave(
                global_num_tokens=int(self.input_ids.numel()),
                cp_rank=int(model.cp_rank_),
                cp_size=int(model.cp_size_),
                device=self.input_ids.device,
            )
            self._apply_cp_plan_to_state(cp_plan)

    def init_dummy_decoder_state(self):
        """Build a 1-row HOLD decoder state so empty DP/EP ranks join collectives safely."""
        state = copy(self)
        rows = slice(0, 1)
        hold_req_id = self.req_manager.HOLD_REQUEST_ID
        hold_swa_slot = self.prefill_att_state.HOLD_SWA_SLOT
        state.batch_size = 1
        state.total_token_num = 1
        state.max_q_seq_len = 1
        state.max_kv_seq_len = 1
        state.max_cache_len = 0
        state.b_req_idx = self.b_req_idx.new_full((1,), hold_req_id)
        state.b_seq_len = self.b_seq_len.new_ones((1,))
        state.b_q_seq_len = self.b_q_seq_len.new_ones((1,))
        state.b_ready_cache_len = self.b_ready_cache_len.new_zeros((1,))
        state.b_q_start_loc = self.b_q_start_loc.new_zeros((1,))
        state.b1_cu_q_seq_len = torch.tensor(
            [0, 1], dtype=self.b1_cu_q_seq_len.dtype, device=self.b1_cu_q_seq_len.device
        )
        state.input_ids = self.input_ids.new_ones((1,))
        state.position_ids = self.position_ids.new_zeros((1,))
        req_to_token_indexs = getattr(self.req_manager, "req_to_token_indexs", None)
        if req_to_token_indexs is not None:
            state.mem_index = req_to_token_indexs[hold_req_id : hold_req_id + 1, 0].to(dtype=self.mem_index.dtype)
        else:
            state.mem_index = self.mem_index[rows]
        state.dsv4_sparse_req_idx = self.dsv4_sparse_req_idx.new_full((1,), hold_req_id)
        state.dsv4_moe_valid_rows = torch.zeros((1,), dtype=torch.bool, device=self.b_req_idx.device)
        state._dsv4_token_to_batch_idx = self._dsv4_token_to_batch_idx.new_zeros((1,))
        state.cp_plan = None
        state._clear_cp_global_fields()
        for name in (
            "position_cos_sliding",
            "position_sin_sliding",
            "position_cos_compress",
            "position_sin_compress",
        ):
            setattr(state, name, getattr(self, name)[rows])
        state.dsv4_swa_write_slots = self.dsv4_swa_write_slots.new_full((1,), hold_swa_slot)
        state.dsv4_swa_runtime_write_slots = None
        state.dsv4_swa_indices = self.dsv4_swa_indices.new_full((1, self.dsv4_swa_indices.shape[1]), -1)
        state.dsv4_swa_indices[0, 0] = hold_swa_slot
        state.dsv4_swa_lengths = self.dsv4_swa_lengths.new_ones((1,))
        state.dsv4_image_left = None
        state.dsv4_image_right = None
        state.prefill_att_state = copy(self.prefill_att_state)
        state.prefill_att_state.init_state()
        state.indexer_metadata = None
        state.c4_indexer_metadata = None
        state.decoder_active_req_indices = None
        state.decoder_active_cu_q_lens = None
        state.indexer_b_req_idx = None
        state.indexer_b_seq_len = None
        state.indexer_token_to_batch_idx = None
        state.dsv4_prefill_replay_mask = None
        state.dsv4_encoder_swa_runtime_write_slots = None
        state.prefill_q_len_mod4_aligned = True
        state.v41_sparse_selection = _slice_v41_sparse_selection(self.v41_sparse_selection, rows)
        if self.candidate_block_indices is not None:
            state.candidate_block_indices = self.candidate_block_indices[rows]
        if getattr(self, "engram_embedding_row_ids", None) is not None:
            state.engram_embedding_row_ids = self.engram_embedding_row_ids[rows]
        state.engram_prefetch = None
        self.decoder_state = state
        self.decoder_token_indices = rows
        return state

    def init_decoder_state(self):
        """Slice decoder layers to at most the last SWA window of finishing requests."""
        if self.decoder_is_dummy:
            self.init_dummy_decoder_state()
            return self.decoder_token_indices
        window = self.swa_state.config.window_size
        has_output_cpu = self.b_prefill_has_output_cpu
        has_skipped_reqs = (
            has_output_cpu is not None
            and len(has_output_cpu) == self.b_seq_len.numel()
            and not all(has_output_cpu)
        )
        state = copy(self)
        state.decoder_active_req_indices = None
        state.decoder_active_cu_q_lens = None
        state.indexer_b_req_idx = None
        state.indexer_b_seq_len = None
        state.indexer_token_to_batch_idx = None
        state.dsv4_prefill_replay_mask = None
        state.dsv4_encoder_swa_runtime_write_slots = None
        if self.prefill_active_q_len_mod4_aligned is not None:
            state.prefill_q_len_mod4_aligned = self.prefill_active_q_len_mod4_aligned
        elif has_skipped_reqs or self.max_q_seq_len > window:
            state.prefill_q_len_mod4_aligned = None
        if self.max_q_seq_len <= window and not has_skipped_reqs:
            rows = slice(None)
        else:
            if has_skipped_reqs and not any(has_output_cpu):
                self.decoder_is_dummy = True
                self.init_dummy_decoder_state()
                return self.decoder_token_indices
            if has_skipped_reqs:
                dev = self.b_q_seq_len.device
                if dev.type == "cuda":
                    has_output_mask = torch.tensor(has_output_cpu, dtype=torch.bool, pin_memory=True).to(
                        device=dev, non_blocking=True
                    )
                else:
                    has_output_mask = torch.tensor(has_output_cpu, dtype=torch.bool, device=dev)
            else:
                has_output_mask = None
            state.b_q_seq_len, state.b_ready_cache_len, state.b1_cu_q_seq_len = build_decoder_lengths(
                self.b_q_seq_len, self.b_seq_len, window, has_output=has_output_mask
            )
            state.b_q_start_loc = state.b1_cu_q_seq_len[:-1]
            if self.b_seq_len.numel() == 1 and not has_skipped_reqs:
                rows = slice(-window, None)
            elif self.prefill_tail_token_num is not None:
                rows = build_decoder_tail_rows(
                    self.b1_cu_q_seq_len, state.b1_cu_q_seq_len, self.prefill_tail_token_num, window
                )
            else:
                batch = (
                    self.cp_global_token_to_batch_idx.long()
                    if self.cp_plan is not None
                    else self._dsv4_token_to_batch_idx.long()
                )
                global_pos = self.cp_global_position_ids if self.cp_plan is not None else self.position_ids
                rows = (global_pos >= state.b_ready_cache_len[batch]).nonzero(as_tuple=True)[0]
            if has_skipped_reqs:
                active_ids_list = [idx for idx, keep in enumerate(has_output_cpu) if keep]
                dev = self.b1_cu_q_seq_len.device
                if dev.type == "cuda":
                    active_indices = torch.tensor(active_ids_list, dtype=torch.long, pin_memory=True).to(
                        device=dev, non_blocking=True
                    )
                else:
                    active_indices = torch.tensor(active_ids_list, dtype=torch.long, device=dev)
                state.decoder_active_req_indices = active_indices
                state.decoder_active_cu_q_lens = torch.nn.functional.pad(
                    state.b1_cu_q_seq_len[1:].index_select(0, active_indices), (1, 0)
                )
        # Slicing changes query rows while retaining this forward's SWA workspace.
        # FlashMLA schedulers cache the query row count and must be rebuilt.
        state.prefill_att_state = copy(self.prefill_att_state)
        state.prefill_att_state.init_state()
        state.indexer_metadata = None
        state.c4_indexer_metadata = None
        if self.cp_plan is not None:
            # Slice global encoder fields first, bound SWA replay globally so pad rows stay HOLD-safe,
            # then apply the owner-preserving tail CP plan (zero redistribution at layer 20).
            state.input_ids = self.cp_global_input_ids[rows]
            state.mem_index = self.cp_global_mem_index[rows]
            state.position_ids = self.cp_global_position_ids[rows]
            state.position_cos_sliding = self.cp_global_pos_cos_sliding[rows]
            state.position_sin_sliding = self.cp_global_pos_sin_sliding[rows]
            state.position_cos_compress = self.cp_global_pos_cos_compress[rows]
            state.position_sin_compress = self.cp_global_pos_sin_compress[rows]
            state.dsv4_sparse_req_idx = self.cp_global_dsv4_sparse_req_idx[rows]
            state.dsv4_swa_write_slots = self.cp_global_swa_write_slots[rows]
            state._dsv4_token_to_batch_idx = self.cp_global_token_to_batch_idx[rows]
            state.dsv4_swa_indices = self.cp_global_swa_indices
            state.dsv4_swa_lengths = self.cp_global_swa_lengths
            if self.cp_global_swa_runtime_write_slots is not None:
                state.dsv4_swa_runtime_write_slots = self.cp_global_swa_runtime_write_slots[rows]
            if self.cp_global_image_left is not None:
                state.dsv4_image_left = self.cp_global_image_left[rows]
            if self.cp_global_image_right is not None:
                state.dsv4_image_right = self.cp_global_image_right[rows]
            if self.cp_global_engram_embedding_row_ids is not None:
                state.engram_embedding_row_ids = self.cp_global_engram_embedding_row_ids[rows]
            bound_swa_replay(state, rows=rows, window=window)
            if isinstance(rows, slice) and rows == slice(None):
                tail_cp_plan = self.cp_plan
            else:
                tail_cp_plan = PrefillCPPlan.create_tail_plan(self.cp_plan, rows)
            state._apply_cp_plan_to_state(tail_cp_plan)
            if has_skipped_reqs and state.decoder_active_req_indices is not None:
                active_indices = state.decoder_active_req_indices
                state.indexer_b_req_idx = self.b_req_idx.index_select(0, active_indices)
                state.indexer_b_seq_len = self.b_seq_len.index_select(0, active_indices)
                active_map = torch.zeros(
                    (self.b_seq_len.numel(),),
                    dtype=state._dsv4_token_to_batch_idx.dtype,
                    device=active_indices.device,
                )
                active_map[active_indices] = torch.arange(
                    active_indices.numel(),
                    dtype=active_map.dtype,
                    device=active_indices.device,
                )
                state.indexer_token_to_batch_idx = active_map[state._dsv4_token_to_batch_idx.long()]
                if (
                    self.prefill_active_max_kv_seq_len is not None
                    and self.prefill_active_total_token_num is not None
                ):
                    state.max_kv_seq_len = int(self.prefill_active_max_kv_seq_len)
                    state.total_token_num = int(self.prefill_active_total_token_num)
                else:
                    active_max_kv, active_total_tokens = torch.stack(
                        (state.indexer_b_seq_len.max().to(torch.int64), state.indexer_b_seq_len.sum().to(torch.int64))
                    ).tolist()
                    state.max_kv_seq_len = int(active_max_kv)
                    state.total_token_num = int(active_total_tokens)
            state.max_q_seq_len = min(self.max_q_seq_len, window)
            if tail_cp_plan.parent_local_indices is not None:
                state.v41_sparse_selection = None
                state.candidate_block_indices = None
            else:
                state.v41_sparse_selection = self.v41_sparse_selection
                state.candidate_block_indices = self.candidate_block_indices
            state.engram_prefetch = None
            self.decoder_state = state
            self.decoder_token_indices = rows
            return rows
        for name in (
            "input_ids",
            "mem_index",
            "position_ids",
            "position_cos_sliding",
            "position_sin_sliding",
            "position_cos_compress",
            "position_sin_compress",
            "dsv4_sparse_req_idx",
            "dsv4_swa_write_slots",
            "_dsv4_token_to_batch_idx",
        ):
            setattr(state, name, getattr(self, name)[rows])
        if has_skipped_reqs and state.decoder_active_req_indices is not None:
            # Build compact active-request indexer metadata so L20..36 do not size
            # capacity or gather_indexer_k to skipped long intermediate requests.
            active_indices = state.decoder_active_req_indices
            state.indexer_b_req_idx = self.b_req_idx.index_select(0, active_indices)
            state.indexer_b_seq_len = self.b_seq_len.index_select(0, active_indices)
            active_map = torch.zeros(
                (self.b_seq_len.numel(),),
                dtype=state._dsv4_token_to_batch_idx.dtype,
                device=active_indices.device,
            )
            active_map[active_indices] = torch.arange(
                active_indices.numel(),
                dtype=active_map.dtype,
                device=active_indices.device,
            )
            state.indexer_token_to_batch_idx = active_map[state._dsv4_token_to_batch_idx.long()]
            if (
                self.prefill_active_max_kv_seq_len is not None
                and self.prefill_active_total_token_num is not None
            ):
                state.max_kv_seq_len = int(self.prefill_active_max_kv_seq_len)
                state.total_token_num = int(self.prefill_active_total_token_num)
            else:
                active_max_kv, active_total_tokens = torch.stack(
                    (state.indexer_b_seq_len.max().to(torch.int64), state.indexer_b_seq_len.sum().to(torch.int64))
                ).tolist()
                state.max_kv_seq_len = int(active_max_kv)
                state.total_token_num = int(active_total_tokens)
        if self.dsv4_swa_runtime_write_slots is not None:
            state.dsv4_swa_runtime_write_slots = self.dsv4_swa_runtime_write_slots[rows]
        state.max_q_seq_len = min(self.max_q_seq_len, window)
        for name in ("dsv4_image_left", "dsv4_image_right"):
            value = getattr(self, name)
            if value is not None:
                setattr(state, name, value[rows])
        bound_swa_replay(state, rows=rows, window=window)
        state.v41_sparse_selection = _slice_v41_sparse_selection(self.v41_sparse_selection, rows)
        if self.candidate_block_indices is not None:
            state.candidate_block_indices = self.candidate_block_indices[rows]
        if getattr(self, "engram_embedding_row_ids", None) is not None:
            state.engram_embedding_row_ids = self.engram_embedding_row_ids[rows]
        state.engram_prefetch = None
        self.decoder_state = state
        self.decoder_token_indices = rows
        return rows

    def prefetch_engram(self, layer_weight, index):
        rows = self.engram_embedding_row_ids
        stream = self.engram_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            embedded = layer_weight.engram_embed_.gather_local(rows[:, index], sort_rows=bool(self.is_prefill))
            rows.record_stream(stream)
            ready = stream.record_event()
        self.engram_prefetch = embedded, ready

    def take_engram_embedding(self):
        embedded, ready = self.engram_prefetch
        self.engram_prefetch = None
        current = torch.cuda.current_stream()
        current.wait_event(ready)
        embedded.record_stream(current)
        return embedded

    def _init_swa_metadata(self, model):
        """Build causal sliding-window metadata for both text and image tokens."""
        positions = self.position_ids
        swa_state = self.swa_state
        window_size = swa_state.config.window_size
        self.dsv4_swa_indices = torch.empty(
            (positions.numel(), window_size), dtype=torch.int32, device=positions.device
        )
        self.dsv4_swa_lengths = torch.empty_like(positions, dtype=torch.int32)
        self.dsv4_swa_write_slots = torch.empty_like(positions, dtype=torch.int32)
        self.dsv4_swa_runtime_write_slots = torch.empty_like(positions, dtype=torch.int32) if self.is_prefill else None
        build_swa_indices(
            token_req_idx=self.dsv4_sparse_req_idx,
            position_ids=positions,
            swa_state=swa_state,
            swa_indices=self.dsv4_swa_indices,
            swa_lengths=self.dsv4_swa_lengths,
            swa_write_slots=self.dsv4_swa_write_slots,
            sliding_window=window_size,
            prefill_state=self.prefill_att_state if self.is_prefill else None,
            swa_runtime_write_slots=self.dsv4_swa_runtime_write_slots,
            token_to_batch_idx=self._dsv4_token_to_batch_idx,
            b_seq_len=self.b_seq_len,
        )
        if self.is_prefill and self.b_orig_ready_cache_len is not None and positions.numel() > 0:
            # Replayed requests started before their true cached prefix length to populate
            # decoder SWA; runtime_swa_buffer does not hold slots before prefill_start, so
            # bound encoder SWA attention for replayed requests to >= prefill_start and
            # mask encoder runtime ring + global KV writes for replayed positions.
            replay_req_mask = self.b_ready_cache_len < self.b_orig_ready_cache_len
            replay_starts = torch.where(replay_req_mask, self.b_ready_cache_len, torch.zeros_like(self.b_ready_cache_len))
            bound_swa_replay(self, rows=None, window=window_size, starts=replay_starts)
            tok_orig_ready = self.b_orig_ready_cache_len[self._dsv4_token_to_batch_idx.long()]
            is_replayed_pos = positions < tok_orig_ready
            self.dsv4_prefill_replay_mask = is_replayed_pos
            if self.dsv4_swa_runtime_write_slots is not None:
                self.dsv4_encoder_swa_runtime_write_slots = torch.where(
                    is_replayed_pos,
                    torch.full_like(self.dsv4_swa_runtime_write_slots, -1),
                    self.dsv4_swa_runtime_write_slots,
                )

    def get_indexer_metadata(
        self,
        logical_layer_id,
        capacity,
        *,
        request_pages=False,
        dense_mqa=False,
        index_n_heads=32,
    ):
        """Reuse scorer inputs for layers using the same compression ratio, page layout, and scorer mode."""
        config = self.get_compressed_kv_state(logical_layer_id).config
        ratio = config.compress_ratio
        if (
            self.indexer_metadata is not None
            and self.indexer_metadata.compress_ratio == ratio
            and self.indexer_metadata.request_pages == request_pages
            and self.indexer_metadata.dense_mqa == dense_mqa
        ):
            return self.indexer_metadata
        import deep_gemm

        hold_req_id = self.req_manager.HOLD_REQUEST_ID
        num_rows = int(self.position_ids.numel())
        valid_lengths = ((self.position_ids + 1) // ratio).to(torch.int32)
        valid_lengths.masked_fill_(self.dsv4_sparse_req_idx == hold_req_id, 0)
        page_size = config.block_token_size // ratio
        use_decode_next2 = (
            not self.is_prefill
            and not request_pages
            and num_rows >= 2
            and _decode_indexer_group_next_n_enabled()
        )
        next_n = 2 if use_decode_next2 else 1

        if self.is_prefill:
            num_sms = deep_gemm.get_num_sms() if dense_mqa else 0
            rows_per_chunk = _resolve_prefill_indexer_rows_per_chunk(
                num_rows,
                capacity,
                num_sms,
                wave_align=bool(dense_mqa),
                index_n_heads=index_n_heads,
            )
        else:
            rows_per_chunk = _resolve_decode_indexer_rows_per_chunk(num_rows, capacity, next_n)

        gather_indices = None
        grouped_valid_lengths = None
        row_to_grouped_slot = None
        grouped_page_rows = ()
        if use_decode_next2:
            (
                group_req_idx,
                group_max_len,
                context_lengths,
                gather_indices,
                grouped_valid_lengths,
                row_to_grouped_slot,
                page_rows,
            ) = pack_decode_next2_groups(
                self.dsv4_sparse_req_idx,
                valid_lengths,
                rows_per_chunk,
                hold_req_id,
            )
            page_table = build_c4_indexer_page_table(
                group_req_idx,
                group_max_len,
                capacity,
                self.req_manager.req_to_token_indexs,
                hold_req_id,
                compress_ratio=ratio,
                zero_inactive=False,
            )
            num_sms = deep_gemm.get_num_sms()
            schedulers = tuple(
                deep_gemm.get_paged_mqa_logits_metadata(
                    context_lengths[start : start + rows_per_chunk], page_size, num_sms
                )
                for start in range(0, num_rows, rows_per_chunk)
            )
            grouped_page_rows = tuple(
                torch.arange(
                    min(rows_per_chunk, num_rows - start),
                    dtype=torch.int32,
                    device=self.position_ids.device,
                ).repeat_interleave(2)
                for start in range(0, num_rows, rows_per_chunk)
            )
        else:
            # DeepGEMM's PagedMQALogitsScheduler constructor unconditionally loads
            # context_lens[batch_size] on idle SMs (where schedule_meta[sm].x == batch_size)
            # before fetch_next_task() returns false. Keep one trailing sentinel row in the
            # backing storage so the final chunk view always has a mapped guard element.
            context_lengths_backing = torch.empty((num_rows + 1, 1), dtype=torch.int32, device=valid_lengths.device)
            if num_rows > 0:
                torch.clamp_min(valid_lengths, 1, out=context_lengths_backing[:num_rows, 0])
            context_lengths_backing[num_rows:].fill_(1)
            context_lengths = context_lengths_backing[:num_rows]
            req_idx_for_pages = self.indexer_b_req_idx if self.indexer_b_req_idx is not None else self.b_req_idx
            seq_len_for_pages = self.indexer_b_seq_len if self.indexer_b_seq_len is not None else self.b_seq_len
            token_to_batch = (
                self.indexer_token_to_batch_idx
                if self.indexer_token_to_batch_idx is not None
                else self._dsv4_token_to_batch_idx
            )
            page_table = build_c4_indexer_page_table(
                req_idx_for_pages if request_pages else self.dsv4_sparse_req_idx,
                seq_len_for_pages // ratio if request_pages else valid_lengths,
                capacity,
                self.req_manager.req_to_token_indexs,
                hold_req_id,
                compress_ratio=ratio,
                zero_inactive=self.is_prefill,
            )
            schedulers = ()
            if not request_pages:
                num_sms = deep_gemm.get_num_sms()
                schedulers = tuple(
                    deep_gemm.get_paged_mqa_logits_metadata(
                        context_lengths[start : start + rows_per_chunk], page_size, num_sms
                    )
                    for start in range(0, num_rows, rows_per_chunk)
                )
            page_rows = token_to_batch if request_pages else None

        self.indexer_metadata = PagedIndexerMetadata(
            compress_ratio=ratio,
            row_page_table=page_table,
            valid_lengths=valid_lengths,
            context_lengths=context_lengths,
            rows_per_chunk=rows_per_chunk,
            schedulers=schedulers,
            page_rows=page_rows,
            request_pages=request_pages,
            dense_mqa=bool(dense_mqa),
            next_n=next_n,
            gather_indices=gather_indices,
            grouped_valid_lengths=grouped_valid_lengths,
            row_to_grouped_slot=row_to_grouped_slot,
            grouped_page_rows=grouped_page_rows,
        )
        return self.indexer_metadata
