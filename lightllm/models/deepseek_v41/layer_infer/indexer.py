import os

import deep_gemm
import torch
import triton

from lightllm.common.basemodel import BaseLayerInfer
from lightllm.models.deepseek_v4.triton_kernel.build_compressed_kv_indices import build_compressed_kv_indices
from ..triton_kernel.attention import (
    candidate_indexer_logits,
    gather_indexer_k,
    select_indexer_candidates,
    select_indexer_topk_slots,
    select_paged_topk,
)
from ..triton_kernel.indexer import rotate_and_cache_indexer_keys, rotate_and_quantize_indexer_queries


def _align_cp_queries(page_rows, real_rows, num_requests, block_q):
    """Return gather and restore indices for request-aligned SM90 query tiles.

    Interleave CP preserves request order except for the trailing HOLD rows.
    Charge those rows to the last local request (their valid lengths stay zero).
    Pad each run by repeating its final query. A static upper bound on padding
    avoids reading a GPU scalar to size the output.
    """
    rows = torch.arange(page_rows.numel(), device=page_rows.device)
    owners = page_rows[:real_rows]
    starts = torch.searchsorted(owners, owners, side="left")
    # Up to block_q - 1 extra rows per preceding request. Rounding down
    # keeps the start aligned and leaves enough room even after skipped IDs.
    aligned = (starts + owners.long() * (block_q - 1)) // block_q * block_q
    shift = aligned - starts
    restore = rows + shift[rows.clamp_max(real_rows - 1)]
    size = page_rows.numel() + (num_requests - 1) * (block_q - 1)
    gather = torch.searchsorted(restore, torch.arange(size, device=rows.device), side="right") - 1
    return gather.clamp_min_(0), restore


class DeepseekV41IndexInfer(BaseLayerInfer):
    def __init__(self, layer_idx, network_config):
        self.layer_idx_ = layer_idx
        self.compress_ratio = network_config["compress_ratios"][layer_idx]
        self.index_topk = network_config["index_topk"]
        self.index_n_heads = network_config["index_n_heads"]
        self.index_head_dim = network_config["index_head_dim"]
        self.indexer_weight_scale = self.index_head_dim**-0.5 * self.index_n_heads**-0.5
        self.eps = network_config["rms_norm_eps"]
        self.is_index_source = layer_idx in network_config["index_source_layer_ids"]
        self.candidate_source = network_config["candidate_source_layer_id"]
        self.candidate_topk_blocks = network_config["candidate_topk_blocks"]
        self.freqs_cis = None

    def write_indexer_k(self, latent, infer_state, layer_weight, *, mem_index=None, position_ids=None):
        key = layer_weight.idx_k_norm_(layer_weight.idx_wk_.mm(latent), eps=self.eps)
        rotate_and_cache_indexer_keys(
            key,
            self.freqs_cis,
            infer_state.mem_index if mem_index is None else mem_index,
            infer_state.position_ids if position_ids is None else position_ids,
            infer_state.get_compressed_kv_view(self.layer_idx_).indexer_k,
            self.compress_ratio,
            infer_state.get_compressed_kv_state(self.layer_idx_).config.block_token_size // self.compress_ratio,
        )

    def build_metadata(self, x, q_lora, infer_state, layer_weight):
        if self.is_index_source:
            infer_state.v41_sparse_selection = self._select_indices(x, q_lora, infer_state, layer_weight)
        indices, lengths = infer_state.v41_sparse_selection if self.compress_ratio else (None, None)
        meta = {
            "swa_indices": infer_state.dsv4_swa_indices.unsqueeze(1),
            "swa_lengths": infer_state.dsv4_swa_lengths,
            "extra_indices": indices,
            "extra_lengths": lengths,
        }
        if (
            self.compress_ratio == 2
            and infer_state.is_prefill
            and getattr(infer_state, "cp_plan", None) is not None
            and x.shape[0] >= 4096
            and os.getenv("LIGHTLLM_CP_SPARSE_PREFILL") == "1"
        ):
            meta["cp_sparse_layer"] = self.layer_idx_
        return meta

    def _project_indexer_q(self, x, q_lora, infer_state, layer_weight):
        tokens = q_lora.shape[0]
        query = layer_weight.idx_wq_b_.mm(q_lora).view(tokens, self.index_n_heads, self.index_head_dim)
        weights = self.alloc_tensor((tokens, self.index_n_heads), dtype=torch.float32, device=x.device)
        weights = layer_weight.idx_weights_proj_.mm(x, out=weights)
        query, weights = rotate_and_quantize_indexer_queries(
            query,
            weights,
            self.indexer_weight_scale,
            self.freqs_cis,
            infer_state.position_ids,
            query_fp8_out=self.alloc_tensor(query.shape, torch.float8_e4m3fn, device=x.device),
            scaled_head_weights_out=self.alloc_tensor((tokens, self.index_n_heads, 1), torch.float32, device=x.device),
        )
        return query, weights.squeeze(-1)

    def _select_indices(self, x, q_lora, infer_state, layer_weight):
        ratio = self.compress_ratio
        capacity = triton.cdiv(max(1, infer_state.max_kv_seq_len // ratio), 64) * 64
        candidate_capacity = self.candidate_topk_blocks * 8
        sparse = self.layer_idx_ > self.candidate_source and capacity > candidate_capacity
        build = (
            self.layer_idx_ == self.candidate_source
            and triton.cdiv(infer_state.max_kv_seq_len, 64) * 64 > candidate_capacity
        )
        slots = self.alloc_tensor((x.shape[0], self.index_topk), dtype=torch.int32, device=x.device)
        lengths = torch.empty(x.shape[0], dtype=torch.int32, device=x.device)
        if capacity <= self.index_topk and not (build or sparse):
            build_compressed_kv_indices(
                infer_state.dsv4_sparse_req_idx,
                infer_state.position_ids,
                infer_state.req_manager.req_to_token_indexs,
                ratio,
                slots,
                lengths,
                hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
                min_length=0,
            )
            return slots.unsqueeze(1), lengths

        query, weights = self._project_indexer_q(x, q_lora, infer_state, layer_weight)
        packed = infer_state.get_compressed_kv_view(self.layer_idx_).indexer_k
        cache = packed.view(packed.shape[0], 64, 1, self.index_head_dim + 4)
        indexer_b_req_idx = getattr(infer_state, "indexer_b_req_idx", None)
        if indexer_b_req_idx is None:
            indexer_b_req_idx = infer_state.b_req_idx
        # Older DeepGEMM SM90 fp8_mqa_logits (compressed logits mode) lacks an upper-bound
        # guard on per-row writes when a BLOCK_Q tile spans multiple requests with
        # different starts. Check dense-prefill eligibility first so Decode (including
        # CUDA graph capture) never evaluates alignment or touches GPU scalars.
        block_q = max(1, 128 // max(1, int(self.index_n_heads)))
        multi_req = indexer_b_req_idx.numel() > 1
        dense = (
            infer_state.is_prefill
            and infer_state.max_q_seq_len > 1
            and max(1, infer_state.total_token_num // ratio) * (self.index_head_dim + 4) <= 256 * 1024 * 1024
        )
        align_cp = False
        align_non_cp = False
        deterministic_topk = False
        if dense and multi_req:
            cp_plan = getattr(infer_state, "cp_plan", None)
            if cp_plan is not None:
                mode = os.getenv("LIGHTLLM_CP_DENSE_INDEXER", "0")
                deterministic_topk = (
                    mode in ("1", "paged")
                    and self.index_topk == 512
                    and self.index_n_heads == 32
                    and self.layer_idx_ < self.candidate_source
                    and ratio == 2
                    and block_q == 4
                    # Short batches lose more to packing than they save in MQA.
                    and x.shape[0] * capacity >= 256 * 1024 * 1024
                    and x.shape[0] >= 4096
                    and cp_plan.local_real_tokens >= 512 * indexer_b_req_idx.numel()
                    and infer_state.total_token_num * 4 >= 5 * infer_state.max_kv_seq_len
                )
                align_cp = dense = deterministic_topk and mode == "1"
            else:
                aligned_hint = getattr(infer_state, "prefill_q_len_mod4_aligned", None)
                if block_q == 4 and aligned_hint is not None:
                    is_aligned = bool(aligned_hint)
                else:
                    q_lens = getattr(infer_state, "b_q_seq_len", None)
                    if q_lens is None or (q_lens.is_cuda and torch.cuda.is_current_stream_capturing()):
                        is_aligned = False
                    else:
                        active_indices = getattr(infer_state, "decoder_active_req_indices", None)
                        if active_indices is not None:
                            q_lens = q_lens.index_select(0, active_indices)
                        is_aligned = not bool(torch.any((q_lens % block_q) != 0).item())
                if not is_aligned:
                    if (
                        not sparse
                        and block_q > 1
                        and x.shape[0] >= max(256, 16 * int(indexer_b_req_idx.numel()))
                        and os.getenv("LIGHTLLM_PREFILL_DENSE_INDEXER_ALIGN", "1") != "0"
                    ):
                        # Pad each request in non-CP multi-req prefill to block_q boundary
                        # (at most 3 dummy rows/req) so SM103 always uses ~2x faster dense fp8_mqa_logits.
                        align_non_cp = True
                        dense = True
                    else:
                        dense = False
        meta = infer_state.get_indexer_metadata(
            self.layer_idx_,
            capacity,
            request_pages=infer_state.is_prefill and (dense or sparse),
            dense_mqa=bool(dense and not sparse),
            index_n_heads=self.index_n_heads,
        )
        # Ensure dense multi-request chunking starts each chunk on a BLOCK_Q boundary.
        loop_rows_per_chunk = meta.rows_per_chunk
        if dense and not sparse and multi_req and (align_cp or align_non_cp or loop_rows_per_chunk < x.shape[0]):
            if loop_rows_per_chunk < block_q:
                dense = False
                meta = infer_state.get_indexer_metadata(
                    self.layer_idx_,
                    capacity,
                    request_pages=False,
                    dense_mqa=False,
                    index_n_heads=self.index_n_heads,
                )
                loop_rows_per_chunk = meta.rows_per_chunk
            elif loop_rows_per_chunk % block_q != 0:
                loop_rows_per_chunk = (loop_rows_per_chunk // block_q) * block_q
        if dense and not sparse:
            indexer_b_req_idx = getattr(infer_state, "indexer_b_req_idx", None)
            if indexer_b_req_idx is None:
                indexer_b_req_idx = infer_state.b_req_idx
            indexer_b_seq_len = getattr(infer_state, "indexer_b_seq_len", None)
            if indexer_b_seq_len is None:
                indexer_b_seq_len = infer_state.b_seq_len
            key_lengths = (indexer_b_seq_len // ratio).to(torch.int32)
            key_lengths.masked_fill_(indexer_b_req_idx == infer_state.req_manager.HOLD_REQUEST_ID, 0)
            offsets = key_lengths.cumsum(0, dtype=torch.int32) - key_lengths
            keys = gather_indexer_k(
                packed,
                ratio,
                indexer_b_req_idx,
                key_lengths,
                offsets,
                infer_state.req_manager.req_to_token_indexs,
                max(1, infer_state.total_token_num // ratio),
                capacity,
            )
        valid_lengths, page_indices = meta.valid_lengths, meta.page_rows
        align_active = (align_cp or align_non_cp) and dense and not sparse
        if align_active:
            real_rows = cp_plan.local_real_tokens if align_cp else query.shape[0]
            gather, restore = _align_cp_queries(
                page_indices, real_rows, indexer_b_req_idx.numel(), block_q
            )
            query = query.view(torch.uint8).index_select(0, gather).view(query.dtype)
            weights = weights.index_select(0, gather)
            valid_lengths = valid_lengths.index_select(0, gather)
            # HOLD rows map to batch 0 in the CP state. Keep zero valid lengths
            # but use the last real start so even the final tile has one owner.
            page_indices = page_indices.index_select(0, gather.clamp_max(real_rows - 1))
            original_slots, original_lengths = slots, lengths
            slots = slots.new_empty((query.shape[0], self.index_topk))
            lengths = lengths.new_empty(query.shape[0])
        if dense and not sparse:
            starts = offsets[page_indices.long()]
            ends = starts + valid_lengths
        if build:
            cand_rows = query.shape[0] if align_active else x.shape[0]
            infer_state.candidate_block_indices = torch.empty(
                (cand_rows, min(self.candidate_topk_blocks, capacity // 8)), dtype=torch.int32, device=x.device
            )
        for start in range(0, query.shape[0], loop_rows_per_chunk):
            rows = slice(start, min(start + loop_rows_per_chunk, query.shape[0]))
            chunk_idx = start // loop_rows_per_chunk
            valid = valid_lengths[rows]
            page_rows = page_indices[rows] if page_indices is not None else None
            pages = meta.row_page_table if page_rows is not None else meta.row_page_table[rows]
            candidates = infer_state.candidate_block_indices[rows] if sparse else None
            if sparse:
                logits = candidate_indexer_logits(
                    query[rows], cache, weights[rows], pages, candidates, valid, page_rows=page_rows
                )
            elif dense:
                # SM90 DeepGEMM already pads the row stride to 256 scores. Request
                # that physical width so ragged top-k can consume it without a
                # full logits copy. `valid` still bounds each request's keys.
                score_width = triton.cdiv(capacity, 256) * 256 if deterministic_topk else capacity
                logits = deep_gemm.fp8_mqa_logits(
                    query[rows],
                    keys,
                    weights[rows],
                    starts[rows],
                    ends[rows],
                    clean_logits=False,
                    max_seqlen_k=score_width,
                )[:, :score_width]
            elif getattr(meta, "next_n", 1) == 2:
                chunk_len = rows.stop - rows.start
                gather_idx = meta.gather_indices[2 * rows.start : 2 * rows.stop]
                grouped_q = (
                    query[rows].index_select(0, gather_idx).view(chunk_len, 2, self.index_n_heads, self.index_head_dim)
                )
                grouped_w = weights[rows].index_select(0, gather_idx)
                chunk_pages = meta.row_page_table[rows]
                logits = deep_gemm.fp8_paged_mqa_logits(
                    grouped_q,
                    cache,
                    grouped_w,
                    meta.context_lengths[rows],
                    chunk_pages,
                    meta.schedulers[chunk_idx],
                    capacity,
                    False,
                )[:, :capacity]
                grouped_valid = meta.grouped_valid_lengths[2 * rows.start : 2 * rows.stop]
                grouped_page_rows = meta.grouped_page_rows[chunk_idx]
                row_to_slot = meta.row_to_grouped_slot[rows]
                if build:
                    grouped_candidates = torch.empty(
                        (2 * chunk_len, infer_state.candidate_block_indices.shape[1]),
                        dtype=torch.int32,
                        device=x.device,
                    )
                    select_indexer_candidates(logits, grouped_valid, grouped_candidates)
                    infer_state.candidate_block_indices[rows].copy_(grouped_candidates.index_select(0, row_to_slot))
                grouped_slots = self.alloc_tensor((2 * chunk_len, self.index_topk), dtype=torch.int32, device=x.device)
                grouped_lengths = torch.empty((2 * chunk_len,), dtype=torch.int32, device=x.device)
                if self.index_topk != 512:
                    row_pages = chunk_pages[grouped_page_rows.long()]
                    select_indexer_topk_slots(
                        logits, grouped_valid, row_pages, grouped_slots, grouped_lengths, 64, None, None
                    )
                else:
                    select_paged_topk(
                        logits,
                        grouped_valid,
                        chunk_pages,
                        grouped_slots,
                        grouped_lengths,
                        None,
                        page_rows=grouped_page_rows,
                    )
                slots[rows].copy_(grouped_slots.index_select(0, row_to_slot))
                lengths[rows].copy_(grouped_lengths.index_select(0, row_to_slot))
                del logits, grouped_q, grouped_w, grouped_slots, grouped_lengths
                continue
            else:
                logits = deep_gemm.fp8_paged_mqa_logits(
                    query[rows].unsqueeze(1),
                    cache,
                    weights[rows],
                    meta.context_lengths[rows],
                    pages,
                    meta.schedulers[chunk_idx],
                    capacity,
                    False,
                )[:, :capacity]
            if build:
                select_indexer_candidates(logits, valid, infer_state.candidate_block_indices[rows])
            if self.index_topk != 512 and candidates is None:
                row_pages = pages if page_rows is None else pages[page_rows.long()]
                select_indexer_topk_slots(logits, valid, row_pages, slots[rows], lengths[rows], 64, None, None)
            elif deterministic_topk:
                select_paged_topk(
                    logits, valid, pages, slots[rows], lengths[rows], page_rows=page_rows, deterministic=True
                )
            else:
                select_paged_topk(logits, valid, pages, slots[rows], lengths[rows], candidates, page_rows=page_rows)
            del logits
        if align_active:
            torch.index_select(slots, 0, restore, out=original_slots)
            torch.index_select(lengths, 0, restore, out=original_lengths)
            slots, lengths = original_slots, original_lengths
            if build:
                infer_state.candidate_block_indices = infer_state.candidate_block_indices.index_select(0, restore)
        return slots.unsqueeze(1), lengths
