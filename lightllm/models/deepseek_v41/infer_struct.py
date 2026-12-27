from copy import copy

import torch

from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo

from .triton_kernel.attention import bound_swa_replay, build_decoder_lengths, build_decoder_tail_rows


class DeepseekV41InferStateInfo(DeepseekV4InferStateInfo):
    prefill_tail_token_num: int | None = None

    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        self.global_kv_write_slots = self.mem_index
        if self.is_prefill and self.b_prefill_commit_start is not None:
            self.global_kv_write_slots = torch.empty_like(self.mem_index)
            bound_swa_replay(self, write_slots=self.global_kv_write_slots)
        self.v41_sparse_selection = None
        self.candidate_block_indices = None
        self.v41_verify_workspace = None
        self.v41_topk_raw_buf = None
        self.v41_prefill_cand_keys = None
        self.dsv41_has_mtp = bool(
            not getattr(model, "is_mtp_draft_model", False) and getattr(getattr(model, "args", None), "mtp_step", 0) > 0
        )
        self.engram_hashes = model.engram_hasher(self) if self.is_prefill and model.engram_hasher is not None else None
        self.engram_stream = model.engram_stream
        self.engram_prefetch = None
        self.decoder_state = None
        self.decoder_token_indices = None

    def prefetch_engram(self, layer_weight, index):
        """Keep one local gather alive until its Engram layer consumes it."""
        stream = self.engram_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            embedded = layer_weight.engram_embed_.gather_local(self.engram_hashes[:, index])
            ready = torch.cuda.Event()
            ready.record(stream)
        self.engram_prefetch = embedded, ready

    def prefetch_engram_prefill(self, layer_weight, index):
        """Cross-layer prefill prefetch for up to 2x2048 rows (48 MiB bounded)."""
        from .engram import (
            ENGRAM_PREFILL_CHUNK_ROWS,
            ENGRAM_PREFILL_PREFETCH_MAX_CHUNKS,
            get_engram_gather_persistent_ctas,
        )

        hashes = self.engram_hashes[:, index]
        rows = hashes.shape[0]
        if rows <= ENGRAM_PREFILL_CHUNK_ROWS:
            self.prefetch_engram(layer_weight, index)
            return
        stream = self.engram_stream
        stream.wait_stream(torch.cuda.current_stream())
        chunk_rows = ENGRAM_PREFILL_CHUNK_ROWS
        n_chunks = min(ENGRAM_PREFILL_PREFETCH_MAX_CHUNKS, (rows + chunk_rows - 1) // chunk_rows)
        ctas = get_engram_gather_persistent_ctas()
        prefetched = []
        with torch.cuda.stream(stream):
            for c in range(n_chunks):
                s = c * chunk_rows
                e = min(s + chunk_rows, rows)
                buf = torch.empty(
                    (e - s, hashes.shape[1], layer_weight.engram_embed_.dim),
                    dtype=torch.bfloat16,
                    device=hashes.device,
                )
                layer_weight.engram_embed_.gather_local(hashes[s:e], out=buf, persistent_ctas=ctas)
                ev = torch.cuda.Event()
                ev.record(stream)
                prefetched.append((buf, ev))
        self.engram_prefetch = ("prefill_chunks", index, rows, prefetched)

    def init_decoder_state(self):
        """Keep the prompt's last window after writing decoder global KV.

        The original state still owns request advancement and prefix checkpoints.
        Decoder SWA reads only replayed rows, including after a prefix-cache hit.
        """
        window = self.req_manager.cache_config.sliding_window
        state = copy(self)
        if self.max_q_seq_len <= window:
            rows = slice(None)
        else:
            state.b_q_seq_len, state.b_ready_cache_len, state.b1_cu_q_seq_len = build_decoder_lengths(
                self.b_q_seq_len, self.b_seq_len, window
            )
            state.b_q_start_loc = state.b1_cu_q_seq_len[:-1]
            if self.b_seq_len.numel() == 1:
                rows = slice(-window, None)
            elif self.prefill_tail_token_num is not None:
                rows = build_decoder_tail_rows(
                    self.b1_cu_q_seq_len, state.b1_cu_q_seq_len, self.prefill_tail_token_num, window
                )
            else:
                batch = self._dsv4_token_to_batch_idx.long()
                rows = (self.position_ids >= state.b_ready_cache_len[batch]).nonzero(as_tuple=True)[0]
        # CED changes query rows while retaining this forward's SWA workspace.
        # FlashMLA schedulers cache the query row count and must be rebuilt.
        state.prefill_att_state = copy(self.prefill_att_state)
        state.prefill_att_state.init_state()
        state.indexer_metadata = None
        state.v41_verify_workspace = None
        state.v41_topk_raw_buf = None
        state.v41_prefill_cand_keys = None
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
            "dsv4_swa_runtime_write_slots",
            "_dsv4_token_to_batch_idx",
        ):
            setattr(state, name, getattr(self, name)[rows])
        state.max_q_seq_len = min(self.max_q_seq_len, window)
        for name in ("dsv4_image_left", "dsv4_image_right"):
            value = getattr(self, name)
            if value is not None:
                setattr(state, name, value[rows])
        # Read encoder SWA slots directly when bounding the decoder rows.
        bound_swa_replay(state, rows=rows)
        state.v41_sparse_selection = {name: value[rows] for name, value in self.v41_sparse_selection.items()}
        # The first decoder indexer produces the candidates after this trim.
        if self.candidate_block_indices is not None:
            state.candidate_block_indices = self.candidate_block_indices[rows]
        if self.v41_prefill_cand_keys is not None:
            k_fp8, k_sc, k_starts = self.v41_prefill_cand_keys
            state.v41_prefill_cand_keys = (k_fp8, k_sc, k_starts[rows])
        if self.engram_hashes is not None:
            state.engram_hashes = self.engram_hashes[rows]
        self.decoder_state = state
        self.decoder_token_indices = rows
        return rows
