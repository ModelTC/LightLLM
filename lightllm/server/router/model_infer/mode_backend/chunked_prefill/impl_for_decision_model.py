"""Prefill-only DecisionModelBackend for SenseNova-Decision-4B.

Runs single-pass stateless prefill (``disable_chunked_prefill=True``, zero decode loop,
zero KV persistence) with:
  1. Soft per-batch prefill token cap (default ``8192``, configurable via
     ``LIGHTLLM_DECISION_SOFT_BATCH_TOKENS``) so short requests pack to saturate GPU TPM
     while long requests (>= 8K) run solo (``B=1``) without head-of-line latency inflation.
  2. Dual-thread CPU/GPU async overlap via LightLLM's native ``OverlapEventPack``:
     GPU ViT + LLM run serially on ``overlap_stream`` while the sibling CPU thread prepares
     the next batch's token buffers, task routing metadata, and pinned SHM image patch reads,
     and performs the previous batch's SHM result writeback — completely folding CPU overhead
     behind GPU compute.
"""

from __future__ import annotations

import ctypes
import os
import time
from typing import List, Optional

import numpy as np
import torch

from lightllm.models.sensenova_decision.layer_infer.post_layer_infer import (
    DECISION_OUTPUT_WIDTH,
    DEFAULT_BBOX_MARKER_IDS,
    build_decision_cpu_meta,
)
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventPack
from lightllm.server.router.model_infer.mode_backend.pre import prepare_prefill_inputs
from lightllm.utils.dist_utils import get_current_device_id
from .impl import ChunkedPrefillBackend

DEFAULT_DECISION_SOFT_BATCH_TOKENS = 8192


class DecisionModelBackend(ChunkedPrefillBackend):
    """Prefill-only backend for SenseNova-Decision models with dual-thread CPU/GPU overlap."""

    def __init__(self) -> None:
        super().__init__()
        self.prefill = self.decision_prefill
        self.classed_req_no_decode = True
        self.support_overlap = os.getenv("LIGHTLLM_DECISION_DISABLE_OVERLAP", "0") != "1"
        self.soft_prefill_batch_tokens = int(
            os.getenv("LIGHTLLM_DECISION_SOFT_BATCH_TOKENS", str(DEFAULT_DECISION_SOFT_BATCH_TOKENS))
        )
        # Double-buffered pinned host staging for async D2H logits copy (zero cudaHostAlloc churn).
        self._scores_pinned: List[Optional[torch.Tensor]] = [None, None]
        self._scores_slot: int = 0
        return

    def _get_pinned_scores_buffer(self, batch_size: int, width: int) -> torch.Tensor:
        slot = self._scores_slot
        self._scores_slot = slot ^ 1
        buf = self._scores_pinned[slot]
        if buf is None or buf.shape[0] < batch_size or buf.shape[1] < width:
            cap_b = max(batch_size, 32)
            buf = torch.empty((cap_b, width), dtype=torch.float32, pin_memory=True)
            self._scores_pinned[slot] = buf
        return buf[:batch_size, :width]

    @torch.inference_mode(mode=True)
    def infer_loop(self):
        """Low-latency prefill-only overlap loop (zero decode path)."""
        torch.cuda.set_device(get_current_device_id())
        try:
            while True:
                event_pack = self.overlap_event_manager.get_overlap_event_pack()
                if not self.support_overlap:
                    event_pack._close_overlap()
                event_pack.wait_to_forward()

                self._try_read_new_reqs()
                prefill_reqs, _, prefill_tokens = self._get_classed_reqs(
                    no_decode=True,
                    strict_prefill=True,
                    recover_paused=True,
                )

                if prefill_reqs:
                    # Ensure any CUDA work from _try_read_new_reqs completes before overlap_stream reads it.
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    self.processed_prefill_tokens += prefill_tokens
                    self.decision_prefill(event_pack=event_pack, prefill_reqs=prefill_reqs)
                else:
                    event_pack.notify_post_handle_and_wait_pre_post_handle()
                    event_pack.notify_forward_and_wait_post_handle()
                    event_pack.notify_pre_post_handle()
                    # Short idle sleep when completely empty; ultra-short yield while in-flight
                    # overlap requests finish Stage 3 and await filter_mark cleanup.
                    sleep_s = 0.0005 if len(g_infer_context.infer_req_ids) == 0 else 0.0001
                    time.sleep(sleep_s)
        except BaseException as e:
            self.logger.exception(str(e))
            raise e

    def decision_prefill(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq]):
        assert self.disable_chunked_prefill is True, "DecisionModelBackend requires --disable_chunked_prefill"

        # Stage 1: CPU batch prep + SHM image patch prefetch + async GPU enqueue on overlap_stream.
        # Under dual-thread overlap, all of Stage 1 for Batch N+1 executes concurrently while GPU
        # runs Batch N's ViT + 32-layer LLM kernels.
        model_input, run_reqs = prepare_prefill_inputs(prefill_reqs, is_chuncked_mode=False)

        seq_lens_cpu = (model_input.b_seq_len - model_input.b_ready_cache_len).tolist()
        start_locs_cpu = model_input.b_prefill_start_loc.tolist()
        post_infer = getattr(self.model, "post_infer", None)
        pre_post_weight = getattr(self.model, "pre_post_weight", None)
        bbox_enabled = bool(getattr(pre_post_weight, "bbox_enabled_", False))
        bbox_marker_ids = getattr(post_infer, "bbox_marker_ids_", DEFAULT_BBOX_MARKER_IDS)
        model_input.decision_cpu_meta = build_decision_cpu_meta(
            input_ids_cpu=model_input.input_ids,
            seq_lens=seq_lens_cpu,
            start_locs=start_locs_cpu,
            bbox_enabled=bbox_enabled,
            bbox_marker_ids=bbox_marker_ids,
        )

        vision_encoder = getattr(self.model, "inprocess_vision_encoder", None)
        if vision_encoder is not None:
            vision_encoder.prefetch_batch_images(model_input.multimodal_params)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output = self.model.forward(model_input)
            logits_gpu = model_output.logits.detach()
            width = min(int(logits_gpu.shape[1]), DECISION_OUTPUT_WIDTH)
            scores_cpu = self._get_pinned_scores_buffer(len(run_reqs), width)
            scores_cpu.copy_(logits_gpu[:, :width].float(), non_blocking=True)
            sync_event = torch.cuda.Event()
            sync_event.record()

        # Stage 2: Wake previous batch's Stage 3 and mark current batch's cur_kv_len as in-flight
        # BEFORE waking the sibling thread so _get_classed_reqs skips these requests.
        event_pack.notify_post_handle_and_wait_pre_post_handle()
        for req_obj in run_reqs:
            req_obj.cur_kv_len = req_obj.get_cur_total_len()

        # Stage 3: Immediately wake the sibling thread to fold Batch N+1 CPU prep + GPU enqueue
        # behind Batch N GPU execution, then wait for Batch N's D2H copy and publish SHM results.
        event_pack.notify_forward_and_wait_post_handle()
        sync_event.synchronize()

        scores_np: np.ndarray = scores_cpu.numpy()
        nbytes = width * 4
        next_token_id = 1
        next_token_logprob = 0.0

        for req_obj, score_row in zip(run_reqs, scores_np):
            req_obj.cur_output_len += 1
            req_obj.set_next_gen_token_id(next_token_id, next_token_logprob, output_len=req_obj.cur_output_len)
            req_obj.update_finish_status(self.eos_id, output_len=req_obj.cur_output_len)

            if self.is_master_in_dp:
                ctypes.memmove(req_obj.shm_req.decision_scores, score_row.ctypes.data, nbytes)

                # Maintain exact SHM publication ordering expected by Router and Detokenizer.
                req_obj.shm_req.shm_cur_kv_len = req_obj.cur_kv_len
                req_obj.shm_req.shm_cur_output_len = req_obj.cur_output_len

                if req_obj.finish_status.is_finished():
                    req_obj.shm_req.finish_token_index = req_obj.get_cur_total_len() - 1
                    req_obj.shm_req.finish_status = req_obj.finish_status

                req_obj.shm_req.candetoken_out_len = req_obj.cur_output_len

        # Stage 4: Notify next batch that Stage 3 post-handle has finished.
        event_pack.notify_pre_post_handle()
        return
