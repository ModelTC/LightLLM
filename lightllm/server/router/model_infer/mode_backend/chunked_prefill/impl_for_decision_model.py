"""Prefill-only DecisionModelBackend for SenseNova-Decision-4B.

Runs single-pass stateless prefill (``disable_chunked_prefill=True``, zero decode loop,
zero KV persistence) and copies the compact ``[batch, 256]`` float32 readout vector
directly into ``req.shm_req.decision_scores`` via ``ctypes.memmove``.
"""

from __future__ import annotations

import ctypes
import time
from typing import List

import numpy as np
import torch

from lightllm.server.router.model_infer.infer_batch import InferReq
from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventPack
from lightllm.server.router.model_infer.mode_backend.pre import prepare_prefill_inputs
from lightllm.utils.dist_utils import get_current_device_id
from .impl import ChunkedPrefillBackend


class DecisionModelBackend(ChunkedPrefillBackend):
    """Prefill-only backend for SenseNova-Decision models."""

    def __init__(self) -> None:
        super().__init__()
        self.prefill = self.decision_prefill
        self.classed_req_no_decode = True
        self.support_overlap = False
        return

    @torch.inference_mode(mode=True)
    def infer_loop(self):
        """Low-latency prefill-only loop (0.5ms idle poll instead of 20ms, zero decode path)."""
        torch.cuda.set_device(get_current_device_id())
        try:
            while True:
                event_pack = self.overlap_event_manager.get_overlap_event_pack()
                event_pack._close_overlap()
                event_pack.wait_to_forward()

                self._try_read_new_reqs()
                prefill_reqs, _, prefill_tokens = self._get_classed_reqs(
                    no_decode=True,
                    strict_prefill=True,
                    recover_paused=True,
                )

                if prefill_reqs:
                    self.processed_prefill_tokens += prefill_tokens
                    self.decision_prefill(event_pack=event_pack, prefill_reqs=prefill_reqs)
                else:
                    event_pack.notify_post_handle_and_wait_pre_post_handle()
                    event_pack.notify_forward_and_wait_post_handle()
                    event_pack.notify_pre_post_handle()
                    time.sleep(0.0005)
        except BaseException as e:
            self.logger.exception(str(e))
            raise e

    def decision_prefill(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq]):
        assert self.disable_chunked_prefill is True, "DecisionModelBackend requires --disable_chunked_prefill"
        model_input, run_reqs = prepare_prefill_inputs(prefill_reqs, is_chuncked_mode=False)

        model_output = self.model.forward(model_input)
        scores_np: np.ndarray = np.ascontiguousarray(
            model_output.logits.detach().cpu().float().numpy(),
            dtype=np.float32,
        )
        width = min(scores_np.shape[1], 256)
        nbytes = width * 4

        next_token_id = 1
        next_token_logprob = 0.0

        for req_obj, score_row in zip(run_reqs, scores_np):
            req_obj.cur_kv_len = req_obj.get_cur_total_len()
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

        event_pack.notify_post_handle_and_wait_pre_post_handle()
        event_pack.notify_forward_and_wait_post_handle()
        event_pack.notify_pre_post_handle()
        return
