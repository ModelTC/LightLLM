from __future__ import annotations

import copy
from contextlib import nullcontext

import torch

from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.triton_kernel.mtp_utils import build_dspark_draft_rows
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.server.router.model_infer.mtp_speculative.proposers.base import BaseSpecProposer
from lightllm.server.router.model_infer.mtp_speculative.proposers.proposal_type import (
    DSparkSpecProposal,
)


class DSparkProposer(BaseSpecProposer):
    """DSpark semi-autoregressive parallel-block proposer.

    A parallel DFlash-style backbone generates the block features in one pass;
    a lightweight sequential Markov head adds intra-block token dependency.
    The confidence head supplies per-position scheduling scores.
    """

    def fill_draft_model_kv_state(
        self,
        target_model_input: ModelInput,
        target_model_output: ModelOutput,
        target_next_token_ids: torch.Tensor,
    ) -> None:
        assert target_model_input.is_prefill
        assert target_model_input.b_position_delta is None
        assert target_next_token_ids.shape == target_model_input.b_req_idx.shape
        assert len(self.backend.draft_models) == 1

        collector = target_model_output.mtp_collector
        target_hidden = collector.spec_hidden
        assert target_hidden is not None
        if target_hidden.numel() == 0:
            return

        # DSpark prefill 直接使用 target prompt 的 token 布局和 hidden，将 prompt
        # KV 写入唯一的 parallel-block draft model。使用浅副本，避免把 draft
        # 专用 hidden 挂到后续流程仍可能读取的 target ModelInput 上。
        draft_model = self.backend.draft_models[0]
        draft_input = copy.copy(target_model_input)
        draft_input.mtp_draft_input_hiddens = target_hidden
        ready = getattr(collector, "spec_hidden_prefill_ready_cache_len", None)
        if ready is not None:
            draft_input.input_ids = collector.spec_hidden_prefill_input_ids
            draft_input.b_ready_cache_len = ready
            draft_input.b_prefill_start_loc = collector.spec_hidden_prefill_start_loc
            tail_max_q = getattr(collector, "spec_hidden_prefill_max_q_seq_len", None)
            window = int(tail_max_q) if tail_max_q is not None else draft_model.config["sliding_window"]
            draft_input.max_q_seq_len = min(draft_input.max_q_seq_len, window)
            has_output = getattr(target_model_input, "b_prefill_has_output_cpu", None)
            if has_output is not None and not all(has_output):
                draft_input.max_cache_len = max(draft_input.max_cache_len, draft_input.max_kv_seq_len)
            else:
                draft_input.max_cache_len = max(draft_input.max_cache_len, max(0, draft_input.max_kv_seq_len - window))
        assert target_hidden.shape[0] == draft_input.input_ids.shape[0]
        draft_model.forward(draft_input)

    @torch.no_grad()
    def propose_next(
        self,
        target_model_input: ModelInput,
        target_model_output: ModelOutput,
        target_next_token_ids: torch.Tensor,
        b_req_mtp_start_loc: torch.Tensor,
        draft_step: int,
        accept_len: torch.Tensor | None = None,
    ) -> DSparkSpecProposal:
        """提交 target verify KV，并生成下一轮 DSpark block proposal。

        首次 draft forward 复用完整 target verify 布局，把本轮所有验证行的
        target hidden 写入 draft KV。随后每个请求取最后接受的 token 作为
        block anchor，并在其后填充 mask token；第二次 forward 一次生成完整
        block。Markov head 可以直接返回具有块内依赖的 token，confidence head
        则为动态 verify 提供每个 draft 位置的条件置信度。
        """

        req_num = int(b_req_mtp_start_loc.shape[0])
        draft_model = self.backend.draft_models[0]
        block_size = int(draft_model.block_size)
        schedule_scores = None

        assert draft_step > 0, "DSpark requires draft_step to be greater than 0 to maintain draft KV state"
        assert draft_step <= block_size
        assert not target_model_input.is_prefill
        assert accept_len is not None
        assert accept_len.shape == (req_num,)
        assert target_next_token_ids.shape[0] == target_model_input.batch_size
        assert target_model_output.mtp_collector.spec_hidden is not None
        assert target_model_output.mtp_collector.spec_hidden.shape[0] == target_model_input.batch_size
        assert target_model_input.b_position_delta is not None
        assert len(self.backend.draft_models) == 1

        # target verify 的行布局和 mem_indexes 已经对应本轮所有被验证 token。
        # 仅附加 target hidden 后执行一次 draft forward，即可把这些行提交到
        # DSpark KV cache；浅副本保证 target_model_input 本身不被修改。
        verify_draft_input = copy.copy(target_model_input)
        verify_draft_input.mtp_draft_input_hiddens = target_model_output.mtp_collector.spec_hidden
        timelog = getattr(self.backend, "decode_timelog", None)
        if timelog is not None:
            timelog.mark("kv_commit_start")
        profiler = getattr(self.backend, "profiler", None)
        with profiler.phase("dspark.kv_commit") if profiler is not None else nullcontext():
            draft_model.forward(verify_draft_input)
        if timelog is not None:
            timelog.mark("kv_commit_end")

        # DSpark 每个请求固定展开一个完整 block。block 第一行是
        # accepted-tail anchor，其余行使用 mask token，由 parallel backbone
        # 一次并行计算；KV 位置由请求页表和序列位置确定。
        draft_input = copy.copy(target_model_input)
        (
            draft_input.input_ids,
            draft_input.b_req_idx,
            draft_input.b_seq_len,
            draft_input.b_position_delta,
            draft_input.b_shared_seq_len,
            draft_input.b_shared_radix_node_id,
        ) = build_dspark_draft_rows(
            b_req_mtp_start_loc,
            accept_len,
            target_next_token_ids,
            target_model_input.b_req_idx,
            target_model_input.b_seq_len,
            target_model_input.b_position_delta,
            target_model_input.b_shared_seq_len,
            target_model_input.b_shared_radix_node_id,
            block_size,
            draft_model.mask_token_id,
        )
        draft_input.mtp_draft_input_hiddens = None
        draft_input.total_token_num = req_num * block_size
        draft_input.batch_size = draft_input.total_token_num
        draft_input.max_q_seq_len = 1
        draft_input.max_kv_seq_len = target_model_input.max_kv_seq_len + block_size
        draft_input.b_mtp_index = g_pin_mem_manager.get_const_gpu_tensor(
            key="dspark_decode_b_mtp_index",
            shape=draft_input.b_req_idx.shape,
            fill_value=0,
            dtype=target_model_input.b_mtp_index.dtype,
        )
        draft_input.multimodal_params = [{"images": [], "audios": []}] * draft_input.batch_size
        if timelog is not None:
            timelog.mark("draft_start")
        with profiler.phase("dspark.draft_proposal") if profiler is not None else nullcontext():
            draft_output = draft_model.forward(draft_input)
        if timelog is not None:
            timelog.mark("draft_end")

        if draft_output.mtp_collector.draft_token_ids is None:
            flat_draft_token_ids = self.backend._gen_argmax_token_ids(draft_output)
        else:
            flat_draft_token_ids = draft_output.mtp_collector.draft_token_ids
        assert flat_draft_token_ids.numel() == req_num * block_size
        block_draft_token_ids = flat_draft_token_ids.reshape(req_num, block_size)
        proposal_token_ids = block_draft_token_ids[:, :draft_step].contiguous()

        if self.enable_dynmaic_mtp:
            confidence_logits = draft_output.mtp_collector.confidence_logits
            if confidence_logits is None:
                raise RuntimeError("DSpark dynamic verify requires confidence head logits")
            assert confidence_logits.ndim == 2
            assert confidence_logits.shape[0] == req_num
            assert confidence_logits.shape[1] >= draft_step
            # Match the clamp used by the GPU dynamic row selector before it
            # converts conditional confidence to prefix survival probability.
            schedule_scores = (
                confidence_logits[:, :draft_step]
                .sigmoid()
                .clamp(
                    min=0.01,
                    max=0.99,
                )
                .contiguous()
            )

        schedule_scores_cpu = None
        if schedule_scores is not None:
            schedule_scores_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                key="dspark_confidence_probs",
                gpu_tensor=schedule_scores,
            )

        return DSparkSpecProposal(
            token_ids=proposal_token_ids,
            schedule_scores=schedule_scores,
            schedule_scores_cpu=schedule_scores_cpu,
        )
