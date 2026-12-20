from lightllm.server import ttft_probe as probe
import copy
import os
import torch
from contextlib import nullcontext
from dataclasses import dataclass, replace
import time
from typing import List, Optional, Tuple
from lightllm.common.basemodel.triton_kernel.mtp_utils import gen_b_req_mtp_start_loc, stage_next_dspark_target_rows
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.common.basemodel.batch_objs import ModelOutput, ModelInput
from lightllm.server.router.model_infer.infer_batch import g_infer_context, InferReq
from lightllm.server.router.model_infer.mode_backend.generic_post_process import sample
from lightllm.server.router.model_infer.mode_backend.pre import (
    prepare_prefill_inputs,
    prepare_decode_inputs,
    overlap_prepare_prefill_inputs,
    overlap_prepare_decode_inputs,
)
from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventPack
from lightllm.utils.dist_utils import get_current_device_id
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.server.router.model_infer.pin_mem_manager import AsyncPinnedCpuTensor, g_pin_mem_manager
from lightllm.server.router.model_infer.mtp_speculative.engine import SpecEngine
from lightllm.server.router.model_infer.mtp_speculative.planner.base import SpecDecodePlan
from lightllm.server.router.model_infer.mtp_speculative.dp_overlap_engine import DPOverlapSpecEngine
from lightllm.server.router.model_infer.mtp_speculative import utils as mtp_utils
from .control_state import DPControlState


@dataclass
class QueuedDSparkTarget:
    requests: List[InferReq]
    model_input: ModelInput
    model_output: ModelOutput
    timing_events: Optional[dict[str, torch.cuda.Event]]
    timing_start: Optional[float]
    spec_plan: Optional[SpecDecodePlan] = None
    selected_row_mask_cpu: Optional[AsyncPinnedCpuTensor] = None
    run_reqs: Optional[List[InferReq]] = None

    def is_live(self, req: InferReq) -> bool:
        return not (
            req.infer_aborted or req.finish_status.is_finished() or (self.spec_plan is not None and req.filter_mark)
        )


class DPChunkedPrefillBackend(ModeBackend):
    def __init__(self) -> None:
        super().__init__()

        # 用于控制每一步是执行prefill 和 decode 还是跳过
        self.control_state_machine = DPControlState(backend=self)

        # 在 mtp 模式下切换绑定的prefill 和 decode 函数
        spec_mode = get_env_start_args().mtp_mode
        if spec_mode is not None:
            if spec_mode in ("dflash", "dflash2"):
                raise NotImplementedError("DP backend does not support DFlash/DFlash2 parallel block drafting yet.")
            if spec_mode == "dspark" and (
                self.enable_prefill_microbatch_overlap or self.enable_decode_microbatch_overlap
            ):
                raise NotImplementedError("DP DSpark does not support prefill/decode microbatch overlap yet.")
            if self.enable_prefill_microbatch_overlap:
                self.prefill = self.prefill_overlap_mtp
            else:
                self.prefill = self.prefill_mtp
            if self.enable_decode_microbatch_overlap:
                self.decode = self.decode_overlap_mtp
            else:
                self.decode = self.decode_mtp
        else:
            if self.enable_prefill_microbatch_overlap:
                self.prefill = self.prefill_overlap
            else:
                self.prefill = self.prefill_normal

            if self.enable_decode_microbatch_overlap:
                self.decode = self.decode_overlap
            else:
                self.decode = self.decode_normal

        self.classed_req_strict_prefill = False
        self.queue_dspark_target = False
        self.dspark_output_stream = None
        self.queue_dynamic_dspark_target = False
        self.dspark_peer_extra_rows = 0
        self.queued_dspark_target: Optional[QueuedDSparkTarget] = None
        return

    def init_spec_engine(self):
        engine_kwargs = dict(
            backend=self,
            spec_mode=self.args.mtp_mode,
            enable_dynmaic_mtp=self.args.mtp_dynamic_verify,
        )
        # 非 overlap DP 与普通后端复用同一个 SpecEngine。
        self.spec_engine = SpecEngine(
            backend=self,
            spec_mode=self.args.mtp_mode,
            enable_dynmaic_mtp=self.args.mtp_dynamic_verify,
        )

        self.dp_overlap_spec_engine = None
        if self.enable_prefill_microbatch_overlap or self.enable_decode_microbatch_overlap:
            self.dp_overlap_spec_engine = DPOverlapSpecEngine(
                **engine_kwargs,
                common_engine=self.spec_engine,
            )
        self.prefill_draft_engine = (
            self.dp_overlap_spec_engine if self.enable_prefill_microbatch_overlap else self.spec_engine
        )
        self.decode_draft_engine = (
            self.dp_overlap_spec_engine if self.enable_decode_microbatch_overlap else self.spec_engine
        )
        if self.run_mode == "decode" and self.args.mtp_mode == "dspark" and not self.enable_decode_microbatch_overlap:
            queue_flag = (
                "LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET"
                if self.args.mtp_dynamic_verify
                else "LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET"
            )
            if os.getenv(queue_flag) == "1":
                self._enable_dspark_target_queue(dynamic=self.args.mtp_dynamic_verify)
        return

    def _enable_dspark_target_queue(self, *, dynamic: bool = False):
        from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel

        if self.args.mtp_mode != "dspark" or bool(self.args.mtp_dynamic_verify) != dynamic:
            raise ValueError("Early target submission requires the matching DSpark verify mode")
        if not isinstance(self.model, DeepseekV41TpPartModel) or self.model.graph is None:
            raise ValueError("Early target submission requires DeepSeek-V4.1 CUDA graphs")
        if self.args.enable_prefill_eplb or self.args.enable_prefill_decode_mixed:
            raise ValueError("Early target submission requires separate prefill and fixed expert placement")
        self.queue_dspark_target = True
        self.queue_dynamic_dspark_target = dynamic
        if dynamic:
            self.dspark_peer_extra_rows = int(os.getenv("LIGHTLLM_DSPARK_PEER_EXTRA_ROWS", "0"))
            if os.getenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL") == "1":
                # The upstream planner already synchronized its final graph size.
                self.dspark_peer_extra_rows = 0
            if self.dspark_peer_extra_rows < 0:
                raise ValueError("LIGHTLLM_DSPARK_PEER_EXTRA_ROWS must be nonnegative")
        if dynamic and os.getenv("LIGHTLLM_DSPARK_ASYNC_OUTPUT") == "1":
            self.dspark_output_stream = torch.cuda.Stream()
        self.dspark_eos_ids = torch.tensor(self.eos_id, dtype=torch.int64, device="cuda")

    def _init_reqs(self, reqs: List[Tuple]):
        if not self.args.enable_dp_prompt_cache_fetch:
            return super()._init_reqs(reqs)

        dp_rank_in_node = self.dp_rank_in_node
        current_dp_reqs = [req for req in reqs if req[3] == dp_rank_in_node]

        if self.is_deepseek_v4:
            matches = self.dp_kv_shared_module.probe_dsv4_matches(reqs)
            trans_tasks = []
            try:
                infer_reqs = g_infer_context.add_reqs(current_dp_reqs, init_prefix_cache=True)
                match_lens = self.dp_kv_shared_module.gather_dsv4_match_lens(reqs, matches)
                trans_tasks, transfer_plan = self.dp_kv_shared_module.build_dsv4_trans_tasks(
                    reqs, infer_reqs, match_lens
                )
                # All ranks see the same plan. An empty plan has no remote readers to fence.
                if any(transfer_plan):
                    self.dp_kv_shared_module.kv_trans_dsv4(trans_tasks, matches, transfer_plan)
            finally:
                # P2P kernels and checkpoint restores must finish before any source pin is dropped.
                torch.cuda.current_stream().synchronize()
                for task in trans_tasks:
                    small_id = task.terminal_small_page_buffer_id
                    if small_id is not None and small_id != task.req.tail_small_page_buffer_id:
                        self.small_page_buffers.free_state_cache([small_id])
                for match in matches.values():
                    match.release()

            req_ids = [req[0] for req in current_dp_reqs]
            if self.args.enable_cpu_cache:
                self._load_cpu_cache_to_reqs(req_ids=req_ids)
            return req_ids

        other_dp_reqs = [req for req in reqs if req[3] != dp_rank_in_node]

        infer_reqs = g_infer_context.add_reqs(reqs, init_prefix_cache=True)
        req_dp_ranks = [req[3] for req in reqs]
        self.dp_kv_shared_module.fill_reqs_info(reqs=infer_reqs)
        trans_taskes = self.dp_kv_shared_module.build_shared_kv_trans_tasks(reqs=infer_reqs, req_dp_ranks=req_dp_ranks)
        self.dp_kv_shared_module.kv_trans(trans_tasks=trans_taskes)

        # other_dp_reqs 只是为本 DP 做完 prefix cache / KV 拉取后的临时本地对象，
        # 真正推理仍在其归属 DP 上进行。这里仅清理本 DP 的 InferReq 与 KV 引用，
        # 不能写 shm_infer_released / final token metadata，否则会误把归属 DP
        # 上尚未结束的请求标记为已完成。所以设置 modify_shm_finish_state 为 False。
        g_infer_context._filter(
            finished_request_ids=[req[0] for req in other_dp_reqs],
            modify_shm_finish_state=False,
        )

        req_ids = [e[0] for e in current_dp_reqs]

        if self.args.enable_cpu_cache:
            self._load_cpu_cache_to_reqs(req_ids=req_ids)

        return req_ids

    def infer_loop(self):
        torch.cuda.set_device(get_current_device_id())
        timelog = self.decode_timelog
        try:
            while True:
                event_pack = self.overlap_event_manager.get_overlap_event_pack()
                if not self.support_overlap:
                    event_pack._close_overlap()

                event_pack.wait_to_forward()

                if self.inference_stopped.is_set():
                    # Release the preceding thread's final handoff without issuing
                    # another collective or submitting more GPU work.
                    event_pack.notify_post_handle_event.set()
                    event_pack.notify_pre_post_handle_event.set()
                    return

                queued_target = self.queued_dspark_target
                self.queued_dspark_target = None
                leased_req_indices = frozenset()
                if self.queue_dspark_target:
                    # A queued forward can run before publication. Compaction and
                    # sampling need the preceding finish and grammar states, and
                    # the CPU copy of its next draft tokens.
                    event_pack.notify_post_handle_and_wait_pre_post_handle()
                if queued_target is not None:
                    leased_req_indices = frozenset(req.req_idx for req in queued_target.requests)

                # EPLB polling performs collectives and may commit weights, so keep all ranks ordered before normal
                # collectives/forward.
                if self.model.eplb_manager is not None:
                    self.model.eplb_manager.poll()

                self._try_read_new_reqs()

                prefill_reqs, decode_reqs, prefill_tokens = self._get_classed_reqs(
                    no_decode=self.classed_req_no_decode,
                    strict_prefill=self.classed_req_strict_prefill,
                    recover_paused=self.control_state_machine.try_recover_paused_reqs(),
                    leased_req_indices=leased_req_indices,
                )

                next_spec_plan = None
                if self.queue_dynamic_dspark_target:
                    current_has_proposal = (
                        bool(decode_reqs)
                        if queued_target is None
                        else any(queued_target.is_live(req) for req in queued_target.requests)
                    )
                    next_spec_plan = self.spec_engine.planner.plan_next_queued(
                        len(decode_reqs), current_has_proposal=current_has_proposal
                    )
                    reservations, local_queue_veto = self._plan_next_dspark_kv(decode_reqs, next_spec_plan)
                else:
                    reservations, local_queue_veto = (
                        self._plan_next_dspark_kv(decode_reqs) if self.queue_dspark_target else (None, None)
                    )
                fill_peer = next_spec_plan is not None and getattr(self, "dspark_peer_extra_rows", 0)
                if probe.ROOT and self.classed_req_no_decode:
                    for entry in prefill_reqs:
                        probe.mark(entry.req_id, "dp_start", prefill_tokens)
                has_prefill, has_decode, allow_early_target = self._dp_all_reduce_req_presence(
                    prefill_reqs=prefill_reqs,
                    decode_reqs=decode_reqs,
                    allow_early_target=reservations is not None,
                    verify_rows=next_spec_plan.dynamic_batch_size if fill_peer else 0,
                )

                if probe.ROOT and self.classed_req_no_decode:
                    for entry in prefill_reqs:
                        probe.mark(entry.req_id, "dp_end")
                stop = bool(self.dp_control_tensor[2])
                queue_next = allow_early_target and has_decode and not (stop or has_prefill)
                if self.queue_dspark_target and timelog is not None and has_decode:
                    if queue_next:
                        decision = "queued"
                    elif stop:
                        decision = "shutdown"
                    elif has_prefill:
                        decision = "prefill"
                    else:
                        decision = local_queue_veto or "peer_veto"
                    counts = timelog.dspark_queue_decisions
                    counts[decision] = counts.get(decision, 0) + 1
                if queue_next:
                    if fill_peer:
                        next_spec_plan = self._fill_peer_capacity(next_spec_plan)
                    for req, tokens in zip(decode_reqs, reservations):
                        if tokens:
                            self._alloc_req_kv_mem(req, tokens, no_blcoking_copy=True)
                next_plan_kwargs = {"next_spec_plan": next_spec_plan} if queue_next and next_spec_plan else {}
                if queued_target is not None:
                    # Consume the same pending graph on every rank. A prefill
                    # decision or shutdown prevents issuing its successor.
                    self.control_state_machine.select_run_way(has_prefill=False, has_decode=True)
                    next_reqs = decode_reqs if queue_next else None
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    pending_reqs = self._compact_queued_dspark_target(queued_target)
                    self.decode_mtp(
                        event_pack, pending_reqs, queued_target=queued_target, next_reqs=next_reqs, **next_plan_kwargs
                    )
                    continue

                if stop:
                    # Carry stop to every rank in the existing control collective.
                    self.inference_stopped.set()
                    event_pack.notify_forward_event.set()
                    event_pack.notify_pre_post_handle()
                    return

                run_way = self.control_state_machine.select_run_way(
                    has_prefill=has_prefill,
                    has_decode=has_decode,
                )

                if run_way.is_prefill():
                    # 进行一次流同步，保证 _try_read_new_reqs 中的一些算子操作，必然已经完成。
                    # 防止后续的推理流程读取到显存中可能存在错误的数据。
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    if self.classed_req_no_decode and self.is_master_in_dp:
                        if probe.ROOT:
                            for entry in prefill_reqs:
                                probe.mark(entry.req_id, "chunk", prefill_tokens)
                        self._before_pd_prefill(prefill_reqs)
                    self.processed_prefill_tokens += prefill_tokens
                    self.prefill(
                        event_pack=event_pack,
                        prefill_reqs=prefill_reqs,
                    )
                    continue
                elif run_way.is_decode():
                    # 进行一次流同步，保证 _try_read_new_reqs 中的一些算子操作，必然已经完成。
                    # 防止后续的推理流程读取到显存中可能存在错误的数据。
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    if queue_next:
                        self.decode_mtp(event_pack, decode_reqs, next_reqs=decode_reqs, **next_plan_kwargs)
                    else:
                        self.decode(event_pack=event_pack, decode_reqs=decode_reqs)
                    continue
                elif run_way.is_pass():
                    event_pack.notify_post_handle_and_wait_pre_post_handle()
                    event_pack.notify_forward_and_wait_post_handle()
                    event_pack.notify_pre_post_handle()
                    time.sleep(0.02)
                    continue

        except BaseException as e:
            self.logger.exception(str(e))
            raise e

    def prefill_normal(
        self,
        event_pack: OverlapEventPack,
        prefill_reqs: List[InferReq],
    ):
        model_input, run_reqs = prepare_prefill_inputs(prefill_reqs, is_chuncked_mode=not self.disable_chunked_prefill)
        run_reqs_num = len(run_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output = self.model.forward(model_input)
            self._capture_prompt_logprobs_if_needed(model_input, run_reqs, model_output.prompt_logics)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if run_reqs_num > 0:
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._sample_and_scatter_token(
                    logits=model_output.logits,
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=True,
                    b_prefill_has_output_cpu=model_input.b_prefill_has_output_cpu,
                )
                g_infer_context.save_hybrid_state_to_cache(
                    b_req_idx=model_input.b_req_idx,
                    reqs=run_reqs,
                )
                sync_event = torch.cuda.Event()
                sync_event.record()

        if run_reqs_num > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def decode_normal(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        model_input, run_reqs = prepare_decode_inputs(req_objs=decode_reqs)
        model_input: ModelInput = model_input
        run_reqs_num = len(run_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output = self.model.forward(model_input)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if run_reqs_num > 0:
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._sample_and_scatter_token(
                    logits=model_output.logits,
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=False,
                )
                sync_event = torch.cuda.Event()
                sync_event.record()

        if run_reqs_num > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=False)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )

            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def prefill_overlap(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq]):
        (
            model_input0,
            run_reqs0,
            model_input1,
            run_reqs1,
        ) = overlap_prepare_prefill_inputs(prefill_reqs)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output0, model_output1 = self.model.microbatch_overlap_prefill(model_input0, model_input1)
            self._capture_prompt_logprobs_if_needed(model_input0, run_reqs0, model_output0.prompt_logics)
            self._capture_prompt_logprobs_if_needed(model_input1, run_reqs1, model_output1.prompt_logics)
            logits0 = model_output0.logits
            logits1 = model_output1.logits

            req_num0, req_num1 = len(run_reqs0), len(run_reqs1)
            logits = torch.empty((req_num0 + req_num1, logits0.shape[1]), dtype=logits0.dtype, device=logits0.device)
            logits[0:req_num0, :].copy_(logits0, non_blocking=True)
            logits[req_num0 : req_num0 + req_num1, :].copy_(logits1, non_blocking=True)

            run_reqs = run_reqs0 + run_reqs1
            b_has_out_cpu = model_input0.b_prefill_has_output_cpu + model_input1.b_prefill_has_output_cpu
            b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
            b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num0 + req_num1 > 0:
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._sample_and_scatter_token(
                    logits=logits,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=True,
                    b_prefill_has_output_cpu=b_has_out_cpu,
                )

                if g_infer_context.is_hybrid_att_model:
                    g_infer_context.save_hybrid_state_to_cache(b_req_idx=b_req_idx, reqs=run_reqs)

                sync_event = torch.cuda.Event()
                sync_event.record()

        if req_num0 + req_num1 > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()

            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def decode_overlap(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        model_input0, run_reqs0, _, model_input1, run_reqs1, _ = overlap_prepare_decode_inputs(req_objs=decode_reqs)
        run_reqs = run_reqs0 + run_reqs1
        req_num0, req_num1 = len(run_reqs0), len(run_reqs1)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output0, model_output1 = self.model.microbatch_overlap_decode(model_input0, model_input1)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num0 + req_num1 > 0:
                logits = torch.cat((model_output0.logits, model_output1.logits), dim=0)
                b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)
                b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._sample_and_scatter_token(
                    logits=logits,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=False,
                )
                sync_event = torch.cuda.Event()
                sync_event.record()

        if req_num0 + req_num1 > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=False)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )

            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def prefill_mtp(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq]):
        # main model prefill
        model_input, run_reqs = prepare_prefill_inputs(
            prefill_reqs,
            is_chuncked_mode=not self.disable_chunked_prefill,
        )
        req_num = len(run_reqs)
        traced = [r for r in run_reqs if probe.sampled(r.req_id)] if probe.ROOT and self.classed_req_no_decode else []
        for r in traced:
            probe.mark(r.req_id, "forward_host", req_num)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if traced:
                stamps = [probe.gpu_stamp()]
            model_output: ModelOutput = self.model.forward(model_input)
            if traced:
                stamps.append(probe.gpu_stamp())
                for r in traced:
                    probe.mark(r.req_id, "forward_sent")
            b_has_out_cpu = model_input.b_prefill_has_output_cpu
            self._capture_prompt_logprobs_if_needed(model_input, run_reqs, model_output.prompt_logics)
            b_req_idx = model_input.b_req_idx
            b_mtp_index = model_input.b_mtp_index

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if traced:
                stamps.append(probe.gpu_stamp())
            if req_num > 0:
                (
                    next_token_ids,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._sample_and_scatter_token(
                    logits=model_output.logits,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=True,
                    b_prefill_has_output_cpu=b_has_out_cpu,
                )
            else:
                next_token_ids = torch.empty((0,), dtype=torch.int64, device=model_input.b_req_idx.device)

            # BaseModel 已负责空 batch 的内部 padding，这里直接把真实 target
            # 输出交给与非 DP 路径相同的 SpecEngine。
            if traced:
                stamps.append(probe.gpu_stamp())
            self.spec_engine.fill_draft_model_kv_state(
                target_model_input=model_input,
                target_model_output=model_output,
                target_next_token_ids=next_token_ids,
            )
            if req_num > 0:
                g_infer_context.save_hybrid_state_to_cache(b_req_idx=b_req_idx, reqs=run_reqs)

            if traced:
                stamps.append(probe.gpu_stamp())
            sync_event = torch.cuda.Event()
            sync_event.record()

        if req_num > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            if traced:
                for r in traced:
                    probe.mark(r.req_id, "sample_ready")
                probe.gpu_intervals(traced, stamps)

            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )

            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def _fill_peer_capacity(self, plan: SpecDecodePlan) -> SpecDecodePlan:
        """Spend limited spare rows on the same proposal, never grow the largest DP plan."""
        local = plan.dynamic_batch_size
        peer = int(self.dp_control_tensor[1])
        rows = min(plan.origin_batch_size, peer, local + self.dspark_peer_extra_rows)
        if rows <= local:
            return plan
        # KV was reserved for the full width before the collective, not for
        # the local top-k. Never introduce a new graph during queued replay.
        graph = self.model.graph
        aligned = self.model._align_decode_batch_size(rows)
        if aligned > graph.max_batch_size or graph.need_capture(aligned):
            return plan
        return replace(plan, dynamic_batch_size=rows)

    def _plan_next_dspark_kv(
        self, decode_reqs: List[InferReq], next_spec_plan: Optional[SpecDecodePlan] = None
    ) -> tuple[Optional[List[int]], Optional[str]]:
        """Return the extra KV reservation for two rounds or the reason this rank vetoed it."""
        width = self.args.mtp_step + 1
        graph = self.model.graph
        target_rows = len(decode_reqs) * width if next_spec_plan is None else next_spec_plan.dynamic_batch_size
        rows = self.model._align_decode_batch_size(max(1, target_rows))
        # Reserve by request, before the GPU has selected rows. The width
        # bound covers the prior accept, next target, and next draft block.
        reserve = 2 * width + self.draft_models[0].block_size
        if next_spec_plan is not None:
            # The next control pass still budgets a full two-width decode
            # window at the advanced KV position while this request is leased.
            reserve = max(reserve, 3 * width)
        max_kv_len = 2
        allocations = []
        if self.extra_post_req_handle_func is not None:
            return None, "post_handle"
        for req in decode_reqs:
            if req.mtp_step + 1 != width:
                return None, "verify_width"
            if req.stop_sequences:
                return None, "stop_sequences"
            # A queued target runs before grammar publication, but sampling
            # waits for the commit and removes finished rows. V4 PD decode
            # publishes at most the separate prompt checkpoint on release.
            if (
                next_spec_plan is not None
                and req.output_constraint is not None
                and not (
                    self.run_mode == "decode"
                    and self.is_deepseek_v4
                    and g_infer_context.is_hybrid_att_model
                    and req.hybrid_cache_len <= req.cur_kv_len
                )
            ):
                return None, "output_constraint"
            # Two accepts, then every row in the second DSpark proposal. The
            # scheduled round already reserved two target widths.
            kv_end = req.cur_kv_len + reserve
            if kv_end > self.model.req_manager.req_to_token_indexs.shape[1]:
                return None, "sequence_capacity"
            max_kv_len = max(max_kv_len, req.cur_kv_len + 2 * width)
            allocations.append(req._kv_cache_alloc_need(kv_end))
        if not graph.can_run(rows, max_kv_len):
            return None, "graph_limits"
        if graph.need_capture(rows):
            return None, "graph_not_captured"
        if sum(allocations) > g_infer_context.get_can_alloc_token_num():
            return None, "kv_capacity"
        return allocations, None

    def _queue_next_dspark_target(
        self,
        next_input: ModelInput,
        next_reqs: List[InferReq],
        source_groups: List[int],
        accept_len: torch.Tensor,
        sampled: torch.Tensor,
        source_start_loc: Optional[torch.Tensor] = None,
        next_spec_plan: Optional[SpecDecodePlan] = None,
    ) -> QueuedDSparkTarget:
        width = self.args.mtp_step + 1
        # Transfer all per-request staging metadata with one asynchronous copy.
        metadata_cpu = g_pin_mem_manager.alloc_pin_tensor(
            key="dspark_next_target_metadata", size=3 * len(next_reqs), dtype=torch.int32
        ).view(3, len(next_reqs))
        metadata = metadata_cpu.numpy()
        metadata[0] = [req.sampling_param.shm_param.max_new_tokens - req.cur_output_len for req in next_reqs]
        metadata[1] = [not req.sampling_param.shm_param.ignore_eos for req in next_reqs]
        metadata[2] = source_groups
        remaining, eos_enabled, sources = metadata_cpu.cuda(non_blocking=True).unbind(0)
        next_input.to_cuda()
        (
            next_input.b_req_idx,
            next_input.b_seq_len,
            next_input.b_mtp_index,
            next_input.b_position_delta,
            next_input.b_shared_seq_len,
            next_input.b_shared_radix_node_id,
            next_input.input_ids,
        ) = stage_next_dspark_target_rows(
            (
                next_input.b_req_idx,
                next_input.b_seq_len,
                next_input.b_mtp_index,
                next_input.b_position_delta,
                next_input.b_shared_seq_len,
                next_input.b_shared_radix_node_id,
            ),
            accept_len,
            sampled,
            remaining,
            eos_enabled,
            self.dspark_eos_ids,
            self.model.req_manager.req_sampling_params_manager.req_to_next_token_ids,
            width,
            self.model.req_manager.HOLD_REQUEST_ID,
            source_groups=sources,
            source_start_loc=source_start_loc,
        )
        # Only a captured graph uses these host-side bounds. Attention and KV
        # writes in the graph use the exact device sequence lengths.
        if next_input.batch_size:
            next_input.max_kv_seq_len += width
        next_input.total_token_num += width * next_input.batch_size
        selected_row_mask_cpu = None
        if next_spec_plan is not None:
            # Read the actual proposal scores after scatter, then keep the
            # exact mask consumed by graph compaction for the next sampler.
            next_input, selected_row_mask_cpu = self.spec_engine.prepare_decode_model_input(
                next_input, len(next_reqs), next_spec_plan, hold_req_id=self.model.req_manager.HOLD_REQUEST_ID
            )
        timing_events = None
        timing_start = None
        timelog = self.decode_timelog
        if timelog is not None and self.control_state_machine.step_count % timelog.every == 0:
            timing_start = time.perf_counter()
            timing_events = {
                name: torch.cuda.Event(enable_timing=True) for name in ("round_start", "target_start", "target_end")
            }
            timing_events["round_start"].record()
            timing_events["target_start"].record()
        with self.profiler.phase("dspark.target_verify_queued") if self.profiler is not None else nullcontext():
            output = self.model.forward(next_input)
        if timing_events is not None:
            timing_events["target_end"].record()
        return QueuedDSparkTarget(
            next_reqs, next_input, output, timing_events, timing_start, next_spec_plan, selected_row_mask_cpu
        )

    def _compact_queued_dspark_target(self, queued: QueuedDSparkTarget) -> List[InferReq]:
        """Discard parked or aborted requests before sampling the queued output."""
        width = self.args.mtp_step + 1
        live_requests = [(i, req) for i, req in enumerate(queued.requests) if queued.is_live(req)]
        if queued.spec_plan is not None:
            if queued.selected_row_mask_cpu is None:
                counts = [width] * len(queued.requests)
            else:
                queued.selected_row_mask_cpu.wait()
                mask = queued.selected_row_mask_cpu.tensor.tolist()
                assert len(mask) == len(queued.requests) * width
                counts = [sum(mask[i : i + width]) for i in range(0, len(mask), width)]
            queued.run_reqs = [req for i, req in live_requests for _ in range(counts[i])]
            offsets = []
            start = 0
            for count in counts:
                offsets.append(start)
                start += count
            assert start == queued.model_input.batch_size
            rows = [offsets[i] + pos for i, _ in live_requests for pos in range(counts[i])]
        else:
            rows = [i * width + pos for i, _ in live_requests for pos in range(width)]
        if len(live_requests) == len(queued.requests):
            return queued.requests
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            selected = g_pin_mem_manager.gen_from_list(
                key="dspark_next_target_live_rows", data=rows, dtype=torch.int64
            ).cuda(non_blocking=True)
            next_input = queued.model_input
            next_input.batch_size = len(rows)
            next_input.multimodal_params = [next_input.multimodal_params[row] for row in rows]
            for field in (
                "b_req_idx",
                "b_seq_len",
                "b_mtp_index",
                "b_position_delta",
                "b_shared_seq_len",
                "b_shared_radix_node_id",
                "input_ids",
            ):
                setattr(next_input, field, getattr(next_input, field).index_select(0, selected))
            # A graph can own its output tensors. Never replace members on its
            # output or collector when compacting the queued view.
            output = copy.copy(queued.model_output)
            output.logits = output.logits.index_select(0, selected)
            if queued.spec_plan is not None and output.logits_token_ids is not None:
                output.logits_token_ids = output.logits_token_ids.index_select(0, selected)
            output.mtp_collector = copy.copy(output.mtp_collector)
            output.mtp_collector.spec_hidden = output.mtp_collector.spec_hidden.index_select(0, selected)
            queued.model_output = output
        return [req for _, req in live_requests]

    def decode_mtp(
        self,
        event_pack: OverlapEventPack,
        decode_reqs: List[InferReq],
        queued_target: Optional[QueuedDSparkTarget] = None,
        next_reqs: Optional[List[InferReq]] = None,
        next_spec_plan: Optional[SpecDecodePlan] = None,
    ):
        """复用普通 SpecEngine 执行 DP speculative draft-and-verify。"""

        timelog = self.decode_timelog
        if timelog is not None:
            timelog.begin()
            if queued_target is not None:
                timelog.active = queued_target.timing_events is not None
                timelog.wall_start = queued_target.timing_start
        if queued_target is None:
            model_input, run_reqs = prepare_decode_inputs(req_objs=decode_reqs)
        else:
            model_input = queued_target.model_input
            run_reqs = queued_target.run_reqs
            if run_reqs is None:
                run_reqs = [req for req in decode_reqs for _ in range(1 + req.mtp_step)]
        spec_engine = self.spec_engine
        req_num = len(decode_reqs)
        if next_reqs is not None:
            next_input, _ = prepare_decode_inputs(req_objs=next_reqs)
            source_by_slot = {req.req_idx: i for i, req in enumerate(decode_reqs)}
            source_groups = [source_by_slot.get(req.req_idx, -1) for req in next_reqs]

        previous_timing_events = None
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if queued_target is None and timelog is not None:
                timelog.mark("round_start")
            if queued_target is not None and queued_target.spec_plan is not None:
                # Never replan a forward already dispatched with the stored mask.
                spec_engine.planner.consume_verify_history()
                spec_plan = queued_target.spec_plan
                async_selected_row_mask_cpu = None
            else:
                spec_plan = spec_engine.plan_decode(
                    model_input=model_input,
                    decode_reqs=decode_reqs,
                )
                model_input, async_selected_row_mask_cpu = spec_engine.prepare_decode_model_input(
                    model_input=model_input,
                    req_num=req_num,
                    plan=spec_plan,
                )
            if queued_target is None:
                if timelog is not None:
                    timelog.mark("target_start")
                with self.profiler.phase("dspark.target_verify") if self.profiler is not None else nullcontext():
                    model_output = self.model.forward(model_input)
                if timelog is not None:
                    timelog.mark("target_end")
            else:
                model_output = queued_target.model_output
                if queued_target.timing_events is not None:
                    previous_timing_events = timelog.events.copy()
                    timelog.events.update(queued_target.timing_events)

            if async_selected_row_mask_cpu is not None:
                async_selected_row_mask_cpu.wait()
                selected_rows = async_selected_row_mask_cpu.tensor.tolist()
                run_reqs = [req for req, selected in zip(run_reqs, selected_rows) if selected]

        # The queued path already waited for publication at the start of this round.
        if not self.queue_dspark_target:
            event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            mtp_accept_len_cpu = None
            if req_num > 0:
                next_token_ids, next_token_logprobs = sample(
                    model_output.logits,
                    run_reqs,
                    self.eos_id,
                    b_mtp_index=model_input.b_mtp_index,
                )
                next_token_ranks = self._get_next_token_ranks(model_output.logits, next_token_ids)

                b_req_mtp_start_loc = gen_b_req_mtp_start_loc(
                    b_mtp_index=model_input.b_mtp_index,
                    num_reqs=req_num,
                )

                mtp_accept_len, accepted_index = mtp_utils.verify_mtp_tokens(
                    backend=self,
                    next_token_ids=next_token_ids,
                    b_req_idx=model_input.b_req_idx,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_mtp_index=model_input.b_mtp_index,
                )
                accepted_index_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="accepted_index",
                    gpu_tensor=accepted_index,
                )
                mtp_accept_len_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="mtp_accept_len",
                    gpu_tensor=mtp_accept_len,
                )
                g_infer_context.req_sampling_manager.update_reqs_out_token_counter_gpu(
                    b_req_idx=model_input.b_req_idx,
                    next_token_ids=next_token_ids,
                    mask=accepted_index == 1,
                )
            else:
                next_token_ids = torch.empty(
                    (0,),
                    dtype=torch.int64,
                    device=model_input.b_req_idx.device,
                )
                b_req_mtp_start_loc = torch.empty(
                    (0,),
                    dtype=torch.int32,
                    device=model_input.b_req_idx.device,
                )
                mtp_accept_len = torch.empty_like(b_req_mtp_start_loc)

            verify_event = torch.cuda.Event()
            verify_event.record()

            # Only overlap pure queued decode. Keep the drain/constraint fallbacks
            # unchanged. Wait for verification, not the later draft, before D2H.
            output_stream = getattr(self, "dspark_output_stream", None)
            overlap_output = output_stream is not None and req_num > 0 and next_reqs is not None
            if overlap_output:
                with torch.cuda.stream(output_stream):
                    output_stream.wait_event(verify_event)
                    (
                        next_token_ids_cpu,
                        next_token_logprobs_cpu,
                        next_token_ranks_cpu,
                    ) = self._async_copy_next_token_infos_to_pin_mem(
                        next_token_ids=next_token_ids,
                        next_token_logprobs=next_token_logprobs,
                        next_token_ranks=next_token_ranks,
                    )
                    output_ready = torch.cuda.Event()
                    output_ready.record()

            proposal = spec_engine.propose_next(
                target_model_input=model_input,
                target_model_output=model_output,
                target_next_token_ids=next_token_ids,
                b_req_mtp_start_loc=b_req_mtp_start_loc,
                draft_step=spec_plan.draft_step,
                accept_len=mtp_accept_len,
            )
            if req_num > 0:
                mtp_utils.scatter_mtp_next_tokens(
                    backend=self,
                    proposal=proposal,
                    target_next_token_ids=next_token_ids,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_req_idx=model_input.b_req_idx,
                    mtp_accept_len=mtp_accept_len,
                )
                if not overlap_output:
                    (
                        next_token_ids_cpu,
                        next_token_logprobs_cpu,
                        next_token_ranks_cpu,
                    ) = self._async_copy_next_token_infos_to_pin_mem(
                        next_token_ids=next_token_ids,
                        next_token_logprobs=next_token_logprobs,
                        next_token_ranks=next_token_ranks,
                    )

            if timelog is not None:
                timelog.mark("round_end")
            sync_event = torch.cuda.Event()
            sync_event.record()
            if overlap_output:
                # Protect cached sampler storage before replay can reuse it.
                torch.cuda.current_stream().wait_event(output_ready)
            if next_reqs is not None:
                self.queued_dspark_target = self._queue_next_dspark_target(
                    next_input,
                    next_reqs,
                    source_groups,
                    mtp_accept_len,
                    next_token_ids,
                    source_start_loc=b_req_mtp_start_loc if next_spec_plan is not None else None,
                    next_spec_plan=next_spec_plan,
                )

        if req_num > 0:
            if spec_plan.skip_verify_sync:
                verify_ok_reqs = run_reqs
            else:
                verify_event.synchronize()
                verify_ok_reqs = [req for req, accepted in zip(run_reqs, accepted_index_cpu.tolist()) if accepted]

            update_packs = self._pre_post_handle(verify_ok_reqs, is_chuncked_mode=False)

        # Control waits for publication on this path, even when the queue drains.
        # The original path can start control while this last GPU fence is pending.
        event_pack.notify_forward_and_wait_post_handle()
        if overlap_output:
            output_ready.synchronize()
        else:
            sync_event.synchronize()

        if req_num > 0:
            if not overlap_output:
                spec_engine.update_planner_statics(
                    plan=spec_plan,
                    proposal=proposal,
                    req_num=req_num,
                    accept_lengths_cpu=mtp_accept_len_cpu,
                )
            mtp_utils.record_request_mtp_metrics(
                backend=self,
                decode_reqs=decode_reqs,
                accept_lengths_cpu=mtp_accept_len_cpu,
                verify_run_reqs=run_reqs,
            )

            select_mask = accepted_index_cpu.to(dtype=torch.bool)
            self._post_handle(
                run_reqs=verify_ok_reqs,
                next_token_ids=next_token_ids_cpu[select_mask],
                next_token_logprobs=next_token_logprobs_cpu[select_mask],
                next_token_ranks=next_token_ranks_cpu[select_mask],
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )

            # The next scheduling decision still depends on the confidence
            # transfer and scatter. Do not release control until both finish.
            if overlap_output:
                sync_event.synchronize()
                spec_engine.update_planner_statics(
                    plan=spec_plan,
                    proposal=proposal,
                    req_num=req_num,
                    accept_lengths_cpu=mtp_accept_len_cpu,
                )

        event_pack.notify_pre_post_handle()
        if timelog is not None and timelog.active:
            timelog.finish(
                requests=req_num,
                verify_rows=model_input.batch_size,
                accepted_tokens=sum(mtp_accept_len_cpu.tolist()) if req_num else 0,
            )
        if previous_timing_events is not None:
            timelog.events.update(previous_timing_events)
        return

    def prefill_overlap_mtp(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq]):
        (
            model_input0,
            run_reqs0,
            model_input1,
            run_reqs1,
        ) = overlap_prepare_prefill_inputs(prefill_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output0, model_output1 = self.model.microbatch_overlap_prefill(model_input0, model_input1)
            self._capture_prompt_logprobs_if_needed(model_input0, run_reqs0, model_output0.prompt_logics)
            self._capture_prompt_logprobs_if_needed(model_input1, run_reqs1, model_output1.prompt_logics)
            logits0 = model_output0.logits
            logits1 = model_output1.logits
            req_num0, req_num1 = len(run_reqs0), len(run_reqs1)
            req_num = req_num0 + req_num1
            logits = torch.empty(
                (req_num0 + req_num1, logits0.shape[1]),
                dtype=logits0.dtype,
                device=logits0.device,
            )
            logits[0:req_num0, :].copy_(logits0, non_blocking=True)
            logits[req_num0 : (req_num0 + req_num1), :].copy_(logits1, non_blocking=True)

            run_reqs = run_reqs0 + run_reqs1
            b_has_out_cpu = model_input0.b_prefill_has_output_cpu + model_input1.b_prefill_has_output_cpu
            b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
            b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num > 0:
                (
                    next_token_ids,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._sample_and_scatter_token(
                    logits=logits,
                    run_reqs=run_reqs,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    is_prefill=True,
                    b_prefill_has_output_cpu=b_has_out_cpu,
                )
            else:
                next_token_ids = torch.empty((0,), dtype=torch.int64, device=logits.device)

            target_next_token_ids_gpu0 = next_token_ids[:req_num0]
            target_next_token_ids_gpu1 = next_token_ids[req_num0:]

            self.prefill_draft_engine.fill_draft_model_kv_state_overlap(
                target_model_input0=model_input0,
                target_model_output0=model_output0,
                target_next_token_ids0=target_next_token_ids_gpu0,
                target_model_input1=model_input1,
                target_model_output1=model_output1,
                target_next_token_ids1=target_next_token_ids_gpu1,
            )

            if req_num > 0 and g_infer_context.is_hybrid_att_model:
                g_infer_context.save_hybrid_state_to_cache(b_req_idx=b_req_idx, reqs=run_reqs)

            sync_event = torch.cuda.Event()
            sync_event.record()

        if req_num > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)

            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()

            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def decode_overlap_mtp(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        (
            model_input0,
            run_reqs0,
            decode_reqs0,
            model_input1,
            run_reqs1,
            decode_reqs1,
        ) = overlap_prepare_decode_inputs(req_objs=decode_reqs)
        real_request_num0 = len(decode_reqs0)
        real_request_num1 = len(decode_reqs1)
        req_num = real_request_num0 + real_request_num1
        spec_engine = self.decode_draft_engine
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            spec_plan = spec_engine.plan_decode(
                model_input0=model_input0,
                model_input1=model_input1,
                decode_reqs=decode_reqs,
            )
            (
                model_input0,
                selected_row_mask_cpu0,
                model_input1,
                selected_row_mask_cpu1,
            ) = spec_engine.prepare_decode_model_inputs(
                model_input0=model_input0,
                req_num0=real_request_num0,
                model_input1=model_input1,
                req_num1=real_request_num1,
                plan=spec_plan,
            )
            model_output0, model_output1 = self.model.microbatch_overlap_decode(model_input0, model_input1)

            if selected_row_mask_cpu0 is not None:
                selected_row_mask_cpu0.wait()
                selected_rows0 = selected_row_mask_cpu0.tensor.tolist()
                run_reqs0 = [req for req, selected in zip(run_reqs0, selected_rows0) if selected]
            if selected_row_mask_cpu1 is not None:
                selected_row_mask_cpu1.wait()
                selected_rows1 = selected_row_mask_cpu1.tensor.tolist()
                run_reqs1 = [req for req, selected in zip(run_reqs1, selected_rows1) if selected]

            verify_row_num0 = model_input0.batch_size
            verify_row_num1 = model_input1.batch_size
            verify_row_num = verify_row_num0 + verify_row_num1
            logits0 = model_output0.logits
            logits1 = model_output1.logits
            run_reqs = run_reqs0 + run_reqs1

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            mtp_accept_len_cpu0 = None
            mtp_accept_len_cpu1 = None
            if req_num > 0:
                assert len(run_reqs) == verify_row_num
                logits = torch.empty(
                    (verify_row_num, logits0.shape[1]),
                    dtype=logits0.dtype,
                    device=logits0.device,
                )
                logits[:verify_row_num0, :].copy_(logits0, non_blocking=True)
                logits[verify_row_num0:, :].copy_(logits1, non_blocking=True)
                b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
                next_token_ids, next_token_logprobs = sample(logits, run_reqs, self.eos_id, b_mtp_index=b_mtp_index)
                next_token_ranks = self._get_next_token_ranks(logits, next_token_ids)
                (
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._async_copy_next_token_infos_to_pin_mem(next_token_ids, next_token_logprobs, next_token_ranks)

                b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)
                b_req_mtp_start_loc = gen_b_req_mtp_start_loc(
                    b_mtp_index=b_mtp_index,
                    num_reqs=req_num,
                )
                mtp_accept_len, accepted_index = mtp_utils.verify_mtp_tokens(
                    backend=self,
                    next_token_ids=next_token_ids,
                    b_req_idx=b_req_idx,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_mtp_index=b_mtp_index,
                )
                mtp_accept_len0 = mtp_accept_len[:real_request_num0]
                mtp_accept_len1 = mtp_accept_len[real_request_num0:]
                accepted_index_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="accepted_index",
                    gpu_tensor=accepted_index,
                )
                mtp_accept_len_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="mtp_accept_len",
                    gpu_tensor=mtp_accept_len,
                )
                accepted_index_cpu0 = accepted_index_cpu[:verify_row_num0]
                accepted_index_cpu1 = accepted_index_cpu[verify_row_num0:]
                mtp_accept_len_cpu0 = mtp_accept_len_cpu[:real_request_num0]
                mtp_accept_len_cpu1 = mtp_accept_len_cpu[real_request_num0:]
            else:
                b_req_idx = torch.empty((0,), dtype=torch.int32, device=model_input0.b_req_idx.device)
                mtp_accept_len = torch.empty((0,), dtype=torch.int32, device=model_input0.b_req_idx.device)
                mtp_accept_len0 = mtp_accept_len
                mtp_accept_len1 = mtp_accept_len
                b_req_mtp_start_loc = torch.empty((0,), dtype=torch.int32, device=model_input0.b_req_idx.device)
                next_token_ids = torch.empty((0,), dtype=torch.int64, device=model_input0.b_req_idx.device)
            verify_event = torch.cuda.Event()
            verify_event.record()

            target_next_token_ids0 = next_token_ids[:verify_row_num0]
            target_next_token_ids1 = next_token_ids[verify_row_num0:]
            proposal = self.decode_draft_engine.propose_next_overlap(
                target_model_input0=model_input0,
                target_model_output0=model_output0,
                target_next_token_ids0=target_next_token_ids0,
                accept_len0=mtp_accept_len0,
                target_model_input1=model_input1,
                target_model_output1=model_output1,
                target_next_token_ids1=target_next_token_ids1,
                accept_len1=mtp_accept_len1,
                draft_step=spec_plan.draft_step,
            )
            if req_num > 0:
                mtp_utils.scatter_mtp_next_tokens(
                    backend=self,
                    proposal=proposal,
                    target_next_token_ids=next_token_ids,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_req_idx=b_req_idx,
                    mtp_accept_len=mtp_accept_len,
                )

            if req_num > 0:
                g_infer_context.req_sampling_manager.update_reqs_out_token_counter_gpu(
                    b_req_idx=b_req_idx,
                    next_token_ids=next_token_ids,
                    mask=accepted_index == 1,
                )
            sync_event = torch.cuda.Event()
            sync_event.record()

        if req_num > 0:
            verify_event.synchronize()
            mtp_utils.record_request_mtp_metrics(
                backend=self,
                decode_reqs=decode_reqs0,
                accept_lengths_cpu=mtp_accept_len_cpu0,
                verify_run_reqs=run_reqs0,
            )
            mtp_utils.record_request_mtp_metrics(
                backend=self,
                decode_reqs=decode_reqs1,
                accept_lengths_cpu=mtp_accept_len_cpu1,
                verify_run_reqs=run_reqs1,
            )
            verify_ok_reqs0 = [req for req, accepted in zip(run_reqs0, accepted_index_cpu0.tolist()) if accepted]
            verify_ok_reqs1 = [req for req, accepted in zip(run_reqs1, accepted_index_cpu1.tolist()) if accepted]
            verify_ok_reqs = verify_ok_reqs0 + verify_ok_reqs1
            update_packs = self._pre_post_handle(verify_ok_reqs, is_chuncked_mode=False)

            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            spec_engine.update_planner_statics(
                plan=spec_plan,
                proposal=proposal,
                req_num=req_num,
                accept_lengths_cpu=mtp_accept_len_cpu,
            )
            select_mask = accepted_index_cpu.to(dtype=torch.bool)
            self._post_handle(
                run_reqs=verify_ok_reqs,
                next_token_ids=next_token_ids_cpu[select_mask],
                next_token_logprobs=next_token_logprobs_cpu[select_mask],
                next_token_ranks=next_token_ranks_cpu[select_mask],
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            event_pack.notify_pre_post_handle()
        return
