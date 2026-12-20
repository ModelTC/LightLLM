from lightllm.server import pd_text_ack
from lightllm.server import ttft_probe as probe
import sys
import os
import asyncio
import uvloop
import time
import datetime
import ujson as json
import pickle
import hashlib
import psutil
from array import array
import httpx
from contextlib import aclosing
from anyio import CancelScope

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
from typing import Union, List, Tuple, Dict, Optional
from lightllm.server.core.objs import FinishStatus
from ..pd_io_struct import (
    PD_Client_Obj,
    PDAllocationReady,
    PDDecodeAllocationPolicy,
    PDUpKVStatus,
    ObjType,
    PDDecodeNodeInfo,
    unpack_pd_compact_token_info,
)
from lightllm.server.core.objs import SamplingParams, StartArgs
from ..multimodal_params import MultimodalParams
from ..tokenizer import get_tokenizer
from ..httpserver.req_id_generator_client import ReqIDGenerator
from ..httpserver.req_id_generator_server import convert_sub_id_to_group_id
from fastapi import Request
from lightllm.utils.log_utils import init_logger
from lightllm.utils.multimodal_utils import URL_RESOURCE_POOL, get_lightllm_multimodal_max_concurrent_fetches
from lightllm.server.metrics.manager import MetricClient
from lightllm.utils.statics_utils import MovingAverage
from lightllm.server.httpserver.manager import AsyncQueue
from lightllm.server.httpserver.stop_seq_match import wrap_stop_match_stream
from lightllm.server.httpserver.grammar import create_output_grammar_compiler
from lightllm.utils.error_utils import (
    ClientDisconnected,
    InvalidRequestError,
    PDTransportUnavailableError,
    ServerBusyError,
)
from lightllm.utils.envs_utils import (
    get_pd_cache_high_priority_max_age_seconds,
    get_pd_cache_high_priority_min_prompt_tokens,
    get_pd_node_busy_retry_timeout_seconds,
    get_pd_node_continuation_resource_wait_timeout_seconds,
    get_pd_node_resource_wait_timeout_seconds,
)
from lightllm.utils.shm_port_args import get_shm_port_args
from .pd_selector import PDSelectionExtraInfo, create_selector

logger = init_logger(__name__)


class HttpServerManagerForPDMaster:
    def __init__(
        self,
        args: StartArgs,
    ):
        self.args = args
        self.release_on_decode = os.environ.get("LIGHTLLM_PD_RELEASE_ON_DECODE", "0") == "1"
        self.audit_first_token = os.environ.get("LIGHTLLM_PD_AUDIT_FIRST_TOKEN", "0") == "1"
        self.max_req_total_len = args.max_req_total_len
        assert self.max_req_total_len is not None
        self.metric_client = MetricClient(get_shm_port_args().metric_port)
        self.id_gen = ReqIDGenerator()

        self.pd_manager = PDManager(args)
        self.pd_node_stats = self.pd_manager.selector.pd_node_stats

        self.req_id_to_out_inf: Dict[int, ReqStatus] = {}
        # 活跃子请求的对外 ID 集合，跨 P/D 分段保持不变。
        # 定点停止时移除 ID，生成循环恢复后据此停止输出并清理当前分段，不影响其他子请求。
        self.active_req_ids: set[int] = set()
        self.infos_queues = None  # 这个需要延迟初始化，否则使用的loop不对
        self.health_timeout = int(os.getenv("HEALTH_TIMEOUT", "200"))
        self.latest_success_infer_time = time.time()
        self.running_request_count = 0
        self._active_media = {}
        self._media_slots = asyncio.Semaphore(get_lightllm_multimodal_max_concurrent_fetches())
        self._media_owners = set()
        self._replay_digests = {}
        self._media_bytes_total = 0
        self._media_bytes_peak = 0
        self.next_request_queue_metric_time = 0.0
        self.next_pd_handshake_metric_time = 0.0
        self._abort_notify_tasks = set()
        # 限流开关只在 PD Master 生效；P/D 节点不读取本地开关或超时配置，只执行 Master 下发的值。
        self.enable_pd_node_self_request_limit = not args.disable_pd_node_self_request_limit
        self.pd_node_resource_wait_timeout_seconds = get_pd_node_resource_wait_timeout_seconds()
        self.pd_node_continuation_resource_wait_timeout_seconds = (
            get_pd_node_continuation_resource_wait_timeout_seconds()
        )
        self.pd_node_busy_retry_timeout_seconds = get_pd_node_busy_retry_timeout_seconds()
        self.pd_cache_high_priority_max_age_seconds = get_pd_cache_high_priority_max_age_seconds()
        self.pd_cache_high_priority_min_prompt_tokens = get_pd_cache_high_priority_min_prompt_tokens()
        self.disable_pd_cache_high_priority = args.disable_pd_cache_high_priority

        self.tokenizer = get_tokenizer(args.model_dir, args.tokenizer_mode, trust_remote_code=args.trust_remote_code)
        self.output_grammar_compiler = create_output_grammar_compiler(args, self.tokenizer)

        self.first_time_costs = MovingAverage()
        self.per_token_costs = MovingAverage()
        return

    def get_real_supported_max_req_total_len(self):
        # HttpServerManager.generate 会借用长度校验逻辑，其中会调用本方法。
        # PD master 无本地 token 池 shm 计数；上限与启动参数及子节点对齐的 max_req_total_len 一致。
        return self.max_req_total_len

    def is_healthy(self):
        time_since_last_success = time.time() - self.latest_success_infer_time
        if time_since_last_success <= self.health_timeout:
            return True
        if self.running_request_count == 0 and len(self.req_id_to_out_inf) == 0:
            return True

        logger.warning(
            f"PD Master health check failed: no successful inference for {int(time_since_last_success)}s "
            f"and {self.running_request_count} requests are still running"
        )
        return False

    async def register_pd(self, pd_info_json, websocket):
        return self.pd_manager.register_pd(pd_info_json, websocket)

    async def remove_pd(self, pd_client: PD_Client_Obj):
        self.pd_manager.remove_pd(pd_client)
        # Wake every stage so the request's existing error path aborts the surviving peer.
        for req_status in self.req_id_to_out_inf.values():
            if req_status.p_node is pd_client or req_status.d_node is pd_client:
                await req_status.set_error(f"PD {pd_client.mode} node {pd_client.client_ip_port} disconnected")
        return

    async def update_req_status(self, status: Union[PDUpKVStatus, PDAllocationReady]):
        group_request_id = convert_sub_id_to_group_id(status.group_request_id)
        req_status = self.req_id_to_out_inf.get(group_request_id)
        if req_status is None:
            return  # A late message for an aborted or finished attempt.
        if isinstance(status, PDAllocationReady):
            req_status.first_token_usage = getattr(status, "first_token_usage", None)
            req_status.allocation_ready_event.set()
        elif not req_status.up_status_event.is_set():
            req_status.up_status_event.upkv_status = status
            req_status.up_status_event.set()

    def tokens(self, prompt, multimodal_params, sampling_params: SamplingParams, kwargs=None):
        kwargs = {"add_special_tokens": sampling_params.add_special_tokens, **(kwargs or {})}
        prompt_ids = self.tokenizer.encode(prompt, None, **kwargs)
        image_tokens = 0
        audio_tokens = 0
        audio_count = 0
        for img in multimodal_params.images:
            self.tokenizer.init_imageitem_extral_params(img, multimodal_params, sampling_params)
            token_num = self.tokenizer.get_image_token_length(img)
            if token_num > self.args.max_image_token_count:
                err_msg = (
                    f"the image token count {token_num} > max_image_token_count {self.args.max_image_token_count}. "
                    f"You can increase this limit by setting --max_image_token_count to a larger value when starting "
                    f"LightLLM. Warning: increasing this limit raises runtime OOM risk."
                )
                logger.warning(err_msg)
                raise ValueError(err_msg)
            image_tokens += token_num
        for audio in multimodal_params.audios:
            audio_count += 1
            self.tokenizer.init_audioitem_extral_params(audio, multimodal_params, sampling_params)
            audio_tokens += self.tokenizer.get_audio_token_length(audio)
        # Image boundaries are already in prompt_ids; expansion only inserts image tokens.
        return len(prompt_ids) + image_tokens + audio_tokens + audio_count

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        if prefetched_cache is not None:
            return await self.pd_manager.select_p_d_node(prompt, sampling_params, multimodal_params, prefetched_cache)
        return await self.pd_manager.select_p_d_node(prompt, sampling_params, multimodal_params)

    async def _wait_for_pd_master_request_slot(self) -> None:
        """达到当前 master worker 的并发上限时直接拒绝新请求。"""
        if self.running_request_count >= self.args.running_max_req_size:
            raise ServerBusyError(
                f"PD master is busy: concurrent request limit {self.args.running_max_req_size} reached"
            )

    def generate(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
    ):
        """统一包裹各 choice 的 stop 匹配，状态覆盖所有 P/D 分段。"""
        generator = self._generate(prompt, sampling_params, multimodal_params, request)
        return wrap_stop_match_stream(self, generator, sampling_params, prompt)

    async def _generate(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
    ):
        await self._wait_for_pd_master_request_slot()

        was_idle = self.running_request_count == 0
        self.running_request_count += 1
        if was_idle:
            self.latest_success_infer_time = time.time()
        try:
            if isinstance(multimodal_params, MultimodalParams) and (
                multimodal_params.images or multimodal_params.audios
            ):
                self._active_media[id(multimodal_params)] = multimodal_params
            generator = self._generate_choices(prompt, sampling_params, multimodal_params, request)
            async with aclosing(generator):
                async for result in generator:
                    yield result
        finally:
            self.running_request_count -= 1
            if isinstance(multimodal_params, MultimodalParams):
                if getattr(self, "_active_media", {}).pop(id(multimodal_params), None) is not None:
                    self._release_media(multimodal_params)
                    self._replay_digests.pop(id(multimodal_params), None)

    def _encode_pure_text_for_prefill(self, prompt, add_special_tokens):
        ids = self.tokenizer.encode(prompt, None, add_special_tokens=add_special_tokens)
        return array("q", ids)

    def _can_forward_ids(self, p_node):
        args = getattr(p_node, "start_args", None) or {}
        return args.get("supports_pure_text_pretokenized_forward", False) and all(
            args.get(key) == getattr(self.args, key) for key in ("model_dir", "tokenizer_mode", "trust_remote_code")
        )

    async def _generate_choices(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
    ):
        assert isinstance(prompt, str), "prompt must be str"
        start_time = time.time()
        if id(multimodal_params) in getattr(self, "_active_media", {}):
            await self._load_media(multimodal_params, request)
            # Concurrent choices share the same payload. Only a single-choice
            # request can drop it without racing another send.
            if sampling_params.n == 1:
                self._replay_digests[id(multimodal_params)] = await asyncio.to_thread(
                    self._media_digest, multimodal_params
                )
        else:
            await multimodal_params.verify_and_preload(request)
        # 计算输入的 input_token_num, 进行校验，如果输入+输出参数设置太长，则将
        # sampling_params 的参数进行修正。
        prompt_ids_for_p = None
        probe.remember(request, "token_submit")
        if (
            isinstance(prompt, str)
            and getattr(getattr(self, "tokenizer", None), "supports_pure_text_pretokenized_forward", False)
            and not multimodal_params.images
            and not multimodal_params.audios
            and len(prompt) <= self.args.max_req_total_len * 8
        ):
            prompt_ids_for_p = await asyncio.to_thread(
                probe.timed_encode,
                request,
                self._encode_pure_text_for_prefill,
                prompt,
                sampling_params.add_special_tokens,
            )
            input_token_num = len(prompt_ids_for_p)
            probe.remember(request, "token_resume")
        else:
            input_token_num = await asyncio.to_thread(self.tokens, prompt, multimodal_params, sampling_params)
        from lightllm.server.httpserver.manager import HttpServerManager

        HttpServerManager._check_and_repair_length(self, prompt_tokens=input_token_num, sampling_params=sampling_params)

        return_output_logprobs = getattr(sampling_params, "return_output_logprobs", True)
        origin_sampling_params = SamplingParams.from_buffer_copy(sampling_params)
        origin_sampling_params.return_output_logprobs = return_output_logprobs
        origin_group_request_id = self.id_gen.generate_id()

        # Record one user request even when it is expanded into multiple independent
        # n=1 requests below. The externally visible ids remain in the same request
        # group so OpenAI streaming can derive choice_index from the sub request id.
        await self._log_req_header(request, origin_group_request_id)
        self.metric_client.counter_inc("lightllm_request_count")
        self.metric_client.histogram_observe("lightllm_request_max_new_tokens", origin_sampling_params.max_new_tokens)

        choice_count = origin_sampling_params.n
        generators = []
        for choice_index in range(choice_count):
            choice_sampling_params = SamplingParams.from_buffer_copy(origin_sampling_params)
            choice_sampling_params.return_output_logprobs = return_output_logprobs
            choice_sampling_params.n = 1
            choice_sampling_params.best_of = 1
            generators.append(
                self._generate_one(
                    prompt,
                    choice_sampling_params,
                    multimodal_params,
                    request,
                    start_time,
                    origin_group_request_id + choice_index,
                    input_token_num,
                    prompt_ids_for_p=prompt_ids_for_p,
                )
            )

        request_finished_successfully = True
        async with aclosing(self._merge_choice_generators(generators)) as generator:
            async for result in generator:
                finish_status = result[3]
                if finish_status.is_error_finished():
                    request_finished_successfully = False
                yield result
        if request_finished_successfully:
            self.metric_client.counter_inc("lightllm_request_success")
        return

    async def _generate_one(
        self,
        prompt: str,
        origin_sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
        start_time: float,
        origin_request_id: int,
        input_token_num: int,
        prompt_ids_for_p: Optional[array] = None,
    ):
        """处理节点繁忙错误；配置正数探测周期时重新选择 P/D 节点并重试。"""
        retry_start_time = time.monotonic()
        has_yielded_result = False

        while True:
            try:
                generator = self._generate_one_attempt(
                    prompt,
                    origin_sampling_params,
                    multimodal_params,
                    request,
                    start_time,
                    origin_request_id,
                    input_token_num,
                    prompt_ids_for_p=prompt_ids_for_p,
                )
                async with aclosing(generator):
                    async for result in generator:
                        has_yielded_result = True
                        yield result
                return
            except PDTransportUnavailableError:
                raise
            except ServerBusyError:
                # 关闭节点自限流时，不启用与该策略配套的 busy 重试，直接透传异常。
                if not self.enable_pd_node_self_request_limit:
                    raise

                # 已向客户端输出 token 后不能从头生成，否则会产生重复内容。
                elapsed_seconds = time.monotonic() - retry_start_time
                if has_yielded_result or elapsed_seconds >= self.pd_node_busy_retry_timeout_seconds:
                    raise

                # 发起下一次尝试前检查客户端连接，避免为已断开的请求继续占用 P/D 节点资源。
                if await request.is_disconnected():
                    disconnect_reason = "_generate_one busy retry check network disconnected"
                    logger.warning(f"group_request_id: {origin_request_id} {disconnect_reason}")
                    raise ClientDisconnected(
                        group_request_id=origin_request_id,
                        reason=disconnect_reason,
                    )
                logger.warning(
                    f"group_request_id: {origin_request_id} PD node is busy, retrying with another node; "
                    f"elapsed: {elapsed_seconds:.3f}s, retry timeout: "
                    f"{self.pd_node_busy_retry_timeout_seconds}s"
                )

    async def _generate_one_attempt(
        self,
        prompt: str,
        origin_sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
        start_time: float,
        origin_request_id: int,
        input_token_num: int,
        prompt_ids_for_p: Optional[array] = None,
    ):
        """执行一次完整的单 choice 生成尝试。

        本函数负责选择 P/D 节点、执行所有分段生成，以及在结束或异常时清理请求和节点负载；
        它不处理重试。若节点返回 ``ServerBusyError``，异常会在本次清理完成后交给
        ``_generate_one``，由外层决定是否重新选择节点并发起下一次尝试。
        """
        block_group_request_id = origin_request_id
        p_node = None
        d_node = None
        pending_prefill_load_chars = None
        self.active_req_ids.add(origin_request_id)

        try:
            remaining_max_new_tokens = origin_sampling_params.max_new_tokens
            # Only the prompt match is speculative. Read current loads, check
            # connection identity and reserve the selected node under one lock.
            selector = self.pd_manager.selector
            prepare = getattr(selector, "prefetch_prompt_cache", None)
            match = await prepare(prompt) if prepare is not None else None
            probe.remember(request, "tree")
            args = (prompt, origin_sampling_params, multimodal_params)
            if match is not None:
                args += (match,)
            async with selector.selection_lock:
                p_node, d_node, selection_extra_info = await self.select_p_d_node(*args)
                probe.remember(request, "route")
                if not p_node or not d_node:
                    logger.error(f"{origin_request_id}: No p_node or d_node found")
                    raise Exception(f"{origin_request_id}: No p_node or d_node found")

                pending_prefill_load_chars = len(prompt)
                await self.pd_node_stats.add_dispatched_info(p_node=p_node, chars=pending_prefill_load_chars, req_num=1)

            # The request-local media envelope travels unchanged to the CPU cache manager.
            if multimodal_params is not None and os.getenv("LIGHTLLM_CLUSTER_L2_HINT") == "1":
                multimodal_params.cluster_l2_hint = getattr(selection_extra_info, "cluster_l2_hint", None)
            cache_age_seconds = None
            if selection_extra_info.cache_last_insert_time is not None:
                cache_age_seconds = max(0.0, time.monotonic() - selection_extra_info.cache_last_insert_time)
            # TODO: 后续应收集系统实际请求的 cache 命中信息及其随时间变化的规律，自动估算并动态调整
            # pd_cache_high_priority_max_age_seconds，而不是继续使用环境变量配置的固定时间窗。
            has_fresh_high_cache_hit = (
                not self.disable_pd_cache_high_priority
                and selection_extra_info.estimated_cache_hit_rate > 0.8
                and cache_age_seconds is not None
                and cache_age_seconds <= self.pd_cache_high_priority_max_age_seconds
                # TODO: 更细粒度的策略可由每个 P 节点维护待调度及尚未完成请求的 token_len 队列，
                # 并向 PD Master 周期上报排队 token 总量、最长请求长度和最老请求等待时间等摘要。
                # PD Master 可用 input_token_num * (1 - estimated_cache_hit_rate) 估算新请求剩余的
                # Prefill 工作量；当目标 P 节点存在长请求时，允许剩余工作量很小的高 cache 命中短请求
                # 提升优先级，以较低额外成本改善其 TTFT。该策略只重排尚未执行的请求，不尝试抢占
                # 已在 GPU 上运行的请求，并应通过最大连续插队次数或最长等待时间防止长请求饥饿。
                and input_token_num >= self.pd_cache_high_priority_min_prompt_tokens
            )

            history_gen_token_strs = []
            origin_prompt_cache_len = None
            segment_index = 0
            # 后续分段的 prompt 会追加已生成内容；始终保留所有分段中最小的 prompt token 数，
            # 对外 usage 才能反映用户的原始输入长度，而不是最后一次续跑的输入长度。
            prompt_tokens = sys.maxsize

            # Decode 节点容量不足时会用专用状态结束当前分段。
            # PD Master 吞掉该内部分段 marker，并用剩余 token 限额在同一组 P/D 节点上继续。
            while remaining_max_new_tokens > 0:
                sampling_params = SamplingParams.from_buffer_copy(origin_sampling_params)
                sampling_params.return_output_logprobs = getattr(origin_sampling_params, "return_output_logprobs", True)
                block_group_request_id = self.id_gen.generate_id()
                if segment_index == 0:
                    probe.attach(request, block_group_request_id)
                sampling_params.group_request_id = block_group_request_id
                logger.debug(f"pd log gen sub req id {block_group_request_id} for main req id {origin_request_id}")
                sampling_params.max_new_tokens = remaining_max_new_tokens
                # high_priority_request 只影响 HTTP 资源申请和 Router 等待队列：首段仅在
                # 输入达到长度门槛、预计 cache 命中率高于 0.8 且命中记录仍有效时提升；
                # 第二段及后续分段统一提升，避免因临时资源紧张导致分段续跑失败。
                sampling_params.high_priority_request = segment_index > 0 or has_fresh_high_cache_hit
                # infer_high_priority 是 PD 内部通信字段，不接受外部请求设置。
                # 仅第二段及后续分段在推理进程中优先排队。
                sampling_params.infer_high_priority = -1 if segment_index > 0 else 0
                # 仅在 Master 开启限流时下发资源等待超时。续跑分段已经产生了部分结果，
                # 使用独立配置的等待时间，提高请求最终完成的成功率。
                if self.enable_pd_node_self_request_limit:
                    resource_wait_timeout_seconds = self.pd_node_resource_wait_timeout_seconds
                    if segment_index > 0:
                        resource_wait_timeout_seconds = self.pd_node_continuation_resource_wait_timeout_seconds
                    sampling_params.pd_node_resource_wait_timeout_seconds = resource_wait_timeout_seconds

                # 分段请求始终复用循环外选定的 P 节点；这里只按每段实际发送的
                # prompt 更新该节点的在途 prefill 负载，不会重新选点。
                block_prompt = prompt + "".join(history_gen_token_strs)
                if segment_index > 0:
                    pending_prefill_load_chars = len(block_prompt)
                    await self.pd_node_stats.add_dispatched_info(
                        p_node=p_node, chars=pending_prefill_load_chars, req_num=1
                    )
                sampling_params.constraint_out_params.pd_previous_output_len = 0
                if history_gen_token_strs and sampling_params.constraint_out_params.has_constraint():
                    block_token_num = await asyncio.to_thread(
                        self.tokens, block_prompt, multimodal_params, sampling_params
                    )
                    # 原始输入长度已在准入时计算；长度差作为重新编码后的历史输出长度。
                    # TODO: 暂不处理 PD 分段续跑时的跨边界分词合并；该问题主要出现在 /generate
                    # 原始字符串 prompt 的极少数边界，例如末尾空格与历史 JSON 开头 {" 合并。
                    # 长度差可能漏掉历史前缀或包含 prompt 内容，导致语法恢复失败或输出不符合约束；
                    # 仅影响当前请求，matcher 拒绝 token 会记录错误并结束请求，不会导致服务崩溃。
                    # OpenAI Chat 的标准模板通常通过独立角色/思考分隔 token 和稳定换行保护边界，
                    # 当前已验证模板下基本不会出现；使用原始 prompt 的 /v1/completions 仍有同类风险。
                    # 后续需要严格支持时，应按真实输出 token 或完整历史文本恢复状态。
                    # 分词边界合并可能使差值为负，按 0 处理，避免非法的重放长度。
                    sampling_params.constraint_out_params.pd_previous_output_len = max(
                        0, block_token_num - input_token_num
                    )
                # Keep text for cache routing, load accounting and continuation
                # boundaries. Only the exact first segment can reuse these IDs.
                wire_prompt = block_prompt
                if segment_index == 0 and prompt_ids_for_p is not None and self._can_forward_ids(p_node):
                    wire_prompt = prompt_ids_for_p
                    if not getattr(self, "_logged_pretokenized_forward", False):
                        logger.info("Forwarding pretokenized pure text to Prefill")
                        self._logged_pretokenized_forward = True
                results_generator = self._wait_to_token_package(
                    p_node,
                    d_node,
                    start_time if segment_index == 0 else time.time(),
                    wire_prompt,
                    sampling_params,
                    multimodal_params,
                    request,
                )
                raw_finish_status = FinishStatus()
                async for sub_req_id, request_output, metadata, raw_finish_status in results_generator:
                    # 应用侧匹配到 stop 后，stop_request 会移除该子请求 ID。
                    # 恢复生成时丢弃后续输出，abort 当前 P/D 分段并结束该子请求，避免容量不足时继续续跑；
                    # 外层 finally 负责清理请求记录和节点负载，不影响其他子请求。
                    if origin_request_id not in self.active_req_ids:
                        await self.abort(block_group_request_id, p_node=p_node, d_node=d_node)
                        # 关闭分段生成器，执行其 finally 中的总结日志和指标记录。
                        await results_generator.aclose()
                        return
                    # PD 分离模式下 metadata 中的 token 序号可能不准确，按实际产出计数。
                    assert sub_req_id == block_group_request_id

                    # 收到当前分段的任意输出，说明该请求已经完成 P 节点的 prefill 派发阶段。
                    # 先置空再扣减，确保远程减法完成后传播取消时，finally 不会重复释放。
                    if pending_prefill_load_chars is not None:
                        dispatched_prompt_chars = pending_prefill_load_chars
                        pending_prefill_load_chars = None
                        await self.pd_node_stats.sub_dispatched_info(
                            p_node=p_node, chars=dispatched_prompt_chars, req_num=1
                        )

                    if raw_finish_status.is_finished_pd_decode_capacity():
                        # 容量不足状态是 PD 内部分段边界：吞掉模拟结束 token，继续生成剩余 token。
                        break

                    # 容量 marker 已在上方过滤，能走到这里的每个 token 都立即扣减全局剩余输出额度。
                    remaining_max_new_tokens -= 1
                    history_gen_token_strs.append(request_output)
                    prompt_tokens = min(prompt_tokens, metadata["prompt_tokens"])
                    metadata["prompt_tokens"] = prompt_tokens
                    needs_prefill_first_token = metadata.pop("needs_prefill_first_token", True)
                    if origin_prompt_cache_len is None:
                        origin_prompt_cache_len = metadata.get("prompt_cache_len", 0)
                        prompt_cache_hit_rate = origin_prompt_cache_len / max(prompt_tokens, 1)
                        self.pd_manager.selector.record_prompt_cache_hit_rate(prompt_cache_hit_rate)
                        if needs_prefill_first_token and not raw_finish_status.is_error_finished():
                            # 只有内层确认所需的 Prefill 输出且请求成功后才记录缓存，避免
                            # 尚未进入推理、已失败或 Decode 完整命中而跳过 Prefill 的请求
                            # 被后续请求误判为可复用的 P 缓存。首个返回 token 可能来自
                            # Decode，不能仅根据 node_mode 判断 P 是否完成推理。
                            await self.pd_manager.selector.insert_prompt_cache(prompt, p_node)
                    metadata["prompt_cache_len"] = origin_prompt_cache_len or 0
                    if (
                        raw_finish_status.is_error_finished()
                        and sampling_params.pd_decode_allocation_policy != PDDecodeAllocationPolicy.EARLY
                    ):
                        await self.abort(block_group_request_id, p_node=p_node, d_node=d_node)
                    yield origin_request_id, request_output, metadata, raw_finish_status

                await self.remove_req(group_request_id=block_group_request_id)
                segment_index += 1
                # 只有 PD Decode 容量不足产生的内部分段需要续跑；其他状态都结束整个请求。
                if not raw_finish_status.is_finished_pd_decode_capacity():
                    break

        except (ClientDisconnected, BaseException) as e:
            logger.error(f"has exception {str(e)}")

            if isinstance(e, ClientDisconnected):
                logger.warning(f"group_request_id: {origin_request_id} {e.reason}")

            with CancelScope(shield=True):
                try:
                    await self.abort(block_group_request_id, p_node=p_node, d_node=d_node)
                except:
                    await self.abort(block_group_request_id)
            raise e

        finally:
            self.active_req_ids.discard(origin_request_id)
            with CancelScope(shield=True):
                if p_node is not None and pending_prefill_load_chars is not None:
                    dispatched_prompt_chars = pending_prefill_load_chars
                    pending_prefill_load_chars = None
                    await self.pd_node_stats.sub_dispatched_info(
                        p_node=p_node, chars=dispatched_prompt_chars, req_num=1
                    )
                await self.remove_req(block_group_request_id)
        return

    async def _merge_choice_generators(self, generators):
        """Merge independent n=1 PD generators into one multi-choice stream."""
        if len(generators) == 1:
            async with aclosing(generators[0]) as generator:
                async for result in generator:
                    yield result
            return

        result_queue = asyncio.Queue()
        generator_done = object()

        async def forward_results(generator):
            try:
                async with aclosing(generator):
                    async for result in generator:
                        await result_queue.put(result)

                await result_queue.put(generator_done)
            except BaseException as error:
                await result_queue.put(error)

        tasks = [asyncio.create_task(forward_results(generator)) for generator in generators]
        remaining_generators = len(tasks)

        try:
            while remaining_generators:
                result = await result_queue.get()
                if result is generator_done:
                    remaining_generators -= 1
                elif isinstance(result, BaseException):
                    raise result
                else:
                    yield result
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _wait_for_event_or_disconnect(
        self,
        event: asyncio.Event,
        request: Request,
        timeout: float,
        group_request_id: int,
        stage: str,
    ) -> None:
        """Wait for an asyncio.Event but abort early if the HTTP client disconnects."""
        deadline = time.time() + timeout
        disconnect_reason = f"fetch_pd_stream {stage} period check network disconnected"

        async def raise_if_disconnected() -> None:
            if await request.is_disconnected():
                logger.warning(f"group_request_id: {group_request_id} {disconnect_reason}")
                raise ClientDisconnected(
                    group_request_id=group_request_id,
                    reason=disconnect_reason,
                )

        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise ServerBusyError(f"PD request {group_request_id} timed out waiting for {stage} after {timeout}s")
            await raise_if_disconnected()
            try:
                await asyncio.wait_for(event.wait(), timeout=min(1.0, remaining))
                await raise_if_disconnected()
                return
            except asyncio.TimeoutError:
                continue

    async def _log_req_header(self, request: Request, group_request_id: int):
        x_request_id = request.headers.get("X-Request-Id", "")
        x_session_id = request.headers.get("X-Session-Id", "")
        format_in_time = datetime.datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d %H:%M:%S")
        logger.info(
            f"received req X-Request-Id:{x_request_id} "
            f"X-Session-Id:{x_session_id} start_time:{format_in_time} "
            f"lightllm_req_id:{group_request_id} "
        )
        return

    @staticmethod
    def _media_digest(media):
        return tuple(hashlib.sha256(item._preload_data or b"").digest() for item in (*media.images, *media.audios))

    async def _load_media(self, media, request):
        # A download semaphore alone cannot bound completed payloads waiting
        # for a Prefill node. Keep a request slot until the bytes are dropped.
        await self._media_slots.acquire()
        self._media_owners.add(id(media))
        try:
            await media.verify_and_preload(request)
            self._media_bytes_total += media.preloaded_bytes()
            current = sum(mm.preloaded_bytes() for mm in self._active_media.values())
            self._media_bytes_peak = max(self._media_bytes_peak, current)
        except BaseException:
            self._release_media(media)
            raise

    def _release_media(self, media):
        media.release_preloaded()
        if id(media) in self._media_owners:
            self._media_owners.remove(id(media))
            self._media_slots.release()

    async def _send_prefill(self, p_node, prompt, sampling_params, media, request):
        digest = getattr(self, "_replay_digests", {}).get(id(media))
        try:
            if digest is not None and id(media) not in self._media_owners:
                # A busy retry or continuation must see exactly the same input.
                await self._load_media(media, request)
                if await asyncio.to_thread(self._media_digest, media) != digest:
                    raise InvalidRequestError("Multimodal content changed during PD replay")
            await p_node.send_control_message(pickle.dumps((ObjType.REQ, (prompt, sampling_params, media))))
        finally:
            if digest is not None:
                self._release_media(media)

    async def fetch_pd_stream(
        self,
        p_node: PD_Client_Obj,
        d_node: PD_Client_Obj,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
    ):
        group_request_id = sampling_params.group_request_id
        sampling_params.pd_master_node_id.initialize(self.args.pd_node_id)
        policy = PDDecodeAllocationPolicy[self.args.pd_decode_allocation_policy.upper()]
        sampling_params.pd_decode_allocation_policy = policy
        deferred = policy != PDDecodeAllocationPolicy.EARLY
        if deferred:
            sampling_params.pd_ready_timeout_seconds = self.args.pd_prefill_ready_timeout

        req_status = ReqStatus(group_request_id, p_node, d_node, awaiting_deferred_bind=deferred)
        self.req_id_to_out_inf[group_request_id] = req_status

        up_status_event = req_status.up_status_event
        prefill_prompt_ids_event = req_status.prefill_prompt_ids_event

        old_max_new_tokens = sampling_params.max_new_tokens
        sampling_params.max_new_tokens = 1
        with pd_text_ack.negotiate(p_node, prompt, multimodal_params) as (wire_media, stamp):
            await self._send_prefill(p_node, prompt, sampling_params, wire_media, request)
            probe.mark(group_request_id, "p_sent")

            try:
                await self._wait_for_event_or_disconnect(
                    prefill_prompt_ids_event,
                    request,
                    timeout=60,
                    group_request_id=group_request_id,
                    stage="prefill",
                )
            except ServerBusyError:
                logger.warning(f"group_request_id: {group_request_id} wait prefill prompt ids time out")
                raise
            req_status.raise_if_error()

            prompt_ids = pd_text_ack.resolve(prefill_prompt_ids_event.prompt_ids, prompt, stamp)
            if stamp is not None and prompt_ids is prompt:
                probe.mark(group_request_id, "ack", len(prompt))
            probe.mark(group_request_id, "ids_return")
            prefill_prompt_ids_event.prompt_ids = None
        prompt_ids_len = len(prompt_ids)
        logger.debug(f"group_request_id: {group_request_id} get prefill prompt ids len {prompt_ids_len}")

        if deferred:
            await self._wait_for_event_or_disconnect(
                req_status.allocation_ready_event,
                request,
                timeout=self.args.pd_prefill_ready_timeout,
                group_request_id=group_request_id,
                stage="prefill allocation readiness",
            )
            req_status.raise_if_error()

        dispatch_time = time.monotonic()
        probe.mark(group_request_id, "d_dispatch")
        sample_handshake = dispatch_time >= self.next_pd_handshake_metric_time
        if sample_handshake:
            self.next_pd_handshake_metric_time = dispatch_time + 1.0
        sampling_params.max_new_tokens = old_max_new_tokens
        try:
            await d_node.send_control_message(
                pickle.dumps((ObjType.REQ, (prompt_ids, sampling_params, MultimodalParams())))
            )
        finally:
            # The decode handshake and usage accounting need only the length.
            prompt_ids = None

        try:
            await self._wait_for_event_or_disconnect(
                up_status_event,
                request,
                timeout=180,
                group_request_id=group_request_id,
                stage="decode",
            )
        except ServerBusyError:
            logger.warning(f"group_request_id: {group_request_id} wait decode stage time out err, server is busy now.")
            raise
        req_status.raise_if_error()

        # 将 decode 节点上报的当前请求使用的decode节点的信息下发给 p 节点，这样 p 节点才知道将 kv 传输给那个 d 节点。
        upkv_status: PDUpKVStatus = up_status_event.upkv_status
        pd_kv_trans_params: bytes = upkv_status.pd_kv_trans_params
        decode_node_info: PDDecodeNodeInfo = pickle.loads(pd_kv_trans_params)
        bind_time = time.monotonic()
        probe.mark(group_request_id, "bound")
        if sample_handshake:
            self.metric_client.histogram_observe("lightllm_pd_master_d_admission_duration", bind_time - dispatch_time)
        bind_type = ObjType.PD_BIND_DECODE_NODE_INFO if deferred else ObjType.PD_REQ_DECODE_NODE_INFO
        await p_node.send_control_message(pickle.dumps((bind_type, group_request_id, decode_node_info)))
        req_status.awaiting_deferred_bind = False
        probe.mark(group_request_id, "bind_sent")
        req_status.raise_if_error()

        if policy == PDDecodeAllocationPolicy.LAST_CHUNK:
            accounting = req_status.first_token_usage
            if accounting is not None and not (
                isinstance(accounting, tuple)
                and len(accounting) == 4
                and all(isinstance(n, int) for n in accounting)
                and accounting[1] == prompt_ids_len
                and 0 <= accounting[0] <= accounting[1]
                and min(accounting[2:]) >= 0
                and accounting[2] + accounting[3] <= accounting[1]
            ):
                req_status.first_token_usage = None
        else:
            req_status.first_token_usage = None

        first_token_gen = False
        first_release_time = None
        needs_prefill_first_token = deferred or decode_node_info.ready_kv_len != prompt_ids_len - 1
        prompt_cache_len_from_prefill = await self._wait_for_prefill_token_if_needed(
            req_status=req_status,
            request=request,
            group_request_id=group_request_id,
            needs_prefill_first_token=needs_prefill_first_token,
            ready_kv_len=decode_node_info.ready_kv_len,
            deferred=deferred,
        )

        next_disconnect_check = 0.0
        while True:
            await req_status.wait_to_ready()
            req_status.raise_if_error()
            now = time.monotonic()
            if now >= next_disconnect_check:
                next_disconnect_check = now + 1.0
                if await request.is_disconnected():
                    raise ClientDisconnected(
                        group_request_id=group_request_id,
                        reason="fetch_pd_stream decode period check network disconnected",
                    )
            request_queue_duration = req_status.oldest_age()
            token_list = req_status.pop_all_tokens()
            if token_list and now >= self.next_request_queue_metric_time:
                self.metric_client.histogram_observe(
                    "lightllm_pd_master_request_queue_duration", request_queue_duration
                )
                self.next_request_queue_metric_time = now + 1.0
            ready_token_list = []
            for sub_req_id, request_output, metadata, finish_status in token_list:
                output_index = metadata.get("count_output_tokens")
                # 因为 pd 的 prefill 和 decode 节点都有可能上报首token，所以需要做一下过滤。
                if output_index == 1:
                    node_run_mode = metadata.pop("node_mode", None)
                    if first_token_gen is False:
                        first_token_gen = True
                        if node_run_mode == "prefill":
                            if old_max_new_tokens != 1 and finish_status.is_finished_length():
                                finish_status = FinishStatus(FinishStatus.NO_FINISH)
                        metadata["prompt_cache_len"] = prompt_cache_len_from_prefill
                        ready_token_list.append((sub_req_id, request_output, metadata, finish_status))
                    elif finish_status.status in (
                        FinishStatus.FINISHED_ABORTED,
                        FinishStatus.FINISHED_ERROR,
                    ):
                        metadata["prompt_cache_len"] = prompt_cache_len_from_prefill
                        ready_token_list.append((sub_req_id, request_output, metadata, finish_status))
                    else:
                        continue
                else:
                    metadata["prompt_cache_len"] = prompt_cache_len_from_prefill
                    ready_token_list.append((sub_req_id, request_output, metadata, finish_status))

            for index, token_info in enumerate(ready_token_list):
                token_info[2]["_pd_stream_batch_end"] = index == len(ready_token_list) - 1
                if sample_handshake:
                    output_index = token_info[2].get("count_output_tokens")
                    finish = token_info[3]
                    if finish.is_error_finished() or finish.is_finished_pd_decode_capacity():
                        sample_handshake = False
                    elif output_index == 1:
                        first_release_time = time.monotonic()
                        self.metric_client.histogram_observe(
                            "lightllm_pd_master_bind_first_token_duration", first_release_time - bind_time
                        )
                    elif output_index == 2 and first_release_time is not None:
                        self.metric_client.histogram_observe(
                            "lightllm_pd_master_first_decode_gap_duration", time.monotonic() - first_release_time
                        )
                        sample_handshake = False
                yield token_info

        return

    async def _wait_for_prefill_token_if_needed(
        self,
        req_status: "ReqStatus",
        request: Request,
        group_request_id: int,
        needs_prefill_first_token: bool,
        ready_kv_len: int,
        deferred: bool,
    ) -> int:
        if not needs_prefill_first_token:
            return ready_kv_len

        new_tokens = []
        prefill_metadata = decode_metadata = None
        p_seen = d_seen = None
        while True:
            await req_status.wait_to_ready()
            req_status.raise_if_error()
            if await request.is_disconnected():
                raise ClientDisconnected(
                    group_request_id=group_request_id,
                    reason="fetch_pd_stream decode period check network disconnected",
                )
            token_list = req_status.pop_all_tokens()
            if not token_list:
                continue

            if deferred:
                # P publishes only after source transfer completion. D echoes P's sampled
                # token with the real stop/length status; P used a one-token budget.
                for token in token_list:
                    metadata = token[2]
                    if token[3].is_error_finished():
                        req_status.put_tokens_to_front([token])
                        return ready_kv_len
                    if metadata.get("node_mode") == "prefill":
                        prefill_metadata = metadata
                        if self.audit_first_token and p_seen is None:
                            p_seen = time.monotonic()
                    else:
                        new_tokens.append(token)
                        if metadata.get("count_output_tokens") == 1:
                            decode_metadata = metadata
                            if self.audit_first_token and d_seen is None:
                                d_seen = time.monotonic()
                if decode_metadata is None:
                    continue

                # Decode echoes the real first sample after receiving KV and attention state.
                # Process the entire batch (including transfer errors) before releasing it.
                accounting = req_status.first_token_usage
                if (
                    prefill_metadata is None
                    and self.release_on_decode
                    and accounting is not None
                    and decode_metadata.get("node_mode") == "decode"
                ):
                    cache, total, image, audio = accounting
                    decode_metadata["input_usage"] = {
                        "input_text_tokens": total - image - audio,
                        "input_audio_tokens": audio,
                        "input_image_tokens": image,
                    }
                    if self.audit_first_token:
                        logger.info(f"pd_gate req={group_request_id} release=decode")
                    req_status.put_tokens_to_front(new_tokens)
                    return cache
                if prefill_metadata is not None:
                    if self.audit_first_token:
                        wait_ms = max(0.0, (p_seen - d_seen) * 1000)
                        usage = prefill_metadata.get("input_usage") or {}
                        valid = accounting is not None and (
                            accounting[0] == prefill_metadata.get("prompt_cache_len", 0)
                            and accounting[2] == usage.get("input_image_tokens")
                            and accounting[3] == usage.get("input_audio_tokens")
                            and accounting[1] - sum(accounting[2:]) == usage.get("input_text_tokens")
                        )
                        logger.info(f"pd_gate req={group_request_id} release=both wait_ms={wait_ms:.3f} valid={valid}")
                    if "input_usage" in prefill_metadata:
                        decode_metadata["input_usage"] = prefill_metadata["input_usage"]
                    req_status.put_tokens_to_front(new_tokens)
                    return prefill_metadata.get("prompt_cache_len", 0)
            else:
                new_tokens.extend(token_list)
                for token in token_list:
                    metadata = token[2]
                    if metadata.get("node_mode") == "prefill":
                        req_status.put_tokens_to_front(new_tokens)
                        return metadata.get("prompt_cache_len", 0)
                    if token[3].is_finished():
                        req_status.put_tokens_to_front(new_tokens)
                        return ready_kv_len

    async def _wait_to_token_package(
        self,
        p_node: PD_Client_Obj,
        d_node: PD_Client_Obj,
        start_time: float,
        prompt: str,
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
    ):
        if sampling_params.disable_prompt_cache:
            assert False, "pd mode dont support set disable_prompt_cache to True"

        out_token_counter = 0
        first_token_cost_ms = float("inf")
        prompt_cache_len = 0
        group_request_id = sampling_params.group_request_id
        unfinished_count = sampling_params.best_of
        is_first_token = True
        sub_req_id_to_mtp_accepted_token_num: Dict[int, int] = {}
        sub_req_id_to_mtp_verify_step_num: Dict[int, int] = {}

        try:
            async for sub_req_id, out_str, metadata, finish_status in self.fetch_pd_stream(
                p_node, d_node, prompt, sampling_params, multimodal_params, request
            ):
                prompt_tokens = metadata["prompt_tokens"]
                out_token_counter += 1
                prompt_cache_len = max(prompt_cache_len, metadata.get("prompt_cache_len", 0))
                sub_req_id_to_mtp_accepted_token_num[sub_req_id] = metadata.get("mtp_accepted_token_num", 0)
                sub_req_id_to_mtp_verify_step_num[sub_req_id] = metadata.get("mtp_verify_step_num", 0)
                if is_first_token:
                    first_token_cost_ms = (time.time() - start_time) * 1000
                    probe.mark(group_request_id, "master_first")
                    is_first_token = False
                    self.first_time_costs.add(first_token_cost_ms)

                self.latest_success_infer_time = time.time()
                yield sub_req_id, out_str, metadata, finish_status
                if finish_status.is_finished():
                    unfinished_count -= 1
                if unfinished_count == 0:
                    break

        finally:
            # 分段可能因 stop、容量切换或取消而提前关闭，已有输出也需要记录总结。
            if out_token_counter:
                total_cost_time_ms = (time.time() - start_time) * 1000
                mean_per_token_cost_time_ms = (total_cost_time_ms - first_token_cost_ms) / out_token_counter
                self.per_token_costs.add(mean_per_token_cost_time_ms)
                headers = request.headers if request is not None else {}
                x_request_id = headers.get("X-Request-Id", "")
                x_session_id = headers.get("X-Session-Id", "")
                prompt_cache_ratio = prompt_cache_len / max(prompt_tokens, 1)
                mtp_total_verify_steps = sum(sub_req_id_to_mtp_verify_step_num.values())
                if mtp_total_verify_steps <= 0:
                    mtp_total_verify_steps = out_token_counter - sum(sub_req_id_to_mtp_accepted_token_num.values())
                mtp_avg_token_per_step = out_token_counter / max(mtp_total_verify_steps, 1)
                format_start_time = datetime.datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
                logger.info(
                    f"X-Request-Id:{x_request_id} "
                    f"X-Session-Id:{x_session_id} start_time:{format_start_time} "
                    f"lightllm_req_id:{group_request_id} first_token_cost:{first_token_cost_ms}ms "
                    f"total_cost_time:{total_cost_time_ms}ms,out_token_counter:{out_token_counter} "
                    f"mean_per_token_cost_time: {mean_per_token_cost_time_ms}ms "
                    f"prompt_token_num:{prompt_tokens} "
                    f"prompt_cache_len:{prompt_cache_len} "
                    f"prompt_cache_ratio:{prompt_cache_ratio} "
                    f"mtp_avg_token_per_step:{mtp_avg_token_per_step} "
                )
                self.metric_client.histogram_observe("lightllm_request_inference_duration", total_cost_time_ms / 1000.0)
                self.metric_client.histogram_observe(
                    "lightllm_request_mean_time_per_token_duration", mean_per_token_cost_time_ms / 1000.0
                )
                self.metric_client.histogram_observe(
                    "lightllm_request_first_token_duration", first_token_cost_ms / 1000.0
                )
                self.metric_client.histogram_observe("lightllm_request_generated_tokens", out_token_counter)
                self.metric_client.histogram_observe("lightllm_request_mtp_avg_token_per_step", mtp_avg_token_per_step)
        return

    async def stop_request(self, request_id: int):
        """标记指定子请求停止，由生成循环恢复后 abort 当前分段并清理资源。"""
        self.active_req_ids.discard(request_id)

    async def abort(
        self, group_request_id, p_node: Optional[PD_Client_Obj] = None, d_node: Optional[PD_Client_Obj] = None
    ):
        logger.warning(f"aborted group_request_id {group_request_id}")

        try:
            req_status = self.req_id_to_out_inf[group_request_id]
            del self.req_id_to_out_inf[group_request_id]
            p_node = req_status.p_node
            d_node = req_status.d_node
        except:
            pass

        async def notify_node(node: Optional[PD_Client_Obj]):
            if node is None:
                return
            try:
                await node.send_control_message(pickle.dumps((ObjType.ABORT, group_request_id)))
            except BaseException:
                pass

        # HTTP request cancellation must not cancel an ABORT while it is waiting for
        # the node's websocket send lock. Keep independent tasks alive until both
        # nodes have received the cleanup message or their connections fail.
        notify_tasks = [asyncio.create_task(notify_node(node)) for node in (p_node, d_node) if node is not None]
        self._abort_notify_tasks.update(notify_tasks)
        for task in notify_tasks:
            task.add_done_callback(self._abort_notify_tasks.discard)

        if notify_tasks:
            await asyncio.gather(*(asyncio.shield(task) for task in notify_tasks))

        return

    async def remove_req(self, group_request_id):
        try:
            del self.req_id_to_out_inf[group_request_id]
        except:
            pass

    async def timer_log(self):
        while True:
            await asyncio.sleep(30)
            logger.info(
                f"pd_master_memory pid={os.getpid()} rss_bytes={psutil.Process().memory_info().rss} "
                f"running={self.running_request_count} inflight_segments={len(self.req_id_to_out_inf)} "
                f"media_requests={len(self._active_media)} media_slots_used={len(self._media_owners)} "
                f"preloaded_bytes={sum(mm.preloaded_bytes() for mm in self._active_media.values())} "
                f"preloaded_peak_bytes={self._media_bytes_peak} preloaded_total_bytes={self._media_bytes_total} "
                f"url_cache_bytes={URL_RESOURCE_POOL.total_bytes}"
            )
            self.first_time_costs.print_log("mean first cost")
            self.per_token_costs.print_log("mean per token cost")

    async def put_to_handle_queue(self, obj):
        await self.infos_queues.put(obj)

    async def handle_loop(self):
        self.infos_queues = AsyncQueue()
        asyncio.create_task(self.timer_log())
        event_loop = asyncio.get_running_loop()
        next_ingress_queue_metric_time = 0.0

        use_config_server = self.args.config_server_host and self.args.config_server_port

        if use_config_server:
            from lightllm.server.httpserver_for_pd_master.register_loop import register_loop

            asyncio.create_task(register_loop(self))
            asyncio.create_task(self.pd_manager.selector.run_metadata_sync())

        while True:
            await self.infos_queues.wait_to_ready()
            ingress_queue_duration = self.infos_queues.oldest_age()
            objs = await self.infos_queues.get_all_data()
            now = event_loop.time()
            if objs and now >= next_ingress_queue_metric_time:
                self.metric_client.histogram_observe(
                    "lightllm_pd_master_ingress_queue_duration", ingress_queue_duration
                )
                next_ingress_queue_metric_time = now + 1.0

            try:
                for obj in objs:
                    if obj[0] in (ObjType.TOKEN_PACKS, ObjType.TOKEN_PACKS_COMPACT):
                        token_list, node_load_info = obj[1], obj[2]
                        self.pd_manager.update_node_load_info(node_load_info)

                        compact_pack = obj[0] == ObjType.TOKEN_PACKS_COMPACT
                        for token_info in token_list:
                            if compact_pack:
                                sub_req_id, text, metadata, finish_status_value = unpack_pd_compact_token_info(
                                    token_info
                                )
                                finish_status = FinishStatus(finish_status_value)
                            else:
                                sub_req_id, text, metadata, finish_status = token_info
                            group_req_id = convert_sub_id_to_group_id(sub_req_id)
                            req_status: ReqStatus = self.req_id_to_out_inf.get(group_req_id)
                            if req_status is not None:
                                if req_status.awaiting_deferred_bind and finish_status.is_error_finished():
                                    await req_status.set_error(
                                        f"PD {metadata.get('node_mode')} finished with "
                                        f"{finish_status.get_finish_reason()} before decode binding"
                                    )
                                else:
                                    req_status.append_token((sub_req_id, text, metadata, finish_status))
                    elif obj[0] == ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS:
                        _, group_req_id, prompt_ids = obj
                        try:
                            req_status: ReqStatus = self.req_id_to_out_inf[group_req_id]
                            req_status.prefill_prompt_ids_event.prompt_ids = prompt_ids
                            req_status.prefill_prompt_ids_event.set()
                        except:
                            logger.error(
                                f"PD_UPLOAD_PREFILL_PROMPT_IDS fail find req status for group_req_id: {group_req_id}"
                            )
                    elif obj[0] == ObjType.PD_UPLOAD_GENERATE_ERROR:
                        _, group_req_id, error_info = obj
                        logger.error(
                            f"received PD node generate error, group_req_id: {group_req_id}, error: {error_info}"
                        )
                        req_status = self.req_id_to_out_inf.get(group_req_id)
                        if req_status is None:
                            logger.error(
                                f"PD_UPLOAD_GENERATE_ERROR fail find req status for group_req_id: {group_req_id}"
                            )
                        else:
                            await req_status.set_error(error_info)
                    elif obj[0] == ObjType.PD_UPLOAD_SERVER_BUSY:
                        _, group_req_id, error_info = obj
                        logger.warning(
                            f"received PD node server busy, group_req_id: {group_req_id}, reason: {error_info}"
                        )
                        req_status = self.req_id_to_out_inf.get(group_req_id)
                        if req_status is None:
                            logger.error(f"PD_UPLOAD_SERVER_BUSY fail find req status for group_req_id: {group_req_id}")
                        else:
                            await req_status.set_error(error_info, is_server_busy=True)
                    else:
                        logger.error(f"recevie error obj {obj}")
            except BaseException as e:
                logger.exception(str(e))
            finally:
                # Do not retain the last batch (including prompt IDs) while idle.
                objs = obj = prompt_ids = req_status = None
        return


class ReqStatus:
    def __init__(self, req_id, p_node, d_node, *, awaiting_deferred_bind=False) -> None:
        self.req_id = req_id
        self.awaiting_deferred_bind = awaiting_deferred_bind
        self.event = asyncio.Event()
        self.up_status_event = asyncio.Event()
        self.allocation_ready_event = asyncio.Event()
        self.first_token_usage = None
        self.prefill_prompt_ids_event = asyncio.Event()
        self.out_token_info_list: List[Tuple[int, str, dict, FinishStatus]] = []
        self.oldest_token_time = None
        self.p_node: PD_Client_Obj = p_node
        self.d_node: PD_Client_Obj = d_node
        self.error_info: Optional[str] = None
        self.is_server_busy = False

    async def wait_to_ready(self):
        try:
            await asyncio.wait_for(self.event.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass

    async def set_error(self, error_info: str, is_server_busy: bool = False):
        # handle_loop and request consumers run on the same event loop.
        self.error_info = error_info
        self.is_server_busy = is_server_busy
        self.event.set()
        self.up_status_event.set()
        self.allocation_ready_event.set()
        self.prefill_prompt_ids_event.set()

    def raise_if_error(self):
        if self.error_info is not None:
            if self.is_server_busy:
                raise ServerBusyError(self.error_info)
            if self.error_info.startswith("InvalidRequestError: "):
                raise InvalidRequestError(self.error_info.removeprefix("InvalidRequestError: "))
            logger.error(
                f"group_request_id: {self.req_id} detected PD node generate error, "
                f"raise exception to end the request flow early: {self.error_info}"
            )
            raise RuntimeError(f"PD node generate failed: {self.error_info}")

    def append_token(self, token_info: Tuple[int, str, dict, FinishStatus]):
        # TOKEN_PACKS handling and fetch_pd_stream run on the same event loop. Keeping
        # the mutation free of awaits makes the empty -> ready transition atomic.
        was_empty = not self.out_token_info_list
        self.out_token_info_list.append(token_info)
        if was_empty:
            self.oldest_token_time = time.monotonic()
            self.event.set()

    def oldest_age(self):
        if self.oldest_token_time is None:
            return 0.0
        return time.monotonic() - self.oldest_token_time

    def pop_all_tokens(self):
        self.event.clear()
        ans = self.out_token_info_list
        self.out_token_info_list = []
        self.oldest_token_time = None
        return ans

    def put_tokens_to_front(self, token_list: List[Tuple[int, str, dict, FinishStatus]]):
        if not token_list:
            return

        was_empty = not self.out_token_info_list
        self.out_token_info_list = token_list + self.out_token_info_list
        if was_empty:
            self.oldest_token_time = time.monotonic()
        self.event.set()


class PDManager:
    def __init__(self, args: StartArgs):
        self.args: StartArgs = args
        self.prefill_nodes: List[PD_Client_Obj] = []
        self.decode_nodes: List[PD_Client_Obj] = []
        self.url_to_pd_nodes: Dict[str, PD_Client_Obj] = {}
        self.selector = create_selector(args.select_p_d_node_strategy, self)
        return

    def is_pd_nodes_ready(self):
        prefill_node_count = len(self.prefill_nodes)
        decode_node_count = len(self.decode_nodes)
        if self.args.pd_master_mode == "elastic":
            return prefill_node_count >= 1 and decode_node_count >= 1

        # pd_master_mode="1p1d" 等固定拓扑配置中的 P 数量表示 prefill 服务数。
        # 例如一个 P 服务开启 DP 拆分后注册了 4 条连接，仍应计为 1 个 P 服务，
        # 因此按 client_ip_port 去重，避免将其计为 4 个 P 而导致就绪检查失败。
        prefill_node_count = len({node.client_ip_port for node in self.prefill_nodes})
        try:
            expected_prefill_node_count, expected_decode_node_count = (
                int(node_count) for node_count in self.args.pd_master_mode[:-1].split("p")
            )
            is_ready = (
                prefill_node_count == expected_prefill_node_count and decode_node_count == expected_decode_node_count
            )
            if not is_ready:
                logger.warning(
                    f"PD nodes are not ready: current_prefill={prefill_node_count}, "
                    f"expected_prefill={expected_prefill_node_count}, current_decode={decode_node_count}, "
                    f"expected_decode={expected_decode_node_count}"
                )
            return is_ready
        except ValueError:
            logger.warning(
                f"invalid pd_master_mode={self.args.pd_master_mode!r}; expected 'elastic' or a fixed topology "
                "such as '2p4d'"
            )
            return False

    async def check_pd_nodes_health(self):
        pd_nodes = [*self.prefill_nodes, *self.decode_nodes]
        if not pd_nodes:
            return True

        async with httpx.AsyncClient(timeout=8, trust_env=False) as client:
            results = await asyncio.gather(
                *(client.get(f"http://{node.client_ip_port}/health") for node in pd_nodes),
                return_exceptions=True,
            )

        for node, result in zip(pd_nodes, results):
            if isinstance(result, BaseException):
                logger.warning(f"PD {node.mode} node {node.client_ip_port} health check failed: {str(result)}")
                return False
            if result.status_code != 200:
                logger.warning(
                    f"PD {node.mode} node {node.client_ip_port} health check returned HTTP {result.status_code}"
                )
                return False

        return True

    def register_pd(self, pd_info_json, websocket):
        pd_client = PD_Client_Obj(**pd_info_json)
        args = pd_client.start_args
        deferred = self.args.pd_decode_allocation_policy != "early"
        node_deferred = args.get("pd_decode_allocation_policy", "early") != "early"
        # A shared P/D pool must acquire resources in the same order for every master.
        shared_pool = args.get("config_server_host") is not None and args.get("config_server_port") is not None
        if (shared_pool or node_deferred) and deferred != node_deferred:
            raise ValueError("PD master and shared nodes must agree on early or deferred allocation")
        if deferred:
            if "pd_decode_allocation_policy" not in args or args["pd_trans_mode"] != "nixl":
                raise ValueError("Deferred decode allocation requires nodes with late-binding NIXL support")
            if pd_client.mode == "prefill" and args["dp"] == 1 and args["nnodes"] > 1:
                raise ValueError("Deferred decode allocation cannot forward bindings across multi-node pure TP")
        client_max_req_total_len = pd_client.start_args["max_req_total_len"]
        if client_max_req_total_len != self.args.max_req_total_len:
            logger.error(
                f"client dont has same max_req_total_len params, but pd master is {self.args.max_req_total_len}"
                f"client is {client_max_req_total_len}"
                f"client info {pd_info_json}"
            )
            assert False

        if pd_client.mode == "prefill":
            for arg_name in ("max_image_pixels", "disable_image_resize"):
                master_value = getattr(self.args, arg_name)
                client_value = pd_client.start_args.get(arg_name)
                if client_value != master_value:
                    error_info = (
                        f"prefill client must use the same {arg_name} as pd master: "
                        f"master={master_value}, client={client_value}, client info={pd_info_json}"
                    )
                    logger.error(error_info)
                    raise ValueError(error_info)

        pd_client.websocket = websocket
        self.url_to_pd_nodes[pd_client.connection_key] = pd_client

        if pd_client.mode == "prefill":
            self.prefill_nodes = [e for e in self.prefill_nodes if e.connection_key != pd_client.connection_key]
            self.prefill_nodes.append(pd_client)
        elif pd_client.mode == "decode":
            self.decode_nodes = [e for e in self.decode_nodes if e.connection_key != pd_client.connection_key]
            self.decode_nodes.append(pd_client)
        else:
            assert False, f"mode must in ['prefill', 'decode'], but get {pd_client.mode}"

        self.selector.update_nodes(self.prefill_nodes, self.decode_nodes)

        logger.info(f"mode: {pd_client.mode} url: {pd_client.client_ip_port} registed")
        return pd_client

    def remove_pd(self, pd_client: PD_Client_Obj):
        # A closing connection must not remove a newer registration at the same address.
        pd_client.websocket = None
        if self.url_to_pd_nodes.get(pd_client.connection_key) is not pd_client:
            return

        self.url_to_pd_nodes.pop(pd_client.connection_key)
        self.prefill_nodes = [e for e in self.prefill_nodes if e.connection_key != pd_client.connection_key]
        self.decode_nodes = [e for e in self.decode_nodes if e.connection_key != pd_client.connection_key]

        self.selector.update_nodes(self.prefill_nodes, self.decode_nodes)

        logger.info(f"mode: {pd_client.mode} url: {pd_client.client_ip_port} dp_index: {pd_client.dp_index} removed")
        return

    def update_transfer_availability(self, pd_client: PD_Client_Obj, available: bool):
        # A delayed heartbeat from an old connection must not change its replacement.
        if self.url_to_pd_nodes.get(pd_client.connection_key) is not pd_client:
            return
        if pd_client.run_status.transfer_available == available:
            return
        pd_client.run_status.transfer_available = available
        self.selector.update_nodes(self.prefill_nodes, self.decode_nodes)
        logger.warning(f"PD {pd_client.connection_key} transfer availability changed: {available}")

    def update_node_load_info(self, load_info: Optional[dict]):
        """更新节点负载信息
        load_info: 节点负载信息字典，内容格式如下，可以为 None
        {
        "total_token_usage_rate": xxxx,
        "connection_key": xxxx,
        }
        """
        try:
            if load_info is None:
                return
            connection_key = load_info["connection_key"]
            total_token_usage_rate = load_info["total_token_usage_rate"]
            pd_client = self.url_to_pd_nodes.get(connection_key)
            pd_client.run_status.total_token_usage_rate = total_token_usage_rate
        except BaseException as e:
            logger.warning(f"udpate node load info failed, load_info: {load_info} error: {str(e)}")
        return

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        if not self.prefill_nodes or not self.decode_nodes:
            raise ServerBusyError(
                "PD nodes unavailable: "
                f"registered_prefill={len(self.prefill_nodes)}, registered_decode={len(self.decode_nodes)}",
                status_code=503,
            )
        if prefetched_cache is not None:
            return await self.selector.select_p_d_node(prompt, sampling_params, multimodal_params, prefetched_cache)
        return await self.selector.select_p_d_node(prompt, sampling_params, multimodal_params)
