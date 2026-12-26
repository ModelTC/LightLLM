from collections import deque
import sys
import os
import asyncio
import inspect
import uvloop
import time
import datetime
import ujson as json
import pickle
import anyio
import httpx
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from contextvars import copy_context

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
from typing import Union, List, Tuple, Dict, Optional
from lightllm.server.core.objs import FinishStatus
from ..pd_io_struct import PD_Client_Obj, PDUpKVStatus, ObjType
from lightllm.server.core.objs import SamplingParams, StartArgs
from ..multimodal_params import MultimodalParams
from ..tokenizer import get_tokenizer
from ..httpserver.req_id_generator_client import ReqIDGenerator
from ..httpserver.req_id_generator_server import convert_sub_id_to_group_id
from fastapi import Request
from lightllm.utils.log_utils import LogThrottle, init_logger
from lightllm.server.metrics.manager import MetricClient
from lightllm.server.router.dynamic_prompt.shared_arr import SharedArray
from lightllm.utils.statics_utils import MovingAverage
from lightllm.server.httpserver.manager import (
    AsyncQueue,
    _parse_skip_output_logprobs_env,
    needs_output_logprobs_metadata,
)
from lightllm.server.httpserver.stop_seq_match import wrap_stop_match_stream
from lightllm.server.httpserver.grammar import create_output_grammar_compiler
from lightllm.utils.error_utils import ClientDisconnected, InvalidRequestError, RequestStopped, ServerBusyError
from lightllm.utils.envs_utils import (
    get_lightllm_websocket_max_message_size,
    get_pd_cache_high_priority_max_age_seconds,
    get_pd_cache_high_priority_min_prompt_tokens,
    get_pd_master_tokenizer_threads,
    get_pd_node_busy_retry_timeout_seconds,
    get_pd_node_continuation_resource_wait_timeout_seconds,
    get_pd_node_resource_wait_timeout_seconds,
)
from lightllm.utils.shm_port_args import get_shm_port_args
from lightllm.utils.websocket_utils import websocket_message_exceeds_limit
from .async_utils import await_cancellation_safe
from .pd_normal_master import HttpPdNormalManagerHelper
from .pd_pf_master import HttpPdPrefillFirstManagerHelper
from .pd_selector import PDSelectionExtraInfo, create_selector

logger = init_logger(__name__)


def _consume_background_task_exception(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    try:
        exc = task.exception()
    except Exception:
        return
    if exc is not None:
        logger.debug("Background prompt cache reserve task failed: %s: %s", type(exc).__name__, exc)


class HttpServerManagerForPDMaster(HttpPdNormalManagerHelper, HttpPdPrefillFirstManagerHelper, object):
    def __init__(
        self,
        args: StartArgs,
    ):
        self.args = args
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
        # 本 worker 最近一次从空闲进入忙碌状态的单调时间戳，用于计算新请求到达后的健康检查宽限期。
        # 仅保存在本地进程，避免其他空闲 worker 刚接收请求就刷新共享的全局推理进度，掩盖已卡死 worker 的超时。
        self._busy_since = time.monotonic()
        # 同一服务的 worker 共享 P/D。每个进程只写自己的槽，探活时再取最大值，
        # 避免逐 token 加锁或多个 worker 用旧时间覆盖新进度；单 worker 也统一走共享数组。
        self._worker_index = int(os.environ["LIGHTLLM_PD_MASTER_WORKER_INDEX"]) if args.httpserver_workers > 1 else 0
        self._worker_success_times = SharedArray("pd_master_success_times", (args.httpserver_workers,), np.float64)
        self.running_request_count = 0
        # 限流开关只在 PD Master 生效；P/D 节点不读取本地开关或超时配置，只执行 Master 下发的值。
        self.enable_pd_node_self_request_limit = not args.disable_pd_node_self_request_limit
        self.pd_node_resource_wait_timeout_seconds = get_pd_node_resource_wait_timeout_seconds()
        self.pd_node_continuation_resource_wait_timeout_seconds = (
            get_pd_node_continuation_resource_wait_timeout_seconds()
        )
        self.pd_node_busy_retry_timeout_seconds = get_pd_node_busy_retry_timeout_seconds()
        from .pd_normal_master import get_pd_prefill_prompt_ids_timeout_secs

        # Validate PD prefill prompt-ids timeout env configuration at startup.
        self.pd_prefill_prompt_ids_timeout_seconds = get_pd_prefill_prompt_ids_timeout_secs()
        self.pd_cache_high_priority_max_age_seconds = get_pd_cache_high_priority_max_age_seconds()
        self.pd_cache_high_priority_min_prompt_tokens = get_pd_cache_high_priority_min_prompt_tokens()
        self.disable_pd_cache_high_priority = args.disable_pd_cache_high_priority
        self.enable_pd_cache_inflight_reserve = os.getenv("LIGHTLLM_PD_CACHE_INFLIGHT_RESERVE", "0").strip() == "1"
        self.pd_cache_inflight_min_chars = max(
            1, int(os.getenv("LIGHTLLM_PD_CACHE_INFLIGHT_MIN_CHARS", "16384") or "16384")
        )
        self.pd_cache_inflight_ttl_s = max(
            1.0, float(os.getenv("LIGHTLLM_PD_CACHE_INFLIGHT_TTL_S", "45.0") or "45.0")
        )
        self.pd_cache_inflight_max_hit_rate = min(
            1.0, max(0.0, float(os.getenv("LIGHTLLM_PD_CACHE_INFLIGHT_MAX_HIT_RATE", "0.95") or "0.95"))
        )
        self.enable_pd_master_pretokenize_to_prefill = (
            os.getenv("LIGHTLLM_PD_MASTER_PRETOKENIZE_TO_PREFILL", "1").strip() != "0"
        )

        self.tokenizer = get_tokenizer(args.model_dir, args.tokenizer_mode, trust_remote_code=args.trust_remote_code)
        self.output_grammar_compiler = create_output_grammar_compiler(args, self.tokenizer)

        self.first_time_costs = MovingAverage()
        self.per_token_costs = MovingAverage()
        self._skip_output_logprobs_override = _parse_skip_output_logprobs_env()
        from lightllm.utils.gc_utils import configure_process_gc

        configure_process_gc(process_label="pd_master", default_threshold=(50000, 20, 20))
        return

    def get_real_supported_max_req_total_len(self):
        # HttpServerManager.generate 会借用 _check_and_repair_length(self, ...)，其中会调用本方法。
        # PD master 无本地 token 池 shm 计数；上限与启动参数及子节点对齐的 max_req_total_len 一致。
        return self.max_req_total_len

    @property
    def latest_success_infer_time(self) -> float:
        return float(self._worker_success_times.arr.max())

    def _record_inference_progress(self, finish_status: FinishStatus) -> None:
        # 失败、取消和 Decode 容量不足的分段标记都不代表实际产出了 token。
        if finish_status.is_error_finished() or finish_status.is_finished_pd_decode_capacity():
            return
        self._worker_success_times.arr[self._worker_index] = time.monotonic()

    def is_healthy(self):
        # 只要本地从空闲转忙的宽限期或全局最近产出 token 时间仍在 health_timeout 内，即判定健康。
        time_since_last_success = time.monotonic() - max(self._busy_since, self.latest_success_infer_time)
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

    async def remove_pd(self, pd_client: PD_Client_Obj, websocket=None):
        self.pd_manager.remove_pd(pd_client=pd_client, websocket=websocket)
        if websocket is None:
            return
        for req_status in tuple(self.req_id_to_out_inf.values()):
            if websocket in (req_status.p_websocket, req_status.d_websocket):
                await req_status.set_error(f"PD {pd_client.mode} node {pd_client.client_ip_port} disconnected")
        return

    async def update_req_status(self, upkv_status: PDUpKVStatus):
        try:
            group_request_id = convert_sub_id_to_group_id(upkv_status.group_request_id)
            up_status_event = self.req_id_to_out_inf[group_request_id].up_status_event
            up_status_event.upkv_status = upkv_status
            up_status_event.set()
        except:
            pass
        return

    def _get_tokenizer_pool(self) -> ThreadPoolExecutor:
        pool = getattr(self, "_tokenizer_pool", None)
        if pool is None:
            pool = ThreadPoolExecutor(
                max_workers=get_pd_master_tokenizer_threads(),
                thread_name_prefix="pd-tokenizer",
            )
            self._tokenizer_pool = pool
        return pool

    async def _async_count_tokens(
        self, prompt: str, multimodal_params: MultimodalParams, sampling_params: SamplingParams
    ) -> int:
        return await asyncio.get_running_loop().run_in_executor(
            self._get_tokenizer_pool(), copy_context().run, self.tokens, prompt, multimodal_params, sampling_params
        )

    def _encode_prompt_with_ids(self, prompt, multimodal_params, sampling_params: SamplingParams, kwargs=None):
        """Tokenize once on PD Master and return (total_token_num, pretokenized_ids_or_None).

        Preserves compatibility with tests/callers that monkeypatch ``self.tokens`` directly.
        For pure-text requests (no images/audios), returns the ``list[int]`` token IDs so the
        first PD segment can send pretokenized IDs to Prefill and skip double BPE tokenization.
        """
        if "tokens" in self.__dict__:
            return self.tokens(prompt, multimodal_params, sampling_params, kwargs=kwargs), None
        encode_kwargs = {"add_special_tokens": sampling_params.add_special_tokens, **(kwargs or {})}
        prompt_ids = self.tokenizer.encode(prompt, None, **encode_kwargs)
        image_tokens = 0
        audio_tokens = 0
        audio_count = 0
        has_mm = False
        if multimodal_params is not None:
            for img in multimodal_params.images:
                has_mm = True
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
                has_mm = True
                audio_count += 1
                self.tokenizer.init_audioitem_extral_params(audio, multimodal_params, sampling_params)
                audio_tokens += self.tokenizer.get_audio_token_length(audio)
        # Image boundaries are already in prompt_ids; expansion only inserts image tokens.
        total_tokens = len(prompt_ids) + image_tokens + audio_tokens + audio_count
        max_prompt_chars = getattr(self, "max_req_total_len", 0) * 8
        if (
            getattr(self, "enable_pd_master_pretokenize_to_prefill", True)
            and not has_mm
            and isinstance(prompt_ids, list)
            and (max_prompt_chars <= 0 or len(prompt) <= max_prompt_chars)
        ):
            return total_tokens, prompt_ids
        return total_tokens, None

    def tokens(self, prompt, multimodal_params, sampling_params: SamplingParams, kwargs=None):
        return self._encode_prompt_with_ids(prompt, multimodal_params, sampling_params, kwargs=kwargs)[0]

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        if prefetched_cache is not None:
            return await self.pd_manager.select_p_d_node(
                prompt,
                sampling_params,
                multimodal_params,
                input_token_num=input_token_num,
                prefetched_cache=prefetched_cache,
            )
        return await self.pd_manager.select_p_d_node(
            prompt, sampling_params, multimodal_params, input_token_num=input_token_num
        )

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        if not hasattr(self.pd_manager, "select_decode_node"):
            _, d_node, _ = await self.select_p_d_node(
                prompt=prompt,
                sampling_params=sampling_params,
                multimodal_params=multimodal_params,
            )
            return d_node
        return await self.pd_manager.select_decode_node(
            prompt, sampling_params, multimodal_params, input_token_num=input_token_num
        )

    async def _wait_for_pd_master_request_slot(self) -> None:
        """PD Master 请求准入的预留接口，当前不执行限流。"""
        return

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
            # 空闲后首个请求的宽限期只对本 worker 生效，接收请求本身不能算全局推理进度。
            self._busy_since = time.monotonic()
        try:
            generator = self._generate_choices(prompt, sampling_params, multimodal_params, request)
            async with aclosing(generator):
                async for result in generator:
                    yield result
        finally:
            self.running_request_count -= 1

    async def _generate_choices(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
    ):
        assert isinstance(prompt, str), "prompt must be str"
        start_time = time.time()
        verify_limits = getattr(multimodal_params, "verify_resource_limits", None)
        if callable(verify_limits):
            verify_limits()
        await multimodal_params.verify_and_preload(request)
        # 计算输入的 input_token_num, 进行校验，如果输入+输出参数设置太长，则将
        # sampling_params 的参数进行修正。同时复用本次分词结果，避免 Prefill 侧重复 BPE 分词。
        input_token_num, pretokenized_prompt_ids = await asyncio.get_running_loop().run_in_executor(
            self._get_tokenizer_pool(),
            copy_context().run,
            self._encode_prompt_with_ids,
            prompt,
            multimodal_params,
            sampling_params,
        )
        # Length validation only checks emptiness and len(); no token list is needed.
        fake_prompt_ids = range(input_token_num)
        from lightllm.server.httpserver.manager import HttpServerManager

        await HttpServerManager._check_and_repair_length(
            self, prompt_ids=fake_prompt_ids, sampling_params=sampling_params
        )

        origin_sampling_params = SamplingParams.from_buffer_copy(sampling_params)
        origin_sampling_params.skip_output_logprobs_metadata = not needs_output_logprobs_metadata(
            sampling_params,
            request,
            override=getattr(self, "_skip_output_logprobs_override", None),
        )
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
                    pretokenized_prompt_ids=pretokenized_prompt_ids,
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
        pretokenized_prompt_ids: Optional[List[int]] = None,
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
                    pretokenized_prompt_ids=pretokenized_prompt_ids,
                )
                async with aclosing(generator):
                    async for result in generator:
                        has_yielded_result = True
                        yield result
                return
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
        pretokenized_prompt_ids: Optional[List[int]] = None,
    ):
        """执行一次完整的单 choice 生成尝试。

        本函数负责选择 P/D 节点、执行所有分段生成，以及在结束或异常时清理请求和节点负载；
        它不处理重试。若节点返回 ``ServerBusyError``，异常会在本次清理完成后交给
        ``_generate_one``，由外层决定是否重新选择节点并发起下一次尝试。
        """
        block_group_request_id = origin_request_id
        claimed = ()
        p_node = None
        d_node = None
        pending_prefill_load_chars = None
        pending_prefill_is_long = False
        active_decode_load_tokens = None
        pending_add_p_task: Optional[asyncio.Task] = None
        pending_add_d_task: Optional[asyncio.Task] = None
        local_inflight_reserve_token = None
        inflight_reserve_task: Optional[asyncio.Task] = None
        inflight_committed = False
        post_t1_tasks: List[asyncio.Task] = []
        decode_nodes = getattr(self.pd_manager, "decode_nodes", None)
        single_decode_node = decode_nodes is not None and len(decode_nodes) == 1
        track_decode_load = (
            not single_decode_node
            and getattr(self.pd_manager.selector, "tracks_decode_load", lambda: False)()
        )
        self.active_req_ids.add(origin_request_id)

        try:
            remaining_max_new_tokens = origin_sampling_params.max_new_tokens
            # cache-aware 会在读取共享统计和写入预占之间发生多次 await。同一 worker
            # 内若不串行化，突发请求可能全部依据同一份旧快照选中同一 P 节点。
            # 该锁只约束本 worker 的首次选点和预占，不覆盖后续网络转发与推理。
            select_t0 = time.perf_counter()
            prefetch_fn = getattr(self.pd_manager.selector, "prefetch_prompt_cache", None)
            prefetched_cache = await prefetch_fn(prompt) if inspect.iscoroutinefunction(prefetch_fn) else None
            cached_sampled_key = (
                prefetched_cache[2]
                if isinstance(prefetched_cache, tuple) and len(prefetched_cache) == 3
                else None
            )
            cluster_router = getattr(self.pd_manager.selector, "cluster_router", None)
            cluster_miss = False
            if (cluster_router and cached_sampled_key is not None and pretokenized_prompt_ids is not None
                    and not getattr(origin_sampling_params, "disable_prompt_cache", False)):
                prefetched_cache, cluster_miss = await cluster_router.lookup(
                    pretokenized_prompt_ids, getattr(request, "headers", {}), prefetched_cache
                )
            should_reserve_inflight = False
            async with self.pd_manager.selector.selection_lock:
                pass_input_token_num = track_decode_load or bool(
                    getattr(self.pd_manager.selector, "accepts_input_token_num", False)
                )
                if pass_input_token_num:
                    p_node, d_node, selection_extra_info = await self.select_p_d_node(
                        prompt,
                        origin_sampling_params,
                        multimodal_params,
                        input_token_num=input_token_num,
                        prefetched_cache=prefetched_cache,
                    )
                else:
                    p_node, d_node, selection_extra_info = await self.select_p_d_node(
                        prompt,
                        origin_sampling_params,
                        multimodal_params,
                        prefetched_cache=prefetched_cache,
                    )
                if not p_node or not d_node:
                    logger.error(f"{origin_request_id}: No p_node or d_node found")
                    raise Exception(f"{origin_request_id}: No p_node or d_node found")
                if getattr(self.pd_manager, "elastic_controller", None):
                    claimed = (p_node, d_node)
                    for node in claimed:
                        node.role_claims = getattr(node, "role_claims", 0) + 1

                if selection_extra_info.effective_prefill_load_chars is not None:
                    prefill_load_chars = selection_extra_info.effective_prefill_load_chars
                else:
                    prefill_load_chars = len(prompt)
                    if (
                        os.getenv("LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST") == "1"
                        and selection_extra_info.estimated_cache_hit_rate > 0.0
                    ):
                        clamped_hit = min(max(selection_extra_info.estimated_cache_hit_rate, 0.0), 1.0)
                        prefill_load_chars = max(1, int(len(prompt) * (1.0 - clamped_hit)))
                if selection_extra_info.is_long_prefill:
                    p_node.dispatched_long_req_num += 1
                    pending_prefill_is_long = True
                if track_decode_load and not getattr(getattr(self, "args", None), "pd_prefill_first", False):
                    decode_load_tokens = max(
                        1,
                        int(input_token_num)
                        if input_token_num and input_token_num > 0
                        else (len(prompt) if isinstance(prompt, list) else max(1, len(prompt) // 3)),
                    )
                    add_p_task = self._track_bg_task(
                        self.pd_node_stats.add_dispatched_info(
                            p_node=p_node, chars=prefill_load_chars, req_num=1
                        )
                    )
                    add_d_task = self._track_bg_task(
                        self.pd_node_stats.add_dispatched_info(
                            p_node=d_node, chars=decode_load_tokens, req_num=1
                        )
                    )
                    pending_add_p_task = add_p_task
                    pending_add_d_task = add_d_task
                    pending_prefill_load_chars = prefill_load_chars
                    active_decode_load_tokens = decode_load_tokens
                    add_results = await asyncio.gather(
                        asyncio.shield(add_p_task),
                        asyncio.shield(add_d_task),
                        return_exceptions=True,
                    )
                    pending_add_p_task = None
                    pending_add_d_task = None
                    if isinstance(add_results[0], BaseException):
                        pending_prefill_load_chars = None
                    if isinstance(add_results[1], BaseException):
                        active_decode_load_tokens = None
                    for res in add_results:
                        if isinstance(res, BaseException):
                            raise res
                else:
                    add_p_task = self._track_bg_task(
                        self.pd_node_stats.add_dispatched_info(
                            p_node=p_node, chars=prefill_load_chars, req_num=1
                        )
                    )
                    pending_add_p_task = add_p_task
                    pending_prefill_load_chars = prefill_load_chars
                    try:
                        await asyncio.shield(add_p_task)
                    except BaseException as exc:
                        if not isinstance(exc, asyncio.CancelledError):
                            pending_prefill_load_chars = None
                            pending_add_p_task = None
                        raise
                    pending_add_p_task = None

                should_reserve_inflight = (
                    getattr(self, "enable_pd_cache_inflight_reserve", False)
                    and not isinstance(prompt, list)
                    and len(prompt) >= getattr(self, "pd_cache_inflight_min_chars", 16384)
                    and selection_extra_info.estimated_cache_hit_rate
                    < getattr(self, "pd_cache_inflight_max_hit_rate", 0.85)
                )
                if should_reserve_inflight:
                    # Record synchronously inside selection_lock in the worker-local fast table so
                    # concurrent same-worker requests coalesce immediately with zero race window.
                    reserve_local_fn = getattr(self.pd_manager.selector, "reserve_local_inflight_cache", None)
                    if callable(reserve_local_fn):
                        if cached_sampled_key is not None:
                            local_tok = reserve_local_fn(
                                prompt,
                                p_node,
                                ttl_s=getattr(self, "pd_cache_inflight_ttl_s", 45.0),
                                sampled_key=cached_sampled_key,
                            )
                        else:
                            local_tok = reserve_local_fn(
                                prompt, p_node, ttl_s=getattr(self, "pd_cache_inflight_ttl_s", 45.0)
                            )
                        if isinstance(local_tok, float) and local_tok < 0.0:
                            local_inflight_reserve_token = local_tok

            if should_reserve_inflight:
                # Propagate the speculative reservation to the shared prompt cache tree off the
                # select_ms / prefill-dispatch critical path.
                reserve_kwargs = (
                    {"sampled_key": cached_sampled_key} if cached_sampled_key is not None else {}
                )
                inflight_reserve_task = asyncio.create_task(
                    self.pd_manager.selector.reserve_prompt_cache(
                        prompt,
                        p_node,
                        ttl_s=getattr(self, "pd_cache_inflight_ttl_s", 45.0),
                        **reserve_kwargs,
                    )
                )
                inflight_reserve_task.add_done_callback(_consume_background_task_exception)

            select_ms = (time.perf_counter() - select_t0) * 1000.0
            cache_rpc_ms = float(getattr(selection_extra_info, "cache_rpc_ms", 0.0) or 0.0)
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
                sampling_params.pd_cluster_l2_miss = cluster_miss and segment_index == 0
                block_group_request_id = self.id_gen.generate_id()
                sampling_params.group_request_id = block_group_request_id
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
                # Preserve SegmentedPrompt subclass on segment 0 so fallback encoding
                # stays bit-identical with master-side _encode_prompt_with_ids.
                block_prompt = prompt if not history_gen_token_strs else (prompt + "".join(history_gen_token_strs))
                if segment_index > 0:
                    pending_prefill_load_chars = len(block_prompt)
                    await self.pd_node_stats.add_dispatched_info(
                        p_node=p_node, chars=pending_prefill_load_chars, req_num=1
                    )
                sampling_params.constraint_out_params.pd_previous_output_len = 0
                if history_gen_token_strs and sampling_params.constraint_out_params.has_constraint():
                    block_token_num = await self._async_count_tokens(block_prompt, multimodal_params, sampling_params)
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
                dispatch_prompt: Union[str, List[int]] = block_prompt
                if (
                    segment_index == 0
                    and pretokenized_prompt_ids is not None
                    and getattr(self, "enable_pd_master_pretokenize_to_prefill", True)
                    and (
                        multimodal_params is None
                        or (not multimodal_params.images and not multimodal_params.audios)
                    )
                ):
                    # Forward pretokenized IDs for pure-text requests when model_dir and
                    # tokenizer_mode match. When Prefill has enable_multimodal=True, require
                    # BOTH master tokenizer parity and explicit Prefill capability advertisement
                    # plus explicit matching model_dir so rolling upgrades and tag-validating
                    # multimodal tokenizers (e.g. Gemma3/InternVL/Qwen2VL) always get raw text.
                    p_start_args = getattr(p_node, "start_args", None) or {}
                    master_args = getattr(self, "args", None)
                    master_model_dir = getattr(master_args, "model_dir", None)
                    p_model_dir = p_start_args.get("model_dir")
                    master_tokenizer_mode = getattr(master_args, "tokenizer_mode", None)
                    p_tokenizer_mode = p_start_args.get("tokenizer_mode")
                    p_is_mm = bool(p_start_args.get("enable_multimodal", False))
                    if p_is_mm:
                        p_mm_forward_ok = (
                            p_node.all_connections_support("pd_prefill_supports_pure_text_pretokenized_forward")
                            if hasattr(p_node, "all_connections_support")
                            else bool(p_start_args.get("pd_prefill_supports_pure_text_pretokenized_forward", False))
                        )
                        mm_prefill_safe = bool(
                            getattr(self.tokenizer, "supports_pure_text_pretokenized_forward", False)
                        ) and p_mm_forward_ok
                        model_dir_match = bool(p_model_dir and master_model_dir and p_model_dir == master_model_dir)
                    else:
                        mm_prefill_safe = True
                        model_dir_match = not p_model_dir or not master_model_dir or p_model_dir == master_model_dir
                    if (
                        mm_prefill_safe
                        and model_dir_match
                        and (
                            not p_tokenizer_mode
                            or not master_tokenizer_mode
                            or p_tokenizer_mode == master_tokenizer_mode
                        )
                    ):
                        dispatch_prompt = pretokenized_prompt_ids
                results_generator = self._wait_to_token_package(
                    p_node,
                    d_node,
                    start_time,
                    dispatch_prompt,
                    sampling_params,
                    multimodal_params,
                    request,
                    origin_request_id,
                    select_ms=select_ms,
                    cache_rpc_ms=cache_rpc_ms,
                    inflight_reserved=int(pending_prefill_load_chars or 0),
                )
                # Drop local reference to the large ID list once handed to segment 0.
                dispatch_prompt = None
                pretokenized_prompt_ids = None
                raw_finish_status = FinishStatus()
                async with aclosing(results_generator):
                    async for sub_req_id, request_output, metadata, raw_finish_status in results_generator:
                        # 应用侧匹配到 stop 后，stop_request 会移除该子请求 ID。
                        # 恢复生成时丢弃后续输出，abort 当前 P/D 分段并结束该子请求，避免容量不足时继续续跑；
                        # 外层 finally 负责清理请求记录和节点负载，不影响其他子请求。
                        if origin_request_id not in self.active_req_ids:
                            await self.abort(block_group_request_id, p_node=p_node, d_node=d_node)
                            return
                        # PD 分离模式下 metadata 中的 token 序号可能不准确，按实际产出计数。
                        assert sub_req_id == block_group_request_id

                        # 收到当前分段的任意输出，说明该请求已经完成 P 节点的 prefill 派发阶段。
                        # 先置空再异步扣减，不阻塞 token #1 的 yield（避免 TTFT p90/p99 抖动），
                        # 同时保证 finally 不会重复释放。
                        if pending_prefill_load_chars is not None:
                            dispatched_prompt_chars = pending_prefill_load_chars
                            was_long_prefill = pending_prefill_is_long
                            pending_prefill_load_chars = None
                            pending_prefill_is_long = False
                            if was_long_prefill:
                                p_node.dispatched_long_req_num = max(0, p_node.dispatched_long_req_num - 1)
                            sub_task = asyncio.create_task(
                                self.pd_node_stats.sub_dispatched_info(
                                    p_node=p_node, chars=dispatched_prompt_chars, req_num=1
                                )
                            )
                            sub_task.add_done_callback(_consume_background_task_exception)
                            post_t1_tasks.append(sub_task)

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
                                # 被后续请求误判为可复用的 P 缓存。异步执行 insert_prompt_cache，
                                # 将其移出 token #1 yield 关键路径以降低 TTFT p90/p99。
                                local_tok_to_clear = local_inflight_reserve_token
                                local_inflight_reserve_token = None

                                async def _commit_prompt_cache_async(
                                    _prompt=prompt,
                                    _p_node=p_node,
                                    _local_tok=local_tok_to_clear,
                                    _sampled_key=cached_sampled_key,
                                ) -> None:
                                    nonlocal inflight_committed
                                    try:
                                        if _sampled_key is not None:
                                            insert_ok = await self.pd_manager.selector.insert_prompt_cache(
                                                _prompt, _p_node, sampled_key=_sampled_key
                                            )
                                        else:
                                            insert_ok = await self.pd_manager.selector.insert_prompt_cache(
                                                _prompt, _p_node
                                            )
                                        if insert_ok is not False:
                                            inflight_committed = True
                                    finally:
                                        if _local_tok is not None:
                                            cancel_local_fn = getattr(
                                                self.pd_manager.selector, "cancel_local_inflight_cache", None
                                            )
                                            if callable(cancel_local_fn):
                                                if _sampled_key is not None:
                                                    cancel_local_fn(
                                                        _prompt,
                                                        _p_node,
                                                        reserve_token=_local_tok,
                                                        sampled_key=_sampled_key,
                                                    )
                                                else:
                                                    cancel_local_fn(_prompt, _p_node, reserve_token=_local_tok)

                                insert_task = asyncio.create_task(_commit_prompt_cache_async())
                                insert_task.add_done_callback(_consume_background_task_exception)
                                post_t1_tasks.append(insert_task)
                        metadata["prompt_cache_len"] = origin_prompt_cache_len or 0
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

            with anyio.CancelScope(shield=True):
                try:
                    await self.abort(block_group_request_id, p_node=p_node, d_node=d_node)
                except:
                    await self.abort(block_group_request_id)
            raise e

        finally:
            self.active_req_ids.discard(origin_request_id)
            if p_node is not None and pending_prefill_is_long:
                pending_prefill_is_long = False
                p_node.dispatched_long_req_num = max(0, p_node.dispatched_long_req_num - 1)
            dispatched_prompt_chars = None
            if p_node is not None and pending_prefill_load_chars is not None:
                dispatched_prompt_chars = pending_prefill_load_chars
                pending_prefill_load_chars = None
            dispatched_decode_tokens = None
            if d_node is not None and active_decode_load_tokens is not None:
                dispatched_decode_tokens = active_decode_load_tokens
                active_decode_load_tokens = None
            add_p_task_to_wait = pending_add_p_task
            pending_add_p_task = None
            add_d_task_to_wait = pending_add_d_task
            pending_add_d_task = None
            if p_node is not None and local_inflight_reserve_token is not None and not isinstance(prompt, list):
                cancel_local_fn = getattr(self.pd_manager.selector, "cancel_local_inflight_cache", None)
                if callable(cancel_local_fn):
                    if cached_sampled_key is not None:
                        cancel_local_fn(
                            prompt,
                            p_node,
                            reserve_token=local_inflight_reserve_token,
                            sampled_key=cached_sampled_key,
                        )
                    else:
                        cancel_local_fn(prompt, p_node, reserve_token=local_inflight_reserve_token)
                local_inflight_reserve_token = None
            reserve_task_to_clean = None
            if p_node is not None and inflight_reserve_task is not None and not isinstance(prompt, list):
                reserve_task_to_clean = inflight_reserve_task
                inflight_reserve_task = None
            pending_bg = [t for t in post_t1_tasks if not t.done()]

            async def _finalize_generate() -> None:
                chars_to_sub_p = dispatched_prompt_chars
                if add_p_task_to_wait is not None:
                    try:
                        await add_p_task_to_wait
                    except BaseException:
                        chars_to_sub_p = None
                if p_node is not None and chars_to_sub_p is not None:
                    await self.pd_node_stats.sub_dispatched_info(
                        p_node=p_node, chars=chars_to_sub_p, req_num=1
                    )
                if pending_bg:
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(asyncio.gather(*pending_bg, return_exceptions=True)),
                            timeout=1.0,
                        )
                    except asyncio.TimeoutError:
                        pass
                if reserve_task_to_clean is not None:
                    if not inflight_committed:
                        token_to_cancel = None
                        timed_out = False
                        try:
                            token_to_cancel = await asyncio.wait_for(
                                asyncio.shield(reserve_task_to_clean), timeout=1.0
                            )
                        except asyncio.TimeoutError:
                            timed_out = True
                        except Exception:
                            token_to_cancel = None
                        if token_to_cancel is not None:
                            try:
                                if cached_sampled_key is not None:
                                    await self.pd_manager.selector.cancel_inflight_prompt_cache(
                                        prompt,
                                        p_node,
                                        reserve_token=token_to_cancel,
                                        sampled_key=cached_sampled_key,
                                    )
                                else:
                                    await self.pd_manager.selector.cancel_inflight_prompt_cache(
                                        prompt, p_node, reserve_token=token_to_cancel
                                    )
                            except Exception:
                                pass
                        elif timed_out and not reserve_task_to_clean.done():
                            # Schedule late cancellation if the remote reserve completes after timeout.
                            def _cancel_late_reserve(
                                done_task: asyncio.Task,
                                _prompt=prompt,
                                _p_node=p_node,
                                _sampled_key=cached_sampled_key,
                            ) -> None:
                                if done_task.cancelled():
                                    return
                                try:
                                    late_token = done_task.result()
                                except Exception:
                                    return
                                if late_token is not None:
                                    cancel_kwargs = {"sampled_key": _sampled_key} if _sampled_key is not None else {}
                                    cancel_task = asyncio.create_task(
                                        self.pd_manager.selector.cancel_inflight_prompt_cache(
                                            _prompt, _p_node, reserve_token=late_token, **cancel_kwargs
                                        )
                                    )
                                    cancel_task.add_done_callback(_consume_background_task_exception)

                            reserve_task_to_clean.add_done_callback(_cancel_late_reserve)
                    elif not reserve_task_to_clean.done():
                        await asyncio.sleep(0)
                tokens_to_sub_d = dispatched_decode_tokens
                if add_d_task_to_wait is not None:
                    try:
                        await add_d_task_to_wait
                    except BaseException:
                        tokens_to_sub_d = None
                if d_node is not None and tokens_to_sub_d is not None:
                    await self.pd_node_stats.sub_dispatched_info(
                        p_node=d_node, chars=tokens_to_sub_d, req_num=1
                    )
                await self.remove_req(block_group_request_id)

            for node in claimed:
                node.role_claims -= 1
            cleanup_task = self._track_bg_task(_finalize_generate())
            with anyio.CancelScope(shield=True):
                await asyncio.shield(cleanup_task)
        return

    async def _merge_choice_generators(self, generators):
        """Merge independent n=1 PD generators into one multi-choice stream."""
        if len(generators) == 1:
            async with aclosing(self._forward_single_choice(generators[0])) as stream:
                async for result in stream:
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

    async def _forward_single_choice(self, generator):
        """Keep the choice progressing while the HTTP consumer writes a response."""
        pending = deque()
        ready = asyncio.Event()
        done = object()

        def publish(item):
            pending.append(item)
            if len(pending) == 1:
                ready.set()

        async def forward():
            try:
                async with aclosing(generator):
                    async for result in generator:
                        publish(result)
            except BaseException as error:
                publish(error)
            else:
                publish(done)

        task = asyncio.create_task(forward())
        try:
            while True:
                await ready.wait()
                while pending:
                    result = pending.popleft()
                    if result is done:
                        return
                    if isinstance(result, BaseException):
                        raise result
                    yield result
                ready.clear()
        finally:
            if not task.done():
                task.cancel()
                await await_cancellation_safe(asyncio.gather(task, return_exceptions=True))

    async def _wait_for_event_or_disconnect(
        self,
        event: asyncio.Event,
        request: Request,
        timeout: float,
        group_request_id: int,
        origin_request_id: int,
        stage: str,
    ) -> None:
        """Wait for an event, checking whether the choice stopped or the HTTP client disconnected."""
        deadline = time.monotonic() + timeout
        disconnect_reason = f"fetch_pd_stream {stage} period check network disconnected"

        async def raise_if_stopped_or_disconnected() -> None:
            # stop_request 移除的是原始 choice ID，当前 P/D 分段记录可能仍然存在。
            # 握手期间可能没有后续 token 可供外层检查 stop，需主动退出，避免继续占用 P/D 资源。
            # 专用异常由调用方捕获，abort 当前分段并正常结束该 choice。
            self.raise_if_request_stopped(origin_request_id)
            if await request.is_disconnected():
                logger.warning(f"group_request_id: {group_request_id} {disconnect_reason}")
                raise ClientDisconnected(
                    group_request_id=group_request_id,
                    reason=disconnect_reason,
                )

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ServerBusyError()
            await raise_if_stopped_or_disconnected()
            try:
                await asyncio.wait_for(event.wait(), timeout=min(1.0, remaining))
                await raise_if_stopped_or_disconnected()
                return
            except asyncio.TimeoutError:
                continue

    async def _log_req_header(self, request: Request, group_request_id: int):
        return

    def _reject_oversized_control_message(self, payload: bytes, group_request_id: int) -> None:
        if websocket_message_exceeds_limit(payload=payload):
            raise InvalidRequestError(
                f"group_request_id {group_request_id} PD control message is {len(payload)} bytes, "
                f"above the websocket limit of {get_lightllm_websocket_max_message_size()} bytes"
            )

    @staticmethod
    def _extract_node_label(node: Optional[PD_Client_Obj]) -> str:
        if node is None:
            return "none"
        return (
            getattr(node, "connection_key", None)
            or getattr(node, "client_ip_port", None)
            or str(getattr(node, "node_id", "none"))
        )

    @staticmethod
    def _extract_node_load(node: Optional[PD_Client_Obj]) -> Optional[float]:
        if node is None:
            return None
        for attr in ("estimated_peak_token_count", "current_load", "token_load"):
            val = getattr(node, attr, None)
            if isinstance(val, (int, float)):
                return round(float(val), 2)
        return None

    def _maybe_emit_req_slow_trace(
        self,
        *,
        req_id: int,
        x_request_id: str,
        in_toks: int,
        cached_toks: int,
        out_toks: int,
        p_node: Optional[PD_Client_Obj],
        d_node: Optional[PD_Client_Obj],
        select_ms: float,
        cache_rpc_ms: float,
        inflight_reserved: int,
        ttft_ms: float,
        t1_to_t2_ms: Optional[float],
        tpot_ms: float,
        finish_reason: str,
    ) -> Optional[dict]:
        slow_ttft_ms = float(os.getenv("LIGHTLLM_PD_MASTER_SLOW_TTFT_MS", "3000.0"))
        slow_t1_to_t2_ms = float(os.getenv("LIGHTLLM_PD_MASTER_SLOW_T1_TO_T2_MS", "500.0"))
        slow_tpot_ms = float(os.getenv("LIGHTLLM_PD_MASTER_SLOW_TPOT_MS", "30.0"))
        default_sample_every = 1 if getattr(getattr(self, "args", None), "detail_log", False) else 200
        sample_every = int(os.getenv("LIGHTLLM_PD_MASTER_TRACE_SAMPLE_EVERY", str(default_sample_every)))

        self._trace_req_counter = getattr(self, "_trace_req_counter", 0) + 1
        is_slow = (
            ttft_ms > slow_ttft_ms
            or (t1_to_t2_ms is not None and t1_to_t2_ms > slow_t1_to_t2_ms)
            or tpot_ms > slow_tpot_ms
        )
        is_sampled = sample_every > 0 and (self._trace_req_counter % sample_every == 0)
        if not (is_slow or is_sampled):
            return None

        payload = {
            "req_id": req_id,
            "x_request_id": x_request_id,
            "in_toks": int(in_toks),
            "cached_toks": int(cached_toks),
            "out_toks": int(out_toks),
            "p_node": self._extract_node_label(p_node),
            "d_node": self._extract_node_label(d_node),
            "select_ms": round(float(select_ms), 2),
            "cache_rpc_ms": round(float(cache_rpc_ms), 2),
            "inflight_reserved": int(inflight_reserved),
            "ttft_ms": round(float(ttft_ms), 2),
            "t1_to_t2_ms": round(float(t1_to_t2_ms), 2) if t1_to_t2_ms is not None else None,
            "tpot_ms": round(float(tpot_ms), 2),
            "finish_reason": finish_reason,
            "p_load": self._extract_node_load(p_node),
            "d_load": self._extract_node_load(d_node),
            "slow": is_slow,
        }
        logger.debug("req_slow_trace %s", json.dumps(payload))
        return payload

    async def _wait_to_token_package(
        self,
        p_node: PD_Client_Obj,
        d_node: PD_Client_Obj,
        start_time: float,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
        origin_request_id: int,
        select_ms: float = 0.0,
        cache_rpc_ms: float = 0.0,
        inflight_reserved: int = 0,
    ):
        if sampling_params.disable_prompt_cache:
            assert False, "pd mode dont support set disable_prompt_cache to True"

        out_token_counter = 0
        first_token_cost_ms = float("inf")
        first_token_perf_t: Optional[float] = None
        t1_to_t2_ms: Optional[float] = None
        prompt_cache_len = 0
        last_finish_reason = "unknown"
        group_request_id = sampling_params.group_request_id
        unfinished_count = sampling_params.best_of
        is_first_token = True
        sub_req_id_to_mtp_accepted_token_num: Dict[int, int] = {}
        sub_req_id_to_mtp_verify_step_num: Dict[int, int] = {}

        try:
            if self.args.pd_prefill_first:
                token_stream = self.fetch_prefill_first_stream(
                    p_node=p_node,
                    prompt=prompt,
                    sampling_params=sampling_params,
                    multimodal_params=multimodal_params,
                    request=request,
                    origin_request_id=origin_request_id,
                )
            else:
                token_stream = self.fetch_pd_stream(
                    p_node=p_node,
                    d_node=d_node,
                    prompt=prompt,
                    sampling_params=sampling_params,
                    multimodal_params=multimodal_params,
                    request=request,
                    origin_request_id=origin_request_id,
                )
            async with aclosing(token_stream):
                async for sub_req_id, out_str, metadata, finish_status in token_stream:
                    if await request.is_disconnected():
                        raise ClientDisconnected(
                            group_request_id=group_request_id, reason="_wait_to_token_package check network disconnected"
                        )

                    prompt_tokens = metadata["prompt_tokens"]
                    out_token_counter += 1
                    prompt_cache_len = max(prompt_cache_len, metadata.get("prompt_cache_len", 0))
                    sub_req_id_to_mtp_accepted_token_num[sub_req_id] = metadata.get("mtp_accepted_token_num", 0)
                    sub_req_id_to_mtp_verify_step_num[sub_req_id] = metadata.get("mtp_verify_step_num", 0)
                    if is_first_token:
                        first_token_cost_ms = (time.time() - start_time) * 1000
                        first_token_perf_t = time.perf_counter()
                        is_first_token = False
                        self.first_time_costs.add(first_token_cost_ms)
                    elif t1_to_t2_ms is None and first_token_perf_t is not None:
                        t1_to_t2_ms = (time.perf_counter() - first_token_perf_t) * 1000.0

                    self._record_inference_progress(finish_status)
                    yield sub_req_id, out_str, metadata, finish_status
                    if finish_status.is_finished():
                        get_reason = getattr(finish_status, "get_finish_reason", None)
                        last_finish_reason = str(get_reason() if callable(get_reason) else finish_status)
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
                mtp_total_verify_steps = sum(sub_req_id_to_mtp_verify_step_num.values())
                if mtp_total_verify_steps <= 0:
                    mtp_total_verify_steps = out_token_counter - sum(sub_req_id_to_mtp_accepted_token_num.values())
                mtp_avg_token_per_step = out_token_counter / max(mtp_total_verify_steps, 1)
                self._maybe_emit_req_slow_trace(
                    req_id=group_request_id,
                    x_request_id=x_request_id,
                    in_toks=prompt_tokens,
                    cached_toks=prompt_cache_len,
                    out_toks=out_token_counter,
                    p_node=p_node,
                    d_node=d_node,
                    select_ms=select_ms,
                    cache_rpc_ms=cache_rpc_ms,
                    inflight_reserved=inflight_reserved,
                    ttft_ms=first_token_cost_ms,
                    t1_to_t2_ms=t1_to_t2_ms,
                    tpot_ms=mean_per_token_cost_time_ms,
                    finish_reason=last_finish_reason,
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

    def raise_if_request_stopped(self, origin_request_id: int) -> None:
        """用原始 choice ID 检查存活，停止后由调用方 abort 当前 P/D 分段。"""
        if origin_request_id not in self.active_req_ids:
            raise RequestStopped(origin_request_id)

    def _track_bg_task(self, coro) -> asyncio.Task:
        """Schedule a cleanup coroutine as an independent tracked Task immune to caller cancellation."""
        task = asyncio.create_task(coro)
        pending_tasks = getattr(self, "_pending_bg_tasks", None)
        if pending_tasks is None:
            pending_tasks = set()
            self._pending_bg_tasks = pending_tasks
        pending_tasks.add(task)

        def _on_done(done_task: asyncio.Task) -> None:
            pending_tasks.discard(done_task)
            _consume_background_task_exception(done_task)

        task.add_done_callback(_on_done)
        return task

    async def abort(
        self, group_request_id, p_node: Optional[PD_Client_Obj] = None, d_node: Optional[PD_Client_Obj] = None
    ):
        try:
            req_status = self.req_id_to_out_inf.pop(group_request_id)
            targets = [
                (req_status.p_websocket, "prefill"),
                (req_status.d_websocket, "decode"),
            ]
        except KeyError:
            targets = []
            for role, node in (("prefill", p_node), ("decode", d_node)):
                if node is not None:
                    targets.extend((ws, role) for ws in node.sub_connections.values())
        tasks = [
            self._track_bg_task(
                self._send_peer_abort_bounded(websocket, group_request_id=group_request_id, peer_role=role)
            )
            for websocket, role in targets
            if websocket is not None
        ]
        if tasks:
            # Shield gather from both AnyIO CancelScope and direct Task.cancel() so
            # every spawned ObjType.ABORT Task runs to completion on the event loop.
            gather_fut = asyncio.gather(*tasks, return_exceptions=True)
            with anyio.CancelScope(shield=True):
                await asyncio.shield(gather_fut)
        return

    async def remove_req(self, group_request_id):
        try:
            del self.req_id_to_out_inf[group_request_id]
        except:
            pass

    async def timer_log(self):
        while True:
            await asyncio.sleep(30)
            self.first_time_costs.print_log("mean first cost")
            self.per_token_costs.print_log("mean per token cost")

    async def put_to_handle_queue(self, obj):
        await self.infos_queues.put(obj)

    async def put_to_handle_queue_with_sender(self, obj, sender_pd_client, sender_websocket):
        if "put_to_handle_queue" in self.__dict__:
            await self.put_to_handle_queue(obj)
            return
        await self.infos_queues.put(_SignedPDQueueEnvelope(obj, sender_pd_client, sender_websocket))

    @staticmethod
    def _sender_owns_req(req_status: "ReqStatus", sender_pd_client, sender_websocket) -> bool:
        if sender_pd_client is None and sender_websocket is None:
            return True
        if sender_websocket is not None:
            if sender_websocket is req_status.p_websocket or sender_websocket is req_status.d_websocket:
                return True
            if req_status.p_websocket is None and req_status.p_node is not None and sender_pd_client is req_status.p_node:
                return True
            if req_status.d_websocket is None and req_status.d_node is not None and sender_pd_client is req_status.d_node:
                return True
            if req_status.p_websocket is not None or req_status.d_websocket is not None:
                return False
        if sender_pd_client is not None:
            if req_status.p_node is None and req_status.d_node is None:
                return True
            return sender_pd_client is req_status.p_node or sender_pd_client is req_status.d_node
        return True

    async def handle_loop(self):
        self.infos_queues = AsyncQueue()
        asyncio.create_task(self.timer_log())
        if getattr(self.pd_manager, "elastic_controller", None):
            self._track_bg_task(self.pd_manager.elastic_controller.run())

        use_config_server = self.args.config_server_host and self.args.config_server_port

        if use_config_server:
            from lightllm.server.httpserver_for_pd_master.register_loop import register_loop

            asyncio.create_task(register_loop(self))

        while True:
            objs = await self.infos_queues.wait_to_get_all_data()

            try:
                for raw_item in objs:
                    if isinstance(raw_item, _SignedPDQueueEnvelope):
                        obj = raw_item.obj
                        sender_pd_client = raw_item.sender_pd_client
                        sender_websocket = raw_item.sender_websocket
                    else:
                        obj = raw_item
                        sender_pd_client = None
                        sender_websocket = None

                    if obj[0] == ObjType.TOKEN_PACKS:
                        token_list = obj[1]

                        if len(token_list) <= 1:
                            for sub_req_id, text, metadata, finish_status in token_list:
                                group_req_id = convert_sub_id_to_group_id(sub_req_id)
                                req_status = self.req_id_to_out_inf.get(group_req_id)
                                if req_status is not None:
                                    if not self._sender_owns_req(req_status, sender_pd_client, sender_websocket):
                                        logger.warning(
                                            "Dropping TOKEN_PACKS for group_req_id=%s from non-owner peer %s",
                                            group_req_id,
                                            getattr(sender_pd_client, "connection_key", None),
                                        )
                                        continue
                                    async with req_status.lock:
                                        req_status.out_token_info_list.append(
                                            (sub_req_id, text, metadata, finish_status)
                                        )
                                        req_status.event.set()
                        else:
                            grouped_tokens: Dict[int, list] = {}
                            for item in token_list:
                                group_req_id = convert_sub_id_to_group_id(item[0])
                                bucket = grouped_tokens.get(group_req_id)
                                if bucket is None:
                                    grouped_tokens[group_req_id] = [item]
                                else:
                                    bucket.append(item)
                            for group_req_id, items in grouped_tokens.items():
                                req_status = self.req_id_to_out_inf.get(group_req_id)
                                if req_status is not None:
                                    if not self._sender_owns_req(req_status, sender_pd_client, sender_websocket):
                                        logger.warning(
                                            "Dropping grouped TOKEN_PACKS for group_req_id=%s from non-owner peer %s",
                                            group_req_id,
                                            getattr(sender_pd_client, "connection_key", None),
                                        )
                                        continue
                                    async with req_status.lock:
                                        req_status.out_token_info_list.extend(items)
                                        req_status.event.set()
                    elif obj[0] == ObjType.PD_PF_PREFILL_PROMPT_IDS:
                        reported = obj[1]
                        if sender_pd_client is not None or sender_websocket is not None:
                            req_status = getattr(self, "req_id_to_out_inf", {}).get(
                                getattr(reported, "group_request_id", None)
                            )
                            if req_status is not None and not self._sender_owns_req(
                                req_status, sender_pd_client, sender_websocket
                            ):
                                logger.warning(
                                    "Dropping PD_PF_PREFILL_PROMPT_IDS for group_req_id=%s from non-owner peer %s",
                                    getattr(reported, "group_request_id", None),
                                    getattr(sender_pd_client, "connection_key", None),
                                )
                                continue
                        self.record_pf_prefill_prompt_ids(reported=reported)
                    elif obj[0] == ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS:
                        _, group_req_id, prompt_ids = obj
                        try:
                            req_status: ReqStatus = self.req_id_to_out_inf[group_req_id]
                            if not self._sender_owns_req(req_status, sender_pd_client, sender_websocket):
                                logger.warning(
                                    "Dropping PD_UPLOAD_PREFILL_PROMPT_IDS for group_req_id=%s from non-owner peer %s",
                                    group_req_id,
                                    getattr(sender_pd_client, "connection_key", None),
                                )
                                continue
                            async with req_status.lock:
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
                        elif not self._sender_owns_req(req_status, sender_pd_client, sender_websocket):
                            logger.warning(
                                "Dropping PD_UPLOAD_GENERATE_ERROR for group_req_id=%s from non-owner peer %s",
                                group_req_id,
                                getattr(sender_pd_client, "connection_key", None),
                            )
                        else:
                            await req_status.set_error(error_info)
                    elif obj[0] == ObjType.PD_UPLOAD_KV_STATUS:
                        # 注册连接上的 KV 握手，唤醒正在等端点信息的请求。
                        upkv_status = obj[1]
                        if sender_pd_client is not None or sender_websocket is not None:
                            group_req_id = convert_sub_id_to_group_id(upkv_status.group_request_id)
                            req_status = getattr(self, "req_id_to_out_inf", {}).get(group_req_id)
                            if req_status is not None and not self._sender_owns_req(
                                req_status, sender_pd_client, sender_websocket
                            ):
                                logger.warning(
                                    "Dropping PD_UPLOAD_KV_STATUS for group_req_id=%s from non-owner peer %s",
                                    group_req_id,
                                    getattr(sender_pd_client, "connection_key", None),
                                )
                                continue
                        await self.update_req_status(upkv_status)
                    elif obj[0] == ObjType.PD_UPLOAD_SERVER_BUSY:
                        _, group_req_id, error_info = obj
                        logger.warning(
                            f"received PD node server busy, group_req_id: {group_req_id}, reason: {error_info}"
                        )
                        req_status = self.req_id_to_out_inf.get(group_req_id)
                        if req_status is None:
                            logger.error(f"PD_UPLOAD_SERVER_BUSY fail find req status for group_req_id: {group_req_id}")
                        elif not self._sender_owns_req(req_status, sender_pd_client, sender_websocket):
                            logger.warning(
                                "Dropping PD_UPLOAD_SERVER_BUSY for group_req_id=%s from non-owner peer %s",
                                group_req_id,
                                getattr(sender_pd_client, "connection_key", None),
                            )
                        else:
                            await req_status.set_error(error_info, is_server_busy=True)
                    else:
                        logger.error(f"recevie error obj {obj}")
            except BaseException as e:
                logger.exception(str(e))
        return


class _SignedPDQueueEnvelope:
    __slots__ = ("obj", "sender_pd_client", "sender_websocket")

    def __init__(self, obj, sender_pd_client, sender_websocket) -> None:
        self.obj = obj
        self.sender_pd_client = sender_pd_client
        self.sender_websocket = sender_websocket


class ReqStatus:
    def __init__(self, req_id, p_node, d_node, p_websocket, d_websocket) -> None:
        self.req_id = req_id
        self.lock = asyncio.Lock()
        self.event = asyncio.Event()
        self.up_status_event = asyncio.Event()
        self.prefill_prompt_ids_event = asyncio.Event()
        self.pf_prefill_prompt_ids_event = asyncio.Event()
        self.out_token_info_list: List[Tuple[int, str, dict, FinishStatus]] = []
        self.p_node: PD_Client_Obj = p_node
        self.d_node: PD_Client_Obj = d_node
        self.p_websocket = p_websocket
        self.d_websocket = d_websocket
        self.error_info: Optional[str] = None
        self.is_server_busy = False

    async def wait_to_ready(self):
        try:
            await asyncio.wait_for(self.event.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass

    async def set_error(self, error_info: str, is_server_busy: bool = False):
        async with self.lock:
            self.error_info = error_info
            self.is_server_busy = is_server_busy
            # 请求可能正在等待旧的 Prefill prompt ids、prefill-first 的 prompt 上报、Decode KV 资源或输出 token，
            # 设置全部事件，让请求自己的执行循环立即醒来并抛出异常。
            self.event.set()
            self.up_status_event.set()
            self.prefill_prompt_ids_event.set()
            self.pf_prefill_prompt_ids_event.set()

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

    async def can_read(self, req_id_to_out_inf):
        async with self.lock:
            self.event.clear()
            assert self.req_id in req_id_to_out_inf, f"error state req_id {self.req_id}"
            if len(self.out_token_info_list) == 0:
                return False
            else:
                return True

    async def pop_all_tokens(self):
        async with self.lock:
            ans = self.out_token_info_list.copy()
            self.out_token_info_list.clear()
        return ans

    async def put_tokens_to_front(self, token_list: List[Tuple[int, str, dict, FinishStatus]]):
        if not token_list:
            return

        async with self.lock:
            merged_tokens = token_list + self.out_token_info_list
            self.out_token_info_list.clear()
            self.out_token_info_list.extend(merged_tokens)
            self.event.set()


class PDManager:
    def __init__(self, args: StartArgs):
        self.args: StartArgs = args
        self.prefill_nodes: List[PD_Client_Obj] = []
        self.decode_nodes: List[PD_Client_Obj] = []
        self.url_to_pd_nodes: Dict[str, PD_Client_Obj] = {}
        self.selector = create_selector(args.select_p_d_node_strategy, self)
        self._last_not_ready_state: Optional[Tuple[int, int, int, int]] = None
        self._not_ready_log_throttle = LogThrottle(interval_sec=30.0)
        self._health_fail_log_throttle = LogThrottle(interval_sec=15.0)
        self.elastic_controller = None
        if os.getenv("LIGHTLLM_PD_ELASTIC") == "1":
            from .elastic import ElasticController

            if (args.httpserver_workers != 1 or args.pd_master_mode != "elastic" or args.pd_prefill_first
                    or args.select_p_d_node_strategy != "cache_aware"):
                raise ValueError("Elastic PD requires a single cache_aware elastic Master with normal PD handoff")
            self.elastic_controller = ElasticController(self)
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
            throttle = getattr(self, "_not_ready_log_throttle", None)
            if throttle is None:
                throttle = LogThrottle(interval_sec=30.0)
                self._not_ready_log_throttle = throttle
            if not is_ready:
                cur_state = (
                    prefill_node_count,
                    expected_prefill_node_count,
                    decode_node_count,
                    expected_decode_node_count,
                )
                prev_state = getattr(self, "_last_not_ready_state", None)
                if prev_state != cur_state:
                    throttle.reset("not_ready")
                    self._last_not_ready_state = cur_state
                should_log, suppressed = throttle.allow("not_ready")
                if should_log:
                    suffix = f" (suppressed {suppressed} similar checks)" if suppressed else ""
                    logger.warning(
                        f"PD nodes are not ready: current_prefill={prefill_node_count}, "
                        f"expected_prefill={expected_prefill_node_count}, current_decode={decode_node_count}, "
                        f"expected_decode={expected_decode_node_count}{suffix}"
                    )
            elif getattr(self, "_last_not_ready_state", None) is not None:
                self._last_not_ready_state = None
                throttle.reset("not_ready")
                logger.info(
                    f"PD nodes are ready: prefill={prefill_node_count}/{expected_prefill_node_count}, "
                    f"decode={decode_node_count}/{expected_decode_node_count}"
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

        api_key = getattr(self.args, "api_key", None)
        if not (isinstance(api_key, str) and api_key.strip()):
            api_key = os.getenv("LIGHTLLM_API_KEY", "").strip() or None
        else:
            api_key = api_key.strip()
        health_headers = {"Authorization": f"Bearer {api_key}"} if api_key else None

        async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
            results = await asyncio.gather(
                *(
                    (
                        client.get(f"http://{node.client_ip_port}/health", headers=health_headers)
                        if health_headers
                        else client.get(f"http://{node.client_ip_port}/health")
                    )
                    for node in pd_nodes
                ),
                return_exceptions=True,
            )

        health_throttle = getattr(self, "_health_fail_log_throttle", None)
        if health_throttle is None:
            health_throttle = LogThrottle(interval_sec=15.0)
            self._health_fail_log_throttle = health_throttle

        for node, result in zip(pd_nodes, results):
            if isinstance(result, BaseException):
                key = (node.mode, node.client_ip_port, type(result).__name__)
                should_log, suppressed = health_throttle.allow(key)
                if should_log:
                    suffix = f" (suppressed {suppressed} similar failures)" if suppressed else ""
                    logger.warning(
                        f"PD {node.mode} node {node.client_ip_port} health check failed: {str(result)}{suffix}"
                    )
                return False
            if result.status_code != 200:
                key = (node.mode, node.client_ip_port, result.status_code)
                should_log, suppressed = health_throttle.allow(key)
                if should_log:
                    suffix = f" (suppressed {suppressed} similar failures)" if suppressed else ""
                    logger.warning(
                        f"PD {node.mode} node {node.client_ip_port} health check returned HTTP {result.status_code}{suffix}"
                    )
                return False

        return True

    def register_pd(self, pd_info_json, websocket):
        info = dict(pd_info_json)
        connection_id = info.pop("connection_id", None)
        pd_client = PD_Client_Obj(**info)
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

        node = self.url_to_pd_nodes.get(pd_client.connection_key)
        if node is None:
            node = pd_client
            self.url_to_pd_nodes[node.connection_key] = node
            if node.mode == "prefill":
                self.prefill_nodes.append(node)
            elif node.mode == "decode":
                self.decode_nodes.append(node)
            else:
                assert False, f"mode must in ['prefill', 'decode'], but get {node.mode}"
            pd_node_stats = getattr(self.selector, "pd_node_stats", None)
            clear_usage_fn = getattr(pd_node_stats, "clear_node_usage_rate_sync", None)
            if callable(clear_usage_fn):
                clear_usage_fn(node.connection_key)
            if node.mode == "prefill":
                invalidate_fn = getattr(self.selector, "invalidate_prefill_node", None)
                if callable(invalidate_fn):
                    invalidate_fn(node.connection_key)
            self.selector.update_nodes(self.prefill_nodes, self.decode_nodes)

        node.sub_connections[connection_id] = websocket
        node.sub_connection_start_args[connection_id] = dict(pd_client.start_args or {})
        logger.info(
            f"mode: {node.mode} url: {node.client_ip_port} dp_index: {node.dp_index} "
            f"connection_id: {connection_id} registed"
        )
        return node

    def remove_pd(self, pd_client, websocket=None):
        # 只摘掉这条 websocket。相同 connection_id 已经换上新连接时，不要把新的删掉。
        if websocket is not None:
            removed_connection_id = None
            for connection_id, current in list(pd_client.sub_connections.items()):
                if current is websocket:
                    pd_client.sub_connections.pop(connection_id, None)
                    pd_client.sub_connection_start_args.pop(connection_id, None)
                    removed_connection_id = connection_id
                    break
            if pd_client.sub_connections:
                if removed_connection_id is not None:
                    logger.info(
                        f"mode: {pd_client.mode} url: {pd_client.client_ip_port} dp_index: {pd_client.dp_index} "
                        f"connection_id: {removed_connection_id} removed, "
                        f"{len(pd_client.sub_connections)} connections remain"
                    )
                return

        if self.url_to_pd_nodes.get(pd_client.connection_key) is not pd_client:
            return

        self.url_to_pd_nodes.pop(pd_client.connection_key, None)
        self.prefill_nodes = [e for e in self.prefill_nodes if e.connection_key != pd_client.connection_key]
        self.decode_nodes = [e for e in self.decode_nodes if e.connection_key != pd_client.connection_key]

        pd_node_stats = getattr(self.selector, "pd_node_stats", None)
        clear_usage_fn = getattr(pd_node_stats, "clear_node_usage_rate_sync", None)
        if callable(clear_usage_fn):
            clear_usage_fn(pd_client.connection_key)
        if pd_client.mode == "prefill":
            invalidate_fn = getattr(self.selector, "invalidate_prefill_node", None)
            if callable(invalidate_fn):
                invalidate_fn(pd_client.connection_key)

        self.selector.update_nodes(self.prefill_nodes, self.decode_nodes)

        logger.info(f"mode: {pd_client.mode} url: {pd_client.client_ip_port} dp_index: {pd_client.dp_index} removed")
        return

    def update_node_load_info(
        self,
        load_info: Optional[dict],
        *,
        expected_pd_client: Optional[PD_Client_Obj] = None,
        websocket=None,
    ):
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
            total_token_usage_rate = float(load_info["total_token_usage_rate"])
            if expected_pd_client is not None:
                connection_key = expected_pd_client.connection_key
                reported_key = load_info.get("connection_key")
                if reported_key is not None and reported_key != connection_key:
                    logger.warning(
                        "Ignoring mismatched heartbeat connection_key=%r on registered socket for %s",
                        reported_key,
                        connection_key,
                    )
                    return
                pd_client = self.url_to_pd_nodes.get(connection_key)
                if pd_client is not expected_pd_client:
                    return
                if websocket is not None and websocket not in pd_client.sub_connections.values():
                    return
            else:
                connection_key = load_info["connection_key"]
                pd_client = self.url_to_pd_nodes.get(connection_key)
                if pd_client is None:
                    return
            pd_client.run_status.total_token_usage_rate = total_token_usage_rate
            pd_node_stats = getattr(getattr(self, "selector", None), "pd_node_stats", None)
            set_usage_fn = getattr(pd_node_stats, "set_node_usage_rate_sync", None)
            if callable(set_usage_fn):
                set_usage_fn(connection_key, total_token_usage_rate)
        except BaseException as e:
            logger.warning(f"udpate node load info failed, load_info: {load_info} error: {str(e)}")
        return

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        if getattr(self.selector, "tracks_decode_load", lambda: False)() or getattr(
            self.selector, "accepts_input_token_num", False
        ):
            if prefetched_cache is not None:
                return await self.selector.select_p_d_node(
                    prompt,
                    sampling_params,
                    multimodal_params,
                    input_token_num=input_token_num,
                    prefetched_cache=prefetched_cache,
                )
            return await self.selector.select_p_d_node(
                prompt, sampling_params, multimodal_params, input_token_num=input_token_num
            )
        if prefetched_cache is not None:
            return await self.selector.select_p_d_node(
                prompt, sampling_params, multimodal_params, prefetched_cache=prefetched_cache
            )
        return await self.selector.select_p_d_node(prompt, sampling_params, multimodal_params)

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        return await self.selector.select_decode_node(
            prompt, sampling_params, multimodal_params, input_token_num=input_token_num
        )
