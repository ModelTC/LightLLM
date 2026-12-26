import os
import sys
import zmq
import zmq.asyncio
import asyncio
import uvloop
import rpyc
import socket
import time
import copy
import hashlib
import datetime
import pickle
import numpy as np
from array import array
from collections import OrderedDict
from itertools import repeat
from frozendict import frozendict

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
from typing import Literal, Union, List, Tuple, Dict, Optional, AsyncGenerator, Sequence
from websockets import ClientConnection
from fastapi import Request
from ..tokenizer import get_tokenizer
from ..pd_io_struct import NodeRole, ObjType, PDDecodeNodeInfo
from ..embed_cache.utils import get_shm_name_data, create_shm
from ..multimodal_params import AudioItem, MultimodalParams, ImageItem
from .req_id_generator_client import ReqIDGenerator
from .async_queue import AsyncQueue
from .stop_seq_match import wrap_stop_match_stream
from .grammar import create_output_grammar_compiler
from lightllm.server.core.objs import Req, FinishStatus, StartArgs
from lightllm.server.core.objs import SamplingParams
from lightllm.server.core.objs.out_token_circlequeue import LIGHTLLM_OUT_TOKEN_QUEUE_SIZE
from lightllm.server.core.objs.io_objs import GroupReqObjs
from lightllm.server.core.objs.shm_req_manager import ShmReqManager
from lightllm.server.core.objs.atomic_array_lock import AtomicShmArrayLock, AsyncLock, AtomicLockItem
from lightllm.server.router.dynamic_prompt.shared_arr import SharedInt
from lightllm.utils.log_utils import init_logger
from lightllm.server.metrics.manager import MetricClient
from .rl_controller import HttpRlController
from .manager_ext import HttpRlManagerHelper
from lightllm.utils.statics_utils import MovingAverage
from lightllm.utils.config_utils import get_vocab_size
from lightllm.utils.shm_port_args import get_shm_port_args
from lightllm.utils.error_utils import (
    ClientDisconnected,
    InvalidRequestError,
    PDPrefillNodeStopGenToken,
    ServerBusyError,
)
from rpyc.utils.classic import obtain

logger = init_logger(__name__)

_GRAMMAR_OFFLOAD_THRESHOLD_BYTES = 1024 * 1024
_GRAMMAR_DIGEST_CACHE_MAXSIZE = 512
_MAX_ZMQ_DRAIN_MSGS = 32
_OPENAI_COMPAT_LOGPROBS_FREE_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
)


def _parse_skip_output_logprobs_env() -> Optional[bool]:
    raw = os.getenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def needs_output_logprobs_metadata(
    sampling_params: SamplingParams,
    request: Optional[Request],
    override: Optional[bool] = None,
) -> bool:
    """Gate legacy per-token metadata['logprobs'] HF tokenizer.decode() calls.

    OpenAI Chat, Completions, Responses, and Anthropic endpoints never read
    metadata['logprobs'] (OpenAI chat logprobs use metadata['id'], metadata['logprob'],
    and metadata['output_top_logprobs']). Skipping the unconditional Python HF
    tokenizer.decode([token_id]) frees the single httpserver event-loop core.

    In PD mode, PD Master evaluates the client endpoint and propagates
    ``sampling_params.skip_output_logprobs_metadata`` to P/D workers over the wire.
    When omitted (e.g. legacy `/generate`, `/generate_stream`, `--use_tgi_api`, or
    older PD Masters), this defaults to ``True`` so legacy endpoints keep receiving
    per-token `metadata['logprobs']`.
    """
    if getattr(sampling_params, "output_top_logprobs", -1) >= 0 or getattr(sampling_params, "prompt_logprobs", -1) >= 0:
        return True
    if override is None:
        override = _parse_skip_output_logprobs_env()
    if override is not None:
        return not override
    if getattr(sampling_params, "skip_output_logprobs_metadata", False) or getattr(
        sampling_params, "_skip_output_logprobs_metadata", False
    ):
        return False
    if request is not None:
        path = getattr(getattr(request, "url", None), "path", "") or ""
        if path.startswith(_OPENAI_COMPAT_LOGPROBS_FREE_PATHS):
            return False
    return True


def _compute_grammar_digest(payload: bytes) -> bytes:
    return hashlib.blake2b(payload, digest_size=16).digest()


class HttpServerManager(HttpRlManagerHelper, object):
    def __init__(
        self,
        args: StartArgs,
    ):
        self.args: StartArgs = args
        ports = get_shm_port_args()
        context = zmq.asyncio.Context(2)
        self.send_to_router = context.socket(zmq.PUSH)
        self.send_to_router.connect(f"{args.zmq_mode}127.0.0.1:{ports.router_port}")

        self.multinode_req_manager = None
        self.nnodes = args.nnodes
        self._shm_lock_pool = AtomicShmArrayLock("lightllm_resource_lock", 2)
        self._resource_lock = AsyncLock(self._shm_lock_pool.get_lock_context(0))
        self._run_reqs_count_lock = AsyncLock(self._shm_lock_pool.get_lock_context(1))
        self.node_rank = args.node_rank
        self.is_multinode_tp = args.dp == 1 and args.nnodes > 1
        self.is_multinode_tp_master = args.dp == 1 and args.nnodes > 1 and args.node_rank == 0
        self.is_multinode_tp_slave = args.dp == 1 and args.nnodes > 1 and args.node_rank > 0
        if self.is_multinode_tp:
            if args.node_rank == 0:
                self.multinode_req_manager = []
                for child_ip in args.child_ips:
                    context = zmq.asyncio.Context(2)
                    self.multinode_req_manager.append(context.socket(zmq.PUSH))
                    self.multinode_req_manager[-1].connect(f"tcp://{child_ip}:{ports.multinode_httpmanager_port}")
                    logger.info(
                        f"HttpServerManager connected to child node at {child_ip}:{ports.multinode_httpmanager_port}"
                    )
            else:
                context = zmq.asyncio.Context(2)
                self.multinode_req_manager = context.socket(zmq.PULL)
                self.multinode_req_manager.bind(f"tcp://*:{ports.multinode_httpmanager_port}")
                logger.info(
                    f"HttpServerManager listening for master node requests on *:{ports.multinode_httpmanager_port}"
                )

        self.enable_multimodal = args.enable_multimodal

        if self.enable_multimodal:
            self.cache_client = rpyc.connect("localhost", ports.cache_port, config={"allow_pickle": True})
            self.cache_client._channel.stream.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        if not self.args.disable_vision:
            self.send_to_visual = context.socket(zmq.PUSH)
            self.send_to_visual.connect(f"{args.zmq_mode}127.0.0.1:{ports.visual_port}")

        if not self.args.disable_audio:
            self.send_to_audio = context.socket(zmq.PUSH)
            self.send_to_audio.connect(f"{args.zmq_mode}127.0.0.1:{ports.audio_port}")

        if args.enable_cpu_cache and not self.args.enable_multimodal:
            self.send_to_multi_level_kv_cache = context.socket(zmq.PUSH)
            self.send_to_multi_level_kv_cache.connect(f"{args.zmq_mode}127.0.0.1:{ports.multi_level_kv_cache_port}")

        self.shm_req_manager = ShmReqManager()

        # recv from detokenization
        self.zmq_recv_socket = context.socket(zmq.SUB)
        self.zmq_recv_socket.connect(f"{args.zmq_mode}127.0.0.1:{ports.http_server_port}")
        self.zmq_recv_socket.setsockopt(zmq.SUBSCRIBE, b"")

        self.tokenizer = get_tokenizer(args.model_dir, args.tokenizer_mode, trust_remote_code=args.trust_remote_code)
        self.output_grammar_compiler = create_output_grammar_compiler(args, self.tokenizer)
        self._grammar_digest_cache: OrderedDict = OrderedDict()
        self._ready_id_full_scan_interval = float(os.getenv("LIGHTLLM_HTTP_FULL_SCAN_INTERVAL_SEC", "0.2"))

        self.req_id_to_out_inf: Dict[int, ReqStatus] = {}  # value type (out_str, metadata, finished, event)
        self.forwarding_queue: AsyncQueue = None  # p d 分离模式使用的转发队列, 需要延迟初始化

        self.max_req_total_len = args.max_req_total_len
        self.metric_client = MetricClient(ports.metric_port)

        self.pd_mode: NodeRole = NodeRole(self.args.run_mode)
        assert self.pd_mode in [NodeRole.NORMAL, NodeRole.P, NodeRole.D]
        self.id_gen = ReqIDGenerator()
        self.first_time_costs = MovingAverage()
        self.per_token_costs = MovingAverage()
        # 有的模型的vocab size 读取tokenizer和config.json中不一致
        self.vocab_size = max(get_vocab_size(args.model_dir), self.tokenizer.vocab_size)

        # Timemark of the latest successful inference, used by passive /health checks.
        self.latest_success_infer_time_mark = SharedInt("latest_success_infer_time_mark")
        self.latest_success_infer_time_mark.set_value(int(time.time()))

        self.rl_controller: Optional[HttpRlController] = HttpRlController(self) if args.enable_rl else None

        self.run_reqs_count_mark = SharedInt("run_reqs_count_mark")
        self.run_reqs_count_mark.set_value(0)

        # 用于记录真实的--max_total_token_num 参数，当这个参数在启动参数中没有设置的时候，其是在推理进程中被分析出来的，
        # 这个时候如果 --max_req_total_len >  --max_total_token_num 时，如果httpserver放过一些非法的输入进入后续的模块可能
        # 会触发整个系统崩溃，所以httpserver需要知道真实的 max_total_token_num的数据，用于提前拦截非法请求等参数。
        # router 进程会在启动后向这个共享内存写入正确的max_total_token_num 参数，用于后续的请求控制。
        self.shm_max_total_token_num = SharedInt("shm_max_total_token_num")
        self._skip_output_logprobs_override = _parse_skip_output_logprobs_env()
        wait_httpserver_workers(worker_num=self.args.httpserver_workers or 1)
        from lightllm.utils.gc_utils import configure_process_gc

        configure_process_gc(process_label=f"httpserver_{args.run_mode}", default_threshold=(50000, 20, 20))
        return

    def _needs_output_logprobs_metadata(
        self,
        sampling_params: SamplingParams,
        request: Optional[Request],
    ) -> bool:
        return needs_output_logprobs_metadata(
            sampling_params,
            request,
            override=getattr(self, "_skip_output_logprobs_override", None),
        )

    async def _get_compiled_grammar_digest(
        self, sampling_params: SamplingParams, compiled_grammar: bytes
    ) -> bytes:
        """Compute and cache 16-byte blake2b digest for compiled grammar without retaining large payloads."""
        constraint_params = getattr(sampling_params, "constraint_out_params", None)
        cache_key = None
        if constraint_params is not None:
            for kind, attr in (
                ("grammar", "guided_grammar"),
                ("regex", "regular_constraint"),
                ("json", "guided_json"),
            ):
                constraint = getattr(constraint_params, attr, None)
                if constraint is not None and getattr(constraint, "length", 0):
                    cache_key = (
                        kind,
                        constraint.to_str(),
                        len(compiled_grammar),
                        compiled_grammar[:64],
                        compiled_grammar[-64:],
                    )
                    break

        cache = getattr(self, "_grammar_digest_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._grammar_digest_cache = cache

        if cache_key is not None and cache_key in cache:
            cache.move_to_end(cache_key)
            return cache[cache_key]

        if len(compiled_grammar) >= _GRAMMAR_OFFLOAD_THRESHOLD_BYTES:
            digest = await asyncio.to_thread(_compute_grammar_digest, compiled_grammar)
        else:
            digest = _compute_grammar_digest(compiled_grammar)

        if cache_key is not None:
            cache[cache_key] = digest
            cache.move_to_end(cache_key)
            if len(cache) > _GRAMMAR_DIGEST_CACHE_MAXSIZE:
                cache.popitem(last=False)
        return digest

    async def _release_unregistered_shm_reqs(
        self,
        alloced_req_indexes: List[int],
        req_objs: List[Req],
        grammar_write_task: Optional[asyncio.Task] = None,
    ) -> None:
        """Wait for any in-flight SHM grammar writer and return allocated slots before re-raising."""
        while grammar_write_task is not None and not grammar_write_task.done():
            try:
                await asyncio.shield(grammar_write_task)
            except BaseException:
                if grammar_write_task.done():
                    break
        for obj in req_objs:
            await self.shm_req_manager.async_put_back_req_obj(obj)
        for req_index in alloced_req_indexes:
            await self.shm_req_manager.async_release_req_index(req_index)

    def _log_stage_timing(self, group_request_id: int, start_time: float, stage: str, **kwargs):
        if self.args.detail_log:
            cost_ms = (time.time() - start_time) * 1000.0
            extras = " ".join(f"{k}:{v}" for k, v in kwargs.items())
            suffix = f" {extras}" if extras else ""
            logger.debug(f"lightllm_req_id:{group_request_id} stage:{stage} elapsed_ms:{cost_ms:.3f}{suffix}")
        return

    async def _alloc_resource(self, items, md5sums, token_nums, datas):
        if len(items) == 0:
            return

        for _ in range(2000):
            # 这里的锁是为了 防止多个含有多张图片的请求 同时申请的record数量 大于cache_capacity，从而造成死锁的问题。
            # 如果不加任何锁，假如请求1和请求2都有6张图片，而cache_capacity为10，
            # 那么如果某一时刻shm中存在请求1的5张图和请求2的5张图，将会资源竞争产生死锁。
            async with self._resource_lock:
                records = obtain(self.cache_client.root.alloc(md5sums, token_nums))
                if records is not None:
                    break
                await asyncio.sleep(0.005)

        # 长时间无法申请到足够资源的时候，则开始进行阻塞式尝试，防止其他请求一起申请相关资源。
        if records is None:
            async with self._resource_lock:
                while records is None:
                    records = obtain(self.cache_client.root.alloc(md5sums, token_nums))
                    if records is not None:
                        break
                    await asyncio.sleep(0.1)

        if isinstance(records, str) and "error" in records:
            logger.error(str(records) + "and try to set --embed_cache_storage_size bigger")
            raise Exception(str(records) + "and try to set --embed_cache_storage_size bigger")

        update_data_ids = []
        for item, rec, data in zip(items, records, datas):
            item: Union[ImageItem, AudioItem] = item
            item.uuid = rec["id"]
            item.token_id = rec["token_id"]
            item.token_num = rec["token_num"]
            item.start_index_in_embed_cache = rec["start_index_in_embed_cache"]

            if not rec["data_ready"]:
                create_shm(get_shm_name_data(rec["id"]), data)
                update_data_ids.append(rec["id"])

        if update_data_ids:
            self.cache_client.root.set_items_data(update_data_ids)
        return

    def _assert_image_token_count(self, token_num: int):
        if token_num > self.args.max_image_token_count:
            err_msg = (
                f"single image token count {token_num} exceeds max_image_token_count {self.args.max_image_token_count}."
                f"You can increase this limit by setting --max_image_token_count to a larger value when starting "
                f"LightLLM. Warning: increasing this limit raises runtime OOM risk."
            )
            logger.warning(err_msg)
            raise ValueError(err_msg)
        return

    async def _alloc_multimodal_resources(self, multimodal_params: MultimodalParams, sampling_params: SamplingParams):
        # 只有 prefill 和 NORMAL 节点需要真的管理多模态资源
        if self.pd_mode.is_P_or_NORMAL():
            items, md5sums, tokens_nums, datas = [], [], [], []
            for img in multimodal_params.images:
                self.tokenizer.init_imageitem_extral_params(img, multimodal_params, sampling_params)
                data = img.read()
                # must after init_imageitem_extral_params
                token_num = self.tokenizer.get_image_token_length(img)
                self._assert_image_token_count(token_num)
                md5sum = hashlib.md5(data).hexdigest() + "_" + str(hash(frozendict(img.extra_params)))
                md5sums.append(md5sum)
                img.md5 = md5sum
                tokens_nums.append(token_num)
                datas.append(data)
                items.append(img)
            for audio in multimodal_params.audios:
                self.tokenizer.init_audioitem_extral_params(audio, multimodal_params, sampling_params)
                data = audio.read()
                token_num = self.tokenizer.get_audio_token_length(audio)
                md5sum = hashlib.md5(data).hexdigest() + "_" + str(hash(frozendict(audio.extra_params)))
                md5sums.append(md5sum)
                audio.md5 = md5sum
                tokens_nums.append(token_num)
                datas.append(data)
                items.append(audio)

            await self._alloc_resource(items, md5sums, tokens_nums, datas)
        return

    async def _release_multimodal_resources(self, multimodal_params: MultimodalParams):
        # 只有 prefill 和 NORMAL 节点需要真的管理多模态资源
        if self.pd_mode.is_P_or_NORMAL():
            if multimodal_params is not None:
                ids_to_release = []
                for img in multimodal_params.images:
                    if img.uuid is not None:
                        ids_to_release.append(img.uuid)
                        # 将 uuid 等 赋值为 None, 防止因为abort等异常情况造成重复释放异常
                        img.uuid = None
                        img.token_id = None
                        img.token_num = None
                        img.start_index_in_embed_cache = None
                for audio in multimodal_params.audios:
                    if audio.uuid is not None:
                        ids_to_release.append(audio.uuid)
                        # 将 uuid 等 赋值为 None, 防止因为abort等异常情况造成重复释放异常
                        audio.uuid = None
                        audio.token_id = None
                        audio.token_num = None
                        audio.start_index_in_embed_cache = None
                if ids_to_release:
                    self.cache_client.root.release(ids_to_release)
        return

    def tokens(self, prompt, multimodal_params, sampling_params: SamplingParams, kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        prompt_ids = self.tokenizer.encode(prompt, None, **kwargs)
        image_tokens = 0
        audio_tokens = 0
        audio_count = 0
        for img in multimodal_params.images:
            self.tokenizer.init_imageitem_extral_params(img, multimodal_params, sampling_params)
            token_num = self.tokenizer.get_image_token_length(img)
            self._assert_image_token_count(token_num)
            image_tokens += token_num
        for audio in multimodal_params.audios:
            audio_count += 1
            self.tokenizer.init_audioitem_extral_params(audio, multimodal_params, sampling_params)
            audio_tokens += self.tokenizer.get_audio_token_length(audio)
        # Image boundaries are already in prompt_ids; expansion only inserts image tokens.
        return len(prompt_ids) + image_tokens + audio_tokens + audio_count

    async def loop_for_request(self):
        assert self.args.node_rank > 0
        while True:
            (
                prompt,
                sampling_params,
                multimodal_params,
            ) = await self.multinode_req_manager.recv_pyobj()
            results_generator = self.generate(prompt, sampling_params, multimodal_params, None)

            async def generate_wrapper(results_generator):
                async for _, _, _, _ in results_generator:
                    pass

            asyncio.create_task(generate_wrapper(results_generator))
        return

    def alloc_req_id(self, sampling_params):
        # 请求的 id 可以由外部传入，也可以由内部生成，但是由外部传入的时候，要自己保证全局唯一性
        # 否则会造成异常问题。目前限制 NORMAL 模式都使用内部id替换， P 和 D 模式按需设置
        if self.pd_mode.is_normal():
            if not self.is_multinode_tp:
                group_request_id = self.id_gen.generate_id()
            else:
                if self.node_rank == 0:
                    group_request_id = self.id_gen.generate_id()
                else:
                    assert sampling_params.group_request_id != -1
                    group_request_id = sampling_params.group_request_id
            sampling_params.group_request_id = group_request_id
        elif self.pd_mode.is_P_or_D():
            assert sampling_params.group_request_id is not None, "p d mode, group_request_id must be setting"
            group_request_id = sampling_params.group_request_id
        else:
            assert False, "dead code path"
        return group_request_id

    def generate(
        self,
        prompt: Union[str, Sequence[int], np.ndarray],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
        pd_upload_websocket: ClientConnection = None,
        pd_event: asyncio.Event = None,
    ) -> AsyncGenerator[Tuple[int, str, dict, FinishStatus], None]:
        """客户端输出统一包裹 stop；P/D 节点和 TP slave 转发原始流。"""
        generator = self._generate(prompt, sampling_params, multimodal_params, request, pd_upload_websocket, pd_event)
        if self.pd_mode.is_normal() and not self.is_multinode_tp_slave:
            return wrap_stop_match_stream(self, generator, sampling_params, prompt)
        return generator

    async def _generate(
        self,
        prompt: Union[str, Sequence[int], np.ndarray],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        request: Request,
        # 该参数只会在 pd mode 中使用，用于上报一些信息给 pd_master
        pd_upload_websocket: ClientConnection = None,
        # 用于等待 pd_master 下发的交换信息
        pd_event: asyncio.Event = None,
    ) -> AsyncGenerator[Tuple[int, str, dict, FinishStatus], None]:

        start_time = time.time()
        # 在请求登记、编码和 PD 握手前获取语法；缓存未命中时先完成编译，避免后续流程等待或校验失败。
        compiled_grammar = await sampling_params.get_compiled_grammar(self.output_grammar_compiler)
        request_headers = request.headers if request is not None else {}
        group_request_id = self.alloc_req_id(sampling_params)
        audio_count = len(multimodal_params.audios) if multimodal_params is not None else 0
        image_count = len(multimodal_params.images) if multimodal_params is not None else 0
        self._log_stage_timing(
            group_request_id,
            start_time,
            "received",
            audio_count=audio_count,
            image_count=image_count,
        )

        running_request_registered = False
        if not self.pd_mode.is_P():
            await self._register_running_request()
            running_request_registered = True

        try:
            # RL：进入 generation admission。若当前处于 pause_generation / abort，
            # 在此阻塞等待恢复；若被标记 abort，则直接返回 FINISHED_ABORTED 空结果，
            # 不进入后续 encode / 调度（请求尚未占用 router 资源）。
            if self.rl_controller is not None:
                should_abort = await self.rl_controller.wait_if_generation_paused(group_request_id)
                if should_abort:
                    for output in self.rl_controller.build_aborted_generation_outputs(
                        group_request_id, sampling_params
                    ):
                        yield output
                    return

            original_multimodal_params = None
            if self.is_multinode_tp_master:
                original_multimodal_params = copy.deepcopy(multimodal_params)

            if self.pd_mode.is_P_or_NORMAL():
                await multimodal_params.verify_and_preload(request)
                self._log_stage_timing(
                    group_request_id,
                    start_time,
                    "verify_and_preload_done",
                )

            # 记录请求到达的相关信息
            await self._log_req_header(request_headers, group_request_id)
            # encode
            prompt_ids = await self._encode(prompt, multimodal_params, sampling_params)
            self._log_stage_timing(
                group_request_id,
                start_time,
                "encode_done",
            )

            prompt_tokens = len(prompt_ids)
            prompt_ids = await self._check_and_repair_length(prompt_ids, sampling_params)
            # 监控
            self.metric_client.counter_inc("lightllm_request_count")
            self.metric_client.histogram_observe("lightllm_request_input_length", prompt_tokens)
            self.metric_client.histogram_observe("lightllm_request_max_new_tokens", sampling_params.max_new_tokens)

            self._log_stage_timing(
                group_request_id,
                start_time,
                "check_and_repair_length_done",
            )

            if pd_upload_websocket is not None and self.pd_mode.is_P():
                # 在 pd 模式下的 prefill 节点，为了兼容多模态推理流程，需要先上报 encode 好的 prompt ids，
                # 再等待 pd_master 下发对应请求的 decode 节点信息，然后执行后续流程。
                logger.debug(
                    f"pd prefill node upload group_req_id {group_request_id} prompt ids len : {len(prompt_ids)}"
                )
                upload_prompt_ids = (
                    prompt_ids if isinstance(prompt_ids, array) and prompt_ids.typecode == "q" else array("q", prompt_ids)
                )
                from lightllm.utils.pd_wire_codec import pd_wire_dumps

                await pd_upload_websocket.send(
                    pd_wire_dumps((ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS, group_request_id, upload_prompt_ids))
                )
                del upload_prompt_ids
                # 截止时间要盖住 Decode 拿到请求后的两段资源等待。两段各用一份预算，并且前后分开计时：
                # _alloc_shm_req_indexes 先等共享请求槽，上限是 resource_wait_seconds；
                # 槽到位、请求进入 Router 后，router_arrival_time 重新起算，
                # has_timed_out_waiting_for_inference 再给一整份 resource_wait_seconds。
                # Router 这段不是到点立刻失败。_wait_to_token_package 每 5 秒才查一次，
                # 最坏会在期限之后将近 5 秒才抛出 ServerBusyError，这个错误还要回到这次握手。
                # 所以在两份预算之外再留 15 秒，这是检查迟到和错误传回的余量，不是第三段资源等待。
                # 预算为负表示没有下发资源等待上限（自限流关闭时字段保持 -1，或环境变量显式为负）。
                # 这时没有两段预算可包住，Master 保持原来的 180 秒，避免 Decode 一直不上报时等待没有截止时间。
                # 预算较小时 max 仍保持原来的 180 秒下限。
                resource_wait_seconds = sampling_params.pd_node_resource_wait_timeout_seconds
                if resource_wait_seconds < 0:
                    handshake_timeout = 180
                else:
                    handshake_timeout = max(180, 2 * resource_wait_seconds + 15)
                # 最初比 Master 多留 15 秒。Prefill 只是略早开始等，5 秒足够让 Master 先超时并发送 ABORT。
                handshake_timeout += 5
                try:
                    await asyncio.wait_for(pd_event.wait(), timeout=handshake_timeout)
                except asyncio.TimeoutError:
                    logger.error(
                        f"pd prefill node wait pd_event {handshake_timeout}s time out, group_req_id {group_request_id}"
                    )
                    raise Exception(f"group_req_id {group_request_id} wait pd_event time out")

                decode_node_info: PDDecodeNodeInfo = pd_event.decode_node_info
                sampling_params.pd_kv_trans_params.set(pickle.dumps(decode_node_info))

                if decode_node_info.ready_kv_len == len(prompt_ids) - 1:
                    # 如果 decode 节点的 ready_kv_len 和 prefill encode 的 len(prompt ids) -1 相等，说明不需要进行 prefill
                    # 直接 raise PDPrefillNodeStopGenToken
                    raise PDPrefillNodeStopGenToken(group_request_id=group_request_id)

            if self.pd_mode.is_P():
                # PD Prefill 节点上报 prompt ids 后，需要等待 PD master 从 Decode 节点取得
                # decode_node_info 和 KV 资源信息。Decode 节点容量已满时，这个等待可能持续较长时间，
                # 此时 Prefill 节点尚未进入本地推理。如果提前增加运行请求计数，期间又没有 token
                # 刷新 latest_success_infer_time_mark，/health 会把正常的 Decode 资源等待误判成 Prefill
                # 推理卡死。因此这里只在 Decode 资源分配完成、且确认确实需要执行 prefill 后登记。
                #
                # 这样会缩小 Prefill 节点自身健康检查的覆盖范围：prompt encode、资源上报及 Decode
                # 资源等待阶段不再计入本地推理健康状态。资源分配异常应由 PD master 侧的运行请求计数、
                # Decode 节点健康检查和本地 shm_req 等待超时负责监控，不能依赖 Prefill 推理计数判断。
                await self._register_running_request()
                running_request_registered = True

            # 在申请 SHM 请求槽前完成大语法摘要计算，避免占用槽位或阻塞事件循环。
            compiled_grammar_digest = (
                await self._get_compiled_grammar_digest(sampling_params, compiled_grammar)
                if compiled_grammar is not None
                else None
            )

            # 申请资源并存储。高优先级请求仍以更短的间隔重试；资源等待上限
            # 完全由 PD Master 下发，与请求优先级无关。
            alloced_req_indexes = await self._alloc_shm_req_indexes(
                sampling_params.n,
                high_priority_request=sampling_params.high_priority_request,
                pd_node_resource_wait_timeout_seconds=sampling_params.pd_node_resource_wait_timeout_seconds,
            )
            req_objs: List[Req] = []
            grammar_write_task: Optional[asyncio.Task] = None
            try:
                for i, req_index in enumerate(alloced_req_indexes):
                    req_obj = await self.shm_req_manager.async_get_req_obj_by_index(req_index)
                    req_objs.append(req_obj)
                    req_obj.init(
                        group_request_id + i,
                        prompt_ids,
                        sampling_params,
                        self.tokenizer,
                        chunked_prefill_size=self.args.chunked_prefill_size,
                    )
                    # None 表示没有输出约束；有约束时需在转发 Router 前发布编译结果，供推理进程加载。
                    if compiled_grammar is not None:
                        if len(compiled_grammar) >= _GRAMMAR_OFFLOAD_THRESHOLD_BYTES:
                            grammar_write_task = asyncio.create_task(
                                asyncio.to_thread(
                                    req_obj.set_compiled_grammar,
                                    compiled_grammar,
                                    compiled_grammar_digest,
                                )
                            )
                            await asyncio.shield(grammar_write_task)
                            grammar_write_task = None
                        else:
                            req_obj.set_compiled_grammar(compiled_grammar, compiled_grammar_digest)
            except BaseException:
                await self._release_unregistered_shm_reqs(
                    alloced_req_indexes=alloced_req_indexes,
                    req_objs=req_objs,
                    grammar_write_task=grammar_write_task,
                )
                raise
            self._log_stage_timing(
                group_request_id,
                start_time,
                "shm_req_init_done",
            )

            logger.debug(
                f"alloc shm_req for req_id {group_request_id}, "
                f"shm_req num: {sampling_params.n} details (req_id, index_in_shm_mem):  "
                f"{[(req_obj.request_id, req_obj.index_in_shm_mem) for req_obj in req_objs]}"
            )

            need_output_logprobs_meta = self._needs_output_logprobs_metadata(sampling_params, request)
            req_status = ReqStatus(
                group_request_id,
                multimodal_params,
                req_objs,
                start_time,
                need_output_logprobs_meta=need_output_logprobs_meta,
            )
            self.req_id_to_out_inf[group_request_id] = req_status
            # RL：请求已登记到 req_id_to_out_inf 并即将转发下游，从 admission gate
            # 注销，避免 pause 统计里仍把它算作“等待准入”的 pending 请求。
            if self.rl_controller is not None:
                await self.rl_controller.unregister_generation_admission(group_request_id)

            await self.transfer_to_next_module_or_node(
                prompt, sampling_params, original_multimodal_params, req_status.group_req_objs
            )
            self._log_stage_timing(
                group_request_id,
                start_time,
                "request_forwarded",
            )

            results_generator = self._wait_to_token_package(
                start_time,
                prompt_ids,
                group_request_id,
                sampling_params,
                req_status,
                request,
            )

            # 计算输入 token 使用量统计
            image_tokens, audio_tokens = self._count_multimodal_tokens(multimodal_params)
            text_tokens = len(prompt_ids) - (image_tokens + audio_tokens)
            input_usage = {
                "input_text_tokens": text_tokens,
                "input_audio_tokens": audio_tokens,
                "input_image_tokens": image_tokens,
            }

            is_first_gen_token = True
            async for sub_req_id, request_output, metadata, finish_status in results_generator:
                # 只有第一个生成的 token 的 metadata 中包含 input_usage
                if is_first_gen_token:
                    metadata["input_usage"] = input_usage
                    is_first_gen_token = False

                yield sub_req_id, request_output, metadata, finish_status

        except (asyncio.CancelledError, BaseException) as e:
            if isinstance(e, ClientDisconnected):
                logger.warning(f"group_request_id: {group_request_id} {e.reason}")
            elif isinstance(e, asyncio.CancelledError):
                logger.warning(f"group_request_id: {group_request_id} has been cancelled")
            else:
                logger.warning(f"group_request_id: {group_request_id} has exception {str(e)}")

            # error need to release multimodel resources.
            # 对于还没有形成正式请求对象管理的多模态资源，需要单独自己释放
            # 已经放入到 req_id_to_out_inf 中的请求对象，由统一的回收循环
            # 进行回收。
            if group_request_id not in self.req_id_to_out_inf:
                await self._release_multimodal_resources(multimodal_params)
            await self.abort(group_request_id)
            raise e
        finally:
            # RL：兜底注销 generation admission（含中途异常 / abort 提前 return），
            # 防止 pending 请求泄漏导致 pause 无法正确结束。
            if self.rl_controller is not None:
                await self.rl_controller.unregister_generation_admission(group_request_id)
            if running_request_registered:
                await self._unregister_running_request()
        return

    def _count_multimodal_tokens(self, multimodal_params: MultimodalParams) -> Tuple[int, int]:
        image_tokens = 0
        audio_tokens = 0

        if self.enable_multimodal and self.pd_mode.is_P_or_NORMAL() and multimodal_params is not None:
            for img in multimodal_params.images:
                if img.token_num is not None:
                    image_tokens += img.token_num
            for audio in multimodal_params.audios:
                if audio.token_num is not None:
                    audio_tokens += audio.token_num

        return image_tokens, audio_tokens

    async def _alloc_shm_req_indexes(
        self,
        req_num: int,
        high_priority_request: bool = False,
        pd_node_resource_wait_timeout_seconds: int = -1,
    ) -> List[int]:
        """为一个请求一次性申请全部 shm_req 索引，等待时不占用部分槽。

        PD Master 下发非负值时启用资源等待超时，负数表示无限等待。多机 TP slave
        不独立限流，由 master 节点统一判断。请求优先级只影响重试间隔，不影响超时值。
        """
        if req_num > self.args.running_max_req_size:
            raise ValueError(
                f"req_num ({req_num}) must not exceed running_max_req_size ({self.args.running_max_req_size})"
            )
        alloc_timeout_seconds = None
        # 多机 TP 各 rank 必须保持请求执行一致；slave 若按本地计时独立超时退出，可能导致
        # master/其他 rank 继续进入 collective 而发生状态不一致或阻塞，因此超时由 master 统一决策。
        if not self.is_multinode_tp_slave and pd_node_resource_wait_timeout_seconds >= 0:
            alloc_timeout_seconds = pd_node_resource_wait_timeout_seconds
        alloc_deadline = time.monotonic() + alloc_timeout_seconds if alloc_timeout_seconds is not None else None

        # 空闲槽不足时整组重试，避免多个 n > 1 的请求各占部分槽后互相等待。
        alloced_req_indexes = await self.shm_req_manager.async_alloc_req_indexes(req_num)
        # 保持相同的退避起点，仅通过系数让高优先级请求更快地重新尝试获取 shm_req。
        sleep_time_factor = 0.2 if high_priority_request else 1
        sleep_time = 0.1
        while alloced_req_indexes is None:
            if alloc_deadline is not None and time.monotonic() >= alloc_deadline:
                logger.warning(
                    f"{self.args.run_mode} node shm_req allocation timed out after "
                    f"{alloc_timeout_seconds} seconds"
                )  # fmt: skip
                raise ServerBusyError(
                    f"PD {self.args.run_mode} node is busy: unable to allocate a shm_req object "
                    f"within {alloc_timeout_seconds} seconds"
                )
            await asyncio.sleep(sleep_time * sleep_time_factor)
            sleep_time = min(1, sleep_time * 1.1)
            alloced_req_indexes = await self.shm_req_manager.async_alloc_req_indexes(req_num)
        return alloced_req_indexes

    async def _log_req_header(self, request_headers, group_request_id: int):
        return

    async def _encode(
        self,
        prompt: Union[str, Sequence[int], np.ndarray],
        multimodal_params: MultimodalParams,
        sampling_params: SamplingParams,
    ):
        if isinstance(prompt, str):
            # pre-verify prompt length
            # The average character length per token is always less than 8
            # TODO: automatically calculate the average character length per token
            max_prompt_chars = self.max_req_total_len * 8
            if len(prompt) > max_prompt_chars:
                raise InvalidRequestError(
                    f"prompt text length {len(prompt)} exceeds the character limit {max_prompt_chars}, "
                    f"the request is rejected before tokenization."
                )

            if self.enable_multimodal:
                multimodal_params.verify_resource_limits()
                await self._alloc_multimodal_resources(multimodal_params, sampling_params)
                prompt_ids = await asyncio.to_thread(
                    self.tokenizer.encode,
                    prompt,
                    multimodal_params,
                    add_special_tokens=sampling_params.add_special_tokens,
                )
            else:
                prompt_ids = await asyncio.to_thread(
                    self.tokenizer.encode,
                    prompt,
                    add_special_tokens=sampling_params.add_special_tokens,
                )

            if self.args.detail_log:
                logger.debug(
                    f"req_id: {sampling_params.group_request_id} prompt: {prompt}\n"
                    f"samplingparmas: {sampling_params.to_dict()}\n"
                    f"token_ids: {prompt_ids}"
                )
            return prompt_ids

        if isinstance(prompt, np.ndarray):
            if self.pd_mode.is_D() and prompt.ndim == 1 and prompt.dtype == np.int64:
                return prompt
            raise InvalidRequestError("PD Decode prompt arrays must be one-dimensional int64 arrays.")

        if isinstance(prompt, array) and prompt.typecode == "q":
            if self.pd_mode.is_D():
                return np.frombuffer(prompt, dtype=np.int64)
            if self.pd_mode.is_P():
                has_mm = multimodal_params is not None and bool(multimodal_params.images or multimodal_params.audios)
                if has_mm:
                    raise InvalidRequestError(
                        "PD Prefill pretokenized array prompts must not carry multimodal images or audios."
                    )
                if self.enable_multimodal and not getattr(
                    self.tokenizer, "supports_pure_text_pretokenized_forward", False
                ):
                    raise InvalidRequestError(
                        "PD Prefill multimodal tokenizer does not opt in to pretokenized array prompts."
                    )
                arr_view = np.frombuffer(prompt, dtype=np.int64)
                if arr_view.size > 0 and (int(arr_view.min()) < 0 or int(arr_view.max()) >= self.vocab_size):
                    raise InvalidRequestError("The input contains token IDs outside the model vocabulary.")
                return prompt

        # 这里的校验对多模态不是很充分, to do
        if all(map(isinstance, prompt, repeat(int))):
            if not self.enable_multimodal and self.pd_mode.is_P_or_NORMAL():
                if all(0 <= e < self.vocab_size for e in prompt):
                    return prompt
                else:
                    raise InvalidRequestError("The input contains token IDs outside the model vocabulary.")
            else:
                if self.enable_multimodal and self.pd_mode.is_P_or_NORMAL():
                    has_mm = multimodal_params is not None and bool(
                        multimodal_params.images or multimodal_params.audios
                    )
                    if not has_mm and getattr(self.tokenizer, "supports_pure_text_pretokenized_forward", False):
                        if all(0 <= e < self.vocab_size for e in prompt):
                            return prompt
                        raise InvalidRequestError("The input contains token IDs outside the model vocabulary.")
                    multimodal_params.verify_resource_limits()
                    await self._alloc_multimodal_resources(multimodal_params, sampling_params)
                    # prompt 已是 List[int]（预分词），但仍可能携带 images/audios。
                    # 多模态 tokenizer.encode 不会对 int 再做文本分词，而是在已有 ids 上
                    # 展开 image/audio 占位 token（如 <img></img> -> 连续 token_id）。
                    # 因此，这里需要再次调用 tokenizer.encode 来展开 image/audio 占位 token。
                    return self.tokenizer.encode(
                        prompt,
                        multimodal_params,
                        add_special_tokens=sampling_params.add_special_tokens,
                    )
                return prompt
        else:
            raise InvalidRequestError("The input prompt must be a string or a list of token IDs.")
        return

    def get_real_supported_max_req_total_len(self):
        # 得到系统真正能支持的最大长度，同时收到启动参数中模型支持长度的限制，也收到token容量的限制。
        # MTP overlap 模式下，达到最大输出长度时，可能仍有部分 accepted token 已提交但停止状态尚未生效；
        # 同时下一轮 overlap 还需要为 target verify 和 draft token 保留 KV 位置。因此按三倍
        # (mtp_step + 1) 预留额外 token，避免请求逻辑长度贴近总容量时发生 KV 申请失败。
        mtp_overlap_token_reserve = 3 * (self.args.mtp_step + 1)
        # 调度器会把单请求的 KV 资源向上扩展到 page_size 的整数倍。额外预留一个页面，
        # 可以在输入阶段截断物理容量不足的请求，避免请求进入等待队列后始终无法被调度。
        return min(
            self.shm_max_total_token_num.get_value() - 36 - mtp_overlap_token_reserve - self.args.page_size,
            self.max_req_total_len,
        )

    async def _check_and_repair_length(
        self, prompt_ids: Union[Sequence[int], np.ndarray], sampling_params: SamplingParams
    ):
        prompt_tokens = len(prompt_ids)
        if prompt_tokens == 0:
            raise InvalidRequestError("The input prompt must not be empty.")
        # -36 用于保留通用边界余量，MTP overlap 所需的额外 KV 窗口由
        # get_real_supported_max_req_total_len 单独扣除。
        real_supported_max_req_total_len = self.get_real_supported_max_req_total_len()

        if prompt_tokens + sampling_params.max_new_tokens > real_supported_max_req_total_len:
            # 修改默认逻辑，如果 prompt_tokens + max_new_tokens 长度超过总的允许长度，则将
            # 修改 max_new_tokens 的值，使其满足合法约束。
            new_max_new_tokens = real_supported_max_req_total_len - prompt_tokens
            if new_max_new_tokens > 0:
                logger.debug(
                    f"the input prompt token len {prompt_tokens} + max_new_tokens"
                    f"{sampling_params.max_new_tokens} > {real_supported_max_req_total_len},"
                    f"so change max_new_tokens to {new_max_new_tokens}"
                )
                sampling_params.max_new_tokens = new_max_new_tokens
            else:
                raise InvalidRequestError(
                    f"This model's maximum context length is {real_supported_max_req_total_len} tokens. "
                    f"However, you requested {sampling_params.max_new_tokens} output tokens and your prompt "
                    f"contains {prompt_tokens} input tokens, for a total of "
                    f"{prompt_tokens + sampling_params.max_new_tokens} tokens. Please reduce the length of "
                    f"the input prompt or the number of requested output tokens."
                )

        # last repaired
        req_total_len = len(prompt_ids) + sampling_params.max_new_tokens
        if req_total_len > self.max_req_total_len:
            raise InvalidRequestError(
                f"This model's maximum context length is {self.max_req_total_len} tokens. "
                f"However, you requested {sampling_params.max_new_tokens} output tokens and your prompt "
                f"contains {prompt_tokens} input tokens, for a total of {req_total_len} tokens. "
                f"Please reduce the length of the input prompt or the number of requested output tokens."
            )

        return prompt_ids

    async def transfer_to_next_module_or_node(
        self,
        prompt: str,
        sampling_params: SamplingParams,
        original_multimodal_params: MultimodalParams,
        group_req_objs: Optional[GroupReqObjs] = None,
    ):
        # 多节点纯tp 运行模式下，master 节点需要将请求转发给slave节点.
        if self.is_multinode_tp_master:
            for sender in self.multinode_req_manager:
                sender.send_pyobj(
                    (prompt, sampling_params, original_multimodal_params),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

        await self.transfer_to_next_module(group_req_objs)
        return

    async def transfer_to_next_module(
        self,
        group_req_objs: Optional[GroupReqObjs] = None,
    ):

        if self.pd_mode.is_P_or_NORMAL():
            if not self.args.disable_vision:
                self.send_to_visual.send_pyobj(group_req_objs.to_group_req_index(), protocol=pickle.HIGHEST_PROTOCOL)
                return

            if not self.args.disable_audio:
                self.send_to_audio.send_pyobj(group_req_objs.to_group_req_index(), protocol=pickle.HIGHEST_PROTOCOL)
                return

            if self.args.enable_cpu_cache:
                self.send_to_multi_level_kv_cache.send_pyobj(
                    group_req_objs.to_group_req_index(),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                return

            self.send_to_router.send_pyobj(
                group_req_objs.to_group_req_index(),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            return

        if self.pd_mode.is_D():
            # 在 D 模式下，不需要传输真的多模态参数，因为其已经被 P 处理好了
            if self.args.enable_cpu_cache:
                self.send_to_multi_level_kv_cache.send_pyobj(
                    group_req_objs.to_group_req_index(),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                return

            self.send_to_router.send_pyobj(
                group_req_objs.to_group_req_index(),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            return

        assert False, "dead code path"
        return

    async def _wait_to_token_package(
        self,
        start_time,
        prompt_ids: Union[Sequence[int], np.ndarray],
        group_request_id: int,
        sampling_params: SamplingParams,
        req_status: "ReqStatus",
        request: Request,
    ):

        event = req_status.event
        unfinished_count = sampling_params.best_of
        out_token_counter = 0
        sub_req_id_to_mtp_accepted_token_num: Dict[int, int] = {}
        sub_req_id_to_mtp_verify_token_num: Dict[int, int] = {}
        sub_req_id_to_mtp_verify_step_num: Dict[int, int] = {}
        first_token_cost_ms = sys.float_info.max
        prompt_tokens = len(prompt_ids)
        is_first_token = True

        while True:
            try:
                await asyncio.wait_for(event.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass

            # 多机 TP slave 只跟随 master 执行，不能独立判定超时并中止请求。
            # handle_loop 把输出（含终态 token）搬进 out_token_info_list 后，out_tokens_queue
            # 即为空；若此时 detoken 已置 can_released_mark 且推理侧已归还引用计数，
            # recycle_resource_loop 可能在当前协程消费首 token（is_first_token 仍为 True）前
            # 就回收该共享请求槽。随后新请求复用此槽会重置 infer_start_time=0 并写入自己的
            # router_arrival_time 与超时配置；当等待超时设为 0（或极小值）或事件循环严重卡顿时，
            # 若仍调用 has_timed_out_waiting_for_inference()，会误读新请求状态并对已有打包输出的
            # 请求错抛 ServerBusyError。因此已有输出时不再依据共享槽判定等待推理超时。
            if (
                is_first_token
                and not req_status.out_token_info_list
                and not self.is_multinode_tp_slave
                and req_status.has_timed_out_waiting_for_inference()
            ):
                resource_wait_timeout_seconds = sampling_params.pd_node_resource_wait_timeout_seconds
                raise ServerBusyError(
                    f"PD {self.args.run_mode} node is busy: request did not enter inference "
                    f"within {resource_wait_timeout_seconds} seconds"
                )

            if request is not None and await request.is_disconnected():
                await self.abort(group_request_id)
                raise ClientDisconnected(
                    group_request_id=group_request_id, reason="_wait_to_token_package check network disconnected"
                )

            # 只在锁内取走当前批次，yield 必须在锁外执行：慢速客户端挂起生成器时若仍持有锁，
            # 会阻塞 handle_loop 对所有请求的 token 搬运，导致请求资源无法回收。
            async with req_status.lock:
                event.clear()
                token_batch = req_status.out_token_info_list
                req_status.out_token_info_list = []

            for sub_req_id, out_str, metadata, finish_status in token_batch:
                if (
                    self.pd_mode.is_D()
                    and finish_status.is_finished_pd_decode_capacity()
                    and metadata.get("count_output_tokens") == 1
                ):
                    # D 命中 CPU cache 后先等待异步 H2D，再为未命中的 KV 分配空间并提交 PD 接收任务。
                    # 等待期间其他请求可能消耗容量，导致 H2D 完成后无法补齐 KV，在提交接收任务前就结束。
                    # 清理流程通过 mark_simulated_finished 追加一个模拟 EOS：此前真实输出为 0，
                    # 所以 count_output_tokens 为 1；这里也覆盖其他首 token 前的容量失败。
                    # 未提交接收任务就不会上报 KV 握手，Master 可能仍在等待 up_status_event；
                    # 普通终态 token 只唤醒输出事件，会让 Master 一直等到握手超时。
                    # 转为 ServerBusyError 后，经 PD_UPLOAD_SERVER_BUSY 通知 Master 设置错误并唤醒握手等待。
                    # 已有真实输出时，模拟 EOS 的计数至少为 2，仍走原来的容量不足分段续跑流程。
                    raise ServerBusyError("PD decode node is busy: insufficient KV capacity before the first token")
                # pd master 节点需要这个做统计信息， 所以放在元数据中返回给 pd master 节点
                metadata["prompt_tokens"] = prompt_tokens

                gpu_prompt_cache_len = metadata.pop("prompt_cache_len", 0)
                cpu_prompt_cache_len = metadata.pop("cpu_prompt_cache_len", 0)
                disk_prompt_cache_len = metadata.pop("disk_prompt_cache_len", 0)
                metadata["prompt_cache_len"] = gpu_prompt_cache_len + cpu_prompt_cache_len + disk_prompt_cache_len
                sub_req_id_to_mtp_accepted_token_num[sub_req_id] = metadata.get("mtp_accepted_token_num", 0)
                cur_mtp_verify_token_num = metadata.get("mtp_verify_token_num", 0)
                sub_req_id_to_mtp_verify_token_num[sub_req_id] = cur_mtp_verify_token_num
                cur_mtp_verify_step_num = metadata.get("mtp_verify_step_num", 0)
                sub_req_id_to_mtp_verify_step_num[sub_req_id] = cur_mtp_verify_step_num

                if is_first_token:
                    first_token_cost_ms = (time.time() - start_time) * 1000
                    is_first_token = False
                    self.first_time_costs.add(first_token_cost_ms)

                out_token_counter += 1

                # update inference timemark
                self.latest_success_infer_time_mark.set_value(int(time.time()))

                yield sub_req_id, out_str, metadata, finish_status
                # 如果有子请求完成，就更新计数
                if finish_status.is_finished():
                    unfinished_count -= 1

                if unfinished_count == 0:
                    total_cost_time_ms = (time.time() - start_time) * 1000
                    mean_per_token_cost_time_ms = (total_cost_time_ms - first_token_cost_ms) / out_token_counter
                    self.per_token_costs.add(mean_per_token_cost_time_ms)
                    x_request_id = request.headers.get("X-Request-Id", "") if request is not None else ""
                    x_session_id = request.headers.get("X-Session-Id", "") if request is not None else ""
                    gpu_prompt_cache_ratio = gpu_prompt_cache_len / prompt_tokens
                    cpu_prompt_cache_ratio = cpu_prompt_cache_len / prompt_tokens
                    disk_prompt_cache_ratio = disk_prompt_cache_len / prompt_tokens
                    prompt_cache_len = gpu_prompt_cache_len + cpu_prompt_cache_len + disk_prompt_cache_len
                    prompt_cache_ratio = prompt_cache_len / prompt_tokens
                    generation_throughput = out_token_counter / max(total_cost_time_ms / 1000.0, 1e-6)

                    mtp_accepted_token_num = sum(sub_req_id_to_mtp_accepted_token_num.values())
                    mtp_verify_token_num = sum(sub_req_id_to_mtp_verify_token_num.values())
                    mtp_total_verify_steps = sum(sub_req_id_to_mtp_verify_step_num.values())
                    if mtp_total_verify_steps <= 0:
                        mtp_total_verify_steps = out_token_counter - mtp_accepted_token_num
                    mtp_avg_token_per_step = out_token_counter / max(mtp_total_verify_steps, 1)
                    mtp_avg_verify_tokens_per_step = mtp_verify_token_num / max(mtp_total_verify_steps, 1)
                    mtp_avg_accepted_tokens_per_step = mtp_accepted_token_num / max(mtp_total_verify_steps, 1)
                    format_start_time = datetime.datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
                    logger.debug(
                        f"X-Request-Id:{x_request_id} "
                        f"X-Session-Id:{x_session_id} start_time:{format_start_time} "
                        f"lightllm_req_id:{group_request_id} first_token_cost:{first_token_cost_ms}ms "
                        f"total_cost_time:{total_cost_time_ms}ms,out_token_counter:{out_token_counter} "
                        f"mean_per_token_cost_time: {mean_per_token_cost_time_ms}ms "
                        f"prompt_token_num:{prompt_tokens} "
                        f"gpu cache hit: {gpu_prompt_cache_ratio > 0} "
                        f"gpu_prompt_cache_len:{gpu_prompt_cache_len} "
                        f"gpu_prompt_cache_ratio:{gpu_prompt_cache_ratio} "
                        f"cpu cache hit: {cpu_prompt_cache_len > 0} "
                        f"cpu_prompt_cache_len:{cpu_prompt_cache_len} "
                        f"cpu_prompt_cache_ratio:{cpu_prompt_cache_ratio} "
                        f"disk cache hit: {disk_prompt_cache_len > 0} "
                        f"disk_prompt_cache_len:{disk_prompt_cache_len} "
                        f"disk_prompt_cache_ratio:{disk_prompt_cache_ratio} "
                        f"mtp_accepted_token_num:{mtp_accepted_token_num} "
                        f"mtp_total_verify_steps:{mtp_total_verify_steps} "
                        f"mtp_total_verify_tokens:{mtp_verify_token_num} "
                        f"mtp_avg_token_per_step:{mtp_avg_token_per_step} "
                        f"mtp_avg_accepted_tokens_per_step:{mtp_avg_accepted_tokens_per_step} "
                        f"mtp_avg_verify_tokens_per_step:{mtp_avg_verify_tokens_per_step} "
                    )

                    self.metric_client.histogram_observe("lightllm_cache_length", prompt_cache_len)
                    self.metric_client.histogram_observe("lightllm_cache_ratio", prompt_cache_ratio)
                    self.metric_client.counter_inc_by("lightllm_prompt_tokens_total", prompt_tokens)
                    self.metric_client.counter_inc_by("lightllm_generation_tokens_total", out_token_counter)
                    self.metric_client.gauge_set("lightllm_cache_hit_rate", prompt_cache_ratio)
                    self.metric_client.gauge_set("lightllm_gen_throughput", generation_throughput)
                    self.metric_client.histogram_observe(
                        "lightllm_request_inference_duration", total_cost_time_ms / 1000.0
                    )
                    self.metric_client.histogram_observe(
                        "lightllm_request_mean_time_per_token_duration", mean_per_token_cost_time_ms / 1000.0
                    )
                    self.metric_client.histogram_observe(
                        "lightllm_request_first_token_duration", first_token_cost_ms / 1000.0
                    )
                    self.metric_client.histogram_observe("lightllm_request_generated_tokens", out_token_counter)
                    self.metric_client.counter_inc("lightllm_request_success")
                    self.metric_client.histogram_observe(
                        "lightllm_request_mtp_avg_token_per_step", mtp_avg_token_per_step
                    )

                    return
        return

    async def stop_request(self, request_id: int):
        """停止指定 choice，保留同组其他请求。"""
        from .req_id_generator_server import convert_sub_id_to_group_id

        req_status = self.req_id_to_out_inf.get(convert_sub_id_to_group_id(request_id))
        if req_status is not None:
            for req in req_status.group_req_objs.shm_req_objs:
                if req.request_id == request_id and not req.finish_status.is_finished():
                    req.is_aborted = True

    async def abort(self, group_req_id: int) -> bool:
        req_status: ReqStatus = self.req_id_to_out_inf.get(group_req_id, None)
        if req_status is None:
            return False

        group_req_objs: GroupReqObjs = req_status.group_req_objs
        for req in group_req_objs.shm_req_objs:
            req.is_aborted = True
        return True

    def _get_router_profiler_client(self):
        router_profiler_client = getattr(self, "router_profiler_client", None)
        if router_profiler_client is None or getattr(router_profiler_client, "closed", False):
            from lightllm.utils.retry_utils import retry

            self.router_profiler_client = retry(max_attempts=20, wait_time=0.5)(rpyc.connect)(
                "localhost",
                get_shm_port_args().router_profiler_port,
                config={"allow_pickle": True},
            )
            self.router_profiler_client._channel.stream.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return self.router_profiler_client

    async def profiler_cmd(self, cmd: Literal["start", "stop"]):
        client = self._get_router_profiler_client()
        client.root.profiler_cmd(cmd)

    async def recycle_resource_loop(self):
        pre_time_mark = time.time()

        while True:
            try:
                await asyncio.wait_for(self.recycle_event.wait(), timeout=0.02)
            except asyncio.TimeoutError:
                pass
            self.recycle_event.clear()

            # 清理已经处理完的可以删除的请求
            release_req_status: List[ReqStatus] = []
            for group_req_id_ in list(self.req_id_to_out_inf.keys()):
                req_status: ReqStatus = self.req_id_to_out_inf.get(group_req_id_, None)
                if req_status is not None and req_status.can_release():
                    release_req_status.append(req_status)

            for req_status in release_req_status:
                self.req_id_to_out_inf.pop(req_status.group_req_objs.group_req_id, None)
                for req in req_status.group_req_objs.shm_req_objs:
                    await self.shm_req_manager.async_put_back_req_obj(req)
                    await self.shm_req_manager.async_release_req_index(req.index_in_shm_mem)
                await self._release_multimodal_resources(req_status.group_req_objs.multimodal_params)

            # 汇总仍在途的请求数，避免逐条刷屏。
            if time.time() - pre_time_mark > 120:
                pre_time_mark = time.time()
                left_count = 0
                releasable_count = 0
                for group_req_id_ in list(self.req_id_to_out_inf.keys()):
                    req_status: ReqStatus = self.req_id_to_out_inf.get(group_req_id_, None)
                    if req_status is None:
                        continue
                    left_count += 1
                    if req_status.group_req_objs.shm_req_objs[0].can_released_mark:
                        releasable_count += 1
                if left_count > 0:
                    logger.debug(f"httpserver_left_reqs count={left_count} releasable={releasable_count}")
        return

    async def _drain_group_req_tokens(self, group_req_id_: int) -> bool:
        """Drain ready tokens for one request group. Returns True if paced stop_sequences still has queued tokens."""
        req_status = self.req_id_to_out_inf.get(group_req_id_, None)
        if req_status is None:
            return False

        token_list = []
        needs_paced_followup = False
        for req in req_status.group_req_objs.shm_req_objs:
            req_id = req.request_id
            stop_seqs = getattr(req.sample_params, "stop_sequences", None)
            has_stop_seqs = getattr(stop_seqs, "size", 0) > 0
            if req.out_tokens_queue.is_full() or not has_stop_seqs:
                read_token_count = LIGHTLLM_OUT_TOKEN_QUEUE_SIZE
            else:
                read_token_count = 1

            for _ in range(read_token_count):
                if not req.out_tokens_queue.is_empty():
                    text, src_index, special, count_output_tokens = req.out_tokens_queue.peek()
                    token_logprob = float(req.shm_logprobs.arr["logprob"][src_index])
                    req.cumlogprob += token_logprob
                    metadata = {
                        "id": int(req.shm_prompt_ids.arr[src_index]),
                        "logprob": token_logprob,
                        "cumlogprob": float(req.cumlogprob) / count_output_tokens,
                        "special": special,
                        "count_output_tokens": count_output_tokens,
                        "prompt_cache_len": req.prompt_cache_len,
                        "cpu_prompt_cache_len": req.cpu_prompt_cache_len,
                        "disk_prompt_cache_len": req.disk_prompt_cache_len,
                        "mtp_accepted_token_num": req.mtp_accepted_token_num,
                        "mtp_verify_token_num": req.mtp_verify_token_num,
                        "mtp_verify_step_num": req.mtp_verify_step_num,
                    }
                    need_logprobs_meta = getattr(req_status, "need_output_logprobs_meta", True)
                    if (
                        need_logprobs_meta
                        or req.sample_params.output_top_logprobs >= 0
                        or req.sample_params.prompt_logprobs >= 0
                    ):
                        metadata["logprobs"] = req.get_output_logprobs_metadata(src_index, self.tokenizer)
                    else:
                        metadata["logprobs"] = {}
                    if self.args.use_reward_model:
                        metadata["score"] = float(req.reward_score)

                    if req.finish_token_index != src_index:
                        finish_status = FinishStatus(FinishStatus.NO_FINISH)
                    else:
                        finish_status = FinishStatus(req.finish_status.status)

                        await req.merge_final_token_metadata(
                            metadata,
                            self.tokenizer,
                            enable_return_routed_experts=self.args.enable_return_routed_experts,
                        )

                        # mark_simulated_finished 追加的 EOS 只负责唤醒 Detoken/HTTP wait。
                        # 对外将它转换成无 token 的 finish marker，VERL 会按 id=None
                        # 跳过 token/logprob，同时仍可读取 finish status 和路由信息。
                        if finish_status.status == FinishStatus.FINISHED_ABORTED:
                            text = ""
                            metadata["id"] = None
                            metadata["logprob"] = None
                            metadata["logprobs"] = {}

                    if (
                        req.sample_params.output_top_logprobs > 0
                        and not finish_status.is_error_finished()
                        and not finish_status.is_finished_pd_decode_capacity()
                    ):
                        token_ids, logprobs = req.output_topk_logprobs_row(
                            output_index=count_output_tokens - 1
                        )
                        metadata["output_top_logprobs"] = [
                            (int(token_id), float(score))
                            for token_id, score in zip(token_ids, logprobs)
                            if token_id >= 0
                        ]

                    req.out_tokens_queue.pop_no_ret()
                    token_list.append((req_id, text, metadata, finish_status))
                else:
                    break

            if has_stop_seqs and not req.out_tokens_queue.is_empty():
                needs_paced_followup = True

        if token_list:
            async with req_status.lock:
                req_status.out_token_info_list.extend(token_list)
                req_status.event.set()
        return needs_paced_followup

    def _collect_ready_group_req_ids(self, msg, ready_ids: set) -> bool:
        """Merge a ZMQ wakeup payload into ready_ids. Returns True if a full scan is required."""
        if msg is None:
            return True
        if isinstance(msg, (tuple, list, set, frozenset)):
            active = self.req_id_to_out_inf
            for gid in msg:
                if gid in active:
                    ready_ids.add(gid)
            return False
        return True

    async def handle_loop(self):
        self.recycle_event = asyncio.Event()
        asyncio.create_task(self.recycle_resource_loop())

        # 多节点tp模式下的slave节点，需要开启一个协程task用来接收
        # master 转发过来的请求对象。
        if self.is_multinode_tp_slave:
            asyncio.create_task(self.loop_for_request())

        if self.pd_mode.is_P_or_D():
            from lightllm.server.httpserver.pd_loop import pd_handle_loop, timer_log

            asyncio.create_task(timer_log(self))
            if self.pd_mode.is_P() and self.args.use_dp_split_mode_connect_pd_master:
                for dp_index in range(max(1, self.args.dp // self.args.nnodes)):
                    asyncio.create_task(pd_handle_loop(self, dp_index))
            else:
                asyncio.create_task(pd_handle_loop(self))

        last_full_scan_ts = time.monotonic()
        full_scan_interval = getattr(self, "_ready_id_full_scan_interval", 0.2)

        while True:
            full_scan = False
            ready_ids = set()
            try:
                msg = await asyncio.wait_for(self.zmq_recv_socket.recv_pyobj(), timeout=0.05)
            except asyncio.TimeoutError:
                full_scan = True
            else:
                full_scan = self._collect_ready_group_req_ids(msg, ready_ids)
                if not full_scan:
                    for _ in range(_MAX_ZMQ_DRAIN_MSGS - 1):
                        try:
                            extra = await self.zmq_recv_socket.recv_pyobj(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if self._collect_ready_group_req_ids(extra, ready_ids):
                            full_scan = True
                            break

            now = time.monotonic()
            if not full_scan and (now - last_full_scan_ts) >= full_scan_interval:
                full_scan = True

            try:
                if full_scan:
                    target_ids = list(self.req_id_to_out_inf.keys())
                    last_full_scan_ts = now
                else:
                    target_ids = list(ready_ids)

                paced_stop_ids = []
                for group_req_id_ in target_ids:
                    if await self._drain_group_req_tokens(group_req_id_):
                        paced_stop_ids.append(group_req_id_)

                # Give waiting consumer coroutines an event-loop turn between paced stop-sequence reads
                # so stop-match abort can fire before subsequent queued tokens are popped.
                remaining_turns = LIGHTLLM_OUT_TOKEN_QUEUE_SIZE
                while paced_stop_ids and remaining_turns > 0:
                    remaining_turns -= 1
                    await asyncio.sleep(0)
                    next_paced = []
                    for group_req_id_ in paced_stop_ids:
                        if await self._drain_group_req_tokens(group_req_id_):
                            next_paced.append(group_req_id_)
                    paced_stop_ids = next_paced
            except BaseException as e:
                logger.exception(str(e))
                raise e

            self.recycle_event.set()
        return

    async def _register_running_request(self):
        """登记一个开始运行的请求，必须与 ``_unregister_running_request`` 配对调用。

        当运行请求数从 0 变为 1 时，同时刷新健康检查时间，避免服务长时间空闲后
        刚开始处理新请求就被误判为推理超时。
        """
        async with self._run_reqs_count_lock:
            prev = self.run_reqs_count_mark.get_value()
            self.run_reqs_count_mark.set_value(prev + 1)
            if prev == 0:
                self.latest_success_infer_time_mark.set_value(int(time.time()))

    async def _unregister_running_request(self):
        """注销一个结束运行的请求，必须在 finally 中与登记操作配对调用。"""
        async with self._run_reqs_count_lock:
            self.run_reqs_count_mark.set_value(self.run_reqs_count_mark.get_value() - 1)


class ReqStatus:
    def __init__(
        self,
        group_request_id,
        multimodal_params,
        req_objs: List[Req],
        start_time,
        need_output_logprobs_meta: bool = True,
    ) -> None:
        self.lock = asyncio.Lock()
        self.event = asyncio.Event()
        self.group_req_objs = GroupReqObjs(
            group_req_id=group_request_id,
            multimodal_params=multimodal_params,
            shm_req_objs=req_objs,
            time_mark=start_time,
        )
        self.out_token_info_list = []
        self.need_output_logprobs_meta = need_output_logprobs_meta

    def has_timed_out_waiting_for_inference(self) -> bool:
        """按 PD Master 下发的资源等待上限判断请求是否在 Router 中超时。"""
        current_time = time.monotonic()
        reqs = self.group_req_objs.shm_req_objs
        # 组内任一请求已经进入新 batch，说明整个请求组已经开始执行，不能再按 Router 等待超时清理。
        if any(req.infer_start_time > 0 for req in reqs):
            return False
        timeout_seconds = reqs[0].sample_params.pd_node_resource_wait_timeout_seconds
        if timeout_seconds < 0:
            return False

        for req in reqs:
            if req.router_arrival_time > 0 and current_time - req.router_arrival_time >= timeout_seconds:
                return True
        return False

    def can_release(self):
        for req in self.group_req_objs.shm_req_objs:
            if not req.can_release():
                return False
        return True


def wait_httpserver_workers(worker_num: int) -> None:
    """等本节点全部 httpserver 完成初始化后再继续。

    目录按服务名分开。进程先拿文件锁，数目录里已有的文件，再放一个随机名字的文件。
    放下之后人数刚满的那个进程删掉整个目录。其他进程已经放开锁，看到目录没了就继续。
    """
    if worker_num <= 1:
        return
    import os
    import shutil
    import uuid
    from filelock import FileLock
    from lightllm.utils.envs_utils import get_unique_server_name

    service_name = get_unique_server_name()
    if not service_name:
        raise RuntimeError("LIGHTLLM_UNIQUE_SERVICE_NAME_ID is unset")
    start_dir = f"/tmp/{service_name}_httpserver_start"
    # 锁放在目录外面。最后一个进程会删目录，锁文件不能一起被删掉。
    lock = FileLock(f"{start_dir}.lock")
    with lock:
        os.makedirs(start_dir, exist_ok=True)
        # 计数和创建都在锁里，避免两个进程读到同一个数量后各放一个文件。
        arrived = len(os.listdir(start_dir)) + 1
        with open(os.path.join(start_dir, f"{uuid.uuid4().hex}{arrived}"), "w", encoding="utf-8"):
            pass
        if arrived >= worker_num:
            # 这是最后一个进程。删目录是放行信号，等在外面的进程靠这个信号继续。
            shutil.rmtree(start_dir)
            logger.info(f"httpserver start barrier {arrived}/{worker_num}, removed {start_dir}")
            return
    # 不能拿着锁等待，否则最后一个进程进不来，目录也就不会被删。
    while os.path.exists(start_dir):
        time.sleep(0.01)
