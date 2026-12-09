from array import array
import os
import math
import ctypes
import asyncio
import hashlib
import weakref
from contextlib import contextmanager
import numpy as np
import time
from .sampling_params import SamplingParams
from .out_token_circlequeue import CircularQueue
from .shm_array import ShmArray
from .token_chunck_hash_list import TokenHashList, CpuCachePageList, TokenPageLenList
from lightllm.server.httpserver.req_id_generator_server import convert_sub_id_to_group_id
from lightllm.utils.envs_utils import get_env_start_args, cpu_cache_need_store_bounded_state
from lightllm.utils.config_utils import is_hybrid_att_model
from lightllm.utils.kv_cache_utils import compute_token_list_hash
from typing import Any, Dict, List, Optional, Tuple, Union
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import create_or_link_shm, unlink_shm_if_exists
from .logprob_utils import logprob_info
from .token_metadata import ReqFinalTokenMetadata

logger = init_logger(__name__)

_OUTPUT_LOGPROB_TOKEN_DECODE_CACHE: "weakref.WeakKeyDictionary[Any, Dict[int, str]]" = weakref.WeakKeyDictionary()
_OUTPUT_LOGPROB_TOKEN_DECODE_CACHE_MAX = 262144


def _decode_single_token_cached(tokenizer: Any, token_id: int) -> Optional[str]:
    if tokenizer is None:
        return None
    try:
        cache = _OUTPUT_LOGPROB_TOKEN_DECODE_CACHE.get(tokenizer)
        if cache is None:
            cache = {}
            _OUTPUT_LOGPROB_TOKEN_DECODE_CACHE[tokenizer] = cache
    except TypeError:
        return tokenizer.decode([token_id], skip_special_tokens=False)

    decoded = cache.get(token_id)
    if decoded is None:
        decoded = tokenizer.decode([token_id], skip_special_tokens=False)
        if len(cache) < _OUTPUT_LOGPROB_TOKEN_DECODE_CACHE_MAX:
            cache[token_id] = decoded
    return decoded


def should_skip_decode_hybrid_prefix_cache(args, is_hybrid: bool) -> bool:
    """Return True when hybrid PD Decode should bypass GPU radix hashing/matching and receive full prefix."""
    if getattr(args, "run_mode", None) != "decode" or not is_hybrid or getattr(args, "enable_cpu_cache", False):
        return False
    return os.getenv("LIGHTLLM_DECODE_SKIP_HYBRID_PREFIX_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class FinishStatus(ctypes.Structure):
    """请求结束状态。API 侧通过 ``get_finish_reason()`` 映射为字符串。

    - ``NO_FINISH``: 未结束
    - ``FINISHED_STOP``: 正常停止（EOS / stop 序列等），finish_reason=``stop``
    - ``FINISHED_LENGTH``: 达到 max_new_tokens 等长度上限，finish_reason=``length``
    - ``FINISHED_PD_DECODE_CAPACITY``: PD Decode 因 token 容量不足提前结束当前分段。
      该状态仅用于 PD 内部分段续跑，不应直接暴露给 API 用户。
    - ``FINISHED_ABORTED``: 客户端/调度主动 abort，finish_reason=``abort``
    - ``FINISHED_ERROR``: 服务端内部错误导致无法继续生成，finish_reason=``error``。
      典型场景：PD 分离 decode 节点 KV 传输失败。与 abort 区分：非用户取消，
      而是传输/系统故障；若同一请求已 abort，应优先标 ``FINISHED_ABORTED``。
    """

    _pack_ = 4
    _fields_ = [("status", ctypes.c_int)]

    NO_FINISH = 0
    FINISHED_STOP = 1
    FINISHED_LENGTH = 2
    # PD Decode 因 token 容量不足时，用此状态结束当前 segment。PD Master 会吞掉
    # 模拟结束 token，并携带剩余 max_new_tokens 继续下一个 segment。值 5 用于保持旧状态编号兼容。
    FINISHED_PD_DECODE_CAPACITY = 5
    FINISHED_ABORTED = 3
    # 内部错误结束（如 PD KV 传输失败）；见类文档。
    FINISHED_ERROR = 4

    def __init__(self, init_state=NO_FINISH):
        self.status = init_state

    def set_status(self, new_status):
        assert 0 <= new_status <= self.FINISHED_PD_DECODE_CAPACITY
        self.status = new_status

    def get_status(self):
        return self.status

    def is_finished(self):
        return self.FINISHED_STOP <= self.status <= self.FINISHED_PD_DECODE_CAPACITY

    def is_stopped(self):
        return self.status == self.FINISHED_STOP

    def is_finished_length(self):
        return self.status == self.FINISHED_LENGTH

    def is_finished_error(self):
        return self.status == self.FINISHED_ERROR

    def is_finished_pd_decode_capacity(self):
        return self.status == self.FINISHED_PD_DECODE_CAPACITY

    def is_error_finished(self):
        return self.status in (self.FINISHED_ABORTED, self.FINISHED_ERROR)

    def get_finish_reason(self):
        if self.status == self.FINISHED_STOP:
            return "stop"
        elif self.status == self.FINISHED_LENGTH:
            return "length"
        elif self.status == self.FINISHED_ABORTED:
            return "abort"
        elif self.status == self.FINISHED_ERROR:
            return "error"
        elif self.status == self.FINISHED_PD_DECODE_CAPACITY:
            # 该内部状态正常会被 PD Master 吞掉；泄漏时按 length 降级处理。
            return "length"
        return None


class Req(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("index_in_shm_mem", ctypes.c_int),
        ("ref_count", ctypes.c_int),  # 个人不要操作这个计数  # 个人不要操作这个引用计数
        ("recv_time", ctypes.c_double),  # 用于记录请求到达服务的时间，主要用于调试
        # Router 收到请求和请求被调度为新 batch 的单调时钟时间戳，用于 HTTP server
        # 判断请求是否在 Router 等待过久。时间戳写入共享内存，供不同进程读取。
        ("router_arrival_time", ctypes.c_double),
        ("infer_start_time", ctypes.c_double),
        ("request_id", ctypes.c_int64),  # 引用计数
        ("group_req_id", ctypes.c_int64),
        ("input_len", ctypes.c_int),
        ("alloc_shm_numpy_len", ctypes.c_int),
        ("shm_infer_released", ctypes.c_bool),  # 推理进程用于标记请求对象已经被推理进程释放，router进程得到信息后亦可释放shm req对象
        ("shm_cur_kv_len", ctypes.c_int),  # 推理进程记录自己当前占用kv 显存长度
        ("shm_cur_output_len", ctypes.c_int),  # 推理进程记录自己输出长度的计数
        # candetoken_out_len 推理进程修改这个数据，让detokenization进程知道需要detoken的长度，
        # 虽然某种程度上 cur_output_len 也有同样的功能，但是为了避免多进程访问导致的问题，添加
        # candetoken_out_len 变量单独传输这个信息。
        ("candetoken_out_len", ctypes.c_int),
        ("prompt_cache_len", ctypes.c_int),  # 用于记录prompt cache 的命中长度，用于统计,这里指gpu kv cache命中长度
        ("cpu_prompt_cache_len", ctypes.c_int),  # 用于记录在 enable_cpu_cache 的场景下,命中的 cpu kv cache 的长度
        ("disk_prompt_cache_len", ctypes.c_int),  # 用于记录从磁盘命中的长度
        ("is_paused", ctypes.c_bool),  # 标记一个Req因为显存资源管理的原因被临时暂停了。
        ("finish_status", FinishStatus),
        # 请求停止信号，主要由 HTTP 写入，Router 读取后通知推理进程执行 abort 并回收资源。
        # 来源包括客户端断开、主动取消，以及 HTTP 匹配到 stop 后停止当前候选的生成。
        # 该字段属于单个 Req：HTTP stop 匹配只设置命中的子请求，整组取消则逐个设置所有子请求。
        # 多机 TP 时，Router 会把主节点的 abort 信号同步到其他节点的同一请求。
        # True 只表示已发出停止信号，不表示推理已经退出，也不直接决定 API 的 finish_reason。
        # HTTP 因 stop 发起 abort 时，输出缓冲记录的结束原因仍为 stop；后续 abort marker 只用于收尾。
        ("is_aborted", ctypes.c_bool),
        # 当FinishStatus 是正常结束状态时，finish_token_index 用于标识结束的
        # token 的index位置
        ("finish_token_index", ctypes.c_int),
        ("out_tokens_queue", CircularQueue),
        ("sample_params", SamplingParams),
        ("chunked_prefill_size", ctypes.c_int),  # 只有chunked prefill模式才使用的参数
        # can_released_mark的作用是：
        # 只有整个流程中的最后一个处理模块，一般是 detokenization 进程，标记这个参数为True后，主管理进程才能真
        # 的释放请求对像。
        ("can_released_mark", ctypes.c_bool),
        # reward_model 使用的变量
        ("reward_score", ctypes.c_float),
        # 请求回复累计概率和
        ("cumlogprob", ctypes.c_float),
        # mtp draft model 多输出命中接受的token数量
        ("mtp_accepted_token_num", ctypes.c_int),
        ("mtp_verify_token_num", ctypes.c_int),
        ("mtp_verify_step_num", ctypes.c_int),
        # mtp_step 保存一个mtp使用的常量参数，用于快速访问，不会被外部输入初始化
        ("_mtp_step", ctypes.c_int),
        # hybrid 模型按 checkpoint 粒度提前计算输入 hash，供大小页 radix 匹配。
        ("hybrid_token_hash_list", TokenHashList),
        # 用于在开启cpu cache 或者 硬盘 cache时，预先计算，分块输入token的hash值。
        ("token_hash_list", TokenHashList),
        # 每个 CPU cache 页的真实 token 数，包含 hybrid 模型不足大页的尾页。
        ("token_hash_page_len_list", TokenPageLenList),
        # 用于保存查找匹配到的可以被复用的cpu cache 页面信息。
        ("cpu_cache_match_page_indexes", CpuCachePageList),
        # HTTP 侧发布编译后语法时写入的摘要描述符，推理侧命中缓存时无需打开或拷贝共享内存。
        ("compiled_grammar_byte_len", ctypes.c_int64),
        ("compiled_grammar_digest", ctypes.c_ubyte * 16),
    ]

    def get_str(self):
        return (
            f"request_id:{self.request_id}, input_len:{self.input_len},"
            f"shm_cur_kv_len:{self.shm_cur_kv_len},"
            f"shm_cur_output_len:{self.shm_cur_output_len},"
            f"finish_status:{self.finish_status.is_finished()}"
        )

    def init(
        self,
        request_id: int,
        prompt_ids: List[int],
        sample_param: Union[dict, SamplingParams],
        tokenizer: Any,
        chunked_prefill_size: int = 0,
    ):
        # 只是为了有更好的编码辅助类型提示
        self.index_in_shm_mem: int = self.index_in_shm_mem
        self.ref_count: int = self.ref_count
        self.recv_time: float = time.time()
        self.router_arrival_time = 0.0
        self.infer_start_time = 0.0

        self.request_id = request_id
        self.group_req_id = convert_sub_id_to_group_id(request_id)
        self.is_paused = False
        self.finish_status = FinishStatus()
        self.is_aborted = False
        self.shm_infer_released = False
        self.shm_cur_kv_len = 0
        self.shm_cur_output_len = 0
        self.candetoken_out_len = 0
        self.prompt_cache_len = 0
        self.cpu_prompt_cache_len = 0
        self.disk_prompt_cache_len = 0
        self.finish_token_index = -1
        self.can_released_mark = False
        self.reward_score = math.nan
        self.cumlogprob = 0.0
        if isinstance(sample_param, SamplingParams):
            self.sample_params = sample_param
        else:
            self.sample_params = SamplingParams()
            self.sample_params.init(tokenizer=tokenizer, **sample_param)
        self.out_tokens_queue = CircularQueue()
        self.input_len = len(prompt_ids)
        self.alloc_shm_numpy_len = self.input_len + self.sample_params.max_new_tokens + 1024  # + 1024 for safe
        self.create_logprobs_shm_array()
        self.create_prompt_ids_shm_array()
        self.chunked_prefill_size = chunked_prefill_size
        if isinstance(prompt_ids, array) and prompt_ids.typecode == "q":
            self.shm_prompt_ids.arr[0 : len(prompt_ids)] = np.frombuffer(prompt_ids, dtype=np.int64)
        else:
            self.shm_prompt_ids.arr[0 : len(prompt_ids)] = prompt_ids
        self.mtp_accepted_token_num = 0
        self.mtp_verify_token_num = 0
        self.mtp_verify_step_num = 0
        self._mtp_step = get_env_start_args().mtp_step
        self.compiled_grammar_byte_len = 0
        ctypes.memset(self.compiled_grammar_digest, 0, 16)
        # Reclaim any oversized historical compiled grammar segment left by a prior request on this slot.
        self._unlink_grammar_shm()

        self.post_init()

        args = get_env_start_args()
        is_hybrid = is_hybrid_att_model(args.model_dir)
        if is_hybrid:
            if should_skip_decode_hybrid_prefix_cache(args, is_hybrid):
                self.hybrid_token_hash_list = TokenHashList()
                self.hybrid_token_hash_list.clear()
            else:
                self._fill_hybrid_token_hash()
        if args.enable_cpu_cache:
            if is_hybrid and cpu_cache_need_store_bounded_state(args):
                cpu_cache_hash_list, cpu_cache_page_len_list = self._calcu_hybrid_cpu_cache_page_len_list()
                self.token_hash_list = TokenHashList()
                self.token_hash_list.clear()
                self.token_hash_list.fill(cpu_cache_hash_list)
            else:
                self._fill_input_token_hash()
                page_num = self.token_hash_list.size
                cpu_cache_page_len_list = [args.cpu_cache_token_page_size * (i + 1) for i in range(page_num)]
            self.token_hash_page_len_list = TokenPageLenList()
            self.token_hash_page_len_list.clear()
            self.token_hash_page_len_list.fill(cpu_cache_page_len_list)
            self.cpu_cache_match_page_indexes = CpuCachePageList()

        # 完成初始化后再统一退页：D 的 hybrid CPU 页只有 KV，不能凭 N-1 命中跳过 P 的运行态恢复。
        # 两个列表同步缩短，后续匹配和写回直接使用该范围；GPU radix 的 hybrid 哈希保持不变。
        if args.enable_cpu_cache and args.run_mode == "decode" and is_hybrid:
            page_num = self.token_hash_page_len_list.size
            if page_num > 0 and self.token_hash_page_len_list.items[page_num - 1] + 1 == self.input_len:
                self.token_hash_page_len_list.size -= 1
                self.token_hash_list.size -= 1

        return

    def post_init(self):
        # 子类继承进行一些额外的初始化操作
        pass

    def _calcu_hybrid_cpu_cache_page_len_list(self):
        token_hash_list = self.hybrid_token_hash_list.get_all()
        hash_page_size = get_env_start_args().linear_att_hash_page_size
        block_num = get_env_start_args().linear_att_page_block_num
        cpu_cache_page_size = get_env_start_args().cpu_cache_token_page_size
        assert cpu_cache_page_size == hash_page_size * block_num
        cpu_cache_hash_list = []
        cpu_cache_page_len_list = []
        cum_sum_len = 0
        for i in range(len(token_hash_list)):
            if i % block_num == (block_num - 1):
                cpu_cache_hash_list.append(token_hash_list[i])
                cum_sum_len += cpu_cache_page_size
                cpu_cache_page_len_list.append(cum_sum_len)
            elif i == len(token_hash_list) - 1:
                cpu_cache_hash_list.append(token_hash_list[len(token_hash_list) - 1])
                page_num = (i % block_num) + 1
                cum_sum_len += page_num * hash_page_size
                cpu_cache_page_len_list.append(cum_sum_len)

        return cpu_cache_hash_list, cpu_cache_page_len_list

    def _fill_input_token_hash(self):
        self.token_hash_list = TokenHashList()
        self.token_hash_list.clear()
        hash_values = compute_token_list_hash(
            self.get_prompt_ids_numpy(), get_env_start_args().cpu_cache_token_page_size
        )
        self.token_hash_list.fill(hash_values)
        return

    def _fill_hybrid_token_hash(self):
        self.hybrid_token_hash_list = TokenHashList()
        self.hybrid_token_hash_list.clear()
        hash_values = compute_token_list_hash(
            self.get_prompt_ids_numpy(), get_env_start_args().linear_att_hash_page_size
        )
        self.hybrid_token_hash_list.fill(hash_values)
        return

    def _unlink_grammar_shm(self) -> bool:
        return unlink_shm_if_exists(f"shm_grammar_{self.index_in_shm_mem}")

    def _unlink_output_topk_logprobs_shm(self) -> bool:
        return unlink_shm_if_exists(f"shm_output_topk_logprobs_{self.index_in_shm_mem}")

    def cleanup_ephemeral_shm(self) -> None:
        """Unlink request-optional SHM segments so idle/reused slots never retain 100-582 MiB in /dev/shm."""
        self.compiled_grammar_byte_len = 0
        ctypes.memset(self.compiled_grammar_digest, 0, 16)
        self._unlink_grammar_shm()
        self._unlink_output_topk_logprobs_shm()

    def set_compiled_grammar(self, payload: bytes, digest: Optional[bytes] = None) -> None:
        """在请求转发 Router 前，将 HTTP 侧编译好的语法写入当前请求槽的共享内存。"""
        if not payload:
            self.compiled_grammar_byte_len = 0
            ctypes.memset(self.compiled_grammar_digest, 0, 16)
            self._unlink_grammar_shm()
            return
        payload_len = len(payload)
        if digest is None:
            digest = hashlib.blake2b(payload, digest_size=16).digest()
        elif len(digest) != 16:
            raise ValueError(f"compiled grammar digest must be 16 bytes, got {len(digest)}")
        # 共享内存按请求槽复用，只在旧请求释放该槽后重建。
        # 通过 numpy.copyto 写入共享内存可释放 GIL，避免 100-300MB 语法拷贝阻塞事件循环。
        shm = create_or_link_shm(f"shm_grammar_{self.index_in_shm_mem}", payload_len, force_mode="create")
        dst = None
        src = None
        try:
            dst = np.frombuffer(shm.buf, dtype=np.uint8, count=payload_len)
            src = np.frombuffer(payload, dtype=np.uint8, count=payload_len)
            np.copyto(dst, src)
        finally:
            del dst, src
            shm.close()
        # 共享内存写入完成后再发布描述符，确保推理侧看到有效长度时数据已就绪。
        ctypes.memmove(self.compiled_grammar_digest, digest, 16)
        self.compiled_grammar_byte_len = payload_len

    def get_compiled_grammar_key(self) -> Optional[Tuple[int, bytes]]:
        """返回已发布编译语法的 (byte_len, blake2b-128) 描述符；无约束或未发布时返回 None。"""
        if not self.sample_params.constraint_out_params.has_grammar_constraint():
            return None
        byte_len = int(self.compiled_grammar_byte_len)
        if byte_len <= 0:
            return None
        return (byte_len, bytes(self.compiled_grammar_digest))

    @contextmanager
    def open_compiled_grammar_buffer(self):
        """以零拷贝 memoryview 视图打开当前请求槽的编译语法共享内存。"""
        if not self.sample_params.constraint_out_params.has_grammar_constraint():
            yield None
            return
        expected_len = int(self.compiled_grammar_byte_len)
        shm = create_or_link_shm(f"shm_grammar_{self.index_in_shm_mem}", -1, force_mode="link")
        mv = None
        try:
            if expected_len > 0:
                if len(shm.buf) < expected_len:
                    raise ValueError(
                        f"Compiled grammar shm_grammar_{self.index_in_shm_mem} length {len(shm.buf)} "
                        f"< expected {expected_len}"
                    )
                mv = memoryview(shm.buf)[:expected_len]
            else:
                mv = memoryview(shm.buf)
            yield mv
        finally:
            if mv is not None:
                mv.release()
            shm.close()

    def get_compiled_grammar(self) -> Optional[bytes]:
        # 无语法约束的请求（包括仅有思考预算）跳过读取，避免误读旧请求留下的语法。
        with self.open_compiled_grammar_buffer() as mv:
            if mv is None:
                return None
            return bytes(mv)

    def create_prompt_ids_shm_array(self):
        name = f"shm_prompts_{self.index_in_shm_mem}"
        self.shm_prompt_ids = ShmArray(name, (self.alloc_shm_numpy_len,), dtype=np.int64)
        self.shm_prompt_ids.create_shm()
        return

    def link_prompt_ids_shm_array(self):
        name = f"shm_prompts_{self.index_in_shm_mem}"
        self.shm_prompt_ids = ShmArray(name, (self.alloc_shm_numpy_len,), dtype=np.int64)
        self.shm_prompt_ids.link_shm()
        return

    def create_logprobs_shm_array(self):
        name = f"shm_logprobs_{self.index_in_shm_mem}"
        self.shm_logprobs = ShmArray(
            name,
            (self.alloc_shm_numpy_len,),
            dtype=[("logprob", np.float32), ("rank", np.int32)],
        )
        self.shm_logprobs.create_shm()
        # rank=-1 表示该位置没有请求或没有计算 rank 元信息。
        # 未开启 prompt_logprobs 时，[:input_len] 永远不会被读取，跳过初始化可避免 500K prompt 上的 ~4MB/1000+ 页错误。
        if self.sample_params.prompt_logprobs >= 0:
            self.shm_logprobs.arr["logprob"][:] = 0.0
            self.shm_logprobs.arr["rank"][:] = -1
        else:
            self.shm_logprobs.arr["logprob"][self.input_len :] = 0.0
            self.shm_logprobs.arr["rank"][self.input_len :] = -1
        topk = int(self.sample_params.output_top_logprobs)
        if topk >= 1:
            self._create_output_topk_logprobs_shm_array(topk=topk)
        else:
            # Reclaim any historical top-k logprobs segment from a previous request on this slot.
            self._unlink_output_topk_logprobs_shm()
        return

    def link_logprobs_shm_array(self):
        name = f"shm_logprobs_{self.index_in_shm_mem}"
        self.shm_logprobs = ShmArray(
            name,
            (self.alloc_shm_numpy_len,),
            dtype=[("logprob", np.float32), ("rank", np.int32)],
        )
        self.shm_logprobs.link_shm()
        topk = int(self.sample_params.output_top_logprobs)
        if topk >= 1:
            self._link_output_topk_logprobs_shm_array(topk=topk)
        return

    def _create_output_topk_logprobs_shm_array(self, topk: int) -> None:
        # max_new_tokens 之外再留 128 个位置，避免模拟结束追加 EOS 等超出请求上限的写入越界。
        self.shm_output_topk_logprobs = ShmArray(
            name=f"shm_output_topk_logprobs_{self.index_in_shm_mem}",
            shape=(self.sample_params.max_new_tokens + 128, 2, topk),
            dtype=np.float32,
        )
        self.shm_output_topk_logprobs.create_shm()
        # PD decode 可能直接复用 prefill 已采样的第一个 token，先把 token id 标成无效。
        self.shm_output_topk_logprobs.arr[0, 0].fill(-1)

    def _link_output_topk_logprobs_shm_array(self, topk: int) -> None:
        # 与创建侧相同，第一维是 max_new_tokens + 128。
        self.shm_output_topk_logprobs = ShmArray(
            name=f"shm_output_topk_logprobs_{self.index_in_shm_mem}",
            shape=(self.sample_params.max_new_tokens + 128, 2, topk),
            dtype=np.float32,
        )
        self.shm_output_topk_logprobs.link_shm()

    def output_topk_logprobs_row(self, output_index: int) -> np.ndarray:
        """该输出位置的候选，形状 (2, topk)。第 0 行是 token id，第 1 行是 logprob。"""
        return self.shm_output_topk_logprobs.arr[output_index]

    def detach_shm_arrays(self):
        """Detach process-local request-scoped SHM handles before slot reuse."""
        for attr_name in ("shm_prompt_ids", "shm_logprobs", "shm_output_topk_logprobs"):
            shm_array = getattr(self, attr_name, None)
            if shm_array is not None:
                shm_array.detach_shm()
                delattr(self, attr_name)

    async def merge_final_token_metadata(
        self,
        metadata: Dict[str, Any],
        tokenizer: Any,
        enable_return_routed_experts: bool = False,
        timeout: float = 60.0,
    ) -> None:
        """等待并读取 final token metadata，按需合并进 HTTP 输出 ``metadata``。

        仅在需要 ``prompt_logprobs`` / ``routed_experts`` 时执行；失败或超时
        不改动 ``metadata``（仅打 warning）。
        """
        # 阶段 1：判断本请求是否需要 final token metadata。
        need_prompt_logprobs = self.sample_params.prompt_logprobs >= 0
        if not (need_prompt_logprobs or enable_return_routed_experts):
            return

        # 阶段 2：等待 Infer 写完 metadata 并释放。
        # Infer 在 dump 之后才会置 shm_infer_released=True，以此作为可读信号。
        start_time = time.time()
        while not self.shm_infer_released:
            if time.time() - start_time > timeout:
                logger.warning(f"wait final_token_metadata ready timeout, req_id={self.request_id}, timeout={timeout}s")
                return
            await asyncio.sleep(0.005)

        # 阶段 3：从 shm 读取并解码（read 内部已尽量吞掉 shm 缺失等错误）。
        try:
            meta = ReqFinalTokenMetadata(self).read(tokenizer)
        except Exception as e:
            logger.warning(f"Failed to read final token metadata for req {self.request_id}: {e}")
            return

        # 阶段 4：按需合并进 HTTP 输出 metadata。
        if need_prompt_logprobs:
            metadata["prompt_logprobs"] = meta["prompt_logprobs"]
            metadata["prompt_token_ids"] = meta["prompt_token_ids"]
        if meta.get("routed_experts") is not None:
            metadata["routed_experts"] = meta["routed_experts"]
        return

    def get_prompt_ids(self):
        return self.shm_prompt_ids.arr[: self.input_len].tolist()

    def get_prompt_ids_numpy(self):
        return self.shm_prompt_ids.arr[: self.input_len]

    def get_host_cache_match_len(self) -> int:
        """Prefix staged in the node-wide host pool before router admission."""
        if self.sample_params.disable_prompt_cache or self.sample_params.prompt_logprobs >= 0:
            return 0
        page_count = self.cpu_cache_match_page_indexes.size
        if not page_count:
            return 0
        return min(self.token_hash_page_len_list.items[page_count - 1], self.input_len - 1)

    def to_router_rpc_obj(self):
        assert hasattr(self, "multimodal_params")
        return (
            self.request_id,
            self.index_in_shm_mem,
            self.multimodal_params,
            self.sample_params.suggested_dp_index,
        )

    def mark_simulated_finished(
        self,
        finish_status: int = FinishStatus.FINISHED_ABORTED,
        output_len: int = 0,
    ) -> bool:
        """模拟/强制结束：补齐 finish token 与 finish_status，供 detoken / HTTP 收尾。

        用于 waiting abort、Infer abort 释放兜底、PD KV 失败强制结束等路径。

        注意：会写 ``finish_status`` / ``candetoken_out_len`` 等 shm 字段，Infer 侧仅
        ``is_master_in_dp`` 节点可调用；router waiting abort 由调度进程独占写，同理。

        无论当前 ``output_len`` 为多少，都在已有输出末尾再追加一个 EOS 作为 finish token，
        最终输出长度变为 ``output_len + 1``。``candetoken_out_len`` 最后写，避免 detoken
        读到不完整状态。

        Returns:
            是否实际写入了结束状态；shm 已 finished 时不覆盖，返回 False。
        """
        if self.finish_status.is_finished():
            return False

        if not hasattr(self, "shm_prompt_ids"):
            self.link_prompt_ids_shm_array()
        if not hasattr(self, "shm_logprobs"):
            self.link_logprobs_shm_array()

        # Append one EOS after existing outputs: [...prompt][...gen][eos]
        new_output_len = output_len + 1
        finish_token_index = self.input_len + new_output_len - 1
        eos_ids = get_env_start_args().eos_id
        token_id = eos_ids[0] if eos_ids else 0
        self.shm_prompt_ids.arr[finish_token_index] = token_id
        self.shm_logprobs.arr["logprob"][finish_token_index] = 0.0
        self.shm_logprobs.arr["rank"][finish_token_index] = -1

        self.finish_token_index = finish_token_index
        self.finish_status.set_status(finish_status)
        self.shm_cur_output_len = new_output_len
        # candetoken_out_len 最后写，避免 detoken 提前读到不完整状态
        self.candetoken_out_len = new_output_len
        return True

    def can_release(self):
        # 只有管理节点有一个引用
        ref_count_ok = self.ref_count == 1
        can_released_mark = self.can_released_mark

        # 回收请求需同时确认：推理端已写入结束状态，detokenization 已完成并设置 can_released_mark，
        # 其他进程已归还 Req 引用（只剩主管理进程的一个引用），且 HTTP 已取走共享输出队列中的所有 token。
        # Infer 在归还引用前写好 finish_status；因此 ref_count_ok 与结束状态共同确认推理端已退出。
        if self.finish_status.is_finished() and can_released_mark and ref_count_ok and self.out_tokens_queue.is_empty():
            return True

        return False

    def get_used_tokens(self):
        return max(0, self.shm_cur_kv_len)

    def get_tuple_tokens(self, is_busy, ema_req_out_len):
        raise NotImplementedError("Subclasses should implement this method")

    def get_output_logprobs_metadata(self, src_index: int, tokenizer=None):
        token_id = int(self.shm_prompt_ids.arr[src_index])
        rank = int(self.shm_logprobs.arr["rank"][src_index])
        rank = None if rank < 0 else rank
        logprob_val = float(self.shm_logprobs.arr["logprob"][src_index])
        return {
            token_id: {
                "logprob": logprob_val,
                "rank": rank,
                "decoded_token": _decode_single_token_cached(tokenizer, token_id),
            }
        }

    def is_infer_decode(self) -> bool:
        """
        judge the req is in decode stage
        """
        if self.shm_cur_kv_len >= self.input_len:
            return True
        else:
            return False

    def print_time_log(self, log_info: str):
        logger.info(f"req_id: {self.request_id} cost_time {time.time() - self.recv_time} s log_info: {log_info}")
        return


class ChunkedPrefillReq(Req):
    _pack_ = 4

    def get_tuple_tokens(self, is_busy, ema_req_out_len):
        args = get_env_start_args()
        has_out_len = self.shm_cur_output_len
        if self.sample_params.ignore_eos:
            cur_max_new_token_len = self.sample_params.max_new_tokens
        elif is_busy:
            cur_max_new_token_len = self.sample_params.max_new_tokens
        else:
            cur_max_new_token_len = min(self.sample_params.max_new_tokens, max(int(1.1 * has_out_len), ema_req_out_len))

        a_len = max(self.input_len + has_out_len + 1, self.shm_cur_kv_len + 1)
        # b_len 用于调度时估算请求后续需要的 token 容量，各项含义如下：
        # 1. 预计生成总量减去已输出的 has_out_len，以及 a_len 已预留的 1 个 token；用 max(0, ...) 避免负数。
        # 2. page_size：KV cache 按页分配，预留一页以覆盖逻辑 token 长度与实际分配容量之间的对齐开销。
        # 3. 2 * (mtp_step + 1)：按每轮最多推进 mtp_step + 1 个 token，预留两轮推理的容量，
        #    为 MTP 和 overlap 执行留出空间；mtp_step 为 0 时仍保留两个普通 decode token 的余量。
        # 4. 16：为 HTTP stop/abort 跨进程通知及推理退出的延迟预留 token 容量。
        b_len = max(0, cur_max_new_token_len - has_out_len - 1) + args.page_size + 2 * (args.mtp_step + 1) + 16

        return (a_len, b_len)
