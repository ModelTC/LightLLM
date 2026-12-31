from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import threading
from typing import TYPE_CHECKING, Callable, Dict, Optional, Sequence, Tuple

from lightllm.utils.envs_utils import (
    get_model_grammar_cache_max_bytes,
    get_model_grammar_cache_max_entry_bytes,
)
from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger
from .state import ConstraintState

if TYPE_CHECKING:
    from xgrammar import CompiledGrammar
    from lightllm.server.core.objs import Req
    from lightllm.server.router.model_infer.infer_batch import InferSamplingParams

logger = init_logger(__name__)


class OutputConstraintStateFactory:
    """缓存已加载的语法，并为每个请求创建独立的输出约束状态机。"""

    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        eos_ids: Sequence[int],
        implicit_reasoning_exit_token_ids: Sequence[int] = (),
    ):
        # Budget-only services reuse the mask pipeline without loading XGrammar.
        self.tokenizer_info = (
            create_tokenizer_info(tokenizer, vocab_size, list(eos_ids)) if tokenizer is not None else None
        )
        self.implicit_reasoning_exit_token_ids = tuple(implicit_reasoning_exit_token_ids)
        self.get_grammar = _DigestGrammarCache(
            loader=self._deserialize,
            max_cache_bytes=get_model_grammar_cache_max_bytes(),
            max_entry_bytes=get_model_grammar_cache_max_entry_bytes(),
        )
        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_lock = threading.Lock()

    def _deserialize(self, payload: bytes) -> "CompiledGrammar":
        import xgrammar as xgr

        return xgr.CompiledGrammar.deserialize_json(payload.decode("utf-8"), self.tokenizer_info)

    def submit_create_state(
        self,
        shm_req: "Req",
        sampling_params: "InferSamplingParams",
    ) -> Tuple[Optional[ConstraintState], Optional[Future]]:
        """无语法约束时同步快速返回；携带编译语法时移交后台线程池反序列化，避免阻塞 infer_loop。"""
        constraint_params = sampling_params.shm_param.constraint_out_params
        if not constraint_params.has_constraint():
            return None, None
        if not constraint_params.has_grammar_constraint():
            return self.create_state(shm_req=shm_req, sampling_params=sampling_params), None
        fut = self._get_executor().submit(
            self.create_state,
            shm_req=shm_req,
            sampling_params=sampling_params,
        )
        return None, fut

    def create_state(self, shm_req: "Req", sampling_params: "InferSamplingParams") -> Optional[ConstraintState]:
        try:
            constraint_params = sampling_params.shm_param.constraint_out_params
            if not constraint_params.has_constraint():
                return None
            payload = shm_req.get_compiled_grammar()
            previous_output_len = constraint_params.pd_previous_output_len
            if not 0 <= previous_output_len <= shm_req.input_len:
                raise ValueError("pd_previous_output_len must be between 0 and the prompt length")
            grammar = self.get_grammar(payload) if payload is not None else None
            # 反序列化完成后立即释放大块 payload 引用，避免在状态机创建与 PD 回放期间滞留内存
            payload = None
            state = ConstraintState.from_grammar(
                grammar,
                constraint_params,
                implicit_reasoning_exit_token_ids=self.implicit_reasoning_exit_token_ids,
            )
            # A new PD segment includes earlier output in its prompt. Replay only
            # that suffix to restore reasoning delimiters and grammar progress;
            # the current segment's first token is committed by normal post_handle.
            start = shm_req.input_len - previous_output_len
            for token_id in shm_req.shm_prompt_ids.arr[start : shm_req.input_len]:
                state.commit(int(token_id))
            return state
        except Exception as exc:
            # Internal transport/version errors use the existing request error
            # path. The inference worker never retries compilation.
            logger.exception("Failed to initialize output grammar")
            return ConstraintState(matcher=None, in_reasoning=False, error=str(exc))

    def close(self) -> None:
        """关闭延迟创建的后台反序列化线程池并等待在途任务退出。"""
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            with self._executor_lock:
                if self._executor is None:
                    # XGrammar C++ 反序列化会释放 GIL；每 rank 保留 2 个后台线程，
                    # 既允许不同大语法并发加载，又避免多卡同机时线程数膨胀。
                    self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="grammar_deser")
        return self._executor


class _DigestGrammarCache:
    """按 payload SHA-256 摘要作为 key、并按 ``memory_size_bytes`` 限制容量的 LRU 缓存。"""

    # 低于 4 KiB 的序列化语法反序列化开销极小，直接加载跳过缓存与摘要计算
    _min_cache_entry_bytes = 4096

    def __init__(
        self,
        loader: Callable[[bytes], "CompiledGrammar"],
        *,
        max_cache_bytes: int = 256 * 1024 * 1024,
        max_entry_bytes: int = 32 * 1024 * 1024,
    ):
        assert max_cache_bytes >= 0, f"max_cache_bytes must be non-negative, got {max_cache_bytes}"
        assert max_entry_bytes >= 0, f"max_entry_bytes must be non-negative, got {max_entry_bytes}"
        self._loader = loader
        self._max_cache_bytes = int(max_cache_bytes)
        self._max_entry_bytes = min(int(max_entry_bytes), self._max_cache_bytes)
        self._cache: OrderedDict[Tuple[bytes, int], Tuple["CompiledGrammar", int]] = OrderedDict()
        self._cache_bytes = 0
        self._lock = threading.Lock()
        # 合并同 key 并发未命中，避免多请求同时到达时重复反序列化同一份大语法。
        self._inflight: Dict[Tuple[bytes, int], threading.Event] = {}

    def __call__(self, payload: bytes) -> "CompiledGrammar":
        payload_len = len(payload)
        if (
            self._max_cache_bytes <= 0
            or payload_len < self._min_cache_entry_bytes
            or payload_len > self._max_entry_bytes
        ):
            return self._loader(payload)

        key = (hashlib.sha256(payload).digest(), payload_len)
        while True:
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    return cached[0]
                inflight_event = self._inflight.get(key)
                if inflight_event is None:
                    inflight_event = threading.Event()
                    self._inflight[key] = inflight_event
                    break
            inflight_event.wait()

        evicted = []
        try:
            grammar = self._loader(payload)
            entry_bytes = int(grammar.memory_size_bytes)
            if entry_bytes <= self._max_cache_bytes:
                with self._lock:
                    self._cache[key] = (grammar, entry_bytes)
                    self._cache_bytes += entry_bytes
                    while self._cache_bytes > self._max_cache_bytes:
                        _, (old, old_len) = self._cache.popitem(last=False)
                        self._cache_bytes -= old_len
                        evicted.append(old)
            return grammar
        finally:
            with self._lock:
                self._inflight.pop(key, None)
                inflight_event.set()
            evicted.clear()
