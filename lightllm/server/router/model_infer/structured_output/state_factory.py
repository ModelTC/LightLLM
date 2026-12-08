from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import _CacheInfo
import hashlib
import os
import threading
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple

from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger
from .state import ConstraintState

if TYPE_CHECKING:
    from xgrammar import CompiledGrammar
    from lightllm.server.core.objs import Req
    from lightllm.server.router.model_infer.infer_batch import InferSamplingParams

logger = init_logger(__name__)


class _DigestGrammarCache:
    """Thread-safe LRU cache keyed by (len, blake2b-128) so 100MB+ payloads aren't pinned as dict keys."""

    def __init__(self, deserializer: Callable[[bytes], "CompiledGrammar"], maxsize: int = 512):
        self._deserializer = deserializer
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._cache: "OrderedDict[Tuple[int, bytes], CompiledGrammar]" = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _make_key(payload: bytes) -> Tuple[int, bytes]:
        return (len(payload), hashlib.blake2b(payload, digest_size=16).digest())

    def __call__(self, payload: bytes) -> "CompiledGrammar":
        key = self._make_key(payload)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return cached
        # Deserialize outside the lock so concurrent cache misses run in parallel (xgrammar releases the GIL).
        grammar = self._deserializer(payload)
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return existing
            self._misses += 1
            self._cache[key] = grammar
            if len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)
            return grammar

    def cache_info(self) -> _CacheInfo:
        with self._lock:
            return _CacheInfo(self._hits, self._misses, self._maxsize, len(self._cache))

    def cache_clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0


class OutputConstraintStateFactory:
    """缓存已加载的语法，并为每个请求创建独立的输出约束状态机。"""

    def __init__(self, tokenizer, vocab_size: int, eos_ids: Sequence[int], cache_size: int = 512):
        # Budget-only services reuse the mask pipeline without loading XGrammar.
        self.tokenizer_info = (
            create_tokenizer_info(tokenizer, vocab_size, list(eos_ids)) if tokenizer is not None else None
        )
        self.get_grammar = _DigestGrammarCache(self._deserialize, maxsize=cache_size)
        self._async_init_enabled = os.getenv("LIGHTLLM_ASYNC_GRAMMAR_INIT", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_lock = threading.Lock()

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            with self._executor_lock:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="grammar_deser")
        return self._executor

    def _deserialize(self, payload: bytes) -> "CompiledGrammar":
        import xgrammar as xgr

        return xgr.CompiledGrammar.deserialize_json(payload.decode("utf-8"), self.tokenizer_info)

    def submit_create_state(
        self, shm_req: "Req", sampling_params: "InferSamplingParams"
    ) -> Tuple[Optional[ConstraintState], Optional[Future]]:
        """Fast-path synchronous init when no compiled grammar is needed; otherwise offload to background thread.

        Large compiled grammars (100-300MB JSON) take 2-10s to deserialize in xgrammar (which releases the GIL).
        Offloading avoids stalling infer_loop and all sibling DP ranks in dp_sync / Gloo broadcast.
        """
        constraint_params = sampling_params.shm_param.constraint_out_params
        if not constraint_params.has_constraint():
            return None, None
        if not self._async_init_enabled or not constraint_params.has_grammar_constraint():
            return self.create_state(shm_req, sampling_params), None
        fut = self._get_executor().submit(self.create_state, shm_req, sampling_params)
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
            state = ConstraintState.from_grammar(grammar, constraint_params)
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
