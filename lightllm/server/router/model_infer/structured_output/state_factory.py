import codecs
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import _CacheInfo
import hashlib
import os
import threading
from typing import TYPE_CHECKING, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger
from .state import ConstraintState

if TYPE_CHECKING:
    from xgrammar import CompiledGrammar
    from lightllm.server.core.objs import Req
    from lightllm.server.router.model_infer.infer_batch import InferSamplingParams

logger = init_logger(__name__)

_PREFAULT_THRESHOLD_BYTES = 1024 * 1024


class _InflightLoad:
    """Single-flight coordinator for concurrent cold deserialization of the same grammar key."""

    __slots__ = ("event", "grammar", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.grammar: Optional["CompiledGrammar"] = None
        self.error: Optional[BaseException] = None


class _DigestGrammarCache:
    """Thread-safe LRU cache keyed by (len, blake2b-128) with single-flight dedup on misses."""

    def __init__(self, deserializer: Callable[[Union[bytes, memoryview]], "CompiledGrammar"], maxsize: int = 512):
        self._deserializer = deserializer
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._cache: "OrderedDict[Tuple[int, bytes], CompiledGrammar]" = OrderedDict()
        self._inflight: "Dict[Tuple[int, bytes], _InflightLoad]" = {}
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _make_key(payload: Union[bytes, memoryview]) -> Tuple[int, bytes]:
        return (len(payload), hashlib.blake2b(payload, digest_size=16).digest())

    def get_cached(self, key: Tuple[int, bytes]) -> Optional["CompiledGrammar"]:
        """O(1) lookup by precomputed (len, blake2b-128) key without opening or copying SHM."""
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return cached
        return None

    def get_or_load(
        self,
        key: Tuple[int, bytes],
        loader: Callable[[], "CompiledGrammar"],
    ) -> "CompiledGrammar":
        """Return cached grammar or run loader once per key (single-flight across concurrent misses)."""
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return cached
            inflight = self._inflight.get(key)
            is_owner = inflight is None
            if is_owner:
                inflight = _InflightLoad()
                self._inflight[key] = inflight

        if not is_owner:
            inflight.event.wait()
            if inflight.error is not None:
                raise inflight.error
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                self._hits += 1
            return inflight.grammar

        try:
            grammar = loader()
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(key, None)
                inflight.error = exc
            inflight.event.set()
            raise

        with self._lock:
            self._inflight.pop(key, None)
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                inflight.grammar = existing
                result = existing
            else:
                self._misses += 1
                self._cache[key] = grammar
                if len(self._cache) > self._maxsize:
                    self._cache.popitem(last=False)
                inflight.grammar = grammar
                result = grammar
        inflight.event.set()
        return result

    def __call__(self, payload: bytes) -> "CompiledGrammar":
        key = self._make_key(payload)
        return self.get_or_load(key, lambda: self._deserializer(payload))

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
        self._sync_replay_max_tokens = max(0, int(os.getenv("LIGHTLLM_SYNC_GRAMMAR_REPLAY_MAX_TOKENS", "64")))
        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_lock = threading.Lock()

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            with self._executor_lock:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="grammar_deser")
        return self._executor

    @staticmethod
    def _prefault_buffer_off_gil(buf: Union[bytes, bytearray, memoryview]) -> None:
        """Touch every 4KB page of a large SHM view via NumPy (releases GIL) before UTF-8 decode."""
        if len(buf) < _PREFAULT_THRESHOLD_BYTES:
            return
        arr = np.frombuffer(buf, dtype=np.uint8)
        try:
            int(arr[::4096].sum(dtype=np.uint64))
        finally:
            del arr

    def _deserialize(self, payload: Union[bytes, bytearray, memoryview]) -> "CompiledGrammar":
        import xgrammar as xgr

        self._prefault_buffer_off_gil(payload)
        # Decode directly from bytes/memoryview without materializing an intermediate bytes(shm.buf) copy.
        text, _ = codecs.utf_8_decode(payload, "strict", True)
        return xgr.CompiledGrammar.deserialize_json(text, self.tokenizer_info)

    def _build_state(
        self, grammar: Optional["CompiledGrammar"], shm_req: "Req", constraint_params
    ) -> ConstraintState:
        previous_output_len = constraint_params.pd_previous_output_len
        if not 0 <= previous_output_len <= shm_req.input_len:
            raise ValueError("pd_previous_output_len must be between 0 and the prompt length")
        state = ConstraintState.from_grammar(grammar, constraint_params)
        # A new PD segment includes earlier output in its prompt. Replay only
        # that suffix to restore reasoning delimiters and grammar progress;
        # the current segment's first token is committed by normal post_handle.
        start = shm_req.input_len - previous_output_len
        for token_id in shm_req.shm_prompt_ids.arr[start : shm_req.input_len]:
            state.commit(int(token_id))
        return state

    def submit_create_state(
        self, shm_req: "Req", sampling_params: "InferSamplingParams"
    ) -> Tuple[Optional[ConstraintState], Optional[Future]]:
        """Fast-path synchronous init on digest-cache hit (short replay) or budget-only; offload cold misses."""
        constraint_params = sampling_params.shm_param.constraint_out_params
        if not constraint_params.has_constraint():
            return None, None
        if not self._async_init_enabled or not constraint_params.has_grammar_constraint():
            return self.create_state(shm_req, sampling_params), None

        # Zero-SHM, zero-GIL-stall fast path when the compiled grammar is already cached locally
        # and any PD continuation replay suffix is bounded.
        get_key = getattr(shm_req, "get_compiled_grammar_key", None)
        key = get_key() if callable(get_key) else None
        if key is not None and 0 <= constraint_params.pd_previous_output_len <= self._sync_replay_max_tokens:
            cached_grammar = self.get_grammar.get_cached(key)
            if cached_grammar is not None:
                try:
                    return self._build_state(cached_grammar, shm_req, constraint_params), None
                except Exception as exc:
                    logger.exception("Failed to initialize output grammar from cache")
                    return ConstraintState(matcher=None, in_reasoning=False, error=str(exc)), None

        fut = self._get_executor().submit(self.create_state, shm_req, sampling_params)
        return None, fut

    def _load_grammar_for_req(self, shm_req: "Req", constraint_params) -> Optional["CompiledGrammar"]:
        if not constraint_params.has_grammar_constraint():
            return None

        get_key = getattr(shm_req, "get_compiled_grammar_key", None)
        key = get_key() if callable(get_key) else None
        open_buf = getattr(shm_req, "open_compiled_grammar_buffer", None)

        if key is not None:
            cached = self.get_grammar.get_cached(key)
            if cached is not None:
                return cached

            if callable(open_buf):
                def _load_from_shm() -> "CompiledGrammar":
                    with open_buf() as mv:
                        if mv is None:
                            raise ValueError("Missing compiled grammar payload in shared memory")
                        return self._deserialize(mv)

                return self.get_grammar.get_or_load(key, _load_from_shm)

            def _load_legacy() -> "CompiledGrammar":
                payload = shm_req.get_compiled_grammar()
                if payload is None:
                    raise ValueError("Missing compiled grammar payload")
                return self._deserialize(payload)

            return self.get_grammar.get_or_load(key, _load_legacy)

        if callable(open_buf):
            with open_buf() as mv:
                if mv is None:
                    return None
                # blake2b over memoryview releases GIL and avoids bytes(shm.buf) copy on hits.
                computed_key = self.get_grammar._make_key(mv)
                return self.get_grammar.get_or_load(computed_key, lambda: self._deserialize(mv))

        payload = shm_req.get_compiled_grammar()
        return self.get_grammar(payload) if payload is not None else None

    def create_state(self, shm_req: "Req", sampling_params: "InferSamplingParams") -> Optional[ConstraintState]:
        try:
            constraint_params = sampling_params.shm_param.constraint_out_params
            if not constraint_params.has_constraint():
                return None
            grammar = self._load_grammar_for_req(shm_req, constraint_params)
            return self._build_state(grammar, shm_req, constraint_params)
        except Exception as exc:
            # Internal transport/version errors use the existing request error
            # path. The inference worker never retries compilation.
            logger.exception("Failed to initialize output grammar")
            return ConstraintState(matcher=None, in_reasoning=False, error=str(exc))
