from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import _CacheInfo
import hashlib
import threading
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple

from lightllm.server.httpserver.grammar import _maybe_malloc_trim, _parse_nonneg_int_env
from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger
from .state import ConstraintState

if TYPE_CHECKING:
    from xgrammar import CompiledGrammar
    from lightllm.server.core.objs import Req
    from lightllm.server.router.model_infer.infer_batch import InferSamplingParams

logger = init_logger(__name__)


_DEFAULT_MODEL_GRAMMAR_CACHE_ITEMS = 512
_DEFAULT_MODEL_GRAMMAR_CACHE_MAX_BYTES = 256 * 1024 * 1024
_DEFAULT_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES = 32 * 1024 * 1024
_MODEL_MALLOC_TRIM_MIN_BYTES = 16 * 1024 * 1024
_MODEL_MALLOC_TRIM_INTERVAL_S = 15.0


class _DigestGrammarCache:
    """LRU cache keyed by a payload digest with explicit serialized-byte limits."""

    def __init__(
        self,
        loader: Callable[[bytes], "CompiledGrammar"],
        *,
        maxsize: int = _DEFAULT_MODEL_GRAMMAR_CACHE_ITEMS,
        max_cache_bytes: int = _DEFAULT_MODEL_GRAMMAR_CACHE_MAX_BYTES,
        max_entry_bytes: int = _DEFAULT_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES,
    ):
        self._loader = loader
        self._maxsize = max(1, int(maxsize))
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._max_entry_bytes = min(max(0, int(max_entry_bytes)), self._max_cache_bytes)
        self._cache: OrderedDict[Tuple[bytes, int], Tuple["CompiledGrammar", int]] = OrderedDict()
        self._cache_bytes = 0
        self._hits = 0
        self._misses = 0
        self._lock = threading.RLock()

    @staticmethod
    def _make_key(payload: bytes) -> Tuple[bytes, int]:
        return hashlib.sha256(payload).digest(), len(payload)

    def __call__(self, payload: bytes) -> "CompiledGrammar":
        key = self._make_key(payload)
        payload_len = len(payload)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return cached[0]
            self._misses += 1

        grammar = self._loader(payload)
        if self._max_cache_bytes <= 0 or payload_len > self._max_entry_bytes:
            return grammar

        evicted = []
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                evicted.append(grammar)
                grammar = existing[0]
            else:
                self._cache[key] = (grammar, payload_len)
                self._cache_bytes += payload_len
                while len(self._cache) > self._maxsize or self._cache_bytes > self._max_cache_bytes:
                    _, (old, old_len) = self._cache.popitem(last=False)
                    self._cache_bytes -= old_len
                    evicted.append(old)
        should_trim = bool(evicted)
        evicted.clear()
        if should_trim:
            _maybe_malloc_trim(min_interval_s=_MODEL_MALLOC_TRIM_INTERVAL_S)
        return grammar

    def cache_info(self):
        with self._lock:
            return _CacheInfo(self._hits, self._misses, self._maxsize, len(self._cache))

    def get_cached(self, key: Tuple[bytes, int]):
        """Return a cached grammar without changing hit accounting or recency."""
        with self._lock:
            cached = self._cache.get(key)
            return None if cached is None else cached[0]

    def cache_clear(self) -> None:
        with self._lock:
            evicted = [grammar for grammar, _ in self._cache.values()]
            self._cache.clear()
            self._cache_bytes = 0
            self._hits = 0
            self._misses = 0
        evicted.clear()
        _maybe_malloc_trim(force=True)


class OutputConstraintStateFactory:
    """缓存已加载的语法，并为每个请求创建独立的输出约束状态机。"""

    def __init__(
        self, tokenizer, vocab_size: int, eos_ids: Sequence[int], cache_size: int = 512, *, async_decode: bool = False
    ):
        self.tokenizer_info = create_tokenizer_info(tokenizer, vocab_size, list(eos_ids))
        max_items = max(1, _parse_nonneg_int_env("LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ITEMS", cache_size))
        max_cache_bytes = _parse_nonneg_int_env(
            "LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_BYTES", _DEFAULT_MODEL_GRAMMAR_CACHE_MAX_BYTES
        )
        max_entry_bytes = _parse_nonneg_int_env(
            "LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES", _DEFAULT_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES
        )
        self.get_grammar = _DigestGrammarCache(
            self._deserialize,
            maxsize=max_items,
            max_cache_bytes=max_cache_bytes,
            max_entry_bytes=max_entry_bytes,
        )
        self._loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grammar_load") if async_decode else None
        # Large serialized grammars can be hundreds of MiB each. Bound the queue per rank.
        self._slots = BoundedSemaphore(2) if async_decode else None

    def _deserialize(self, payload: bytes) -> "CompiledGrammar":
        import xgrammar as xgr

        return xgr.CompiledGrammar.deserialize_json(payload.decode("utf-8"), self.tokenizer_info)

    def start_decode_state(self, shm_req, sampling_params):
        """Only the owner reads shared memory. A cancelled request may immediately reuse its slot."""
        if (
            self._loader is None
            or sampling_params.shm_param.pd_decode_allocation_policy != PDDecodeAllocationPolicy.LAST_CHUNK
            or not sampling_params.shm_param.constraint_out_params.has_constraint()
            or not self._slots.acquire(blocking=False)
        ):
            return self.create_state(shm_req, sampling_params), None
        try:
            payload = shm_req.get_compiled_grammar()
            if payload is None:
                self._slots.release()
                return None, None
            future = self._loader.submit(self.get_grammar, payload)
        except Exception as exc:
            self._slots.release()
            logger.exception("Failed to submit output grammar")
            return ConstraintState(matcher=None, in_reasoning=False, error=str(exc)), None
        future.add_done_callback(lambda _: self._slots.release())
        return None, future

    def create_state(
        self, shm_req: "Req", sampling_params: "InferSamplingParams", *, ready: Optional[Future] = None
    ) -> Optional[ConstraintState]:
        try:
            if ready is None:
                payload = shm_req.get_compiled_grammar()
                if payload is None:
                    return None
            constraint_params = sampling_params.shm_param.constraint_out_params
            previous_output_len = constraint_params.pd_previous_output_len
            if not 0 <= previous_output_len <= shm_req.input_len:
                raise ValueError("pd_previous_output_len must be between 0 and the prompt length")
            grammar = self.get_grammar(payload) if ready is None else ready.result()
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
