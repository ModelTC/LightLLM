import codecs
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from functools import _CacheInfo
import hashlib
import os
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence, Tuple, Union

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
_UTF8_VALIDATE_CHUNK_BYTES = 1024 * 1024
_TVM_FFI_STATIC_OBJECT_BEGIN = 64
_TVM_FFI_ERROR_TYPE_INDEX = 67
_OFF_GIL_UNSUPPORTED = object()


def _validate_utf8_off_gil(arr: np.ndarray) -> None:
    """Validate strict UTF-8 parity without long GIL holds.

    Pure-ASCII buffers (the overwhelming majority of serialized XGrammar JSON) are verified
    in a single NumPy C pass off-GIL (``arr.max() < 0x80``). Buffers with non-ASCII bytes
    skip pure-ASCII 1 MiB chunks and incrementally validate only non-ASCII chunks so any
    malformed or truncated UTF-8 raises the exact same ``UnicodeDecodeError`` as
    ``codecs.utf_8_decode(..., "strict", True)`` while bounding any GIL slice to < 1 ms.
    """
    n = int(arr.nbytes)
    if n == 0 or int(arr.max()) < 0x80:
        return
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    pos = 0
    chunk = None
    try:
        while pos < n:
            end = min(pos + _UTF8_VALIDATE_CHUNK_BYTES, n)
            chunk = arr[pos:end]
            if decoder.getstate()[0] == b"" and int(chunk.max()) < 0x80:
                pos = end
                continue
            decoder.decode(chunk.tobytes(), final=False)
            pos = end
        decoder.decode(b"", final=True)
    finally:
        # Release any SharedMemory-backed buffer views before propagating UnicodeDecodeError
        # so exception tracebacks cannot block shm.close() with BufferError.
        chunk = None
        arr = None


class _TVMFFIByteArray(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_size_t)]


class _TVMFFIAnyValue(ctypes.Union):
    _fields_ = [("v_int64", ctypes.c_int64), ("v_ptr", ctypes.c_void_p)]


class _TVMFFIAny(ctypes.Structure):
    _fields_ = [
        ("type_index", ctypes.c_int32),
        ("zero_padding", ctypes.c_int32),
        ("value", _TVMFFIAnyValue),
    ]


_TVM_FFI_SAFE_CALL_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_TVMFFIAny),
    ctypes.c_int32,
    ctypes.POINTER(_TVMFFIAny),
)


class _TvmFfiOffGilGrammarBridge:
    """Zero-GIL bytes -> xgrammar.CompiledGrammar bridge via libtvm_ffi.so C API.

    Standard ``codecs.utf_8_decode`` + ``xgr.CompiledGrammar.deserialize_json(str)`` holds
    the Python GIL through UTF-8 decoding, ``str.encode("utf-8")`` inside tvm_ffi's
    ``TVMFFIPyArgSetterStr_``, and ``TVMFFIStringFromByteArray`` (~165ms for 250MB, ~407ms
    for 582MB, ~850ms for ~1GB grammars), freezing all DP8 decode ranks at the next
    node-wide SHM barrier. Calling ``libtvm_ffi.so`` via ``ctypes.CDLL`` releases the GIL
    across the byte copy, C++ JSON parse, and temporary string deallocation while avoiding
    both Python ``str`` and ``bytes`` allocations.
    """

    def __init__(
        self,
        *,
        lib: Any,
        adopt_fn: Callable[[int, int], Any],
        deser_fn: Any,
        compiled_grammar_cls: Any,
        orig_deserialize_json: Any,
    ) -> None:
        self._lib = lib
        self._adopt_fn = adopt_fn
        self._deser_fn = deser_fn
        self._compiled_grammar_cls = compiled_grammar_cls
        self._orig_deserialize_json = orig_deserialize_json

    @classmethod
    def try_create(cls) -> Optional["_TvmFfiOffGilGrammarBridge"]:
        try:
            import tvm_ffi
            import xgrammar as xgr
            from xgrammar.tvm_ffi_binding import _ffi_api as xgr_core

            deser_fn = getattr(getattr(xgr_core, "CompiledGrammar", None), "deserialize_json", None)
            if deser_fn is None or not callable(getattr(deser_fn, "__chandle__", None)):
                return None

            lib_path = None
            libinfo = getattr(tvm_ffi, "libinfo", None)
            find_lib = getattr(libinfo, "find_libtvm_ffi", None) if libinfo is not None else None
            if callable(find_lib):
                lib_path = find_lib()
            if not lib_path:
                lib_path = os.path.join(os.path.dirname(tvm_ffi.__file__), "lib", "libtvm_ffi.so")
            if not os.path.exists(lib_path):
                return None

            lib = ctypes.CDLL(lib_path)
            lib.TVMFFIStringFromByteArray.argtypes = [
                ctypes.POINTER(_TVMFFIByteArray),
                ctypes.POINTER(_TVMFFIAny),
            ]
            lib.TVMFFIStringFromByteArray.restype = ctypes.c_int
            lib.TVMFFIFunctionCall.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_TVMFFIAny),
                ctypes.c_int32,
                ctypes.POINTER(_TVMFFIAny),
            ]
            lib.TVMFFIFunctionCall.restype = ctypes.c_int
            lib.TVMFFIObjectDecRef.argtypes = [ctypes.c_void_p]
            lib.TVMFFIObjectDecRef.restype = ctypes.c_int
            lib.TVMFFIErrorMoveFromRaised.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            lib.TVMFFIErrorMoveFromRaised.restype = None

            def _adopt_cb(_self, args, _num_args, result):
                result[0].type_index = int(args[1].value.v_int64)
                result[0].zero_padding = 0
                result[0].value.v_ptr = int(args[0].value.v_int64)
                return 0

            cb = _TVM_FFI_SAFE_CALL_TYPE(_adopt_cb)
            adopt_fn = tvm_ffi.core.Function.__from_extern_c__(
                ctypes.cast(cb, ctypes.c_void_p).value,
                keep_alive_object=cb,
            )
            adopt_fn.release_gil = False

            return cls(
                lib=lib,
                adopt_fn=adopt_fn,
                deser_fn=deser_fn,
                compiled_grammar_cls=xgr.CompiledGrammar,
                orig_deserialize_json=xgr.CompiledGrammar.deserialize_json,
            )
        except Exception:
            logger.debug("Off-GIL tvm_ffi grammar bridge unavailable; using standard UTF-8 decode path", exc_info=True)
            return None

    def _raise_last_error(self, fallback_msg: str) -> None:
        err_ptr = ctypes.c_void_p()
        self._lib.TVMFFIErrorMoveFromRaised(ctypes.byref(err_ptr))
        if err_ptr.value:
            adopted = False
            try:
                err_obj = self._adopt_fn(int(err_ptr.value), _TVM_FFI_ERROR_TYPE_INDEX)
                adopted = True
            finally:
                if not adopted:
                    self._lib.TVMFFIObjectDecRef(err_ptr.value)
            py_err = err_obj.py_error() if hasattr(err_obj, "py_error") else RuntimeError(str(err_obj))
            raise py_err
        raise RuntimeError(fallback_msg)

    def deserialize(
        self,
        payload: Union[bytes, bytearray, memoryview],
        tokenizer_info: Any,
        xgr: Any,
    ) -> Any:
        if (
            getattr(xgr, "CompiledGrammar", None) is not self._compiled_grammar_cls
            or getattr(xgr.CompiledGrammar, "deserialize_json", None) is not self._orig_deserialize_json
        ):
            return _OFF_GIL_UNSUPPORTED

        tok_handle_obj = getattr(tokenizer_info, "_handle", None)
        if tok_handle_obj is None or not callable(getattr(tok_handle_obj, "__chandle__", None)):
            return _OFF_GIL_UNSUPPORTED
        tok_type_info = getattr(type(tok_handle_obj), "__tvm_ffi_type_info__", None)
        tok_type_idx = getattr(tok_type_info, "type_index", None)
        if tok_type_idx is None:
            return _OFF_GIL_UNSUPPORTED

        arr = None
        try:
            try:
                arr = np.frombuffer(payload, dtype=np.uint8)
            except (TypeError, ValueError):
                return _OFF_GIL_UNSUPPORTED
            if not arr.flags.c_contiguous:
                return _OFF_GIL_UNSUPPORTED

            _validate_utf8_off_gil(arr)

            # Pre-allocate all ctypes containers and resolve borrowed handles BEFORE creating the
            # owned TVMFFIString so no fallible Python step can leak the payload-sized allocation.
            tok_handle = int(tok_handle_obj.__chandle__())
            deser_handle = int(self._deser_fn.__chandle__())
            args = (_TVMFFIAny * 2)()
            args[1].type_index = int(tok_type_idx)
            args[1].zero_padding = 0
            args[1].value.v_ptr = tok_handle
            res = _TVMFFIAny()

            ba = _TVMFFIByteArray(data=arr.ctypes.data if arr.nbytes > 0 else 0, size=arr.nbytes)
            any_str = _TVMFFIAny()
            rc = self._lib.TVMFFIStringFromByteArray(ctypes.byref(ba), ctypes.byref(any_str))
        finally:
            # Always release the SharedMemory-backed numpy view even if UTF-8 validation raises.
            arr = None
        if rc != 0:
            self._raise_last_error(f"TVMFFIStringFromByteArray failed with code {rc}")

        try:
            args[0] = any_str
            rc2 = self._lib.TVMFFIFunctionCall(deser_handle, args, 2, ctypes.byref(res))
        finally:
            if any_str.type_index >= _TVM_FFI_STATIC_OBJECT_BEGIN and any_str.value.v_ptr:
                self._lib.TVMFFIObjectDecRef(any_str.value.v_ptr)
            # Keep tok_handle_obj alive across TVMFFIFunctionCall.
            del tok_handle_obj

        if rc2 != 0:
            if res.type_index >= _TVM_FFI_STATIC_OBJECT_BEGIN and res.value.v_ptr:
                self._lib.TVMFFIObjectDecRef(res.value.v_ptr)
            self._raise_last_error(f"CompiledGrammar.deserialize_json failed with code {rc2}")

        if res.type_index < _TVM_FFI_STATIC_OBJECT_BEGIN or not res.value.v_ptr:
            raise RuntimeError(f"CompiledGrammar.deserialize_json returned unexpected type_index={res.type_index}")

        adopted = False
        try:
            cg_handle = self._adopt_fn(int(res.value.v_ptr), int(res.type_index))
            adopted = True
            return xgr.CompiledGrammar._create_from_handle(cg_handle)
        finally:
            if not adopted and res.value.v_ptr:
                self._lib.TVMFFIObjectDecRef(res.value.v_ptr)


_TVM_FFI_BRIDGE_LOCK = threading.Lock()
_TVM_FFI_BRIDGE_INITIALIZED = False
_TVM_FFI_BRIDGE: Optional[_TvmFfiOffGilGrammarBridge] = None


def _get_tvm_ffi_grammar_bridge() -> Optional[_TvmFfiOffGilGrammarBridge]:
    global _TVM_FFI_BRIDGE_INITIALIZED, _TVM_FFI_BRIDGE
    if _TVM_FFI_BRIDGE_INITIALIZED:
        return _TVM_FFI_BRIDGE
    with _TVM_FFI_BRIDGE_LOCK:
        if not _TVM_FFI_BRIDGE_INITIALIZED:
            _TVM_FFI_BRIDGE = _TvmFfiOffGilGrammarBridge.try_create()
            _TVM_FFI_BRIDGE_INITIALIZED = True
        return _TVM_FFI_BRIDGE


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
        self._off_gil_deser_threshold_bytes = max(
            0, int(os.getenv("LIGHTLLM_OFF_GIL_GRAMMAR_MIN_BYTES", str(_PREFAULT_THRESHOLD_BYTES)))
        )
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

        if len(payload) >= self._off_gil_deser_threshold_bytes:
            bridge = _get_tvm_ffi_grammar_bridge()
            if bridge is not None:
                res = bridge.deserialize(payload, self.tokenizer_info, xgr)
                if res is not _OFF_GIL_UNSUPPORTED:
                    return res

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
