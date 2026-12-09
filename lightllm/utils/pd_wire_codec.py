"""Safe allowlisted serialization, control-plane auth, and optional HMAC for PD channels."""

from __future__ import annotations

import array as _array_mod
import ctypes
import functools
import hashlib
import hmac
import io
import os
import pickle
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np

from lightllm.utils.envs_utils import get_env_start_args, get_lightllm_websocket_max_message_size

_HMAC_MAGIC = b"LPD1"
_HMAC_LEN = 32
_HMAC_HEADER_LEN = len(_HMAC_MAGIC) + _HMAC_LEN

_MAX_NUMPY_NDIM = 8
_DEFAULT_MAX_ALLOC_CALLS = 65536

_ALLOWED_ARRAY_TYPECODES = frozenset({"b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "f", "d"})
_ALLOWED_BUILTINS = frozenset({"set", "frozenset", "slice", "complex"})

# Cached allowlist of lazily imported classes for strict unpickling.
_ALLOWED_CTYPES_CLASSES: Optional[Tuple[type, ...]] = None


class _DisallowedNestedPickleError(pickle.UnpicklingError):
    """Raised when a nested transport metadata blob attempts to reference a disallowed global/op."""


class PDWirePayloadTooLargeError(ValueError):
    """Raised when a serialized PD wire payload exceeds the configured wire byte limit."""


def get_pd_wire_max_bytes() -> int:
    raw = os.getenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return get_lightllm_websocket_max_message_size()


def get_pd_wire_max_frame_bytes() -> int:
    """Maximum WebSocket binary frame size including the optional HMAC header."""
    return get_pd_wire_max_bytes() + _HMAC_HEADER_LEN


class _DecodeBudget:
    """Per-frame cumulative decoded byte and allocation-call budget."""

    __slots__ = ("max_bytes", "used_bytes", "max_allocs", "alloc_count")

    def __init__(self, max_bytes: int, max_allocs: int = _DEFAULT_MAX_ALLOC_CALLS) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.max_allocs = max_allocs
        self.alloc_count = 0

    def charge(self, nbytes: int) -> None:
        self.alloc_count += 1
        if self.alloc_count > self.max_allocs:
            raise pickle.UnpicklingError(
                f"PD wire payload allocation count exceeds limit ({self.max_allocs})"
            )
        if nbytes < 0:
            raise pickle.UnpicklingError("Negative allocation size in PD wire payload")
        self.used_bytes += nbytes
        if self.used_bytes > self.max_bytes:
            raise pickle.UnpicklingError(
                f"Cumulative decoded allocation ({self.used_bytes} bytes) exceeds PD wire limit ({self.max_bytes} bytes)"
            )


def _get_allowed_ctypes_classes() -> Tuple[type, ...]:
    global _ALLOWED_CTYPES_CLASSES
    if _ALLOWED_CTYPES_CLASSES is None:
        from lightllm.server.core.objs.req import FinishStatus
        from lightllm.server.core.objs.sampling_params import SamplingParams

        _ALLOWED_CTYPES_CLASSES = (SamplingParams, FinishStatus)
    return _ALLOWED_CTYPES_CLASSES


def _validate_shape_and_bytes(shape: Any, itemsize: int, max_bytes: int) -> int:
    if isinstance(shape, int):
        shape = (shape,)
    if not isinstance(shape, tuple) or len(shape) > _MAX_NUMPY_NDIM:
        raise pickle.UnpicklingError(f"Disallowed numpy shape in PD wire payload: {shape!r}")
    if itemsize <= 0:
        raise pickle.UnpicklingError(f"Invalid numpy itemsize in PD wire payload: {itemsize!r}")
    total_elems = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            raise pickle.UnpicklingError(f"Invalid numpy dimension in PD wire payload: {dim!r}")
        total_elems *= dim
        if total_elems * itemsize > max_bytes:
            raise pickle.UnpicklingError(
                f"Numpy array allocation in PD wire payload exceeds limit ({max_bytes} bytes)"
            )
    return total_elems * itemsize


def _safe_bytes_ctor(budget: _DecodeBudget, *args: Any) -> bytes:
    if len(args) == 0:
        budget.charge(0)
        return b""
    if len(args) == 1:
        arg = args[0]
        if isinstance(arg, int):
            if arg < 0 or arg > budget.max_bytes:
                raise pickle.UnpicklingError(
                    f"bytes allocation ({arg}) exceeds PD wire byte budget ({budget.max_bytes})"
                )
            budget.charge(arg)
            return bytes(arg)
        if isinstance(arg, (bytes, bytearray, memoryview)):
            budget.charge(len(arg))
            return bytes(arg)
        if isinstance(arg, (list, tuple)):
            budget.charge(len(arg))
            return bytes(arg)
        raise pickle.UnpicklingError(f"Disallowed bytes constructor arg type: {type(arg).__name__}")
    if len(args) in (2, 3) and isinstance(args[0], str):
        if len(args[0]) > budget.max_bytes:
            raise pickle.UnpicklingError("bytes string arg exceeds PD wire byte budget")
        out = bytes(*args)
        budget.charge(len(out))
        return out
    raise pickle.UnpicklingError("Disallowed bytes constructor signature in PD wire payload")


def _safe_ctypes_unpickle(budget: _DecodeBudget, typ: Any, state: Any) -> Any:
    allowed = _get_allowed_ctypes_classes()
    if typ not in allowed or not issubclass(typ, ctypes.Structure):
        raise pickle.UnpicklingError(f"Disallowed ctypes target in PD wire payload: {typ!r}")
    struct_size = ctypes.sizeof(typ)
    if (
        not isinstance(state, tuple)
        or len(state) != 2
        or not isinstance(state[0], dict)
        or not isinstance(state[1], (bytes, bytearray))
        or len(state[1]) != struct_size
    ):
        raise pickle.UnpicklingError("Malformed ctypes state in PD wire payload")
    budget.charge(struct_size)
    import _ctypes

    obj = _ctypes._unpickle(typ, state)
    # R2-1: Validate nested SamplingParams.pd_kv_trans_params before allowing it into workers/SHM.
    if typ.__name__ == "SamplingParams":
        trans_obj = getattr(obj, "pd_kv_trans_params", None)
        if trans_obj is not None:
            data_len = int(getattr(trans_obj, "data_len", 0))
            cap = len(trans_obj.data)
            if data_len < 0 or data_len > cap:
                raise pickle.UnpicklingError(
                    f"Malformed SamplingParams.pd_kv_trans_params.data_len={data_len} (cap={cap})"
                )
            if data_len > 0:
                _pd_wire_loads_decode_node_info_with_budget(trans_obj.get(), budget=budget)
    return obj


def _safe_array_ctor(budget: _DecodeBudget, typecode: str, initializer: Any = b"") -> Any:
    if not isinstance(typecode, str) or typecode not in _ALLOWED_ARRAY_TYPECODES:
        raise pickle.UnpicklingError(f"Disallowed array typecode in PD wire payload: {typecode!r}")
    itemsize = _array_mod.array(typecode).itemsize
    if isinstance(initializer, (bytes, bytearray, memoryview)):
        budget.charge(len(initializer))
        return _array_mod.array(typecode, initializer)
    if isinstance(initializer, (list, tuple)):
        budget.charge(len(initializer) * itemsize)
        return _array_mod.array(typecode, initializer)
    raise pickle.UnpicklingError(f"Disallowed array initializer type in PD wire payload: {type(initializer).__name__}")


def _safe_array_reconstructor(
    budget: _DecodeBudget, array_ctor_marker: Any, arraytype: Any, typecode: str, mformat_code: int, items: bytes
) -> Any:
    if arraytype not in (_array_mod.array, array_ctor_marker):
        raise pickle.UnpicklingError(f"Disallowed array type in PD wire payload: {arraytype!r}")
    if not isinstance(typecode, str) or typecode not in _ALLOWED_ARRAY_TYPECODES:
        raise pickle.UnpicklingError(f"Disallowed array typecode in PD wire payload: {typecode!r}")
    if not isinstance(items, (bytes, bytearray)):
        raise pickle.UnpicklingError("Malformed array payload in PD wire payload")
    budget.charge(len(items))
    return _array_mod._array_reconstructor(_array_mod.array, typecode, mformat_code, items)


def _safe_numpy_dtype(*args: Any, **kwargs: Any) -> np.dtype:
    dt = np.dtype(*args, **kwargs)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    return dt


def _safe_numpy_ndarray_ctor(
    budget: _DecodeBudget,
    shape: Any,
    dtype: Any = float,
    buffer: Any = None,
    offset: int = 0,
    strides: Any = None,
    order: Any = None,
) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    nbytes = _validate_shape_and_bytes(shape, dt.itemsize, budget.max_bytes)
    budget.charge(nbytes)
    return np.ndarray(shape, dtype=dt, buffer=buffer, offset=offset, strides=strides, order=order)


def _safe_numpy_reconstruct(
    budget: _DecodeBudget, ndarray_ctor_marker: Any, subtype: Any, shape: Any, dtype: Any
) -> np.ndarray:
    if subtype not in (np.ndarray, ndarray_ctor_marker):
        raise pickle.UnpicklingError(f"Disallowed numpy subtype in PD wire payload: {subtype!r}")
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    nbytes = _validate_shape_and_bytes(shape, dt.itemsize, budget.max_bytes)
    budget.charge(nbytes)
    return np.ndarray.__new__(np.ndarray, shape, dt)


def _safe_numpy_scalar(budget: _DecodeBudget, dtype: Any, raw: Any) -> Any:
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object scalar dtype in PD wire payload: {dt!r}")
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != dt.itemsize:
        raise pickle.UnpicklingError("Malformed numpy scalar payload in PD wire payload")
    budget.charge(dt.itemsize)
    return np.frombuffer(raw, dtype=dt, count=1)[0]


def _safe_numpy_frombuffer(budget: _DecodeBudget, buf: Any, dtype: Any, shape: Any, order: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise pickle.UnpicklingError(f"Disallowed numpy buffer type in PD wire payload: {type(buf).__name__}")
    expected_bytes = _validate_shape_and_bytes(shape, dt.itemsize, budget.max_bytes)
    if len(buf) != expected_bytes:
        raise pickle.UnpicklingError(
            f"Numpy buffer length {len(buf)} does not match shape {shape!r} ({expected_bytes} bytes)"
        )
    budget.charge(expected_bytes)
    return np.frombuffer(buf, dtype=dt).reshape(shape, order=order).copy()


_MAX_VALIDATION_VISITS = 65536


def _is_safe_primitive_tree(obj: Any, *, max_depth: int = 8, max_visits: int = _MAX_VALIDATION_VISITS) -> bool:
    stack = [(obj, 0)]
    visited: set[int] = set()
    visits = 0
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return False
        if cur is None or isinstance(cur, (bool, int, float, str, bytes)):
            continue
        visits += 1
        if visits > max_visits:
            return False
        obj_id = id(cur)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        if isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, (str, int, bytes)):
                    return False
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for v in cur:
                stack.append((v, depth + 1))
        else:
            return False
    return True


class _RestrictedTransportMetaUnpickler(pickle.Unpickler):
    """Pure-data unpickler used to validate nested NCCL/NIXL transport metadata blobs."""

    def __init__(self, file_obj: io.BytesIO, *, allow_nccl_agent: bool):
        super().__init__(file_obj)
        self._allow_nccl_agent = allow_nccl_agent

    def persistent_load(self, pid: Any) -> Any:
        raise _DisallowedNestedPickleError("Persistent IDs are disallowed in transport metadata")

    def find_class(self, module: str, name: str) -> Any:
        if (
            self._allow_nccl_agent
            and module == "lightllm.server.router.model_infer.mode_backend.pd.nccl_kv_transporter"
            and name == "NcclAgentMetadata"
        ):
            mod = __import__(module, fromlist=[name])
            return getattr(mod, name)
        raise _DisallowedNestedPickleError(f"Disallowed global in nested transport metadata: {module}.{name}")


def _validate_nested_transport_blob(
    blob: Any,
    *,
    field_name: str,
    allow_nccl_agent: bool,
    allow_opaque_raw: bool,
    max_bytes: int,
) -> None:
    if not isinstance(blob, bytes):
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo.{field_name} must be bytes, got {type(blob).__name__}")
    if len(blob) > max_bytes:
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo.{field_name} exceeds limit ({max_bytes} bytes)")
    if not blob:
        return

    # Binary pickle protocol 2..5 streams always begin with 0x80 <proto>; reject malformed frames strictly.
    looks_binary_pickle = len(blob) >= 2 and blob[0] == 0x80 and 2 <= blob[1] <= 5

    try:
        decoded = _RestrictedTransportMetaUnpickler(
            io.BytesIO(blob), allow_nccl_agent=allow_nccl_agent
        ).load()
    except _DisallowedNestedPickleError:
        raise
    except Exception as exc:
        if not allow_opaque_raw or looks_binary_pickle:
            raise pickle.UnpicklingError(
                f"Malformed pickled payload in PDDecodeNodeInfo.{field_name}: {type(exc).__name__}"
            ) from exc
        # Opaque NIXL C++ binary agent_metadata is not a pickle stream; Python's pickle.loads
        # fails at the exact same opcode before invoking any global/callable.
        return

    if allow_nccl_agent:
        if type(decoded).__name__ != "NcclAgentMetadata" or type(decoded).__module__ != (
            "lightllm.server.router.model_infer.mode_backend.pd.nccl_kv_transporter"
        ):
            raise _DisallowedNestedPickleError(
                f"Unexpected pickled type in PDDecodeNodeInfo.{field_name}: {type(decoded).__name__}"
            )
        if not (
            isinstance(decoded.agent_name, str)
            and isinstance(decoded.host_ip, str)
            and isinstance(decoded.control_port, int)
            and isinstance(decoded.device_id, int)
        ):
            raise _DisallowedNestedPickleError(f"Malformed NcclAgentMetadata in PDDecodeNodeInfo.{field_name}")
    else:
        if not isinstance(decoded, dict) or not _is_safe_primitive_tree(decoded):
            raise _DisallowedNestedPickleError(
                f"Unexpected pickled structure in PDDecodeNodeInfo.{field_name}: {type(decoded).__name__}"
            )


def _validate_decode_node_info(info: Any, *, budget: Optional[_DecodeBudget] = None) -> None:
    max_bytes = budget.max_bytes if budget is not None else get_pd_wire_max_bytes()
    if not (
        isinstance(info.decode_node_id, int)
        and isinstance(info.pd_master_node_id, int)
        and isinstance(info.agent_name, str)
        and isinstance(info.num_pages, int)
        and isinstance(info.request_id, int)
        and isinstance(info.ready_kv_len, int)
    ):
        raise pickle.UnpicklingError("Malformed scalar fields in PDDecodeNodeInfo")
    _validate_nested_transport_blob(
        info.agent_metadata,
        field_name="agent_metadata",
        allow_nccl_agent=True,
        allow_opaque_raw=True,
        max_bytes=max_bytes,
    )
    _validate_nested_transport_blob(
        info.page_reg_desc,
        field_name="page_reg_desc",
        allow_nccl_agent=False,
        allow_opaque_raw=False,
        max_bytes=max_bytes,
    )


def _validate_nested_pd_objects(obj: Any, *, budget: Optional[_DecodeBudget] = None) -> None:
    stack = [(obj, 0)]
    visited: set[int] = set()
    visits = 0
    while stack:
        cur, depth = stack.pop()
        if depth > 6 or cur is None or isinstance(cur, (bool, int, float, str, bytes)):
            continue
        visits += 1
        if visits > _MAX_VALIDATION_VISITS:
            raise pickle.UnpicklingError("PD wire object graph exceeds validation visit limit")
        obj_id = id(cur)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        cls = type(cur)
        mod_name = cls.__module__
        cls_name = cls.__name__
        if mod_name == "lightllm.server.pd_io_struct":
            if cls_name == "PDDecodeNodeInfo":
                _validate_decode_node_info(cur, budget=budget)
                continue
            if cls_name == "PDUpKVStatus":
                trans_params = getattr(cur, "pd_kv_trans_params", None)
                if not isinstance(trans_params, bytes):
                    raise pickle.UnpicklingError("PDUpKVStatus.pd_kv_trans_params must be bytes")
                max_bytes = budget.max_bytes if budget is not None else get_pd_wire_max_bytes()
                if len(trans_params) > max_bytes:
                    raise pickle.UnpicklingError("PDUpKVStatus.pd_kv_trans_params exceeds byte limit")
                if trans_params:
                    _pd_wire_loads_decode_node_info_with_budget(trans_params, budget=budget)
                continue
        if isinstance(cur, (tuple, list)):
            for item in cur:
                if item is not None and not isinstance(item, (bool, int, float, str, bytes)):
                    stack.append((item, depth + 1))
        elif isinstance(cur, dict):
            for val in cur.values():
                if val is not None and not isinstance(val, (bool, int, float, str, bytes)):
                    stack.append((val, depth + 1))


class _RestrictedPDUnpickler(pickle.Unpickler):
    """Strict allowlisted unpickler permitting only PD control/data value types with cumulative byte budget."""

    _DIRECT_ALLOWLIST: dict[Tuple[str, str], Tuple[str, str]] = {
        ("lightllm.server.pd_io_struct", "ObjType"): ("lightllm.server.pd_io_struct", "ObjType"),
        ("lightllm.server.pd_io_struct", "NodeRole"): ("lightllm.server.pd_io_struct", "NodeRole"),
        ("lightllm.server.pd_io_struct", "PDUpKVStatus"): ("lightllm.server.pd_io_struct", "PDUpKVStatus"),
        ("lightllm.server.pd_io_struct", "PDDecodeNodeInfo"): ("lightllm.server.pd_io_struct", "PDDecodeNodeInfo"),
        ("lightllm.server.pd_io_struct", "PdPfPrefillPromptIds"): (
            "lightllm.server.pd_io_struct",
            "PdPfPrefillPromptIds",
        ),
        ("lightllm.server.pd_io_struct", "PD_Master_Obj"): ("lightllm.server.pd_io_struct", "PD_Master_Obj"),
        ("lightllm.server.visualserver.objs", "VIT_Obj"): ("lightllm.server.visualserver.objs", "VIT_Obj"),
        ("lightllm.server.core.objs.req", "FinishStatus"): ("lightllm.server.core.objs.req", "FinishStatus"),
        ("lightllm.server.core.objs.sampling_params", "SamplingParams"): (
            "lightllm.server.core.objs.sampling_params",
            "SamplingParams",
        ),
        ("lightllm.server.core.objs.sampling_params", "StopStrMatchMode"): (
            "lightllm.server.core.objs.sampling_params",
            "StopStrMatchMode",
        ),
        ("lightllm.server.multimodal_params", "MultimodalParams"): (
            "lightllm.server.multimodal_params",
            "MultimodalParams",
        ),
        ("lightllm.server.multimodal_params", "ImageItem"): ("lightllm.server.multimodal_params", "ImageItem"),
        ("lightllm.server.multimodal_params", "AudioItem"): ("lightllm.server.multimodal_params", "AudioItem"),
        ("lightllm.models.deepseek_v4.tokenizer", "_reconstruct_segmented_prompt"): (
            "lightllm.models.deepseek_v4.tokenizer",
            "_reconstruct_segmented_prompt",
        ),
        ("lightllm.models.deepseek_v4.tokenizer", "SegmentedPrompt"): (
            "lightllm.models.deepseek_v4.tokenizer",
            "SegmentedPrompt",
        ),
    }

    def __init__(
        self,
        file_obj: io.BytesIO,
        *,
        max_bytes: Optional[int] = None,
        budget: Optional[_DecodeBudget] = None,
    ) -> None:
        super().__init__(file_obj)
        if budget is None:
            budget = _DecodeBudget(get_pd_wire_max_bytes() if max_bytes is None else max_bytes)
        self._budget = budget
        self._bytes_ctor = functools.partial(_safe_bytes_ctor, budget)
        self._ctypes_unpickle = functools.partial(_safe_ctypes_unpickle, budget)
        self._array_ctor = functools.partial(_safe_array_ctor, budget)
        self._array_reconstructor = functools.partial(_safe_array_reconstructor, budget, self._array_ctor)
        self._ndarray_ctor = functools.partial(_safe_numpy_ndarray_ctor, budget)
        self._numpy_reconstruct = functools.partial(_safe_numpy_reconstruct, budget, self._ndarray_ctor)
        self._numpy_scalar = functools.partial(_safe_numpy_scalar, budget)
        self._numpy_frombuffer = functools.partial(_safe_numpy_frombuffer, budget)

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("Persistent IDs are disallowed in PD wire payload")

    def find_class(self, module: str, name: str) -> Any:
        if module == "_ctypes" and name == "_unpickle":
            return self._ctypes_unpickle
        if module == "array":
            if name == "_array_reconstructor":
                return self._array_reconstructor
            if name == "array":
                return self._array_ctor
        if module == "numpy":
            if name == "ndarray":
                return self._ndarray_ctor
            if name == "dtype":
                return _safe_numpy_dtype
        if module in ("numpy._core.multiarray", "numpy.core.multiarray"):
            if name == "_reconstruct":
                return self._numpy_reconstruct
            if name == "scalar":
                return self._numpy_scalar
        if module in ("numpy._core.numeric", "numpy.core.numeric") and name == "_frombuffer":
            return self._numpy_frombuffer
        if module == "builtins":
            if name == "bytes":
                return self._bytes_ctor
            if name in _ALLOWED_BUILTINS:
                import builtins

                return getattr(builtins, name)

        target = self._DIRECT_ALLOWLIST.get((module, name))
        if target is not None:
            mod_name, attr_name = target
            mod = __import__(mod_name, fromlist=[attr_name])
            return getattr(mod, attr_name)

        raise pickle.UnpicklingError(f"Disallowed global in PD wire payload: {module}.{name}")


def _resolve_dedicated_wire_secret(secret: Optional[str] = None) -> Optional[str]:
    if secret is not None:
        s = secret.strip()
        return s or None
    env_secret = os.getenv("LIGHTLLM_PD_WIRE_SECRET", "").strip()
    return env_secret or None


def _resolve_configured_api_key_str(args: Any = None) -> Optional[str]:
    env_api_key = os.getenv("LIGHTLLM_API_KEY", "").strip()
    if env_api_key:
        return env_api_key
    if args is None:
        try:
            args = get_env_start_args()
        except Exception:
            args = None
    api_key = getattr(args, "api_key", None) if args is not None else None
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip()
    return None


def resolve_pd_control_auth_token(args: Any = None, *, secret: Optional[str] = None) -> Optional[str]:
    """Resolve the credential required for internal PD control channels (/pd_register, /pd_report, config_server).

    Prefers the dedicated ``LIGHTLLM_PD_WIRE_SECRET`` over the public inference ``--api_key``
    so deployments can isolate worker registration from inference callers.
    """
    dedicated = _resolve_dedicated_wire_secret(secret)
    if dedicated is not None:
        return dedicated
    return _resolve_configured_api_key_str(args)


def get_pd_control_auth_headers(args: Any = None, *, secret: Optional[str] = None) -> Dict[str, str]:
    token = resolve_pd_control_auth_token(args, secret=secret)
    if not token:
        return {}
    return {
        "Authorization": f"Bearer {token}",
        "X-PD-Wire-Secret": token,
    }


def _extract_header_tokens(headers: Any) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    bearer_tok: Optional[str] = None
    x_api_key_tok: Optional[str] = None
    x_pd_secret_tok: Optional[str] = None
    if headers is None:
        return bearer_tok, x_api_key_tok, x_pd_secret_tok
    if hasattr(headers, "items"):
        items = headers.items()
    else:
        items = headers
    for raw_name, raw_val in items:
        name = (raw_name.decode("latin-1") if isinstance(raw_name, (bytes, bytearray)) else str(raw_name)).lower()
        val = raw_val.decode("latin-1") if isinstance(raw_val, (bytes, bytearray)) else str(raw_val)
        if name == "authorization":
            parts = val.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                bearer_tok = parts[1].strip()
        elif name == "x-api-key" and val.strip():
            x_api_key_tok = val.strip()
        elif name == "x-pd-wire-secret" and val.strip():
            x_pd_secret_tok = val.strip()
    return bearer_tok, x_api_key_tok, x_pd_secret_tok


def _safe_token_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def is_pd_control_authorized(headers: Any, args: Any = None, *, secret: Optional[str] = None) -> bool:
    """Authorize an internal PD control-plane request/WebSocket before admission.

    - If ``LIGHTLLM_PD_WIRE_SECRET`` is configured, ONLY that dedicated secret is accepted
      (ordinary public ``--api_key`` tokens are rejected).
    - Else if ``--api_key`` / ``LIGHTLLM_API_KEY`` is configured, that key is required.
    - Else (neither set), returns True for backward-compatible unauthenticated deployments.
    """
    dedicated = _resolve_dedicated_wire_secret(secret)
    bearer_tok, x_api_key_tok, x_pd_secret_tok = _extract_header_tokens(headers)
    if dedicated is not None:
        if x_pd_secret_tok is not None and _safe_token_equal(x_pd_secret_tok, dedicated):
            return True
        if bearer_tok is not None and _safe_token_equal(bearer_tok, dedicated):
            return True
        return False

    api_key = _resolve_configured_api_key_str(args)
    if api_key is None:
        return True
    for candidate in (x_pd_secret_tok, bearer_tok, x_api_key_tok):
        if candidate is not None and _safe_token_equal(candidate, api_key):
            return True
    return False


def resolve_pd_wire_secret(secret: Optional[str] = None) -> Optional[bytes]:
    token = resolve_pd_control_auth_token(secret=secret)
    return token.encode("utf-8") if token is not None else None


def pd_wire_dumps(obj: Any, *, secret: Optional[str] = None) -> bytes:
    """Serialize a PD wire message, signing with HMAC-SHA256 when a shared secret is active."""
    payload = pickle.dumps(obj)
    max_bytes = get_pd_wire_max_bytes()
    if len(payload) > max_bytes:
        raise PDWirePayloadTooLargeError(
            f"PD wire payload size ({len(payload)} bytes) exceeds limit ({max_bytes} bytes)"
        )
    key = resolve_pd_wire_secret(secret)
    if key is None:
        return payload
    mac = hmac.new(key, payload, hashlib.sha256).digest()
    return _HMAC_MAGIC + mac + payload


def pd_wire_loads(
    data: bytes,
    *,
    secret: Optional[str] = None,
    require_hmac_if_secret: bool = True,
    allowed_obj_types: Optional[Set[Any]] = None,
) -> Any:
    """Safely deserialize a PD wire message using optional HMAC verification and strict allowlisting."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise pickle.UnpicklingError(f"PD wire payload must be bytes, got {type(data).__name__}")
    raw = bytes(data)
    max_bytes = get_pd_wire_max_bytes()
    if len(raw) > max_bytes + _HMAC_HEADER_LEN:
        raise pickle.UnpicklingError(f"PD wire frame exceeds size limit ({max_bytes} bytes)")

    key = resolve_pd_wire_secret(secret) if require_hmac_if_secret else None
    if key is not None:
        if len(raw) < _HMAC_HEADER_LEN or raw[: len(_HMAC_MAGIC)] != _HMAC_MAGIC:
            raise pickle.UnpicklingError("Missing HMAC header on PD wire frame")
        provided_mac = raw[len(_HMAC_MAGIC) : _HMAC_HEADER_LEN]
        payload = raw[_HMAC_HEADER_LEN:]
        expected_mac = hmac.new(key, payload, hashlib.sha256).digest()
        if not hmac.compare_digest(provided_mac, expected_mac):
            raise pickle.UnpicklingError("Invalid HMAC signature on PD wire frame")
    else:
        if raw.startswith(_HMAC_MAGIC):
            raise pickle.UnpicklingError("Received HMAC-signed PD wire frame but no wire secret is configured")
        payload = raw

    if len(payload) > max_bytes:
        raise pickle.UnpicklingError(f"PD wire payload exceeds size limit ({max_bytes} bytes)")

    budget = _DecodeBudget(max_bytes)
    obj = _RestrictedPDUnpickler(io.BytesIO(payload), budget=budget).load()
    if allowed_obj_types is not None:
        if not (isinstance(obj, tuple) and obj and obj[0] in allowed_obj_types):
            raise pickle.UnpicklingError("Unexpected message type on PD wire channel")
    _validate_nested_pd_objects(obj, budget=budget)
    return obj


def _pd_wire_loads_decode_node_info_with_budget(data: bytes, *, budget: Optional[_DecodeBudget] = None) -> Any:
    from lightllm.server.pd_io_struct import PDDecodeNodeInfo

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo payload must be bytes, got {type(data).__name__}")
    raw = bytes(data)
    active_budget = _DecodeBudget(get_pd_wire_max_bytes()) if budget is None else budget
    if len(raw) > active_budget.max_bytes:
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo payload exceeds size limit ({active_budget.max_bytes} bytes)")
    active_budget.charge(len(raw))
    obj = _RestrictedPDUnpickler(io.BytesIO(raw), budget=active_budget).load()
    if not isinstance(obj, PDDecodeNodeInfo):
        raise pickle.UnpicklingError(f"Expected PDDecodeNodeInfo, got {type(obj).__name__}")
    _validate_decode_node_info(obj, budget=active_budget)
    return obj


def pd_wire_loads_decode_node_info(data: bytes) -> Any:
    """Safely deserialize PDDecodeNodeInfo bytes from internal KV transfer metadata."""
    return _pd_wire_loads_decode_node_info_with_budget(data)
