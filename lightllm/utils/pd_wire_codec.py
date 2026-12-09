"""Safe allowlisted serialization, control-plane auth, and optional HMAC for PD channels."""

from __future__ import annotations

import array as _array_mod
import ctypes
import hashlib
import hmac
import io
import math
import os
import pickle
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np

from lightllm.utils.envs_utils import get_env_start_args

_HMAC_MAGIC = b"LPD1"
_HMAC_LEN = 32
_HMAC_HEADER_LEN = len(_HMAC_MAGIC) + _HMAC_LEN

_DEFAULT_PD_WIRE_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB
_MAX_NUMPY_NDIM = 8

_ALLOWED_ARRAY_TYPECODES = frozenset({"b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "f", "d"})
_ALLOWED_BUILTINS = frozenset({"set", "frozenset", "slice", "complex"})

# Cached allowlist of lazily imported classes for strict unpickling.
_ALLOWED_CTYPES_CLASSES: Optional[Tuple[type, ...]] = None


class _DisallowedNestedPickleError(pickle.UnpicklingError):
    """Raised when a nested transport metadata blob attempts to reference a disallowed global/op."""


def get_pd_wire_max_bytes() -> int:
    raw = os.getenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_PD_WIRE_MAX_BYTES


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


def _safe_bytes_ctor(*args: Any) -> bytes:
    max_bytes = get_pd_wire_max_bytes()
    if len(args) == 0:
        return b""
    if len(args) == 1:
        arg = args[0]
        if isinstance(arg, int):
            if arg < 0 or arg > max_bytes:
                raise pickle.UnpicklingError(f"bytes allocation ({arg}) exceeds PD wire byte budget ({max_bytes})")
            return bytes(arg)
        if isinstance(arg, (bytes, bytearray, memoryview)):
            if len(arg) > max_bytes:
                raise pickle.UnpicklingError("bytes payload exceeds PD wire byte budget")
            return bytes(arg)
        if isinstance(arg, (list, tuple)):
            if len(arg) > max_bytes:
                raise pickle.UnpicklingError("bytes sequence exceeds PD wire byte budget")
            return bytes(arg)
        raise pickle.UnpicklingError(f"Disallowed bytes constructor arg type: {type(arg).__name__}")
    if len(args) in (2, 3) and isinstance(args[0], str):
        if len(args[0]) > max_bytes:
            raise pickle.UnpicklingError("bytes string arg exceeds PD wire byte budget")
        out = bytes(*args)
        if len(out) > max_bytes:
            raise pickle.UnpicklingError("encoded bytes exceed PD wire byte budget")
        return out
    raise pickle.UnpicklingError("Disallowed bytes constructor signature in PD wire payload")


def _safe_ctypes_unpickle(typ: Any, state: Any) -> Any:
    allowed = _get_allowed_ctypes_classes()
    if typ not in allowed or not issubclass(typ, ctypes.Structure):
        raise pickle.UnpicklingError(f"Disallowed ctypes target in PD wire payload: {typ!r}")
    if (
        not isinstance(state, tuple)
        or len(state) != 2
        or not isinstance(state[0], dict)
        or not isinstance(state[1], (bytes, bytearray))
        or len(state[1]) != ctypes.sizeof(typ)
    ):
        raise pickle.UnpicklingError("Malformed ctypes state in PD wire payload")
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
                pd_wire_loads_decode_node_info(trans_obj.get())
    return obj


def _safe_array_ctor(typecode: str, initializer: Any = b"") -> Any:
    if not isinstance(typecode, str) or typecode not in _ALLOWED_ARRAY_TYPECODES:
        raise pickle.UnpicklingError(f"Disallowed array typecode in PD wire payload: {typecode!r}")
    max_bytes = get_pd_wire_max_bytes()
    itemsize = _array_mod.array(typecode).itemsize
    if isinstance(initializer, (bytes, bytearray, memoryview)):
        if len(initializer) > max_bytes:
            raise pickle.UnpicklingError("Array initializer exceeds PD wire byte budget")
        return _array_mod.array(typecode, initializer)
    if isinstance(initializer, (list, tuple)):
        if len(initializer) * itemsize > max_bytes:
            raise pickle.UnpicklingError("Array initializer exceeds PD wire byte budget")
        return _array_mod.array(typecode, initializer)
    raise pickle.UnpicklingError(f"Disallowed array initializer type in PD wire payload: {type(initializer).__name__}")


def _safe_array_reconstructor(arraytype: Any, typecode: str, mformat_code: int, items: bytes) -> Any:
    if arraytype not in (_array_mod.array, _safe_array_ctor):
        raise pickle.UnpicklingError(f"Disallowed array type in PD wire payload: {arraytype!r}")
    if not isinstance(typecode, str) or typecode not in _ALLOWED_ARRAY_TYPECODES:
        raise pickle.UnpicklingError(f"Disallowed array typecode in PD wire payload: {typecode!r}")
    if not isinstance(items, (bytes, bytearray)) or len(items) > get_pd_wire_max_bytes():
        raise pickle.UnpicklingError("Array payload exceeds PD wire byte budget")
    return _array_mod._array_reconstructor(_array_mod.array, typecode, mformat_code, items)


def _safe_numpy_dtype(*args: Any, **kwargs: Any) -> np.dtype:
    dt = np.dtype(*args, **kwargs)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    return dt


def _safe_numpy_ndarray_ctor(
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
    _validate_shape_and_bytes(shape, dt.itemsize, get_pd_wire_max_bytes())
    return np.ndarray(shape, dtype=dt, buffer=buffer, offset=offset, strides=strides, order=order)


def _safe_numpy_reconstruct(subtype: Any, shape: Any, dtype: Any) -> np.ndarray:
    if subtype not in (np.ndarray, _safe_numpy_ndarray_ctor):
        raise pickle.UnpicklingError(f"Disallowed numpy subtype in PD wire payload: {subtype!r}")
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    _validate_shape_and_bytes(shape, dt.itemsize, get_pd_wire_max_bytes())
    return np.ndarray.__new__(np.ndarray, shape, dt)


def _safe_numpy_scalar(dtype: Any, raw: Any) -> Any:
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object scalar dtype in PD wire payload: {dt!r}")
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != dt.itemsize:
        raise pickle.UnpicklingError("Malformed numpy scalar payload in PD wire payload")
    return np.frombuffer(raw, dtype=dt, count=1)[0]


def _safe_numpy_frombuffer(buf: Any, dtype: Any, shape: Any, order: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt.hasobject or dt.kind == "O":
        raise pickle.UnpicklingError(f"Disallowed numpy object dtype in PD wire payload: {dt!r}")
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise pickle.UnpicklingError(f"Disallowed numpy buffer type in PD wire payload: {type(buf).__name__}")
    expected_bytes = _validate_shape_and_bytes(shape, dt.itemsize, get_pd_wire_max_bytes())
    if len(buf) != expected_bytes:
        raise pickle.UnpicklingError(
            f"Numpy buffer length {len(buf)} does not match shape {shape!r} ({expected_bytes} bytes)"
        )
    return np.frombuffer(buf, dtype=dt).reshape(shape, order=order).copy()


def _is_safe_primitive_tree(obj: Any, *, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return True
    if isinstance(obj, dict):
        return all(
            isinstance(k, (str, int, bytes)) and _is_safe_primitive_tree(v, depth=depth + 1)
            for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple)):
        return all(_is_safe_primitive_tree(v, depth=depth + 1) for v in obj)
    return False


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
    max_bytes: int,
) -> None:
    if not isinstance(blob, bytes):
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo.{field_name} must be bytes, got {type(blob).__name__}")
    if len(blob) > max_bytes:
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo.{field_name} exceeds limit ({max_bytes} bytes)")
    if not blob:
        return

    try:
        decoded = _RestrictedTransportMetaUnpickler(
            io.BytesIO(blob), allow_nccl_agent=allow_nccl_agent
        ).load()
    except _DisallowedNestedPickleError:
        raise
    except Exception:
        # Not a valid pickle stream (e.g., raw opaque NIXL C++ metadata bytes or test placeholder):
        # Python's pickle.loads fails at the exact same opcode before invoking any global/callable.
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


def _validate_decode_node_info(info: Any) -> None:
    max_bytes = get_pd_wire_max_bytes()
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
        max_bytes=max_bytes,
    )
    _validate_nested_transport_blob(
        info.page_reg_desc,
        field_name="page_reg_desc",
        allow_nccl_agent=False,
        max_bytes=max_bytes,
    )


def _validate_nested_pd_objects(obj: Any, *, depth: int = 0) -> None:
    if depth > 6 or obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return
    cls = type(obj)
    mod_name = cls.__module__
    cls_name = cls.__name__
    if mod_name == "lightllm.server.pd_io_struct":
        if cls_name == "PDDecodeNodeInfo":
            _validate_decode_node_info(obj)
            return
        if cls_name == "PDUpKVStatus":
            trans_params = getattr(obj, "pd_kv_trans_params", None)
            if not isinstance(trans_params, bytes):
                raise pickle.UnpicklingError("PDUpKVStatus.pd_kv_trans_params must be bytes")
            max_bytes = get_pd_wire_max_bytes()
            if len(trans_params) > max_bytes:
                raise pickle.UnpicklingError("PDUpKVStatus.pd_kv_trans_params exceeds byte limit")
            if trans_params:
                try:
                    inner = _RestrictedPDUnpickler(io.BytesIO(trans_params)).load()
                except _DisallowedNestedPickleError:
                    raise
                except pickle.UnpicklingError as exc:
                    if "Disallowed" in str(exc) or "Persistent IDs" in str(exc) or "exceeds" in str(exc):
                        raise
                    return
                except Exception:
                    return
                if (
                    type(inner).__module__ != "lightllm.server.pd_io_struct"
                    or type(inner).__name__ != "PDDecodeNodeInfo"
                ):
                    raise pickle.UnpicklingError(
                        f"Unexpected pickled type in PDUpKVStatus.pd_kv_trans_params: {type(inner).__name__}"
                    )
                _validate_decode_node_info(inner)
            return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _validate_nested_pd_objects(item, depth=depth + 1)
    elif isinstance(obj, dict):
        for val in obj.values():
            _validate_nested_pd_objects(val, depth=depth + 1)


class _RestrictedPDUnpickler(pickle.Unpickler):
    """Strict allowlisted unpickler permitting only PD control/data value types."""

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

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("Persistent IDs are disallowed in PD wire payload")

    def find_class(self, module: str, name: str) -> Any:
        if module == "_ctypes" and name == "_unpickle":
            return _safe_ctypes_unpickle
        if module == "array":
            if name == "_array_reconstructor":
                return _safe_array_reconstructor
            if name == "array":
                return _safe_array_ctor
        if module == "numpy":
            if name == "ndarray":
                return _safe_numpy_ndarray_ctor
            if name == "dtype":
                return _safe_numpy_dtype
        if module in ("numpy._core.multiarray", "numpy.core.multiarray"):
            if name == "_reconstruct":
                return _safe_numpy_reconstruct
            if name == "scalar":
                return _safe_numpy_scalar
        if module in ("numpy._core.numeric", "numpy.core.numeric") and name == "_frombuffer":
            return _safe_numpy_frombuffer
        if module == "builtins":
            if name == "bytes":
                return _safe_bytes_ctor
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
        if x_pd_secret_tok is not None and hmac.compare_digest(x_pd_secret_tok, dedicated):
            return True
        if bearer_tok is not None and hmac.compare_digest(bearer_tok, dedicated):
            return True
        return False

    api_key = _resolve_configured_api_key_str(args)
    if api_key is None:
        return True
    for candidate in (x_pd_secret_tok, bearer_tok, x_api_key_tok):
        if candidate is not None and hmac.compare_digest(candidate, api_key):
            return True
    return False


def resolve_pd_wire_secret(secret: Optional[str] = None) -> Optional[bytes]:
    token = resolve_pd_control_auth_token(secret=secret)
    return token.encode("utf-8") if token is not None else None


def pd_wire_dumps(obj: Any, *, secret: Optional[str] = None) -> bytes:
    """Serialize a PD wire message, signing with HMAC-SHA256 when a shared secret is active."""
    payload = pickle.dumps(obj)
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

    obj = _RestrictedPDUnpickler(io.BytesIO(payload)).load()
    if allowed_obj_types is not None:
        if not (isinstance(obj, tuple) and obj and obj[0] in allowed_obj_types):
            raise pickle.UnpicklingError("Unexpected message type on PD wire channel")
    _validate_nested_pd_objects(obj)
    return obj


def pd_wire_loads_decode_node_info(data: bytes) -> Any:
    """Safely deserialize PDDecodeNodeInfo bytes from internal KV transfer metadata."""
    from lightllm.server.pd_io_struct import PDDecodeNodeInfo

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo payload must be bytes, got {type(data).__name__}")
    raw = bytes(data)
    max_bytes = get_pd_wire_max_bytes()
    if len(raw) > max_bytes:
        raise pickle.UnpicklingError(f"PDDecodeNodeInfo payload exceeds size limit ({max_bytes} bytes)")
    obj = _RestrictedPDUnpickler(io.BytesIO(raw)).load()
    if not isinstance(obj, PDDecodeNodeInfo):
        raise pickle.UnpicklingError(f"Expected PDDecodeNodeInfo, got {type(obj).__name__}")
    _validate_decode_node_info(obj)
    return obj
