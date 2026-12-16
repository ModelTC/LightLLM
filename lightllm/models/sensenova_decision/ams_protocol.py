"""AMS <-> LightLLM Decision (Jev 1.14) Engine Protocol v1 codec and validators.

Implements the exact wire contract for ``POST /v1/score`` (``Content-Type: application/msgpack``):
  - Zero-copy little-endian u32 token IDs (``prefix_ids_le`` / ``token_ids_le``) via MsgPack ``bin``
  - Zero-copy little-endian f32 debug logits (``raw_logits_le``) via MsgPack ``bin``
  - ``PreparedMedia`` (``tensor-pack-v1`` single LZ4 frame + inline ``image_grid_thw``)
  - Strict ``version == 1`` fail-closed probing, size/content-type checks, and structured
    ``DecisionEngineErrorV1`` error codes
  - All 5 ``ScoreReadoutSpecV1`` variants (``classification_head``, ``scalar_head``,
    ``first_token_logits``, ``multi_way_readout``, ``box``)
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import ctypes.util
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROTOCOL_VERSION_V1 = 1
SCORE_HTTP_PATH = "/v1/score"
CONTENT_TYPE_MSGPACK = "application/msgpack"
MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB hard cap

LZ4_FRAME_MAGIC = 0x184D2204

# DType string -> (numpy dtype for raw buffer, byte width)
PREPARED_DTYPE_SPEC: Dict[str, Tuple[str, int]] = {
    "u8": ("<u1", 1),
    "i32": ("<i4", 4),
    "i64": ("<i8", 8),
    "f16": ("<f2", 2),
    "bf16": ("<u2", 2),  # restored via uint16 -> torch.bfloat16 view
    "f32": ("<f4", 4),
}


class DecisionErrorCode:
    UNSUPPORTED_VERSION = "unsupported_version"
    INVALID_REQUEST = "invalid_request"
    CONTEXT_LIMIT_EXCEEDED = "context_limit_exceeded"
    UNSUPPORTED_READOUT = "unsupported_readout"
    MEDIA_FETCH_FAILED = "media_fetch_failed"
    MEDIA_CORRUPTED = "media_corrupted"
    OVERLOADED = "overloaded"
    ABORTED = "aborted"
    INTERNAL_ERROR = "internal_error"


class DecisionProtocolError(Exception):
    """Structured error mapped directly to HTTP status + DecisionEngineErrorV1 MsgPack body."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        request_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.request_id = request_id

    def to_payload(self) -> dict:
        payload: dict = {
            "version": PROTOCOL_VERSION_V1,
            "code": self.code,
            "message": self.message,
        }
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        return payload


def encode_msgpack(obj: Any) -> bytes:
    import msgpack

    return msgpack.packb(obj, use_bin_type=True)


def decode_msgpack(raw: bytes) -> Any:
    import msgpack

    return msgpack.unpackb(raw, raw=False)


def pack_u32_le(ids: Sequence[int]) -> bytes:
    return np.asarray(ids, dtype="<u4").tobytes()


def unpack_u32_le(buf: Any, field_name: str, request_id: Optional[str] = None) -> np.ndarray:
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"{field_name} must be a MsgPack bin buffer (little-endian u32), got {type(buf).__name__}",
            request_id=request_id,
        )
    if len(buf) % 4 != 0:
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"{field_name} byte length {len(buf)} is not a multiple of 4",
            request_id=request_id,
        )
    return np.frombuffer(buf, dtype="<u4")


def pack_f32_le(values: Sequence[float]) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


def _checked_shape_bytes(shape: Any, dtype: str, name: str, request_id: Optional[str]) -> Tuple[Tuple[int, ...], int]:
    if dtype not in PREPARED_DTYPE_SPEC:
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"Unsupported tensor dtype {dtype!r} for tensor {name!r}",
            request_id=request_id,
        )
    if not isinstance(shape, (list, tuple)):
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"Tensor {name!r} shape must be a list of non-negative integers",
            request_id=request_id,
        )
    dims: List[int] = []
    prod = 1
    for d in shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"Invalid dimension {d!r} in tensor {name!r} shape",
                request_id=request_id,
            )
        dims.append(d)
        prod *= d
    _, width = PREPARED_DTYPE_SPEC[dtype]
    return tuple(dims), prod * width


@dataclass
class PreparedTensorDesc:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data_kind: str  # "inline_bytes" | "payload_slice"
    inline_bytes: Optional[bytes] = None
    offset: int = 0
    length: int = 0


@dataclass
class PreparedMediaGrant:
    media_key: str
    url: str
    encoded_bytes: int
    decoded_bytes: int
    tensors: List[PreparedTensorDesc]
    inline_grid_thw: Optional[Tuple[int, int, int]] = None


@dataclass
class FeatureSegment:
    token_start: int
    length: int
    encoder_item: int
    feature_start: int


@dataclass
class MediaBinding:
    occurrence_id: int
    media_idx: int
    expanded_range: Tuple[int, int]
    feature_segments: List[FeatureSegment]


@dataclass
class ReadoutSpec:
    kind: str  # "classification_head" | "scalar_head" | "first_token_logits" | "multi_way_readout" | "box"
    num_classes: Optional[int] = None
    num_ways: Optional[int] = None
    candidate_token_ids: Optional[List[int]] = None


@dataclass
class ParsedBranch:
    branch_id: int
    full_token_ids: np.ndarray  # uint32 1-D array (prefix + suffix if shared_prefix)
    prefix_len: int
    media_bindings: List[MediaBinding]  # offsets relative to full_token_ids[0]
    readout: ReadoutSpec


@dataclass
class ParsedScoreRequest:
    request_id: str
    execution_mode: str  # "shared_prefix" | "independent"
    media: List[PreparedMediaGrant]
    prefix_fingerprints: List[int]
    branches: List[ParsedBranch]
    return_raw_logits: bool = False


def _validate_media_item(item: Any, idx: int, request_id: str) -> PreparedMediaGrant:
    if not isinstance(item, dict):
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}] must be a map", request_id=request_id
        )
    kind = item.get("kind")
    if kind == "encoded_feature":
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"media[{idx}].kind='encoded_feature' is reserved for Phase-2 E/P disaggregation",
            request_id=request_id,
        )
    if kind != "prepared_read_grant":
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"Unsupported media[{idx}].kind={kind!r}; expected 'prepared_read_grant'",
            request_id=request_id,
        )

    media_key = item.get("media_key")
    url = item.get("url")
    encoded_bytes = item.get("encoded_bytes")
    decoded_bytes = item.get("decoded_bytes")
    tensors_raw = item.get("tensors")

    if not isinstance(media_key, str) or not media_key:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].media_key must be a non-empty string", request_id=request_id
        )
    if not isinstance(url, str) or not url:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].url must be a non-empty string", request_id=request_id
        )
    if not isinstance(encoded_bytes, int) or isinstance(encoded_bytes, bool) or encoded_bytes < 0:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].encoded_bytes must be a non-negative integer", request_id=request_id
        )
    if not isinstance(decoded_bytes, int) or isinstance(decoded_bytes, bool) or decoded_bytes < 0:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].decoded_bytes must be a non-negative integer", request_id=request_id
        )
    if not isinstance(tensors_raw, list) or not tensors_raw:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].tensors must be a non-empty list", request_id=request_id
        )

    seen_names = set()
    parsed_tensors: List[PreparedTensorDesc] = []
    slice_ranges: List[Tuple[int, int, str]] = []
    inline_grid_thw: Optional[Tuple[int, int, int]] = None

    for t_idx, tdesc in enumerate(tensors_raw):
        if not isinstance(tdesc, dict):
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].tensors[{t_idx}] must be a map", request_id=request_id
            )
        tname = tdesc.get("name")
        if not isinstance(tname, str) or not tname:
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"media[{idx}].tensors[{t_idx}].name must be a non-empty string", request_id=request_id
            )
        if tname in seen_names:
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"Duplicate tensor name {tname!r} in media[{idx}]", request_id=request_id
            )
        seen_names.add(tname)

        mem_order = tdesc.get("memory_order", "c")
        if mem_order != "c":
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"Unsupported memory_order {mem_order!r} for tensor {tname!r}; expected 'c'",
                request_id=request_id,
            )

        dtype = tdesc.get("dtype")
        shape, expected_nbytes = _checked_shape_bytes(tdesc.get("shape"), dtype, tname, request_id)
        data = tdesc.get("data")
        if not isinstance(data, dict):
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"Tensor {tname!r} data must be a map", request_id=request_id
            )
        dkind = data.get("kind")
        if dkind == "inline_bytes":
            raw_b = data.get("bytes")
            if not isinstance(raw_b, (bytes, bytearray, memoryview)):
                raise DecisionProtocolError(
                    400, DecisionErrorCode.INVALID_REQUEST, f"Tensor {tname!r} inline_bytes must be MsgPack bin", request_id=request_id
                )
            if len(raw_b) != expected_nbytes:
                raise DecisionProtocolError(
                    400,
                    DecisionErrorCode.INVALID_REQUEST,
                    f"Tensor {tname!r} inline_bytes length {len(raw_b)} != expected {expected_nbytes}",
                    request_id=request_id,
                )
            b_bytes = bytes(raw_b)
            parsed_tensors.append(
                PreparedTensorDesc(
                    name=tname, dtype=dtype, shape=shape, data_kind="inline_bytes", inline_bytes=b_bytes
                )
            )
            if tname == "image_grid_thw":
                np_dtype, _ = PREPARED_DTYPE_SPEC[dtype]
                arr = np.frombuffer(b_bytes, dtype=np_dtype).reshape(shape)
                flat = arr.reshape(-1)
                if flat.size != 3:
                    raise DecisionProtocolError(
                        400,
                        DecisionErrorCode.INVALID_REQUEST,
                        f"image_grid_thw must have 3 elements (T, H, W), got shape {shape}",
                        request_id=request_id,
                    )
                t_g, h_g, w_g = int(flat[0]), int(flat[1]), int(flat[2])
                if t_g <= 0 or h_g <= 0 or w_g <= 0:
                    raise DecisionProtocolError(
                        400,
                        DecisionErrorCode.INVALID_REQUEST,
                        f"image_grid_thw dimensions must be positive, got {(t_g, h_g, w_g)}",
                        request_id=request_id,
                    )
                inline_grid_thw = (t_g, h_g, w_g)
        elif dkind == "payload_slice":
            offset = data.get("offset")
            length = data.get("length")
            if (
                not isinstance(offset, int)
                or isinstance(offset, bool)
                or offset < 0
                or not isinstance(length, int)
                or isinstance(length, bool)
                or length < 0
            ):
                raise DecisionProtocolError(
                    400,
                    DecisionErrorCode.INVALID_REQUEST,
                    f"Tensor {tname!r} payload_slice requires non-negative int offset and length",
                    request_id=request_id,
                )
            if length != expected_nbytes:
                raise DecisionProtocolError(
                    400,
                    DecisionErrorCode.INVALID_REQUEST,
                    f"Tensor {tname!r} payload_slice length {length} != expected {expected_nbytes}",
                    request_id=request_id,
                )
            if offset + length > decoded_bytes:
                raise DecisionProtocolError(
                    400,
                    DecisionErrorCode.INVALID_REQUEST,
                    f"Tensor {tname!r} slice [{offset}, {offset + length}) exceeds decoded_bytes={decoded_bytes}",
                    request_id=request_id,
                )
            slice_ranges.append((offset, offset + length, tname))
            parsed_tensors.append(
                PreparedTensorDesc(
                    name=tname, dtype=dtype, shape=shape, data_kind="payload_slice", offset=offset, length=length
                )
            )
        else:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"Unsupported tensor data kind {dkind!r} for tensor {tname!r}",
                request_id=request_id,
            )

    # Validate non-overlapping payload slices and exact decoded_bytes end boundary (Section 4.2)
    if slice_ranges:
        slice_ranges.sort(key=lambda x: x[0])
        prev_end = 0
        for s_start, s_end, s_name in slice_ranges:
            if s_start < prev_end:
                raise DecisionProtocolError(
                    400,
                    DecisionErrorCode.INVALID_REQUEST,
                    f"Overlapping payload_slice for tensor {s_name!r} at offset {s_start} < {prev_end}",
                    request_id=request_id,
                )
            prev_end = s_end
        if prev_end != decoded_bytes:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"Last payload_slice end ({prev_end}) != decoded_bytes ({decoded_bytes}) in media[{idx}]",
                request_id=request_id,
            )

    return PreparedMediaGrant(
        media_key=media_key,
        url=url,
        encoded_bytes=encoded_bytes,
        decoded_bytes=decoded_bytes,
        tensors=parsed_tensors,
        inline_grid_thw=inline_grid_thw,
    )


def _validate_media_bindings(
    bindings_raw: Any,
    seq_token_ids: np.ndarray,
    num_media: int,
    image_pad_token_id: Optional[int],
    request_id: str,
    offset_shift: int = 0,
) -> List[MediaBinding]:
    if bindings_raw is None:
        return []
    if not isinstance(bindings_raw, list):
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "media bindings must be a list", request_id=request_id
        )

    seq_len = int(seq_token_ids.shape[0])
    parsed: List[MediaBinding] = []
    for b_idx, b in enumerate(bindings_raw):
        if not isinstance(b, dict):
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"media binding[{b_idx}] must be a map", request_id=request_id
            )
        occ_id = b.get("occurrence_id", b_idx)
        media_idx = b.get("media_idx")
        exp_range = b.get("expanded_range")
        segs_raw = b.get("feature_segments")

        if not isinstance(media_idx, int) or isinstance(media_idx, bool) or media_idx < 0 or media_idx >= num_media:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"media_idx={media_idx!r} out of range [0, {num_media})",
                request_id=request_id,
            )
        if (
            not isinstance(exp_range, (list, tuple))
            or len(exp_range) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in exp_range)
            or exp_range[0] < 0
            or exp_range[1] < exp_range[0]
            or exp_range[1] > seq_len
        ):
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"Invalid expanded_range={exp_range!r} for sequence length {seq_len}",
                request_id=request_id,
            )
        if not isinstance(segs_raw, list) or not segs_raw:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"media binding[{b_idx}].feature_segments must be a non-empty list",
                request_id=request_id,
            )

        segs: List[FeatureSegment] = []
        for s_idx, seg in enumerate(segs_raw):
            if not isinstance(seg, dict):
                raise DecisionProtocolError(
                    400, DecisionErrorCode.INVALID_REQUEST, f"feature_segments[{s_idx}] must be a map", request_id=request_id
                )
            t_start = seg.get("token_start")
            length = seg.get("length")
            enc_item = seg.get("encoder_item", 0)
            feat_start = seg.get("feature_start", 0)
            if (
                not isinstance(t_start, int)
                or isinstance(t_start, bool)
                or not isinstance(length, int)
                or isinstance(length, bool)
                or t_start < 0
                or length <= 0
                or t_start + length > seq_len
            ):
                raise DecisionProtocolError(
                    400,
                    DecisionErrorCode.INVALID_REQUEST,
                    f"feature_segments[{s_idx}] [{t_start}, +{length}) out of sequence bounds {seq_len}",
                    request_id=request_id,
                )
            # Section 4.3: assert every token in [token_start, token_start + length) is image_pad_token_id
            if image_pad_token_id is not None:
                seg_slice = seq_token_ids[t_start : t_start + length]
                if not bool(np.all(seg_slice == image_pad_token_id)):
                    raise DecisionProtocolError(
                        400,
                        DecisionErrorCode.INVALID_REQUEST,
                        f"feature_segments[{s_idx}] range [{t_start}, {t_start + length}) contains tokens "
                        f"other than image_pad_token_id={image_pad_token_id}",
                        request_id=request_id,
                    )
            segs.append(
                FeatureSegment(
                    token_start=t_start + offset_shift,
                    length=length,
                    encoder_item=int(enc_item),
                    feature_start=int(feat_start),
                )
            )
        parsed.append(
            MediaBinding(
                occurrence_id=int(occ_id),
                media_idx=media_idx,
                expanded_range=(exp_range[0] + offset_shift, exp_range[1] + offset_shift),
                feature_segments=segs,
            )
        )
    return parsed


def _validate_readout(
    readout_raw: Any,
    *,
    max_decision_classes: int,
    bbox_enabled: bool,
    supports_first_token_logits: bool,
    request_id: str,
) -> ReadoutSpec:
    if not isinstance(readout_raw, dict):
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "branch.readout must be a map", request_id=request_id
        )
    rtype = readout_raw.get("type")
    if rtype == "classification_head":
        num_classes = readout_raw.get("num_classes")
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes <= 0:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"classification_head.num_classes must be a positive int, got {num_classes!r}",
                request_id=request_id,
            )
        if num_classes > max_decision_classes:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.UNSUPPORTED_READOUT,
                f"Requested classification_head(num_classes={num_classes}) exceeds loaded head width {max_decision_classes}",
                request_id=request_id,
            )
        return ReadoutSpec(kind="classification_head", num_classes=num_classes)

    if rtype == "multi_way_readout":
        num_ways = readout_raw.get("num_ways")
        if not isinstance(num_ways, int) or isinstance(num_ways, bool) or num_ways <= 0:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                f"multi_way_readout.num_ways must be a positive int, got {num_ways!r}",
                request_id=request_id,
            )
        if num_ways > max_decision_classes:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.UNSUPPORTED_READOUT,
                f"Requested multi_way_readout(num_ways={num_ways}) exceeds loaded head width {max_decision_classes}",
                request_id=request_id,
            )
        return ReadoutSpec(kind="multi_way_readout", num_ways=num_ways)

    if rtype == "scalar_head":
        if max_decision_classes < 1:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.UNSUPPORTED_READOUT,
                "Loaded model does not support scalar_head readout",
                request_id=request_id,
            )
        return ReadoutSpec(kind="scalar_head")

    if rtype == "first_token_logits":
        cand_ids = readout_raw.get("candidate_token_ids")
        if (
            not isinstance(cand_ids, list)
            or not cand_ids
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in cand_ids)
        ):
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                "first_token_logits.candidate_token_ids must be a non-empty list of non-negative ints",
                request_id=request_id,
            )
        if not supports_first_token_logits:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.UNSUPPORTED_READOUT,
                "Loaded decision checkpoint uses a dedicated readout head and does not expose full-vocab first_token_logits",
                request_id=request_id,
            )
        return ReadoutSpec(kind="first_token_logits", candidate_token_ids=cand_ids)

    if rtype == "box":
        if not bbox_enabled:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.UNSUPPORTED_READOUT,
                "Loaded checkpoint does not have a box localization head",
                request_id=request_id,
            )
        return ReadoutSpec(kind="box")

    raise DecisionProtocolError(
        400,
        DecisionErrorCode.UNSUPPORTED_READOUT,
        f"Unknown or unsupported readout type {rtype!r}",
        request_id=request_id,
    )


def parse_and_validate_score_request(
    body: bytes,
    content_type: str,
    *,
    max_seq_len: int,
    image_pad_token_id: Optional[int],
    max_decision_classes: int = 255,
    bbox_enabled: bool = True,
    supports_first_token_logits: bool = False,
) -> ParsedScoreRequest:
    """Validate raw HTTP request body and headers according to AMS v1 protocol spec."""
    if not content_type or not content_type.lower().strip().startswith(CONTENT_TYPE_MSGPACK):
        raise DecisionProtocolError(
            415,
            DecisionErrorCode.INVALID_REQUEST,
            f"Content-Type must be {CONTENT_TYPE_MSGPACK!r}, got {content_type!r}",
        )
    if len(body) > MAX_BODY_BYTES:
        raise DecisionProtocolError(
            413,
            DecisionErrorCode.INVALID_REQUEST,
            f"Request body size {len(body)} exceeds {MAX_BODY_BYTES} byte (16 MiB) limit",
        )
    if not body:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "Request body is empty"
        )

    try:
        req = decode_msgpack(body)
    except Exception as exc:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, f"Failed to decode MsgPack body: {exc}"
        )

    if not isinstance(req, dict):
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "Top-level MsgPack payload must be a map"
        )

    raw_req_id = req.get("request_id")
    safe_req_id = raw_req_id if isinstance(raw_req_id, str) and raw_req_id else None

    # Section 2.2: probe version == 1 FIRST, fail-closed on unknown version.
    version = req.get("version")
    if version != PROTOCOL_VERSION_V1 or isinstance(version, bool):
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.UNSUPPORTED_VERSION,
            f"Only protocol version {PROTOCOL_VERSION_V1} is supported, got {version!r}",
            request_id=safe_req_id,
        )

    if safe_req_id is None:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "request_id must be a non-empty UTF-8 string"
        )

    return_raw_logits = req.get("return_raw_logits", False)
    if not isinstance(return_raw_logits, bool):
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            "return_raw_logits must be a boolean",
            request_id=safe_req_id,
        )

    # Media table
    media_raw = req.get("media")
    if not isinstance(media_raw, list):
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "media must be a list", request_id=safe_req_id
        )
    media = [_validate_media_item(m, idx, safe_req_id) for idx, m in enumerate(media_raw)]

    # Execution mode
    exec_mode_raw = req.get("execution_mode")
    if not isinstance(exec_mode_raw, dict):
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "execution_mode must be a map", request_id=safe_req_id
        )
    mode = exec_mode_raw.get("mode")
    prefix_ids = np.empty((0,), dtype="<u4")
    prefix_bindings: List[MediaBinding] = []
    prefix_fingerprints: List[int] = []

    if mode == "shared_prefix":
        prefix_ids = unpack_u32_le(exec_mode_raw.get("prefix_ids_le"), "execution_mode.prefix_ids_le", safe_req_id)
        prefix_bindings = _validate_media_bindings(
            exec_mode_raw.get("prefix_media", []),
            prefix_ids,
            len(media),
            image_pad_token_id,
            safe_req_id,
            offset_shift=0,
        )
        fps = exec_mode_raw.get("prefix_fingerprints", [])
        if not isinstance(fps, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in fps):
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.INVALID_REQUEST,
                "execution_mode.prefix_fingerprints must be a list of u64 integers",
                request_id=safe_req_id,
            )
        prefix_fingerprints = [int(x) for x in fps]
    elif mode != "independent":
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.INVALID_REQUEST,
            f"Unsupported execution_mode.mode={mode!r}; expected 'shared_prefix' or 'independent'",
            request_id=safe_req_id,
        )

    # Branches
    branches_raw = req.get("branches")
    if not isinstance(branches_raw, list) or not branches_raw:
        raise DecisionProtocolError(
            400, DecisionErrorCode.INVALID_REQUEST, "branches must be a non-empty list", request_id=safe_req_id
        )

    seen_branch_ids = set()
    parsed_branches: List[ParsedBranch] = []
    prefix_len = int(prefix_ids.shape[0])

    for b_idx, br in enumerate(branches_raw):
        if not isinstance(br, dict):
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"branches[{b_idx}] must be a map", request_id=safe_req_id
            )
        bid = br.get("branch_id")
        if not isinstance(bid, int) or isinstance(bid, bool) or bid < 0 or bid >= (1 << 32):
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"Invalid branch_id={bid!r}", request_id=safe_req_id
            )
        if bid in seen_branch_ids:
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"Duplicate branch_id={bid}", request_id=safe_req_id
            )
        seen_branch_ids.add(bid)

        suffix_ids = unpack_u32_le(br.get("token_ids_le"), f"branches[{b_idx}].token_ids_le", safe_req_id)
        total_len = prefix_len + int(suffix_ids.shape[0])
        if total_len == 0:
            raise DecisionProtocolError(
                400, DecisionErrorCode.INVALID_REQUEST, f"Branch {bid} has 0 tokens", request_id=safe_req_id
            )
        if total_len > max_seq_len:
            raise DecisionProtocolError(
                400,
                DecisionErrorCode.CONTEXT_LIMIT_EXCEEDED,
                f"Branch {bid} token length {total_len} exceeds engine context limit {max_seq_len}",
                request_id=safe_req_id,
            )

        suffix_bindings = _validate_media_bindings(
            br.get("media", []),
            suffix_ids,
            len(media),
            image_pad_token_id,
            safe_req_id,
            offset_shift=prefix_len,
        )
        readout = _validate_readout(
            br.get("readout"),
            max_decision_classes=max_decision_classes,
            bbox_enabled=bbox_enabled,
            supports_first_token_logits=supports_first_token_logits,
            request_id=safe_req_id,
        )

        if prefix_len > 0:
            full_ids = np.concatenate([prefix_ids, suffix_ids])
            combined_bindings = list(prefix_bindings) + suffix_bindings
        else:
            full_ids = suffix_ids
            combined_bindings = suffix_bindings

        parsed_branches.append(
            ParsedBranch(
                branch_id=bid,
                full_token_ids=full_ids,
                prefix_len=prefix_len,
                media_bindings=combined_bindings,
                readout=readout,
            )
        )

    return ParsedScoreRequest(
        request_id=safe_req_id,
        execution_mode=mode,
        media=media,
        prefix_fingerprints=prefix_fingerprints,
        branches=parsed_branches,
        return_raw_logits=return_raw_logits,
    )


def _check_lz4_single_frame_header(lz4_bytes: bytes, expected_decoded_bytes: int, request_id: Optional[str]) -> None:
    """Inspect LZ4 Frame header to enforce magic + content_size == decoded_bytes (Section 4.2)."""
    if len(lz4_bytes) < 7:
        raise DecisionProtocolError(
            500, DecisionErrorCode.MEDIA_CORRUPTED, "LZ4 payload too short to be a valid frame", request_id=request_id
        )
    magic = struct.unpack_from("<I", lz4_bytes, 0)[0]
    if magic != LZ4_FRAME_MAGIC:
        raise DecisionProtocolError(
            500,
            DecisionErrorCode.MEDIA_CORRUPTED,
            f"Invalid LZ4 frame magic 0x{magic:08x} (expected 0x{LZ4_FRAME_MAGIC:08x})",
            request_id=request_id,
        )
    flg = lz4_bytes[4]
    has_content_size = bool(flg & 0x08)
    has_dict_id = bool(flg & 0x01)
    if has_dict_id:
        raise DecisionProtocolError(
            500,
            DecisionErrorCode.MEDIA_CORRUPTED,
            "LZ4 frame with external dictionary is forbidden by tensor-pack-v1",
            request_id=request_id,
        )
    if has_content_size:
        if len(lz4_bytes) < 15:
            raise DecisionProtocolError(
                500, DecisionErrorCode.MEDIA_CORRUPTED, "Truncated LZ4 frame header", request_id=request_id
            )
        content_size = struct.unpack_from("<Q", lz4_bytes, 6)[0]
        if content_size != expected_decoded_bytes:
            raise DecisionProtocolError(
                500,
                DecisionErrorCode.MEDIA_CORRUPTED,
                f"LZ4 frame header content_size={content_size} != declared decoded_bytes={expected_decoded_bytes}",
                request_id=request_id,
            )


_LIBLZ4_CACHE = None


def _get_liblz4():
    global _LIBLZ4_CACHE
    if _LIBLZ4_CACHE is not None:
        return _LIBLZ4_CACHE
    lib_path = ctypes.util.find_library("lz4") or "liblz4.so.1"
    lib = ctypes.CDLL(lib_path)
    lib.LZ4F_isError.argtypes = [ctypes.c_size_t]
    lib.LZ4F_isError.restype = ctypes.c_uint
    lib.LZ4F_getErrorName.argtypes = [ctypes.c_size_t]
    lib.LZ4F_getErrorName.restype = ctypes.c_char_p
    lib.LZ4F_createDecompressionContext.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.LZ4F_createDecompressionContext.restype = ctypes.c_size_t
    lib.LZ4F_freeDecompressionContext.argtypes = [ctypes.c_void_p]
    lib.LZ4F_freeDecompressionContext.restype = ctypes.c_size_t
    lib.LZ4F_decompress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.LZ4F_decompress.restype = ctypes.c_size_t
    lib.LZ4F_compressFrameBound.argtypes = [ctypes.c_size_t, ctypes.c_void_p]
    lib.LZ4F_compressFrameBound.restype = ctypes.c_size_t
    lib.LZ4F_compressFrame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.LZ4F_compressFrame.restype = ctypes.c_size_t
    _LIBLZ4_CACHE = lib
    return lib


class _LZ4F_frameInfo_t(ctypes.Structure):
    _fields_ = [
        ("blockSizeID", ctypes.c_uint),
        ("blockMode", ctypes.c_uint),
        ("contentChecksumFlag", ctypes.c_uint),
        ("frameType", ctypes.c_uint),
        ("contentSize", ctypes.c_ulonglong),
        ("dictID", ctypes.c_uint),
        ("blockChecksumFlag", ctypes.c_uint),
    ]


class _LZ4F_preferences_t(ctypes.Structure):
    _fields_ = [
        ("frameInfo", _LZ4F_frameInfo_t),
        ("compressionLevel", ctypes.c_int),
        ("autoFlush", ctypes.c_uint),
        ("favorDecSpeed", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 3),
    ]


def lz4_frame_decompress(lz4_bytes: bytes, expected_decoded_bytes: int) -> bytes:
    """Decompress a single standard LZ4 Frame (prefers ``lz4.frame``, falls back to ``liblz4.so.1``)."""
    try:
        import lz4.frame

        # return_bytes_read validates there is no trailing concatenated frame
        raw = lz4.frame.decompress(lz4_bytes)
        if len(raw) != expected_decoded_bytes:
            raise ValueError(f"decompressed {len(raw)} bytes != expected {expected_decoded_bytes}")
        return raw
    except ImportError:
        pass

    lib = _get_liblz4()
    dctx = ctypes.c_void_p()
    err = lib.LZ4F_createDecompressionContext(ctypes.byref(dctx), 100)
    if lib.LZ4F_isError(err):
        raise RuntimeError(f"LZ4F_createDecompressionContext failed: {lib.LZ4F_getErrorName(err).decode()}")

    try:
        src_buf = ctypes.create_string_buffer(lz4_bytes, len(lz4_bytes))
        dst_buf = ctypes.create_string_buffer(max(1, expected_decoded_bytes))
        src_ptr = ctypes.cast(src_buf, ctypes.c_void_p).value
        dst_ptr = ctypes.cast(dst_buf, ctypes.c_void_p).value

        src_off = 0
        dst_off = 0
        src_total = len(lz4_bytes)

        while True:
            dst_size = ctypes.c_size_t(expected_decoded_bytes - dst_off)
            src_size = ctypes.c_size_t(src_total - src_off)
            ret = lib.LZ4F_decompress(
                dctx,
                ctypes.c_void_p(dst_ptr + dst_off),
                ctypes.byref(dst_size),
                ctypes.c_void_p(src_ptr + src_off),
                ctypes.byref(src_size),
                None,
            )
            if lib.LZ4F_isError(ret):
                raise ValueError(f"LZ4F_decompress failed: {lib.LZ4F_getErrorName(ret).decode()}")
            src_off += src_size.value
            dst_off += dst_size.value
            if ret == 0:
                # Reached end of single LZ4 frame; forbid trailing/concatenated frames
                if src_off != src_total:
                    raise ValueError(
                        f"Trailing bytes after LZ4 frame end ({src_total - src_off} extra bytes; concatenated frames forbidden)"
                    )
                break
            if src_size.value == 0 and dst_size.value == 0:
                raise ValueError("Truncated LZ4 frame or output buffer exhausted before frame end")

        if dst_off != expected_decoded_bytes:
            raise ValueError(f"Decompressed size {dst_off} != declared decoded_bytes={expected_decoded_bytes}")
        return dst_buf.raw[:dst_off]
    finally:
        lib.LZ4F_freeDecompressionContext(dctx)


def lz4_frame_compress(raw_bytes: bytes) -> bytes:
    """Compress raw bytes into a single LZ4 Frame with ``contentSize`` stored in header."""
    try:
        import lz4.frame

        return lz4.frame.compress(raw_bytes, store_size=True)
    except ImportError:
        pass

    lib = _get_liblz4()
    prefs = _LZ4F_preferences_t()
    prefs.frameInfo.contentSize = len(raw_bytes)
    bound = lib.LZ4F_compressFrameBound(len(raw_bytes), ctypes.byref(prefs))
    dst_buf = ctypes.create_string_buffer(bound)
    src_buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    written = lib.LZ4F_compressFrame(
        dst_buf, bound, src_buf, len(raw_bytes), ctypes.byref(prefs)
    )
    if lib.LZ4F_isError(written):
        raise RuntimeError(f"LZ4F_compressFrame failed: {lib.LZ4F_getErrorName(written).decode()}")
    return dst_buf.raw[:written]


def restore_prepared_tensors_numpy(
    media: PreparedMediaGrant,
    lz4_bytes: bytes,
    request_id: Optional[str] = None,
) -> Dict[str, Tuple[np.ndarray, str]]:
    """Verify and restore ``tensor-pack-v1`` LZ4 payload + inline tensors into ``{name: (ndarray, dtype_str)}``.

    For ``bf16``, the returned ndarray has dtype ``uint16`` with raw BF16 bit patterns (ready for
    zero-copy ``torch.from_numpy(...).view(torch.bfloat16)`` or direct SHM write).
    """
    if len(lz4_bytes) != media.encoded_bytes:
        raise DecisionProtocolError(
            500,
            DecisionErrorCode.MEDIA_CORRUPTED,
            f"Fetched media {media.media_key!r} size {len(lz4_bytes)} != encoded_bytes={media.encoded_bytes}",
            request_id=request_id,
        )

    _check_lz4_single_frame_header(lz4_bytes, media.decoded_bytes, request_id)

    try:
        raw = lz4_frame_decompress(lz4_bytes, media.decoded_bytes)
    except Exception as exc:
        raise DecisionProtocolError(
            500,
            DecisionErrorCode.MEDIA_CORRUPTED,
            f"LZ4 decompression failed for media {media.media_key!r}: {exc}",
            request_id=request_id,
        )

    if len(raw) != media.decoded_bytes:
        raise DecisionProtocolError(
            500,
            DecisionErrorCode.MEDIA_CORRUPTED,
            f"Decompressed media {media.media_key!r} size {len(raw)} != decoded_bytes={media.decoded_bytes}",
            request_id=request_id,
        )

    restored: Dict[str, Tuple[np.ndarray, str]] = {}
    for desc in media.tensors:
        np_dtype, _ = PREPARED_DTYPE_SPEC[desc.dtype]
        if desc.data_kind == "inline_bytes":
            buf = desc.inline_bytes
        else:
            buf = raw[desc.offset : desc.offset + desc.length]
        arr = np.frombuffer(buf, dtype=np_dtype).reshape(desc.shape)
        restored[desc.name] = (arr, desc.dtype)
    return restored


def pack_tensor_pack_v1_lz4(tensors: Dict[str, Tuple[np.ndarray, str]]) -> Tuple[bytes, int, List[dict]]:
    """Helper to build a compliant ``tensor-pack-v1`` single LZ4 frame + descriptor list.

    Useful for unit tests, golden fixtures, and offline validation against ``files-gateway`` specs.
    ``tensors`` maps ``name -> (ndarray, dtype_str)``; ``image_grid_thw`` is inlined while
    all other tensors are 64-byte aligned in lexicographical name order inside the LZ4 payload.
    """
    descs: List[dict] = []
    payload_buf = bytearray()

    for name in sorted(tensors.keys()):
        arr, dtype = tensors[name]
        np_dtype, width = PREPARED_DTYPE_SPEC[dtype]
        arr_c = np.ascontiguousarray(arr.view(np_dtype) if dtype == "bf16" and arr.dtype != np.uint16 else arr, dtype=np_dtype)
        raw_bytes = arr_c.tobytes()
        assert len(raw_bytes) == int(np.prod(arr_c.shape)) * width

        if name == "image_grid_thw":
            descs.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": [int(d) for d in arr_c.shape],
                    "memory_order": "c",
                    "data": {"kind": "inline_bytes", "bytes": raw_bytes},
                }
            )
        else:
            if len(payload_buf) > 0:
                pad = (-len(payload_buf)) % 64
                if pad:
                    payload_buf.extend(b"\x00" * pad)
            offset = len(payload_buf)
            payload_buf.extend(raw_bytes)
            descs.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": [int(d) for d in arr_c.shape],
                    "memory_order": "c",
                    "data": {"kind": "payload_slice", "offset": offset, "length": len(raw_bytes)},
                }
            )

    decoded_bytes = len(payload_buf)
    lz4_bytes = lz4_frame_compress(bytes(payload_buf))
    return lz4_bytes, decoded_bytes, descs


def format_ams_branch_output(
    branch: ParsedBranch,
    raw_scores: Sequence[float],
    *,
    return_raw_logits: bool = False,
) -> dict:
    """Convert raw 256-float SHM output vector into ``ScoreBranchOutputV1``."""
    spec = branch.readout
    if spec.kind == "box":
        x1, y1, x2, y2 = (
            float(raw_scores[0]),
            float(raw_scores[1]),
            float(raw_scores[2]),
            float(raw_scores[3]),
        )
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise DecisionProtocolError(
                500, DecisionErrorCode.INTERNAL_ERROR, f"Non-finite box coordinates for branch {branch.branch_id}"
            )
        # Enforce strict spec invariant: 0.0 <= top < bottom <= 1.0 and 0.0 <= left < right <= 1.0
        left = max(0.0, min(1.0, min(x1, x2)))
        right = max(0.0, min(1.0, max(x1, x2)))
        top = max(0.0, min(1.0, min(y1, y2)))
        bottom = max(0.0, min(1.0, max(y1, y2)))
        eps = 1e-6
        if right <= left:
            if left + eps <= 1.0:
                right = left + eps
            else:
                left = max(0.0, right - eps)
        if bottom <= top:
            if top + eps <= 1.0:
                bottom = top + eps
            else:
                top = max(0.0, bottom - eps)

        pred_iou = float(raw_scores[4])
        confidence: Optional[float] = (
            pred_iou if (math.isfinite(pred_iou) and 0.0 <= pred_iou <= 1.0) else None
        )
        out: dict = {
            "branch_id": branch.branch_id,
            "output": {
                "type": "box",
                "top": top,
                "bottom": bottom,
                "left": left,
                "right": right,
                # Always serialized (including None -> MsgPack nil), never fabricated as 0.0
                "confidence": confidence,
            },
        }
        if return_raw_logits:
            out["raw_logits_le"] = pack_f32_le([x1, y1, x2, y2, pred_iou])
        return out

    if spec.kind == "classification_head":
        k = int(spec.num_classes)
    elif spec.kind == "multi_way_readout":
        k = int(spec.num_ways)
    elif spec.kind == "scalar_head":
        k = 1
    else:
        raise DecisionProtocolError(
            400,
            DecisionErrorCode.UNSUPPORTED_READOUT,
            f"Readout {spec.kind!r} cannot be formatted from decision score buffer",
        )

    vals = [float(raw_scores[i]) for i in range(k)]
    if not all(math.isfinite(v) for v in vals):
        raise DecisionProtocolError(
            500, DecisionErrorCode.INTERNAL_ERROR, f"Non-finite score output for branch {branch.branch_id}"
        )
    out = {
        "branch_id": branch.branch_id,
        "output": {
            "type": "scores",
            "values": vals,
        },
    }
    if return_raw_logits:
        out["raw_logits_le"] = pack_f32_le(vals)
    return out
