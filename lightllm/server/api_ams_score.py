"""AMS <-> LightLLM Decision (Jev 1.14) ``POST /v1/score`` MsgPack Engine Endpoint (v1).

Implements the engine-side contract of ``AMS <-> LightLLM Decision (Jev 1.14) 引擎协议规范 v1``:
  - Unary ``POST /v1/score`` with ``Content-Type: application/msgpack`` (<= 16 MiB)
  - Zero-copy little-endian u32 token IDs (no JSON parsing, no template rendering, no tokenization)
  - ``PreparedMedia`` (``tensor-pack-v1`` single LZ4 frame + inline ``image_grid_thw``)
  - Layer-2 Vision Cache skip keyed directly by ``media_key`` (no hot-path SHA256)
  - Structured ``DecisionEngineErrorV1`` error responses + ``X-Request-Id`` / ``traceparent`` propagation
  - Optional Phase-2 disconnect cancellation via ``request.is_disconnected()`` (HTTP 499 / ``aborted``)
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import aiohttp
from fastapi import Request
from fastapi.responses import Response

from lightllm.models.sensenova_decision.ams_protocol import (
    CONTENT_TYPE_MSGPACK,
    DecisionErrorCode,
    DecisionProtocolError,
    PROTOCOL_VERSION_V1,
    ParsedBranch,
    ParsedScoreRequest,
    PreparedMediaGrant,
    encode_msgpack,
    format_ams_branch_output,
    parse_and_validate_score_request,
    restore_prepared_tensors_numpy,
)
from lightllm.models.sensenova_decision.vision import (
    DEFAULT_GPU_VISION_CACHE_MB,
    alloc_decision_shm_uid,
    unlink_decision_shm,
    write_preprocessed_patches_shm,
)
from lightllm.server.core.objs import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.multimodal_params import ImageItem, MultimodalParams
from lightllm.utils.config_utils import get_config_json
from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_MODEL_META_CACHE: Dict[str, dict] = {}
_MEDIA_HTTP_SESSION: Optional[aiohttp.ClientSession] = None


class _VisionKeyCacheMirror:
    """Bounded LRU mirror tracking media_keys guaranteed hot in GPUVisionEmbedCache.

    Budget is kept strictly below the GPU cache capacity (75% by default) so any hit
    in this mirror safely skips S3 GET, LZ4 decompression, SHM write, H2D, and ViT.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.cur_bytes = 0
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, int]" = OrderedDict()

    def contains(self, media_key: str) -> bool:
        if self.max_bytes <= 0:
            return False
        with self._lock:
            if media_key in self._entries:
                self._entries.move_to_end(media_key)
                return True
            return False

    def record(self, media_key: str, est_gpu_bytes: int) -> None:
        if self.max_bytes <= 0 or est_gpu_bytes > self.max_bytes:
            return
        with self._lock:
            old = self._entries.pop(media_key, None)
            if old is not None:
                self.cur_bytes -= old
            while self._entries and self.cur_bytes + est_gpu_bytes > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self.cur_bytes -= evicted
            self._entries[media_key] = est_gpu_bytes
            self.cur_bytes += est_gpu_bytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.cur_bytes = 0


_gpu_cache_mb = int(os.getenv("LIGHTLLM_DECISION_GPU_VISION_CACHE_MB", str(DEFAULT_GPU_VISION_CACHE_MB)))
_mirror_mb = int(os.getenv("LIGHTLLM_AMS_VISION_MIRROR_MB", str(int(_gpu_cache_mb * 0.75))))
_VISION_CACHE_MIRROR = _VisionKeyCacheMirror(max_bytes=_mirror_mb * 1024 * 1024)


def _get_ams_model_meta(httpserver_manager: HttpServerManager) -> dict:
    model_dir = httpserver_manager.args.model_dir
    cached = _MODEL_META_CACHE.get(model_dir)
    if cached is not None:
        return cached

    cfg = get_config_json(model_dir)
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    vision_cfg = cfg.get("vision_config") if isinstance(cfg.get("vision_config"), dict) else {}

    max_decision_classes = 255
    bbox_enabled = False
    head_path = os.path.join(model_dir, "native-head.json")
    if os.path.isfile(head_path):
        with open(head_path, "r", encoding="utf-8") as f:
            head_cfg = json.load(f)
        max_decision_classes = int(head_cfg.get("num_classes", 255))
        bbox_enabled = isinstance(head_cfg.get("bbox"), dict)
    elif "decision_codebook" in cfg or "decision_attention_mode" in cfg:
        bbox_enabled = True
    elif "num_labels" in cfg:
        max_decision_classes = int(cfg["num_labels"])

    image_pad_token_id = cfg.get("image_token_id")
    if image_pad_token_id is None:
        image_pad_token_id = text_cfg.get("image_token_id", 151655)

    meta = {
        "max_decision_classes": max_decision_classes,
        "bbox_enabled": bbox_enabled,
        "supports_first_token_logits": False,
        "image_pad_token_id": int(image_pad_token_id),
        "merge_size": int(vision_cfg.get("spatial_merge_size", 2)),
        "hidden_size": int(text_cfg.get("hidden_size", 2560)),
    }
    _MODEL_META_CACHE[model_dir] = meta
    return meta


async def _get_media_http_session() -> aiohttp.ClientSession:
    global _MEDIA_HTTP_SESSION
    if _MEDIA_HTTP_SESSION is None or _MEDIA_HTTP_SESSION.closed:
        connector = aiohttp.TCPConnector(limit=64, keepalive_timeout=60)
        _MEDIA_HTTP_SESSION = aiohttp.ClientSession(connector=connector)
    return _MEDIA_HTTP_SESSION


async def _fetch_prepared_media_bounded(
    media: PreparedMediaGrant,
    request_id: str,
) -> bytes:
    """Bounded async HTTP GET of ``PreparedMedia`` LZ4 object (aborts immediately if > encoded_bytes)."""
    timeout_s = float(os.getenv("LIGHTLLM_AMS_MEDIA_TIMEOUT_S", "10.0"))
    session = await _get_media_http_session()
    try:
        async with session.get(
            media.url,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            if resp.status != 200:
                status = 502 if resp.status >= 500 or resp.status in (403, 404) else 503
                raise DecisionProtocolError(
                    status,
                    DecisionErrorCode.MEDIA_FETCH_FAILED,
                    f"Failed to fetch media {media.media_key!r}: upstream HTTP {resp.status}",
                    request_id=request_id,
                )
            content_len = resp.headers.get("Content-Length")
            if content_len is not None and content_len.isdigit():
                if int(content_len) > media.encoded_bytes:
                    raise DecisionProtocolError(
                        500,
                        DecisionErrorCode.MEDIA_CORRUPTED,
                        f"Media {media.media_key!r} Content-Length {content_len} > encoded_bytes={media.encoded_bytes}",
                        request_id=request_id,
                    )
            chunks: List[bytes] = []
            total = 0
            async for chunk in resp.content.iter_chunked(65536):
                total += len(chunk)
                if total > media.encoded_bytes:
                    raise DecisionProtocolError(
                        500,
                        DecisionErrorCode.MEDIA_CORRUPTED,
                        f"Media {media.media_key!r} stream exceeded encoded_bytes={media.encoded_bytes}",
                        request_id=request_id,
                    )
                chunks.append(chunk)
            return b"".join(chunks)
    except DecisionProtocolError:
        raise
    except asyncio.TimeoutError:
        raise DecisionProtocolError(
            503,
            DecisionErrorCode.MEDIA_FETCH_FAILED,
            f"Timed out fetching media {media.media_key!r} after {timeout_s}s",
            request_id=request_id,
        )
    except aiohttp.ClientError as exc:
        raise DecisionProtocolError(
            502,
            DecisionErrorCode.MEDIA_FETCH_FAILED,
            f"HTTP error fetching media {media.media_key!r}: {exc}",
            request_id=request_id,
        )


def _grid_thw_to_thwd(grid_thw: Tuple[int, int, int], merge_size: int) -> Tuple[Tuple[int, int, int, int], int]:
    gt, gh, gw = grid_thw
    merged_h = gh // merge_size
    merged_w = gw // merge_size
    token_num = gt * merged_h * merged_w
    pos_delta = max(merged_h, merged_w) - token_num
    return (gt, merged_h, merged_w, pos_delta), token_num


def _msgpack_response(
    payload: dict,
    status_code: int = 200,
    request_id: Optional[str] = None,
    traceparent: Optional[str] = None,
) -> Response:
    headers: Dict[str, str] = {}
    if request_id:
        headers["X-Request-Id"] = request_id
    if traceparent:
        headers["traceparent"] = traceparent
    return Response(
        content=encode_msgpack(payload),
        status_code=status_code,
        media_type=CONTENT_TYPE_MSGPACK,
        headers=headers,
    )


async def _prepare_ams_media(
    parsed: ParsedScoreRequest,
    merge_size: int,
    hidden_size: int,
) -> Tuple[Dict[int, dict], List[int], int, int, List[Tuple[str, int]]]:
    """Fetch, validate, and publish only uncached PreparedMedia items to SHM.

    Returns ``(media_meta_by_idx, allocated_shm_uids, hits, misses, new_cache_records)``.
    Deduplicates by ``media_key`` within a request and skips S3 GET + LZ4 on Layer-2 hits.
    """
    if not parsed.media:
        return {}, [], 0, 0, []

    # Collect which media indices are actually referenced by at least one branch
    referenced_indices = set()
    for br in parsed.branches:
        for binding in br.media_bindings:
            referenced_indices.add(binding.media_idx)

    # Deduplicate by media_key across referenced items
    key_to_first_idx: Dict[str, int] = {}
    unique_misses: List[Tuple[int, PreparedMediaGrant]] = []
    media_meta_by_key: Dict[str, dict] = {}
    hits = 0
    misses = 0

    for idx in sorted(referenced_indices):
        m = parsed.media[idx]
        if m.media_key in key_to_first_idx:
            # Already accounted for in this request (counts as cache hit / reuse)
            hits += 1
            continue
        key_to_first_idx[m.media_key] = idx

        if m.inline_grid_thw is not None and _VISION_CACHE_MIRROR.contains(m.media_key):
            grid_thwd, token_num = _grid_thw_to_thwd(m.inline_grid_thw, merge_size)
            media_meta_by_key[m.media_key] = {
                "uuid": -1,
                "md5": m.media_key,
                "grid_thw": m.inline_grid_thw,
                "grid_thwd": grid_thwd,
                "token_num": token_num,
                "patch_dtype": "bf16",
            }
            hits += 1
        else:
            unique_misses.append((idx, m))
            misses += 1

    allocated_shm_uids: List[int] = []
    new_cache_records: List[Tuple[str, int]] = []

    async def _load_one(m: PreparedMediaGrant) -> Tuple[str, dict, int, int]:
        lz4_bytes = await _fetch_prepared_media_bounded(m, parsed.request_id)
        restored = await asyncio.to_thread(restore_prepared_tensors_numpy, m, lz4_bytes, parsed.request_id)

        if "pixel_values" not in restored:
            raise DecisionProtocolError(
                500,
                DecisionErrorCode.MEDIA_CORRUPTED,
                f"PreparedMedia {m.media_key!r} missing required tensor 'pixel_values'",
                request_id=parsed.request_id,
            )
        if "image_grid_thw" not in restored:
            raise DecisionProtocolError(
                500,
                DecisionErrorCode.MEDIA_CORRUPTED,
                f"PreparedMedia {m.media_key!r} missing required tensor 'image_grid_thw'",
                request_id=parsed.request_id,
            )

        pix_arr, pix_dtype = restored["pixel_values"]
        grid_arr, _ = restored["image_grid_thw"]
        flat_g = grid_arr.reshape(-1)
        grid_thw = (int(flat_g[0]), int(flat_g[1]), int(flat_g[2]))
        grid_thwd, token_num = _grid_thw_to_thwd(grid_thw, merge_size)

        shm_uid = alloc_decision_shm_uid()
        await asyncio.to_thread(write_preprocessed_patches_shm, shm_uid, pix_arr)
        meta = {
            "uuid": shm_uid,
            "md5": m.media_key,
            "grid_thw": grid_thw,
            "grid_thwd": grid_thwd,
            "token_num": token_num,
            "patch_dtype": pix_dtype,
        }
        est_gpu_bytes = token_num * hidden_size * 2  # BF16 [token_num, hidden_size]
        return m.media_key, meta, shm_uid, est_gpu_bytes

    if unique_misses:
        loaded = await asyncio.gather(*(_load_one(m) for _, m in unique_misses))
        for mkey, meta, shm_uid, est_bytes in loaded:
            media_meta_by_key[mkey] = meta
            allocated_shm_uids.append(shm_uid)
            new_cache_records.append((mkey, est_bytes))

    media_meta_by_idx: Dict[int, dict] = {}
    for idx in referenced_indices:
        m = parsed.media[idx]
        media_meta_by_idx[idx] = media_meta_by_key[m.media_key]

    return media_meta_by_idx, allocated_shm_uids, hits, misses, new_cache_records


def _build_branch_multimodal_params(
    branch: ParsedBranch,
    media_meta_by_idx: Dict[int, dict],
) -> MultimodalParams:
    if not branch.media_bindings:
        return MultimodalParams(images=[], audios=[])

    params = MultimodalParams(images=[], audios=[])
    for binding in branch.media_bindings:
        meta = media_meta_by_idx[binding.media_idx]
        for seg in binding.feature_segments:
            item = ImageItem(type="base64", data="")
            item.uuid = meta["uuid"]
            item.md5 = meta["md5"]
            item.token_id = 0
            item.token_num = seg.length
            item.start_idx = seg.token_start
            item.grid_thw = meta["grid_thw"]
            item.grid_thwd = meta["grid_thwd"]
            item.preprocessed_patches = True
            item.patch_dtype = meta["patch_dtype"]
            item.feature_start = seg.feature_start
            params.images.append(item)
    return params


async def lightllm_ams_score(
    request: Request,
    httpserver_manager: HttpServerManager,
) -> Response:
    """Handle ``POST /v1/score`` (AMS <-> LightLLM Decision Engine Protocol v1)."""
    traceparent = request.headers.get("traceparent")
    hdr_req_id = request.headers.get("x-request-id")
    parsed_req_id: Optional[str] = hdr_req_id

    try:
        if not httpserver_manager.args.use_decision_model:
            raise DecisionProtocolError(
                500,
                DecisionErrorCode.INTERNAL_ERROR,
                "This LightLLM instance is not configured as a Decision worker",
                request_id=parsed_req_id,
            )

        content_type = request.headers.get("content-type", "")
        body = await request.body()
        meta = _get_ams_model_meta(httpserver_manager)
        max_seq_len = int(httpserver_manager.args.max_req_total_len)

        parsed = parse_and_validate_score_request(
            body,
            content_type,
            max_seq_len=max_seq_len,
            image_pad_token_id=meta["image_pad_token_id"],
            max_decision_classes=meta["max_decision_classes"],
            bbox_enabled=meta["bbox_enabled"],
            supports_first_token_logits=meta["supports_first_token_logits"],
        )
        parsed_req_id = parsed.request_id

        if await request.is_disconnected():
            raise DecisionProtocolError(
                499,
                DecisionErrorCode.ABORTED,
                "Client disconnected before inference started",
                request_id=parsed.request_id,
            )

        allocated_shm_uids: List[int] = []
        try:
            media_meta_by_idx, allocated_shm_uids, vision_hits, vision_misses, new_cache_records = (
                await _prepare_ams_media(parsed, meta["merge_size"], meta["hidden_size"])
            )

            gpu_t0 = time.perf_counter()

            async def _run_branch(branch: ParsedBranch) -> Tuple[dict, int]:
                sampling_params = SamplingParams()
                sampling_params.init(
                    tokenizer=httpserver_manager.tokenizer,
                    max_new_tokens=1,
                    do_sample=False,
                    add_special_tokens=False,
                    ignore_eos=True,
                )
                mm_params = _build_branch_multimodal_params(branch, media_meta_by_idx)
                prompt_ids = branch.full_token_ids.tolist()

                raw_scores = None
                prompt_tokens = len(prompt_ids)
                async for _, _, metadata, _ in httpserver_manager.generate(
                    prompt_ids, sampling_params, mm_params, request=request
                ):
                    if "prompt_tokens" in metadata and metadata["prompt_tokens"]:
                        prompt_tokens = int(metadata["prompt_tokens"])
                    if "decision_scores" in metadata:
                        raw_scores = metadata["decision_scores"]

                if raw_scores is None:
                    raise DecisionProtocolError(
                        500,
                        DecisionErrorCode.INTERNAL_ERROR,
                        f"Decision backend returned no scores for branch {branch.branch_id}",
                        request_id=parsed.request_id,
                    )
                branch_out = format_ams_branch_output(
                    branch,
                    raw_scores,
                    return_raw_logits=parsed.return_raw_logits,
                )
                return branch_out, prompt_tokens

            branch_results = await asyncio.gather(*(_run_branch(br) for br in parsed.branches))
            gpu_latency_us = int((time.perf_counter() - gpu_t0) * 1_000_000)

            for mkey, est_bytes in new_cache_records:
                _VISION_CACHE_MIRROR.record(mkey, est_bytes)
        finally:
            for uid in allocated_shm_uids:
                unlink_decision_shm(uid)

        if await request.is_disconnected():
            raise DecisionProtocolError(
                499,
                DecisionErrorCode.ABORTED,
                "Client disconnected during inference",
                request_id=parsed.request_id,
            )

        out_branches = [b for b, _ in branch_results]
        prefill_tokens = sum(t for _, t in branch_results)

        resp_payload = {
            "version": PROTOCOL_VERSION_V1,
            "request_id": parsed.request_id,
            "branches": out_branches,
            "metrics": {
                "prefill_tokens": int(prefill_tokens),
                "cached_prefix_tokens": 0,
                "vision_cache_hits": int(vision_hits),
                "vision_cache_misses": int(vision_misses),
                "gpu_latency_us": int(gpu_latency_us),
            },
        }
        return _msgpack_response(
            resp_payload,
            status_code=200,
            request_id=parsed.request_id,
            traceparent=traceparent,
        )

    except DecisionProtocolError as err:
        return _msgpack_response(
            err.to_payload(),
            status_code=err.status_code,
            request_id=err.request_id or parsed_req_id,
            traceparent=traceparent,
        )
    except ServerBusyError as err:
        return _msgpack_response(
            DecisionProtocolError(
                503,
                DecisionErrorCode.OVERLOADED,
                str(err) or "Engine overloaded",
                request_id=parsed_req_id,
            ).to_payload(),
            status_code=503,
            request_id=parsed_req_id,
            traceparent=traceparent,
        )
    except asyncio.CancelledError:
        return _msgpack_response(
            DecisionProtocolError(
                499,
                DecisionErrorCode.ABORTED,
                "Request cancelled",
                request_id=parsed_req_id,
            ).to_payload(),
            status_code=499,
            request_id=parsed_req_id,
            traceparent=traceparent,
        )
    except Exception as exc:
        logger.error("AMS /v1/score internal error (req_id=%s): %s", parsed_req_id, exc, exc_info=True)
        return _msgpack_response(
            DecisionProtocolError(
                500,
                DecisionErrorCode.INTERNAL_ERROR,
                "Internal engine error",
                request_id=parsed_req_id,
            ).to_payload(),
            status_code=500,
            request_id=parsed_req_id,
            traceparent=traceparent,
        )
