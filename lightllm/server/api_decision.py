"""HTTP API handlers for SenseNova-Decision-4B (/v1/decision and Jev 1.14 /v1/systemone).

Splits a multi-question request into concurrent sub-requests that share deduplicated,
asynchronously preprocessed image patch buffers (encoded once by the co-located GPU ViT
with MD5 LRU caching) and pack into a single varlen GPU forward batch.
"""

from __future__ import annotations

import asyncio
import base64
from http import HTTPStatus
import os
import time
from typing import Dict, List, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse, Response

from lightllm.models.sensenova_decision.protocol import (
    PreparedQuestion,
    VISION_MAX_TOKENS,
    build_decision_labels,
    format_question_answer,
    image_source_to_lightllm_item,
    prepare_questions,
)
from lightllm.models.sensenova_decision.vision import (
    alloc_decision_shm_uid,
    preprocess_image_bytes_cpu,
    unlink_decision_shm,
    write_preprocessed_patches_shm,
)
from lightllm.server.api_errors import create_error_response
from lightllm.server.core.objs import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.multimodal_params import ImageItem, MultimodalParams
from lightllm.utils.config_utils import get_config_json
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.multimodal_utils import fetch_resource

logger = init_logger(__name__)

_CACHED_DECISION_META: Dict[str, Tuple[List[str], int, dict]] = {}


def _get_decision_meta(httpserver_manager: HttpServerManager) -> Tuple[List[str], int, dict]:
    model_dir = httpserver_manager.args.model_dir
    cached = _CACHED_DECISION_META.get(model_dir)
    if cached is not None:
        return cached
    model_cfg = get_config_json(model_dir)
    num_classes = 255
    head_path = os.path.join(model_dir, "native-head.json")
    if os.path.isfile(head_path):
        import json

        with open(head_path, "r", encoding="utf-8") as f:
            num_classes = int(json.load(f).get("num_classes", 255))
    labels = build_decision_labels(httpserver_manager.tokenizer, model_cfg, num_classes=num_classes)
    meta = (labels, num_classes, model_cfg)
    _CACHED_DECISION_META[model_dir] = meta
    return meta


async def _load_image_bytes(src: str, request: Request) -> bytes:
    item = image_source_to_lightllm_item(src)
    if item["type"] == "url":
        timeout = int(os.getenv("REQUEST_TIMEOUT", "10"))
        proxy = os.getenv("REQUEST_PROXY", None)
        return await fetch_resource(item["data"], request, timeout=timeout, proxy=proxy)
    return base64.b64decode(item["data"])


async def _prepare_unique_images_inprocess(
    unique_sources: List[str],
    request: Request,
    httpserver_manager: HttpServerManager,
    model_cfg: dict,
) -> Tuple[Dict[str, dict], List[int]]:
    """Decode & patchify unique images concurrently off the event loop and publish to SHM."""
    if not unique_sources:
        return {}, []

    tok = httpserver_manager.tokenizer
    patch_size = int(getattr(tok, "patch_size", 16))
    merge_size = int(getattr(tok, "merge_size", 2))
    min_pixels = int(getattr(tok, "min_pixel", 65536))
    max_pixels = int(getattr(tok, "max_pixel", 1638400))
    img_proc = getattr(tok, "image_processor", None)
    image_mean = tuple(getattr(img_proc, "image_mean", (0.5, 0.5, 0.5)))
    image_std = tuple(getattr(img_proc, "image_std", (0.5, 0.5, 0.5)))

    async def _process_one(src: str) -> Tuple[str, dict, int]:
        raw_bytes = await _load_image_bytes(src, request)
        patches_fp16, grid_thw, grid_thwd, token_num, md5_hex = await asyncio.to_thread(
            preprocess_image_bytes_cpu,
            raw_bytes,
            patch_size=patch_size,
            merge_size=merge_size,
            temporal_patch_size=2,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            image_mean=image_mean,
            image_std=image_std,
        )
        shm_uid = alloc_decision_shm_uid()
        await asyncio.to_thread(write_preprocessed_patches_shm, shm_uid, patches_fp16)
        meta = {
            "uuid": shm_uid,
            "md5": md5_hex,
            "grid_thw": grid_thw,
            "grid_thwd": grid_thwd,
            "token_num": token_num,
        }
        return src, meta, shm_uid

    results = await asyncio.gather(*(_process_one(src) for src in unique_sources))
    by_src: Dict[str, dict] = {}
    allocated_uids: List[int] = []
    for src, meta, uid in results:
        by_src[src] = meta
        allocated_uids.append(uid)
    return by_src, allocated_uids


def _build_inprocess_multimodal_params(
    image_sources: List[str],
    image_meta_by_src: Dict[str, dict],
    vocab_size: int,
) -> MultimodalParams:
    params = MultimodalParams(images=[], audios=[])
    next_virtual_token_id = vocab_size + 1
    for src in image_sources:
        meta = image_meta_by_src[src]
        item = ImageItem(type="base64", data="")
        item.uuid = meta["uuid"]
        item.md5 = meta["md5"]
        item.token_id = next_virtual_token_id
        item.token_num = meta["token_num"]
        item.grid_thwd = meta["grid_thwd"]
        item.preprocessed_patches = True
        params.images.append(item)
        next_virtual_token_id += meta["token_num"]
    return params


async def lightllm_decision(
    request: Request,
    httpserver_manager: HttpServerManager,
    *,
    force_jev_official: bool = False,
) -> Response:
    """Handle ``/v1/decision`` (native + Jev auto) and ``/v1/systemone`` (Jev 1.14 official)."""
    t_start = time.perf_counter()
    if not httpserver_manager.args.use_decision_model:
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "This server is not running a decision model; start with a SenseNova-Decision checkpoint or --use_decision_model.",
        )

    try:
        payload = await request.json()
    except Exception as e:
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {e}")

    labels, num_classes, model_cfg = _get_decision_meta(httpserver_manager)
    try:
        prepared = prepare_questions(payload, labels=labels, num_classes=num_classes)
    except (ValueError, KeyError, TypeError) as e:
        raise InvalidRequestError(str(e))

    use_external_visual = bool(httpserver_manager.enable_multimodal)
    unique_images: List[str] = []
    seen_images = set()
    for pq in prepared:
        for src in pq.images:
            if src not in seen_images:
                seen_images.add(src)
                unique_images.append(src)

    image_meta_by_src: Dict[str, dict] = {}
    allocated_shm_uids: List[int] = []
    try:
        if unique_images and not use_external_visual:
            image_meta_by_src, allocated_shm_uids = await _prepare_unique_images_inprocess(
                unique_images, request, httpserver_manager, model_cfg
            )

        # Pre-tokenize pure-text sub-questions concurrently off the event loop before dispatch,
        # so all N sub-questions enter Router back-to-back and pack into a single GPU batch.
        async def _pretokenize(pq: PreparedQuestion):
            if pq.images:
                return pq.prompt
            return await asyncio.to_thread(
                httpserver_manager.tokenizer.encode,
                pq.prompt,
                add_special_tokens=False,
            )

        encoded_prompts = await asyncio.gather(*(_pretokenize(pq) for pq in prepared))

        async def _run_one(pq: PreparedQuestion, prompt_input) -> Tuple[str, dict, int]:
            sampling_params = SamplingParams()
            sampling_params.init(
                tokenizer=httpserver_manager.tokenizer,
                max_new_tokens=1,
                do_sample=False,
                add_special_tokens=False,
                ignore_eos=True,
            )
            if pq.images:
                if use_external_visual:
                    mm_params = MultimodalParams(
                        images=[image_source_to_lightllm_item(src) for src in pq.images],
                        audios=[],
                    )
                else:
                    mm_params = _build_inprocess_multimodal_params(
                        pq.images, image_meta_by_src, httpserver_manager.vocab_size
                    )
            else:
                mm_params = MultimodalParams(images=[], audios=[])

            raw_scores = None
            prompt_tokens = 0
            async for _, _, metadata, _ in httpserver_manager.generate(
                prompt_input, sampling_params, mm_params, request=request
            ):
                if "prompt_tokens" in metadata and metadata["prompt_tokens"]:
                    prompt_tokens = int(metadata["prompt_tokens"])
                if "decision_scores" in metadata:
                    raw_scores = metadata["decision_scores"]

            if raw_scores is None:
                raise RuntimeError(f"Decision backend did not return scores for question {pq.qid!r}")
            if pq.images and prompt_tokens > VISION_MAX_TOKENS:
                raise InvalidRequestError(
                    f"Image question {pq.qid!r} has {prompt_tokens} tokens, exceeding limit {VISION_MAX_TOKENS}"
                )
            answer = format_question_answer(pq, raw_scores, force_jev_official=force_jev_official)
            return pq.qid, answer, prompt_tokens

        sub_results = await asyncio.gather(*(_run_one(pq, p_in) for pq, p_in in zip(prepared, encoded_prompts)))
    finally:
        for uid in allocated_shm_uids:
            unlink_decision_shm(uid)

    answers = {qid: ans for qid, ans, _ in sub_results}
    total_input_tokens = sum(toks for _, _, toks in sub_results)
    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    return JSONResponse(
        content={
            "model": "sensenova-decision-4b",
            "answers": answers,
            "usage": {
                "input_tokens": total_input_tokens,
                "output_tokens": 0,
            },
            "wall_ms": wall_ms,
        }
    )
