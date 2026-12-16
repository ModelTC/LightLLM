"""Co-located in-process Vision Encoder + GPU LRU cache for SenseNova-Decision-4B.

Avoids spawning a separate ``visualserver`` process and eliminates the
SHM -> ZMQ -> RPyC -> visualserver -> GPU ViT -> CPU embed_cache -> GPU roundtrip:
  1. HTTP workers decode/resize/patchify images asynchronously on a CPU thread pool
     (non-blocking event loop) and write compact preprocessed patch tensors into SHM once
     per unique image MD5.
  2. The LLM worker runs the 334M ViT directly on the same GPU for only uncached images
     in a single batched forward pass, caches the resulting ``[token_num, 2560]`` BF16
     embeddings in a GPU LRU cache keyed by MD5, and scatters GPU->GPU directly into
     ``inputs_embeds``.
"""

from __future__ import annotations

from collections import OrderedDict
from io import BytesIO
import hashlib
import math
import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from lightllm.models.qwen3_vl.qwen3_visual import Qwen3VisionTransformerPretrainedModel
from lightllm.server.embed_cache.utils import create_shm, get_shm_name_data, read_shm
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

DEFAULT_GPU_VISION_CACHE_MB = 2048

_SHM_UID_LOCK = threading.Lock()
_SHM_UID_COUNTER = (os.getpid() & 0xFFFF) * 1_000_000 + 1


def alloc_decision_shm_uid() -> int:
    """Allocate a process-scoped unique integer SHM slot ID for decision image patch handoff."""
    global _SHM_UID_COUNTER
    with _SHM_UID_LOCK:
        uid = _SHM_UID_COUNTER
        _SHM_UID_COUNTER += 1
        return uid


def unlink_decision_shm(shm_uid: int) -> None:
    """Best-effort unlink of a temporary decision image SHM buffer."""
    from multiprocessing import shared_memory

    name = get_shm_name_data(shm_uid)
    try:
        shm = shared_memory.SharedMemory(name=name)
        shm.close()
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError(f"Image aspect ratio exceeds 200: {width}x{height}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        scale = math.sqrt(max_pixels / (height * width))
        h_bar = max(factor, math.floor(height * scale / factor) * factor)
        w_bar = max(factor, math.floor(width * scale / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * scale / factor) * factor
        w_bar = math.ceil(width * scale / factor) * factor
    return h_bar, w_bar


def preprocess_image_bytes_cpu(
    raw_bytes: bytes,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    min_pixels: int = 65536,
    max_pixels: int = 1638400,
    image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> Tuple[np.ndarray, Tuple[int, int, int], Tuple[int, int, int, int], int, str]:
    """Decode + RGBA->white RGB + BICUBIC smart_resize + Qwen3-VL patchify on CPU thread.

    Returns ``(patches_fp16, grid_thw, grid_thwd, token_num, md5_hex)``.
    Matches SenseNova-Decision-4B's official ``protocol.py`` + ``Qwen2VLImageProcessorFast``
    numerically while executing entirely off the asyncio event loop and GPU worker thread.
    """
    md5_hex = hashlib.md5(raw_bytes).hexdigest()
    img = Image.open(BytesIO(raw_bytes))
    if img.mode == "RGBA":
        rgb = Image.new("RGB", img.size, "white")
        rgb.paste(img, mask=img.getchannel("A"))
    else:
        rgb = img.convert("RGB")

    width, height = rgb.size
    factor = patch_size * merge_size
    resized_h, resized_w = _smart_resize(height, width, factor, min_pixels, max_pixels)
    if (resized_w, resized_h) != (width, height):
        rgb = rgb.resize((resized_w, resized_h), Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    # HWC -> CHW -> duplicate along temporal_patch_size (T=2 for still image)
    chw = np.transpose(arr, (2, 0, 1))  # [3, H, W]
    tchw = np.repeat(chw[None, ...], temporal_patch_size, axis=0)  # [2, 3, H, W]

    grid_t = 1
    grid_h = resized_h // patch_size
    grid_w = resized_w // patch_size
    # Exact Qwen2-VL / Qwen3-VL patch reordering for Conv3d PatchEmbed:
    # [grid_t, temporal_patch_size, C, grid_h//m, m, p, grid_w//m, m, p]
    # -> [grid_t, grid_h//m, grid_w//m, m, m, C, temporal_patch_size, p, p]
    patches = tchw.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = patches.reshape(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    patches_fp16 = np.ascontiguousarray(patches, dtype=np.float16)

    merged_h = grid_h // merge_size
    merged_w = grid_w // merge_size
    token_num = merged_h * merged_w
    pos_delta = max(merged_h, merged_w) - token_num
    grid_thw = (grid_t, grid_h, grid_w)
    grid_thwd = (grid_t, merged_h, merged_w, pos_delta)
    return patches_fp16, grid_thw, grid_thwd, token_num, md5_hex


def write_preprocessed_patches_shm(shm_uid: int, patches_fp16: np.ndarray) -> None:
    """Write preprocessed patch array bytes into SHM slot ``shm_uid``."""
    create_shm(get_shm_name_data(shm_uid), patches_fp16.tobytes())


class GPUVisionEmbedCache:
    """Bounded GPU LRU cache mapping image MD5 -> ``[token_num, hidden_size]`` BF16 tensor."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.cur_bytes = 0
        self._cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    def get(self, key: str) -> Optional[torch.Tensor]:
        tensor = self._cache.get(key)
        if tensor is not None:
            self._cache.move_to_end(key)
        return tensor

    def put(self, key: str, tensor: torch.Tensor) -> None:
        if self.max_bytes <= 0:
            return
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > self.max_bytes:
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self.cur_bytes -= old.numel() * old.element_size()
        while self._cache and self.cur_bytes + nbytes > self.max_bytes:
            _, evicted = self._cache.popitem(last=False)
            self.cur_bytes -= evicted.numel() * evicted.element_size()
        self._cache[key] = tensor
        self.cur_bytes += nbytes


class InProcessDecisionVisionEncoder:
    """Co-located GPU ViT + GPU LRU cache living directly inside SenseNovaDecisionTpPartModel."""

    def __init__(self, weight_dir: str, vision_config: dict, data_type: torch.dtype) -> None:
        self.weight_dir = weight_dir
        self.data_type = data_type
        self.spatial_merge_size = int(vision_config.get("spatial_merge_size", 2))
        self.patch_size = int(vision_config.get("patch_size", 16))
        self.temporal_patch_size = int(vision_config.get("temporal_patch_size", 2))
        self.patch_dim = 3 * self.temporal_patch_size * self.patch_size * self.patch_size

        from lightllm.models.qwen2_vl.qwen2_visual import VisionRotaryEmbedding
        from lightllm.server.visualserver import VIT_ATTN_BACKEND, set_vit_att_backend

        if VIT_ATTN_BACKEND is None:
            set_vit_att_backend("fa3")

        kvargs = {"data_type": data_type}
        self.vit = Qwen3VisionTransformerPretrainedModel(kvargs, **vision_config).eval().to(dtype=data_type)
        self.vit.load_model(weight_dir)
        self.vit = self.vit.cuda()
        # Keep VisionRotaryEmbedding.inv_freq strictly in float32 (casting to bf16 corrupts 2D RoPE phase).
        head_dim = self.vit.hidden_size // self.vit.num_heads
        self.vit.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2).cuda()

        cache_mb = int(os.getenv("LIGHTLLM_DECISION_GPU_VISION_CACHE_MB", str(DEFAULT_GPU_VISION_CACHE_MB)))
        self.cache = GPUVisionEmbedCache(max_bytes=cache_mb * 1024 * 1024)
        logger.info(
            f"Initialized co-located SenseNova-Decision ViT on GPU "
            f"(cache={cache_mb} MiB, merge_size={self.spatial_merge_size})"
        )

    def _read_shm_patches_cpu(self, img: dict, *, pin_memory: bool = False) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        """Read one image's SHM buffer on CPU into a contiguous (optionally pinned) tensor."""
        grid_thw = img.get("grid_thw")
        if grid_thw is None:
            thwd = img["grid_thwd"]
            grid_thw = (
                int(thwd[0]),
                int(thwd[1]) * self.spatial_merge_size,
                int(thwd[2]) * self.spatial_merge_size,
            )
        else:
            grid_thw = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))

        n_patches = grid_thw[0] * grid_thw[1] * grid_thw[2]
        shm_uid = img.get("uuid")
        if shm_uid is None or int(shm_uid) < 0:
            raise RuntimeError(
                f"Vision embedding cache miss for key={img.get('md5')!r} with no SHM patch buffer (uuid={shm_uid})"
            )
        raw = read_shm(get_shm_name_data(shm_uid))
        if img.get("preprocessed_patches", False):
            patch_dtype = img.get("patch_dtype", "f16")
            if patch_dtype == "bf16":
                src = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).reshape(n_patches, self.patch_dim)).view(
                    torch.bfloat16
                )
                dst = torch.empty((n_patches, self.patch_dim), dtype=torch.bfloat16, pin_memory=pin_memory)
                dst.copy_(src)
                return dst, grid_thw
            if patch_dtype == "f32":
                src = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(n_patches, self.patch_dim))
                dst = torch.empty((n_patches, self.patch_dim), dtype=torch.float32, pin_memory=pin_memory)
                dst.copy_(src)
                return dst, grid_thw
            src = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).reshape(n_patches, self.patch_dim))
            dst = torch.empty((n_patches, self.patch_dim), dtype=torch.float16, pin_memory=pin_memory)
            dst.copy_(src)
            return dst, grid_thw

        # Fallback if raw image bytes were placed in SHM (e.g. standard visual path).
        patches_fp16, grid_thw, _, _, _ = preprocess_image_bytes_cpu(
            raw,
            patch_size=self.patch_size,
            merge_size=self.spatial_merge_size,
            temporal_patch_size=self.temporal_patch_size,
            min_pixels=self.vit.processor.min_pixels,
            max_pixels=self.vit.processor.max_pixels,
            image_mean=tuple(self.vit.processor.image_mean),
            image_std=tuple(self.vit.processor.image_std),
        )
        src = torch.from_numpy(patches_fp16)
        if pin_memory:
            dst = torch.empty_like(src, pin_memory=True)
            dst.copy_(src)
            return dst, grid_thw
        return src, grid_thw

    def prefetch_batch_images(self, multimodal_params: Optional[List[dict]]) -> None:
        """Read uncached SHM patch tensors into pinned CPU RAM prior to GPU stream dispatch.

        Runs during Stage 1 of dual-thread overlap so CPU SHM reads and host copies execute
        completely in parallel with the previous batch's GPU ViT + LLM forward pass.
        """
        if not multimodal_params:
            return
        seen_missing = set()
        for p in multimodal_params:
            imgs = p.get("images")
            if not imgs:
                continue
            for img in imgs:
                md5 = img.get("md5")
                if not md5 or md5 in seen_missing:
                    continue
                if self.cache.get(md5) is not None:
                    continue
                seen_missing.add(md5)
                if "_prefetched_patches" not in img:
                    tensor_cpu, grid_thw = self._read_shm_patches_cpu(img, pin_memory=True)
                    img["_prefetched_patches"] = tensor_cpu
                    img["_prefetched_grid_thw"] = grid_thw

    @torch.inference_mode()
    def encode_batch_images(self, image_metas: List[dict]) -> Dict[str, torch.Tensor]:
        """Return ``{md5: [token_num, hidden_size]}`` GPU tensors for all unique images in batch.

        Cached images hit GPU memory directly; uncached images are concatenated and encoded
        in a single batched ViT forward pass.
        """
        result: Dict[str, torch.Tensor] = {}
        missing: List[dict] = []
        seen_missing = set()

        for img in image_metas:
            md5 = img.get("md5")
            if not md5:
                continue
            if md5 in result:
                continue
            cached = self.cache.get(md5)
            if cached is not None:
                result[md5] = cached
            elif md5 not in seen_missing:
                seen_missing.add(md5)
                missing.append(img)

        if not missing:
            return result

        pixel_chunks: List[torch.Tensor] = []
        grid_list: List[Tuple[int, int, int]] = []
        token_counts: List[int] = []
        merge_sq = self.spatial_merge_size * self.spatial_merge_size

        for img in missing:
            prefetched = img.pop("_prefetched_patches", None)
            grid_thw = img.pop("_prefetched_grid_thw", None)
            if prefetched is not None and grid_thw is not None:
                pixel_chunks.append(prefetched)
            else:
                tensor_cpu, grid_thw = self._read_shm_patches_cpu(img, pin_memory=False)
                pixel_chunks.append(tensor_cpu)
            grid_list.append(grid_thw)
            token_counts.append((grid_thw[0] * grid_thw[1] * grid_thw[2]) // merge_sq)

        cpu_pixels = pixel_chunks[0] if len(pixel_chunks) == 1 else torch.cat(pixel_chunks, dim=0)
        pixel_values = cpu_pixels.to(device="cuda", dtype=self.data_type, non_blocking=True)
        grid_tensor = torch.tensor(grid_list, dtype=torch.long, device="cuda")
        img_embeds, _ = self.vit.forward(pixel_values, grid_thw=grid_tensor)

        offset = 0
        for img, count in zip(missing, token_counts):
            emb = img_embeds[offset : offset + count].contiguous()
            offset += count
            md5 = img["md5"]
            self.cache.put(md5, emb)
            result[md5] = emb

        return result
