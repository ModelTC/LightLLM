"""Multimodal parameters for text generation."""
import asyncio
import os
import librosa
import base64
import numpy as np
from typing import List, Tuple, Optional
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageFile
from fastapi import Request
from lightllm.server.embed_cache.utils import read_shm, get_shm_name_data
from lightllm.utils.error_utils import ClientDisconnected
from lightllm.utils.multimodal_utils import (
    SafeMultimodalError,
    fetch_resource,
    get_lightllm_multimodal_max_bytes,
    get_lightllm_multimodal_max_concurrent_fetches,
    get_lightllm_multimodal_request_max_bytes,
    sanitize_fetch_error_message,
)
from lightllm.utils.log_utils import init_logger
from lightllm.utils.envs_utils import get_env_start_args


logger = init_logger(__name__)


_DEFAULT_MAX_DECODE_PIXELS = 89_478_485  # Matches PIL.Image.MAX_IMAGE_PIXELS default
_DEFAULT_MAX_AUDIO_SECONDS = 600.0


def _get_max_decode_pixels(max_image_pixels: Optional[int] = None) -> int:
    raw = os.getenv("LIGHTLLM_MULTIMODAL_MAX_DECODE_PIXELS", "").strip()
    if raw:
        val = int(raw)
        if val < 1:
            raise ValueError(f"LIGHTLLM_MULTIMODAL_MAX_DECODE_PIXELS must be >= 1, got {raw!r}")
        return val
    base = _DEFAULT_MAX_DECODE_PIXELS
    if isinstance(max_image_pixels, int) and max_image_pixels > 0:
        return max(base, max_image_pixels * 16)
    return base


def _get_max_audio_seconds() -> float:
    raw = os.getenv("LIGHTLLM_MULTIMODAL_MAX_AUDIO_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_MAX_AUDIO_SECONDS
    val = float(raw)
    if val <= 0:
        raise ValueError(f"LIGHTLLM_MULTIMODAL_MAX_AUDIO_SECONDS must be > 0, got {raw!r}")
    return val


class _RequestByteBudget:
    """Tracks aggregate raw bytes across all multimodal items in a single request."""

    def __init__(self, limit_bytes: int) -> None:
        self.limit_bytes = limit_bytes
        self.used_bytes = 0

    def remaining(self) -> int:
        return max(0, self.limit_bytes - self.used_bytes)

    def consume(self, nbytes: int) -> None:
        self.used_bytes += nbytes
        if self.used_bytes > self.limit_bytes:
            raise SafeMultimodalError(
                f"Total multimodal payload exceeds request limit ({self.limit_bytes} bytes)"
            )


class AudioItem:
    def __init__(self, **kwargs):
        self._type = kwargs["type"]
        self._data = kwargs["data"]
        # the unique id for the image
        self.uuid = None
        # the start audio token id
        self.token_id = None
        # the start index in embed cache
        self.start_index_in_embed_cache = None
        # the audio token num
        self.token_num = None
        # the start index of the audio in the final input_ids
        self.start_idx = None
        # the data md5 sum
        self.md5 = None
        # the audio length
        self.audio_length = None

        self._preload_data = None
        self.extra_params = {}

    async def preload(self, request: Request, byte_budget: Optional[_RequestByteBudget] = None):
        if self._preload_data is not None:
            return

        try:
            if self._type == "url":
                timeout = float(os.getenv("REQUEST_TIMEOUT", "15"))
                proxy = os.getenv("REQUEST_PROXY", None)
                audio_data = await fetch_resource(self._data, request, timeout=timeout, proxy=proxy)
            elif self._type == "base64":
                max_bytes = get_lightllm_multimodal_max_bytes()
                if isinstance(self._data, str) and len(self._data) > ((max_bytes + 2) // 3) * 4 + 16:
                    raise SafeMultimodalError(f"audio payload exceeds max size limit ({max_bytes} bytes)")
                audio_data = base64.b64decode(self._data)
                if len(audio_data) > max_bytes:
                    raise SafeMultimodalError(f"audio payload exceeds max size limit ({max_bytes} bytes)")
            else:
                raise SafeMultimodalError(f"cannot read audio which type is {self._type}!")

            if byte_budget is not None:
                byte_budget.consume(len(audio_data))

            # Cap decoded audio length both by max duration and remaining request byte budget
            # BEFORE decoding/copying float32 PCM bytes.
            max_audio_seconds = _get_max_audio_seconds()
            decode_duration_cap = max_audio_seconds
            if byte_budget is not None:
                max_pcm_bytes = byte_budget.remaining() + len(audio_data)
                budget_seconds = max_pcm_bytes / (16000.0 * 4.0)
                decode_duration_cap = min(decode_duration_cap, budget_seconds)
            audio_values, _ = await asyncio.to_thread(
                librosa.load, BytesIO(audio_data), sr=16000, duration=decode_duration_cap + 0.1
            )
            audio_values = np.asarray(audio_values, dtype=np.float32)
            max_audio_samples = int(max_audio_seconds * 16000)
            if audio_values.shape[0] > max_audio_samples:
                raise SafeMultimodalError(f"audio duration exceeds max limit ({max_audio_seconds:.1f}s)")

            from lightllm.models.whisper.defaults import MIN_AUDIO_LEN

            if audio_values.shape[0] < MIN_AUDIO_LEN:
                audio_values = np.pad(
                    audio_values, (0, MIN_AUDIO_LEN - audio_values.shape[0]), mode="constant", constant_values=0.0
                )
                logger.warning(f"audio length is too short, pad to {MIN_AUDIO_LEN}")

            if byte_budget is not None:
                pcm_delta = int(audio_values.nbytes) - len(audio_data)
                if pcm_delta > 0:
                    byte_budget.consume(pcm_delta)
            self.audio_length = int(audio_values.shape[0])
            self._preload_data = audio_values.tobytes()
            return

        except ClientDisconnected as e:
            # Preserve client-disconnect signal so the API layer can return 499
            # without the noisy 'Failed to read audio' error logs.
            raise e
        except Exception as e:
            err_detail = sanitize_fetch_error_message(e)
            raise ValueError(f"Failed to read audio (type={self._type}): {err_detail}")

    def read(self):
        assert self._preload_data is not None
        ans = self._preload_data
        self._preload_data = None
        self._data = None
        return ans

    def to_dict(self):
        ret = {}
        ret["uuid"] = self.uuid
        ret["token_id"] = self.token_id
        ret["token_num"] = self.token_num
        ret["start_idx"] = self.start_idx
        ret["start_index_in_embed_cache"] = self.start_index_in_embed_cache
        ret["md5"] = self.md5
        return ret

    def to_origin_dict(self):
        """
        将内容转换为原始请求的形式，主要用于请求转发
        """
        ret = {}
        ret["type"] = self._type
        ret["data"] = self._data
        return ret

    def load_audio_from_shm_payload(self) -> np.ndarray:
        audio_data = read_shm(get_shm_name_data(self.uuid))
        audio_array = np.frombuffer(audio_data, dtype=np.float32)
        if audio_array.shape[0] != self.audio_length:
            logger.error(f"audio length is not match, {audio_array.shape[0]} != {self.audio_length}")
            assert audio_array.shape[0] == self.audio_length
        return audio_array


class ImageItem:
    def __init__(self, **kwargs):
        self._type = kwargs["type"]
        self._data = kwargs["data"]
        # the unique id for the image
        self.uuid = None
        # the start image token id
        self.token_id = None
        # the start index in embed cache
        self.start_index_in_embed_cache = None
        # the image token num
        self.token_num = None
        # the data md5 sum
        self.md5 = None
        # the start index of the image in the input_ids
        # used for mrope position id calculation
        self.start_idx = None
        self.grid_thwd = None
        self.image_w = 0
        self.image_h = 0

        self._preload_data = None
        self.extra_params = {}

    async def preload(self, request: Request, byte_budget: Optional[_RequestByteBudget] = None):
        if self._preload_data is not None:
            return

        start_args = get_env_start_args()
        max_image_pixels = start_args.max_image_pixels
        disable_image_resize = start_args.disable_image_resize

        try:
            if self._type == "url":
                timeout = float(os.getenv("REQUEST_TIMEOUT", "15"))
                proxy = os.getenv("REQUEST_PROXY", None)
                img_data = await fetch_resource(self._data, request, timeout=timeout, proxy=proxy)
            elif self._type == "base64":
                max_bytes = get_lightllm_multimodal_max_bytes()
                if isinstance(self._data, str) and len(self._data) > ((max_bytes + 2) // 3) * 4 + 16:
                    raise SafeMultimodalError(f"image payload exceeds max size limit ({max_bytes} bytes)")
                img_data = base64.b64decode(self._data)
                if len(img_data) > max_bytes:
                    raise SafeMultimodalError(f"image payload exceeds max size limit ({max_bytes} bytes)")
            elif self._type == "image_size":
                # image_size 代表直接传入图片的 width，height，主要是用于一些场景
                # 的 token 计数判断, 所以只需要图片长宽信息，不需要具体图片的内容信息
                src_w = self._data[0]
                src_h = self._data[1]
                if disable_image_resize:
                    self.image_w, self.image_h = src_w, src_h
                else:
                    self.image_w, self.image_h = _resize_image_dimensions_if_needed(src_w, src_h, max_image_pixels)
                    if (self.image_w, self.image_h) != (src_w, src_h):
                        logger.warning(
                            f"image_size pixels {src_w * src_h} exceed max_image_pixels={max_image_pixels}, "
                            f"resized to {self.image_w}x{self.image_h}"
                        )
                return
            else:
                raise SafeMultimodalError(f"cannot read image which type is {self._type}!")

            if byte_budget is not None:
                byte_budget.consume(len(img_data))

            # Do pixel-level decoding verification in a thread pool to avoid blocking the event loop;
            # Decoding is mainly done in the C libraries (libjpeg/libpng/libwebp), which releases the GIL,
            # and multiple threads can achieve true parallelism.
            loop = asyncio.get_running_loop()
            max_decode_pixels = _get_max_decode_pixels(max_image_pixels)
            # 1) Verify header pixel budget & original input bytes first.
            src_w, src_h = await loop.run_in_executor(_IMAGE_VERIFY_POOL, _verify_image_bytes, img_data, max_decode_pixels)
            # 2) Resize after verification unless --disable_image_resize is set.
            if disable_image_resize:
                self.image_w, self.image_h = src_w, src_h
            else:
                img_data, resized_w, resized_h = await loop.run_in_executor(
                    _IMAGE_VERIFY_POOL,
                    _resize_image_bytes_if_needed,
                    img_data,
                    src_w,
                    src_h,
                    max_image_pixels,
                )
                self.image_w, self.image_h = resized_w, resized_h
                if (resized_w, resized_h) != (src_w, src_h):
                    logger.warning(
                        f"image pixels {src_w * src_h} exceed max_image_pixels={max_image_pixels},"
                        f" resized to {self.image_w}x{self.image_h}"
                    )

            self._preload_data = img_data
            return

        except ClientDisconnected as e:
            # Preserve client-disconnect signal so the API layer can return 499
            # without the noisy 'Failed to read image' error logs.
            raise e
        except Exception as e:
            err_detail = sanitize_fetch_error_message(e)
            raise ValueError(f"Failed to read image (type={self._type}): {err_detail}")

    def read(self):
        assert self._preload_data is not None
        ans = self._preload_data
        self._preload_data = None
        self._data = None
        return ans

    def to_dict(self):
        ret = {}
        ret["uuid"] = self.uuid
        ret["token_id"] = self.token_id
        ret["start_index_in_embed_cache"] = self.start_index_in_embed_cache
        ret["token_num"] = self.token_num
        ret["grid_thwd"] = self.grid_thwd
        ret["start_idx"] = self.start_idx
        ret["md5"] = self.md5
        return ret

    def to_origin_dict(self):
        """
        将内容转换为原始请求的形式，主要用于请求转发
        """
        ret = {}
        ret["type"] = self._type
        ret["data"] = self._data
        return ret


class MultimodalParams:
    def __init__(
        self,
        images: List[dict] = [],
        audios: List[dict] = [],
    ) -> None:
        self.images = [ImageItem(**i) for i in images]
        self.audios = [AudioItem(**a) for a in audios]
        return

    async def verify_and_preload(self, request: Request):
        if self.images or self.audios:
            self.verify_resource_limits()
        items = [*self.images, *self.audios]
        if not items:
            return

        sem = asyncio.Semaphore(get_lightllm_multimodal_max_concurrent_fetches())
        byte_budget = _RequestByteBudget(get_lightllm_multimodal_request_max_bytes())

        async def _preload_one(item):
            async with sem:
                await item.preload(request, byte_budget=byte_budget)

        tasks = [asyncio.create_task(_preload_one(item)) for item in items]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return

    def verify_resource_limits(self):
        """校验多模态资源数量与 vision/audio 开关是否满足启动配置。

        - images + audios 总数不能超过 ``--cache_capacity``
        - 若携带 image，则不能处于 ``--disable_vision``
        - 若携带 audio，则不能处于 ``--disable_audio``
        """
        if not self.images and not self.audios:
            return
        args = get_env_start_args()
        if len(self.images) + len(self.audios) > args.cache_capacity:
            raise ValueError(
                f"too many multimodal items: {len(self.images) + len(self.audios)}"
                f" > cache_capacity={args.cache_capacity}"
            )
        if self.images and args.disable_vision:
            raise ValueError("vision multimodal not enabled")
        if self.audios and args.disable_audio:
            raise ValueError("audio multimodal not enabled")
        return

    def to_dict(self):
        ret = {}
        ret["images"] = [i.to_dict() for i in self.images]
        ret["audios"] = [a.to_dict() for a in self.audios]
        return ret

    def to_origin_dict(self):
        """
        将内容转换为原始请求的形式，主要用于请求转发
        """
        ret = {}
        ret["images"] = [i.to_origin_dict() for i in self.images]
        ret["audios"] = [a.to_origin_dict() for a in self.audios]
        return ret


_IMAGE_VERIFY_POOL = ThreadPoolExecutor(
    max_workers=int(os.getenv("LIGHTLLM_IMAGE_VERIFY_WORKERS", 4)),
    thread_name_prefix="img-verify",
)


def _verify_image_bytes(img_data: bytes, max_decode_pixels: Optional[int] = None) -> Tuple[int, int]:
    """
    Verify image bytes in a thread pool to find truncated/corrupted images.
    Checks decoded pixel count from the image header BEFORE calling image.load()
    to reject decompression-bomb images without allocating full pixel buffers.
    """
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    pixel_limit = _get_max_decode_pixels() if max_decode_pixels is None else max_decode_pixels

    with Image.open(BytesIO(img_data)) as image:
        w, h = image.size
        if w * h > pixel_limit:
            raise SafeMultimodalError(
                f"image dimensions {w}x{h} ({w * h} pixels) exceed max decode limit ({pixel_limit})"
            )
        image.load()
    return w, h


def _resize_image_bytes_if_needed(
    img_data: bytes, src_w: int, src_h: int, max_image_pixels: int
) -> Tuple[bytes, int, int]:
    """
    Resize image bytes to satisfy max pixel constraint and return resized bytes with size.
    """
    new_w, new_h = _resize_image_dimensions_if_needed(src_w, src_h, max_image_pixels)
    if (new_w, new_h) == (src_w, src_h):
        return img_data, src_w, src_h

    with Image.open(BytesIO(img_data)) as image:
        resampling = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        resized_image = image.resize((new_w, new_h), resampling).convert("RGB")

        buffer = BytesIO()
        resized_image.save(buffer, format="JPEG", quality=96, optimize=True)
        return buffer.getvalue(), new_w, new_h


def _resize_image_dimensions_if_needed(src_w: int, src_h: int, max_image_pixels: int) -> Tuple[int, int]:
    """
    Compute resized (w, h) under a max pixel budget while preserving aspect ratio.
    """
    old_pixels = src_w * src_h
    if old_pixels <= max_image_pixels:
        return src_w, src_h

    scale = (max_image_pixels / old_pixels) ** 0.5
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    # Avoid overflow from integer rounding.
    while new_w * new_h > max_image_pixels:
        if new_w >= new_h:
            new_w = max(1, new_w - 1)
        else:
            new_h = max(1, new_h - 1)

    assert new_w > 0 and new_h > 0, "resized image dimensions must be positive"
    return new_w, new_h
