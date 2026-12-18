"""Multimodal parameters for text generation."""

import asyncio
import os
import weakref
from anyio import CancelScope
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
    fetch_resource,
    get_lightllm_multimodal_max_bytes,
    get_lightllm_multimodal_request_max_bytes,
    get_lightllm_multimodal_max_concurrent_fetches,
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
            raise ValueError(
                f"Total multimodal payload exceeds request limit ({self.limit_bytes} bytes)"
            )


# A single limit across concurrent requests in this HTTP worker. Never pickle
# event-loop state with MultimodalParams, which travels from Master to Prefill.
_fetch_slots = weakref.WeakValueDictionary()


def _worker_slots(limit):
    loop_id = id(asyncio.get_running_loop())
    slots = _fetch_slots.get(loop_id)
    if slots is None:
        slots = _fetch_slots[loop_id] = asyncio.Semaphore(limit)
    return slots


def _decode_base64(data, byte_budget):
    limit = get_lightllm_multimodal_max_bytes()
    if byte_budget is not None:
        limit = min(limit, byte_budget.remaining())
    if len(data) > 4 * ((limit + 2) // 3):
        raise ValueError(f"Base64 multimodal item exceeds limit ({limit} bytes)")
    decoded = base64.b64decode(data)
    if len(decoded) > limit:
        raise ValueError(f"Base64 multimodal item exceeds limit ({limit} bytes)")
    if byte_budget is not None:
        byte_budget.consume(len(decoded))
    return decoded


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

    async def preload(self, request: Request, *, byte_budget=None):
        if self._preload_data is not None:
            if byte_budget is not None:
                byte_budget.consume(len(self._preload_data))
            return

        try:
            if self._type == "url":
                timeout = int(os.getenv("REQUEST_TIMEOUT", "5"))
                proxy = os.getenv("REQUEST_PROXY", None)
                audio_data = await fetch_resource(
                    self._data, request, timeout=timeout, proxy=proxy, byte_budget=byte_budget
                )
            elif self._type == "base64":
                audio_data = _decode_base64(self._data, byte_budget)
            else:
                raise ValueError(f"cannot read audio which type is {self._type}!")

            # check if valid audio bytes
            max_samples = int(_get_max_audio_seconds() * 16000)
            if byte_budget is not None:
                max_samples = min(max_samples, (byte_budget.remaining() + len(audio_data)) // 4)
            audio_values, _ = await asyncio.to_thread(
                librosa.load, BytesIO(audio_data), sr=16000, duration=(max_samples + 1) / 16000
            )
            if len(audio_values) > max_samples:
                raise ValueError("Audio exceeds duration or request byte limit")
            audio_values = np.asarray(audio_values, dtype=np.float32)

            from lightllm.models.whisper.defaults import MIN_AUDIO_LEN

            if audio_values.shape[0] < MIN_AUDIO_LEN:
                audio_values = np.pad(
                    audio_values, (0, MIN_AUDIO_LEN - audio_values.shape[0]), mode="constant", constant_values=0.0
                )
                logger.warning(f"audio length is too short, pad to {MIN_AUDIO_LEN}")

            if byte_budget is not None:
                byte_budget.consume(max(0, audio_values.nbytes - len(audio_data)))
            self.audio_length = int(audio_values.shape[0])
            self._preload_data = audio_values.tobytes()
            return

        except ClientDisconnected as e:
            # Preserve client-disconnect signal so the API layer can return 499
            # without the noisy 'Failed to read audio' error logs.
            raise e
        except Exception as e:
            raise ValueError(f"Failed to read audio type={self._type}, data[:100]={self._data[:100]}: {e}!")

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

    async def preload(self, request: Request, *, byte_budget=None):
        if self._preload_data is not None:
            if byte_budget is not None:
                byte_budget.consume(len(self._preload_data))
            return

        start_args = get_env_start_args()
        max_image_pixels = start_args.max_image_pixels
        disable_image_resize = start_args.disable_image_resize

        try:
            if self._type == "url":
                timeout = int(os.getenv("REQUEST_TIMEOUT", "5"))
                proxy = os.getenv("REQUEST_PROXY", None)
                img_data = await fetch_resource(
                    self._data, request, timeout=timeout, proxy=proxy, byte_budget=byte_budget
                )
            elif self._type == "base64":
                img_data = _decode_base64(self._data, byte_budget)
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
                raise ValueError(f"cannot read image which type is {self._type}!")

            # Do pixel-level decoding verification in a thread pool to avoid blocking the event loop;
            # Decoding is mainly done in the C libraries (libjpeg/libpng/libwebp), which releases the GIL,
            # and multiple threads can achieve true parallelism.
            loop = asyncio.get_running_loop()
            input_bytes = len(img_data)
            # 1) Verify original input bytes first.
            src_w, src_h = await loop.run_in_executor(
                _IMAGE_VERIFY_POOL, _verify_image_bytes, img_data, _get_max_decode_pixels(max_image_pixels)
            )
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

            if byte_budget is not None:
                byte_budget.consume(max(0, len(img_data) - input_bytes))
            self._preload_data = img_data
            return

        except ClientDisconnected as e:
            # Preserve client-disconnect signal so the API layer can return 499
            # without the noisy 'Failed to read image' error logs.
            raise e
        except Exception as e:
            raise ValueError(f"Failed to read image type={self._type}, data[:100]={self._data[:100]}: {e}!")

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
        if not self.images and not self.audios:
            return
        self.verify_resource_limits()
        limit = get_lightllm_multimodal_max_concurrent_fetches()
        slots = _worker_slots(limit)
        byte_budget = _RequestByteBudget(get_lightllm_multimodal_request_max_bytes())
        pending = iter([*self.images, *self.audios])

        async def preload_items():
            for item in pending:
                async with slots:
                    await item.preload(request, byte_budget=byte_budget)

        count = min(limit, len(self.images) + len(self.audios))
        tasks = [asyncio.create_task(preload_items()) for _ in range(count)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            with CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)
            self.release_preloaded()
            raise

    def release_preloaded(self):
        for item in (*self.images, *self.audios):
            item._preload_data = None

    def preloaded_bytes(self):
        return sum(len(item._preload_data or b"") for item in (*self.images, *self.audios))

    def verify_resource_limits(self):
        """校验多模态资源数量与 vision/audio 开关是否满足启动配置。

        - images + audios 总数不能超过 ``--cache_capacity``
        - 若携带 image，则不能处于 ``--disable_vision``
        - 若携带 audio，则不能处于 ``--disable_audio``
        """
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


def _verify_image_bytes(img_data: bytes, pixel_limit: Optional[int] = None) -> Tuple[int, int]:
    """
    Verify image bytes in a thread pool to find truncated/corrupted images.
    image.verify() only does header-level verification and cannot find truncated images;
    image.load() reads the entire pixel data and truncated images will raise OSError.
    """
    # Disable PIL's truncated image loading tolerance to make truncated images raise OSError in load()
    # so that the frontend can intercept it and avoid crashing in the subsequent encode/preprocess stage.
    ImageFile.LOAD_TRUNCATED_IMAGES = False

    with Image.open(BytesIO(img_data)) as image:
        w, h = image.size
        if w * h > (pixel_limit or _get_max_decode_pixels()):
            raise ValueError("Image exceeds decode pixel limit")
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
