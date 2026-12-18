import os
import inspect
import time
import base64
import httpx
from PIL import Image
from io import BytesIO
from fastapi import Request
from functools import lru_cache
from collections import OrderedDict
from typing import Optional, Tuple
from lightllm.utils.error_utils import ClientDisconnected
from lightllm.utils.envs_utils import get_env_start_args, get_lightllm_url_pool_maxsize
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


DEFAULT_MULTIMODAL_MAX_BYTES = 20 * 1024 * 1024  # 20 MiB
DEFAULT_MULTIMODAL_REQUEST_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_MULTIMODAL_MAX_CONCURRENT_FETCHES = 8
DEFAULT_URL_POOL_MAX_BYTES = 128 * 1024 * 1024  # 128 MiB
DEFAULT_URL_POOL_TTL_SECONDS = 300.0
_STREAM_CHUNK_SIZE = 64 * 1024


def get_lightllm_multimodal_max_bytes() -> int:
    raw = os.getenv("LIGHTLLM_MULTIMODAL_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_MULTIMODAL_MAX_BYTES
    val = int(raw)
    if val < 1:
        raise ValueError(f"LIGHTLLM_MULTIMODAL_MAX_BYTES must be >= 1, got {raw!r}")
    return val


def get_lightllm_multimodal_request_max_bytes() -> int:
    raw = os.getenv("LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES", "").strip()
    if raw:
        val = int(raw)
        if val < 1:
            raise ValueError(f"LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES must be >= 1, got {raw!r}")
        return val
    return max(DEFAULT_MULTIMODAL_REQUEST_MAX_BYTES, get_lightllm_multimodal_max_bytes() * 4)


def get_lightllm_multimodal_max_concurrent_fetches() -> int:
    raw = os.getenv("LIGHTLLM_MULTIMODAL_MAX_CONCURRENT_FETCHES", "").strip()
    if not raw:
        return DEFAULT_MULTIMODAL_MAX_CONCURRENT_FETCHES
    val = int(raw)
    if val < 1:
        raise ValueError(f"LIGHTLLM_MULTIMODAL_MAX_CONCURRENT_FETCHES must be >= 1, got {raw!r}")
    return val


def get_lightllm_url_pool_max_bytes() -> int:
    raw = os.getenv("LIGHTLLM_URL_POOL_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_URL_POOL_MAX_BYTES
    val = int(raw)
    if val < 0:
        raise ValueError(f"LIGHTLLM_URL_POOL_MAX_BYTES must be >= 0, got {raw!r}")
    return val


def get_lightllm_url_pool_ttl_seconds() -> float:
    raw = os.getenv("LIGHTLLM_URL_POOL_TTL_SECONDS", "").strip()
    if not raw:
        return DEFAULT_URL_POOL_TTL_SECONDS
    val = float(raw)
    if val < 0:
        raise ValueError(f"LIGHTLLM_URL_POOL_TTL_SECONDS must be >= 0, got {raw!r}")
    return val


class UrlResourcePool:
    """Cache image, video, and audio URL content with entry count, byte budget, and TTL eviction."""

    def __init__(
        self,
        maxsize: int = 256,
        max_bytes: Optional[int] = None,
        ttl_seconds: Optional[float] = None,
    ):
        self._maxsize = maxsize
        self._max_bytes = get_lightllm_url_pool_max_bytes() if max_bytes is None else int(max_bytes)
        self._ttl_seconds = get_lightllm_url_pool_ttl_seconds() if ttl_seconds is None else float(ttl_seconds)
        self._cache: "OrderedDict[Tuple[str, Optional[str]], bytes]" = OrderedDict()
        self._expires: dict[Tuple[str, Optional[str]], float] = {}
        self._total_bytes: int = 0

    def _reconcile_if_cleared(self) -> None:
        if not self._cache and (self._total_bytes != 0 or self._expires):
            self._expires.clear()
            self._total_bytes = 0

    def _evict_expired(self, now: float) -> None:
        if self._ttl_seconds <= 0 or not self._expires:
            return
        expired_keys = [k for k, exp in self._expires.items() if exp <= now]
        for k in expired_keys:
            self._expires.pop(k, None)
            removed = self._cache.pop(k, None)
            if removed is not None:
                self._total_bytes = max(0, self._total_bytes - len(removed))

    def clear(self) -> None:
        self._cache.clear()
        self._expires.clear()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        self._reconcile_if_cleared()
        return self._total_bytes

    def get(self, url: str, proxy: Optional[str]) -> Optional[bytes]:
        if not get_env_start_args().enable_multimodal_url_cache:
            return None
        self._reconcile_if_cleared()

        key = (url.strip(), proxy)
        cached = self._cache.get(key)
        if cached is None:
            return None

        now = time.monotonic()
        exp = self._expires.get(key)
        if exp is not None and exp <= now:
            self._cache.pop(key, None)
            self._expires.pop(key, None)
            self._total_bytes = max(0, self._total_bytes - len(cached))
            return None

        self._cache.move_to_end(key)
        logger.info("url_pool hit")
        return cached

    def put(self, url: str, proxy: Optional[str], content: bytes) -> None:
        if not get_env_start_args().enable_multimodal_url_cache or self._maxsize <= 0 or self._max_bytes <= 0:
            return
        self._reconcile_if_cleared()

        item_len = len(content)
        if item_len > self._max_bytes:
            return

        now = time.monotonic()
        self._evict_expired(now)

        key = (url.strip(), proxy)
        existing = self._cache.pop(key, None)
        if existing is not None:
            self._total_bytes = max(0, self._total_bytes - len(existing))
        self._expires.pop(key, None)

        self._cache[key] = content
        self._total_bytes += item_len
        if self._ttl_seconds > 0:
            self._expires[key] = now + self._ttl_seconds
        self._cache.move_to_end(key)

        while len(self._cache) > self._maxsize or self._total_bytes > self._max_bytes:
            old_key, old_val = self._cache.popitem(last=False)
            self._expires.pop(old_key, None)
            self._total_bytes = max(0, self._total_bytes - len(old_val))


URL_RESOURCE_POOL = UrlResourcePool(maxsize=get_lightllm_url_pool_maxsize())


def _httpx_async_client_proxy_kwargs(proxy) -> dict:
    """
    httpx 0.28+ 使用 AsyncClient(proxy=...)；更早版本使用 proxies=...
    用签名检测避免写死版本号。
    """
    if proxy is None:
        return {}
    params = inspect.signature(httpx.AsyncClient.__init__).parameters

    if "proxy" in params:
        return {"proxy": proxy}
    if "proxies" in params:
        return {"proxies": proxy}
    return {}


def image2base64(img_str: str):
    image_obj = Image.open(img_str)
    if image_obj.format is None:
        raise ValueError("No image format found.")
    buffer = BytesIO()
    image_obj.save(buffer, format=image_obj.format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@lru_cache(maxsize=256)
def _get_xhttp_client(proxy=None):
    kvargs = _httpx_async_client_proxy_kwargs(proxy)
    kvargs["limits"] = httpx.Limits(max_connections=10000, max_keepalive_connections=20)
    return httpx.AsyncClient(**kvargs)


async def fetch_resource(url, request: Request, timeout, proxy=None, *, byte_budget=None):
    limit = get_lightllm_multimodal_max_bytes()

    def charge(size):
        if size > limit:
            raise ValueError(f"Multimodal item exceeds limit ({limit} bytes)")
        if byte_budget is not None:
            byte_budget.consume(size)

    logger.info(f"Begin to download resource from url: {url}")
    cached = URL_RESOURCE_POOL.get(url, proxy)
    if cached is not None:
        charge(len(cached))
        return cached

    start_time = time.time()
    client = _get_xhttp_client(proxy)
    async with client.stream("GET", url, timeout=timeout) as response:
        response.raise_for_status()
        declared = response.headers.get("content-length")
        if declared and int(declared) > limit:
            raise ValueError(f"Multimodal item exceeds limit ({limit} bytes)")
        received = 0
        ans_bytes = []
        async for chunk in response.aiter_bytes(chunk_size=_STREAM_CHUNK_SIZE):
            if request is not None and await request.is_disconnected():
                await response.aclose()
                raise ClientDisconnected(reason=f"client disconnected during download of {url}")
            received += len(chunk)
            if received > limit:
                raise ValueError(f"Multimodal item exceeds limit ({limit} bytes)")
            charge(len(chunk))
            ans_bytes.append(chunk)

    content = b"".join(ans_bytes)
    end_time = time.time()
    cost_time = end_time - start_time
    logger.info(f"Download url {url} resource cost time: {cost_time} seconds")
    URL_RESOURCE_POOL.put(url, proxy, content)
    return content
