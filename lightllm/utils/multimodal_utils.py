import asyncio
import inspect
import ipaddress
import os
import re
import socket
import time
import base64
import zlib
from urllib.parse import urlsplit
import httpx
import httpcore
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
_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)
_BLOCKED_HOSTNAME_SUFFIXES = (".localhost", ".local", ".internal")
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _env_truthy(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def allow_private_multimodal_urls() -> bool:
    return _env_truthy("LIGHTLLM_ALLOW_PRIVATE_MULTIMODAL_URLS", "0")


def allow_proxy_multimodal_urls() -> bool:
    return _env_truthy("LIGHTLLM_ALLOW_PROXY_MULTIMODAL_URLS", "0")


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


_URL_SCHEME_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+")


class SafeMultimodalError(ValueError):
    """App-authored validation/SSRF/limit error whose message is safe to return to API clients."""


def sanitize_fetch_error_message(exc: Exception) -> str:
    """Format a fetch/decode exception without leaking URLs, userinfo, query credentials, or raw third-party text."""
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = getattr(getattr(exc, "response", None), "status_code", "unknown")
        return f"HTTPStatusError: HTTP {status_code}"
    if isinstance(exc, httpx.HTTPError):
        return type(exc).__name__
    if not isinstance(exc, SafeMultimodalError):
        return type(exc).__name__
    msg = str(exc)
    if not msg:
        return type(exc).__name__
    msg = _URL_SCHEME_RE.sub("<redacted-url>", msg)
    return f"ValueError: {msg}"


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


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if _is_blocked_ip(ip_obj.ipv4_mapped):
            return True
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return True
    return False


def _parse_ip_literal(hostname: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    host = hostname.strip().rstrip(".")
    if not host:
        return None
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    # Strip IPv6 zone identifier (e.g., fe80::1%eth0) before parsing.
    zone_idx = host.find("%")
    if zone_idx != -1:
        host = host[:zone_idx]
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    # Catch non-canonical IPv4 literals (decimal, hex, octal, shorthand like 127.1 / 0x7f000001).
    try:
        packed = socket.inet_aton(host)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _validate_multimodal_url(url: str) -> Tuple[str, int]:
    if not isinstance(url, str) or not url.strip():
        raise SafeMultimodalError("Multimodal URL must be a non-empty string")
    parsed = urlsplit(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SafeMultimodalError(f"Unsupported multimodal URL scheme {scheme!r}; only http and https are allowed")
    hostname = parsed.hostname
    if not hostname:
        raise SafeMultimodalError("Multimodal URL must contain a valid hostname")
    port = parsed.port or (443 if scheme == "https" else 80)

    if not allow_private_multimodal_urls():
        lower_host = hostname.lower().rstrip(".")
        if lower_host in _BLOCKED_HOSTNAMES or any(lower_host.endswith(suf) for suf in _BLOCKED_HOSTNAME_SUFFIXES):
            raise SafeMultimodalError("Multimodal URL targets a blocked private or internal host")
        ip_obj = _parse_ip_literal(lower_host)
        if ip_obj is not None and _is_blocked_ip(ip_obj):
            raise SafeMultimodalError("Multimodal URL targets a blocked private, loopback, or link-local IP address")
    return hostname, port


async def _resolve_and_validate_connect_host(host: str, port: int) -> str:
    lower_host = host.strip().lower().rstrip(".")
    if lower_host in _BLOCKED_HOSTNAMES or any(lower_host.endswith(suf) for suf in _BLOCKED_HOSTNAME_SUFFIXES):
        raise SafeMultimodalError("Multimodal URL targets a blocked private or internal host")

    ip_literal = _parse_ip_literal(lower_host)
    if ip_literal is not None:
        if _is_blocked_ip(ip_literal):
            raise SafeMultimodalError("Multimodal URL targets a blocked private, loopback, or link-local IP address")
        return str(ip_literal)

    infos = await asyncio.to_thread(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise SafeMultimodalError("Unable to resolve multimodal URL host")

    resolved_ips = []
    for _family, _type, _proto, _canonname, sockaddr in infos:
        ip_str = sockaddr[0]
        ip_obj = _parse_ip_literal(ip_str)
        if ip_obj is None or _is_blocked_ip(ip_obj):
            raise SafeMultimodalError("Multimodal URL resolved to a blocked private, loopback, or link-local IP address")
        resolved_ips.append(str(ip_obj))
    return resolved_ips[0]


class _SSRFGuardedNetworkBackend(httpcore.AnyIOBackend):
    """AnyIO network backend that validates DNS resolution and pins the TCP target IP."""

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options=None,
    ):
        target_host = host
        if not allow_private_multimodal_urls():
            target_host = await _resolve_and_validate_connect_host(host, port)
        return await super().connect_tcp(
            target_host,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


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
    limits = httpx.Limits(max_connections=10000, max_keepalive_connections=20)
    default_headers = {"Accept-Encoding": "gzip, deflate, identity"}
    if proxy is None:
        transport = httpx.AsyncHTTPTransport(limits=limits)
        if not (hasattr(transport, "_pool") and hasattr(transport._pool, "_network_backend")):
            raise RuntimeError("Failed to install SSRF-guarded network backend on httpx AsyncHTTPTransport")
        transport._pool._network_backend = _SSRFGuardedNetworkBackend()
        return httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            headers=default_headers,
        )
    kvargs = _httpx_async_client_proxy_kwargs(proxy)
    kvargs["limits"] = limits
    kvargs["follow_redirects"] = False
    kvargs["headers"] = default_headers
    return httpx.AsyncClient(**kvargs)


_RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_HTTPX_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.RemoteProtocolError,
)


def _is_retryable_fetch_error(exc: Exception) -> bool:
    if isinstance(exc, _RETRYABLE_HTTPX_ERRORS):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code in _RETRYABLE_HTTP_STATUS_CODES
    return False


async def _read_bounded_response(response, request: Request, max_bytes: int) -> bytes:
    headers = getattr(response, "headers", None)
    if headers:
        content_length_raw = headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except (TypeError, ValueError):
                content_length = None
            if content_length is not None and content_length > max_bytes:
                await response.aclose()
                raise SafeMultimodalError(
                    f"Multimodal resource Content-Length {content_length} exceeds limit of {max_bytes} bytes"
                )

    content_encoding = (headers.get("content-encoding", "") if headers else "").strip().lower()

    if hasattr(response, "aiter_raw"):
        if content_encoding in ("", "identity"):
            decompressor = None
            is_deflate = False
        elif content_encoding in ("gzip", "x-gzip"):
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            is_deflate = False
        elif content_encoding == "deflate":
            decompressor = zlib.decompressobj(zlib.MAX_WBITS)
            is_deflate = True
        else:
            await response.aclose()
            raise SafeMultimodalError(f"Unsupported Content-Encoding {content_encoding!r} for multimodal resource")

        raw_total = 0
        out_total = 0
        out_chunks = []
        first_chunk = True
        async for raw_chunk in response.aiter_raw(chunk_size=_STREAM_CHUNK_SIZE):
            if request is not None and await request.is_disconnected():
                await response.aclose()
                raise ClientDisconnected(reason="client disconnected during multimodal download")
            if not raw_chunk:
                continue
            raw_total += len(raw_chunk)
            if raw_total > max_bytes:
                await response.aclose()
                raise SafeMultimodalError(f"Multimodal resource exceeds compressed size limit of {max_bytes} bytes")

            if decompressor is None:
                out_chunks.append(raw_chunk)
                out_total = raw_total
                continue

            remaining = max_bytes - out_total
            try:
                decoded = decompressor.decompress(raw_chunk, remaining + 1)
            except zlib.error:
                if is_deflate and first_chunk:
                    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                    decoded = decompressor.decompress(raw_chunk, remaining + 1)
                else:
                    await response.aclose()
                    raise SafeMultimodalError("Failed to decompress multimodal resource")
            first_chunk = False
            out_total += len(decoded)
            if out_total > max_bytes or decompressor.unconsumed_tail:
                await response.aclose()
                raise SafeMultimodalError(f"Multimodal resource exceeds decompressed size limit of {max_bytes} bytes")
            if decoded:
                out_chunks.append(decoded)

        if decompressor is not None:
            remaining = max_bytes - out_total
            tail = decompressor.flush(remaining + 1)
            out_total += len(tail)
            if out_total > max_bytes:
                await response.aclose()
                raise SafeMultimodalError(f"Multimodal resource exceeds decompressed size limit of {max_bytes} bytes")
            if tail:
                out_chunks.append(tail)
        return b"".join(out_chunks)

    # Fallback for stream doubles that only implement aiter_bytes().
    out_chunks = []
    out_total = 0
    async for chunk in response.aiter_bytes(chunk_size=_STREAM_CHUNK_SIZE):
        if request is not None and await request.is_disconnected():
            await response.aclose()
            raise ClientDisconnected(reason="client disconnected during multimodal download")
        out_total += len(chunk)
        if out_total > max_bytes:
            await response.aclose()
            raise SafeMultimodalError(f"Multimodal resource exceeds size limit of {max_bytes} bytes")
        out_chunks.append(chunk)
    return b"".join(out_chunks)


async def fetch_resource(
    url,
    request: Request,
    timeout,
    proxy=None,
    max_retries: Optional[int] = None,
    retry_backoff: Optional[float] = None,
):
    hostname, port = _validate_multimodal_url(url)

    cached = URL_RESOURCE_POOL.get(url, proxy)
    if cached is not None:
        return cached

    if proxy is not None and not allow_private_multimodal_urls():
        if not allow_proxy_multimodal_urls():
            raise SafeMultimodalError(
                "Proxy multimodal URL fetching is disabled while private URL SSRF protection is active; "
                "set LIGHTLLM_ALLOW_PROXY_MULTIMODAL_URLS=1 only when the proxy enforces destination egress filtering"
            )
        await _resolve_and_validate_connect_host(hostname, port)

    if max_retries is None:
        max_retries = max(0, int(os.getenv("REQUEST_RETRIES", "2")))
    if retry_backoff is None:
        retry_backoff = max(0.0, float(os.getenv("REQUEST_RETRY_BACKOFF", "0.2")))

    max_bytes = get_lightllm_multimodal_max_bytes()
    start_time = time.time()
    client = _get_xhttp_client(proxy)
    content = None
    for attempt in range(max_retries + 1):
        try:
            async with client.stream("GET", url, timeout=timeout) as response:
                response.raise_for_status()
                status_code = getattr(response, "status_code", 200)
                if isinstance(status_code, int) and 300 <= status_code < 400:
                    await response.aclose()
                    raise SafeMultimodalError(f"Multimodal URL redirect (HTTP {status_code}) is not permitted")
                content = await _read_bounded_response(response, request=request, max_bytes=max_bytes)
            break
        except ClientDisconnected:
            raise
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_fetch_error(exc):
                raise
            if request is not None and await request.is_disconnected():
                raise ClientDisconnected(reason="client disconnected before retrying multimodal download")
            delay = retry_backoff * (2 ** attempt)
            logger.warning(
                "Transient error fetching multimodal resource (attempt %d/%d, %s); retrying in %.2fs",
                attempt + 1,
                max_retries + 1,
                sanitize_fetch_error_message(exc),
                delay,
            )
            if delay > 0:
                await asyncio.sleep(delay)

    end_time = time.time()
    cost_time = end_time - start_time
    logger.info(f"Download multimodal resource cost time: {cost_time:.4f} seconds")
    URL_RESOURCE_POOL.put(url, proxy, content)
    return content
