import asyncio
import importlib.machinery
import io
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx
from PIL import Image

from lightllm.utils.error_utils import ClientDisconnected
from lightllm.utils import multimodal_utils


class _FakeStreamResponse:
    def __init__(self, chunks=None, status_code=200, enter_exc=None, iter_exc=None):
        self._chunks = chunks or []
        self._status_code = status_code
        self._enter_exc = enter_exc
        self._iter_exc = iter_exc
        self.closed = False

    async def __aenter__(self):
        if self._enter_exc is not None:
            raise self._enter_exc
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self._status_code >= 400:
            req = httpx.Request("GET", "https://example.com/img.jpg")
            resp = httpx.Response(self._status_code, request=req)
            raise httpx.HTTPStatusError(f"HTTP {self._status_code}", request=req, response=resp)

    async def aiter_bytes(self, chunk_size=1024 * 1024):
        for chunk in self._chunks:
            yield chunk
        if self._iter_exc is not None:
            raise self._iter_exc

    async def aclose(self):
        self.closed = True


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def stream(self, method, url, timeout=None):
        self.calls.append((method, url, timeout))
        return self._responses.pop(0)


class _FakeRequest:
    def __init__(self, disconnected_seq=None):
        self._seq = list(disconnected_seq or [False])

    async def is_disconnected(self):
        if len(self._seq) > 1:
            return self._seq.pop(0)
        return self._seq[0]


def _make_png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


def _import_multimodal_params():
    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server import multimodal_params

    return multimodal_params


class TestMultimodalFetchRetry(unittest.TestCase):
    def setUp(self):
        multimodal_utils.URL_RESOURCE_POOL._cache.clear()

    def test_fetch_resource_retries_transient_errors_and_succeeds(self):
        payload = b"image-bytes-ok"
        client = _FakeClient(
            [
                _FakeStreamResponse(enter_exc=httpx.ReadTimeout("")),
                _FakeStreamResponse(status_code=503),
                _FakeStreamResponse(chunks=[payload]),
            ]
        )
        req = _FakeRequest([False])
        args = SimpleNamespace(enable_multimodal_url_cache=False)

        with mock.patch.object(multimodal_utils, "_get_xhttp_client", return_value=client), mock.patch.object(
            multimodal_utils, "get_env_start_args", return_value=args
        ):
            data = asyncio.run(
                multimodal_utils.fetch_resource(
                    "https://cbu01.alicdn.com/a.jpg",
                    req,
                    timeout=15.0,
                    max_retries=2,
                    retry_backoff=0.0,
                )
            )
        self.assertEqual(data, payload)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(client.calls[0][2], 15.0)

    def test_fetch_resource_does_not_retry_http_404(self):
        client = _FakeClient([_FakeStreamResponse(status_code=404)])
        req = _FakeRequest([False])
        args = SimpleNamespace(enable_multimodal_url_cache=False)

        with mock.patch.object(multimodal_utils, "_get_xhttp_client", return_value=client), mock.patch.object(
            multimodal_utils, "get_env_start_args", return_value=args
        ):
            with self.assertRaises(httpx.HTTPStatusError):
                asyncio.run(
                    multimodal_utils.fetch_resource(
                        "https://cbu01.alicdn.com/missing.jpg",
                        req,
                        timeout=15.0,
                        max_retries=2,
                        retry_backoff=0.0,
                    )
                )
        self.assertEqual(len(client.calls), 1)

    def test_fetch_resource_aborts_when_client_disconnected_before_retry(self):
        client = _FakeClient(
            [
                _FakeStreamResponse(enter_exc=httpx.ConnectTimeout("")),
                _FakeStreamResponse(chunks=[b"should-not-run"]),
            ]
        )
        req = _FakeRequest([True])
        args = SimpleNamespace(enable_multimodal_url_cache=False)

        with mock.patch.object(multimodal_utils, "_get_xhttp_client", return_value=client), mock.patch.object(
            multimodal_utils, "get_env_start_args", return_value=args
        ):
            with self.assertRaises(ClientDisconnected):
                asyncio.run(
                    multimodal_utils.fetch_resource(
                        "https://cbu01.alicdn.com/slow.jpg",
                        req,
                        timeout=15.0,
                        max_retries=2,
                        retry_backoff=0.0,
                    )
                )
        self.assertEqual(len(client.calls), 1)

    def test_url_resource_pool_caches_when_enabled(self):
        payload = b"cached-img"
        client = _FakeClient([_FakeStreamResponse(chunks=[payload])])
        req = _FakeRequest([False])
        args = SimpleNamespace(enable_multimodal_url_cache=True)

        with mock.patch.object(multimodal_utils, "_get_xhttp_client", return_value=client), mock.patch.object(
            multimodal_utils, "get_env_start_args", return_value=args
        ):
            d1 = asyncio.run(multimodal_utils.fetch_resource("https://cbu01.alicdn.com/c.jpg", req, timeout=15.0))
            d2 = asyncio.run(multimodal_utils.fetch_resource("https://cbu01.alicdn.com/c.jpg", req, timeout=15.0))

        self.assertEqual(d1, payload)
        self.assertEqual(d2, payload)
        self.assertEqual(len(client.calls), 1)

    def test_image_item_default_timeout_and_nonempty_error_message(self):
        mp = _import_multimodal_params()
        png_bytes = _make_png_bytes()
        seen_timeouts = []

        async def fake_fetch(url, request, timeout, proxy=None):
            seen_timeouts.append(timeout)
            return png_bytes

        args = SimpleNamespace(max_image_pixels=3686400, disable_image_resize=False)
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(
            mp, "get_env_start_args", return_value=args
        ), mock.patch.object(mp, "fetch_resource", side_effect=fake_fetch):
            os.environ.pop("REQUEST_TIMEOUT", None)
            item = mp.ImageItem(type="url", data="https://cbu01.alicdn.com/ok.png")
            asyncio.run(item.preload(_FakeRequest([False])))
            self.assertEqual(seen_timeouts, [15.0])
            self.assertEqual((item.image_w, item.image_h), (4, 4))

        async def failing_fetch(url, request, timeout, proxy=None):
            raise httpx.ReadTimeout("")

        with mock.patch.object(mp, "get_env_start_args", return_value=args), mock.patch.object(
            mp, "fetch_resource", side_effect=failing_fetch
        ):
            item = mp.ImageItem(type="url", data="https://cbu01.alicdn.com/timeout.png")
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(item.preload(_FakeRequest([False])))
            self.assertIn("ReadTimeout", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
