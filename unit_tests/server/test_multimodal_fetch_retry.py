import asyncio
import io
import logging
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from lightllm.server import multimodal_params
from lightllm.utils import multimodal_utils
from lightllm.utils.error_utils import ClientDisconnected

URL = "https://example.com/resource?signature=fake-secret"


@pytest.fixture
def transport(monkeypatch):
    for name in ("REQUEST_TIMEOUT", "REQUEST_PROXY", "LIGHTLLM_REQUEST_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    args = SimpleNamespace(enable_multimodal_url_cache=True, max_image_pixels=3686400, disable_image_resize=False)
    monkeypatch.setattr(multimodal_utils, "get_env_start_args", lambda: args)
    monkeypatch.setattr(multimodal_params, "get_env_start_args", lambda: args)
    monkeypatch.setattr(multimodal_utils, "URL_RESOURCE_POOL", multimodal_utils.UrlResourcePool())
    handler = Mock()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(multimodal_utils, "_get_xhttp_client", lambda proxy: client)
    yield handler
    asyncio.run(client.aclose())


def test_retry_logs_and_caches_success(transport, caplog, monkeypatch):
    transport.side_effect = [httpx.Response(503), httpx.Response(200, content=b"ok")]
    monkeypatch.setattr(multimodal_utils.logger, "handlers", [caplog.handler])
    with caplog.at_level(logging.INFO, logger=multimodal_utils.logger.name):
        assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"ok"
        assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"ok"
    assert transport.call_count == 2
    records = [record for record in caplog.records if record.name == multimodal_utils.logger.name]
    assert any(r.levelno == logging.INFO for r in records)
    warnings = [r.message for r in records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert all(field in warnings[0] for field in ("HTTPStatusError", "503", "1/1"))


def test_timeout_retries_immediately(transport):
    transport.side_effect = [httpx.ReadTimeout(""), httpx.Response(200, content=b"ok")]
    assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"ok"
    assert transport.call_count == 2


def test_partial_read_and_429_retry(transport, monkeypatch):
    monkeypatch.setenv("LIGHTLLM_REQUEST_RETRIES", "2")

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * (1024 * 1024)
            raise httpx.ReadError("reset")

    transport.side_effect = [
        httpx.Response(200, stream=BrokenStream()),
        httpx.Response(429),
        httpx.Response(200, content=b"recovered"),
    ]
    assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"recovered"
    assert transport.call_count == 3


def test_404_is_not_retried(transport):
    transport.return_value = httpx.Response(404)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15))
    assert exc.value.response.status_code == 404
    transport.assert_called_once()
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


def test_disconnect_stops_retry(transport):
    transport.side_effect = [httpx.Response(503), httpx.Response(404)]
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
    with pytest.raises(ClientDisconnected):
        asyncio.run(multimodal_utils.fetch_resource(URL, request, timeout=15))
    transport.assert_called_once()
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


def test_disconnect_during_download_closes_response(transport):
    response = httpx.Response(200, stream=httpx.ByteStream(b"partial"))
    transport.return_value = response
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
    with pytest.raises(ClientDisconnected):
        asyncio.run(multimodal_utils.fetch_resource(URL, request, timeout=15))
    assert response.is_closed
    transport.assert_called_once()
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


@pytest.mark.parametrize("retries, attempts", [("-1", 1), ("0", 1), ("1", 2), ("2", 3)])
def test_retry_limit_propagates_last_error_without_caching(transport, monkeypatch, retries, attempts):
    monkeypatch.setenv("LIGHTLLM_REQUEST_RETRIES", retries)
    errors = [httpx.ReadTimeout("") for _ in range(attempts)]
    transport.side_effect = errors
    with pytest.raises(httpx.ReadTimeout) as exc:
        asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15))
    assert exc.value is errors[-1]
    assert transport.call_count == attempts
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


def test_image_default_timeout(transport):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="PNG")
    transport.return_value = httpx.Response(200, content=buf.getvalue())
    item = multimodal_params.ImageItem(type="url", data=URL)
    asyncio.run(item.preload(None))
    assert transport.call_args.args[0].extensions["timeout"]["read"] == 15.0
    assert (item.image_w, item.image_h) == (4, 4)


def test_audio_default_timeout_and_decode(transport):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 1600)
    transport.return_value = httpx.Response(200, content=buf.getvalue())
    item = multimodal_params.AudioItem(type="url", data=URL)
    asyncio.run(item.preload(None))
    assert transport.call_args.args[0].extensions["timeout"]["read"] == 15.0
    assert item.audio_length == 1600


@pytest.mark.parametrize("item_type", [multimodal_params.AudioItem, multimodal_params.ImageItem])
@pytest.mark.parametrize("error", ["timed out", "404 Not Found"])
def test_preload_reports_fetch_error(transport, item_type, error):
    if error == "timed out":
        transport.side_effect = httpx.ReadTimeout("timed out")
    else:
        transport.return_value = httpx.Response(404)
    with pytest.raises(ValueError, match=error):
        asyncio.run(item_type(type="url", data=URL).preload(None))


@pytest.mark.parametrize("item_type", [multimodal_params.AudioItem, multimodal_params.ImageItem])
def test_preload_preserves_size_limit_error_without_retry(transport, item_type):
    class OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(129):
                yield b"x" * (1024 * 1024)

    transport.return_value = httpx.Response(200, stream=OversizedStream())
    with pytest.raises(ValueError, match="recv data is too big"):
        asyncio.run(item_type(type="url", data=URL).preload(None))
    transport.assert_called_once()


@pytest.mark.parametrize("item_type", [multimodal_params.AudioItem, multimodal_params.ImageItem])
def test_preload_preserves_decode_error(transport, item_type):
    transport.return_value = httpx.Response(200, content=b"not a valid media payload")
    with pytest.raises(ValueError) as exc:
        asyncio.run(item_type(type="url", data=URL).preload(None))
    message = str(exc.value)
    assert "Failed to read" in message and "type=url" in message
    if item_type is multimodal_params.ImageItem:
        assert "cannot identify image file" in message
    else:
        assert "Format not recognised" in message
