import asyncio
import io
import logging
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
from PIL import Image

from lightllm.server import multimodal_params
from lightllm.utils import multimodal_utils
from lightllm.utils.error_utils import ClientDisconnected

URL = "https://example.com/resource?signature=fake-secret"


@pytest.fixture
def transport(monkeypatch):
    for name in ("REQUEST_TIMEOUT", "REQUEST_PROXY", "REQUEST_RETRIES", "REQUEST_RETRY_BACKOFF"):
        monkeypatch.delenv(name, raising=False)
    args = SimpleNamespace(enable_multimodal_url_cache=True, max_image_pixels=3686400, disable_image_resize=False)
    monkeypatch.setattr(multimodal_utils, "get_env_start_args", lambda: args)
    monkeypatch.setattr(multimodal_params, "get_env_start_args", lambda: args)
    monkeypatch.setattr(multimodal_utils, "URL_RESOURCE_POOL", multimodal_utils.UrlResourcePool())
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    handler = Mock()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(multimodal_utils, "_get_xhttp_client", lambda proxy: client)
    yield handler
    asyncio.run(client.aclose())


def test_signed_url_retry_logs_and_caches_success(transport, caplog, monkeypatch):
    transport.side_effect = [httpx.Response(503), httpx.Response(200, content=b"ok")]
    monkeypatch.setattr(multimodal_utils.logger, "handlers", [caplog.handler])
    with caplog.at_level(logging.INFO, logger=multimodal_utils.logger.name):
        assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"ok"
        assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"ok"
    assert transport.call_count == 2
    records = [record for record in caplog.records if record.name == multimodal_utils.logger.name]
    assert all("example.com" not in r.message and "fake-secret" not in r.message for r in records)
    assert any(r.levelno == logging.INFO for r in records)
    warnings = [r.message for r in records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert all(field in warnings[0] for field in ("HTTPStatusError", "503", "1/2", "0.20"))


def test_timeout_retries_with_configured_zero_backoff(transport, monkeypatch):
    monkeypatch.setenv("REQUEST_RETRY_BACKOFF", "0")
    transport.side_effect = [httpx.ReadTimeout(""), httpx.Response(200, content=b"ok")]
    assert asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15)) == b"ok"
    assert transport.call_count == 2
    asyncio.sleep.assert_not_awaited()


def test_partial_read_and_429_retry_with_exponential_backoff(transport):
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
    assert asyncio.sleep.await_args_list == [call(0.2), call(0.4)]


def test_404_is_not_retried(transport):
    transport.return_value = httpx.Response(404)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15))
    assert exc.value.response.status_code == 404
    transport.assert_called_once()
    asyncio.sleep.assert_not_awaited()
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


@pytest.mark.parametrize("during_sleep", [False, True], ids=["before-backoff", "during-backoff"])
def test_disconnect_stops_retry(transport, during_sleep):
    transport.side_effect = [httpx.Response(503), httpx.Response(404)]
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=not during_sleep))

    def disconnect(delay):
        request.is_disconnected.return_value = True

    asyncio.sleep.side_effect = disconnect
    with pytest.raises(ClientDisconnected) as exc:
        asyncio.run(multimodal_utils.fetch_resource(URL, request, timeout=15))
    assert "example.com" not in exc.value.reason and "fake-secret" not in exc.value.reason
    transport.assert_called_once()
    assert asyncio.sleep.await_args_list == ([call(0.2)] if during_sleep else [])
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


def test_disconnect_during_download_closes_response(transport):
    response = httpx.Response(200, stream=httpx.ByteStream(b"partial"))
    transport.return_value = response
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
    with pytest.raises(ClientDisconnected) as exc:
        asyncio.run(multimodal_utils.fetch_resource(URL, request, timeout=15))
    assert "example.com" not in exc.value.reason and "fake-secret" not in exc.value.reason
    assert response.is_closed
    transport.assert_called_once()
    assert multimodal_utils.URL_RESOURCE_POOL.get(URL, None) is None


@pytest.mark.parametrize("retries, attempts", [("-1", 1), ("0", 1), ("2", 3)])
def test_retry_limit_propagates_last_error_without_caching(transport, monkeypatch, retries, attempts):
    monkeypatch.setenv("REQUEST_RETRIES", retries)
    errors = [httpx.ReadTimeout("") for _ in range(attempts)]
    transport.side_effect = errors
    with pytest.raises(httpx.ReadTimeout) as exc:
        asyncio.run(multimodal_utils.fetch_resource(URL, None, timeout=15))
    assert exc.value is errors[-1]
    assert transport.call_count == attempts
    assert asyncio.sleep.await_count == attempts - 1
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
@pytest.mark.parametrize("error", ["ReadTimeout", "HTTPStatusError"])
def test_preload_reports_error_type_without_signed_url(transport, item_type, error):
    if error == "ReadTimeout":
        transport.side_effect = httpx.ReadTimeout("")
    else:
        transport.return_value = httpx.Response(404)
    with pytest.raises(ValueError, match=error) as exc:
        asyncio.run(item_type(type="url", data=URL).preload(None))
    assert "example.com" not in str(exc.value) and "fake-secret" not in str(exc.value)
