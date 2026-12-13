import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from lightllm.server import api_http, api_openai
from lightllm.server.api_models import ChatCompletionRequest


@pytest.mark.parametrize(
    "endpoint",
    ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"],
)
def test_api_rejects_local_image_urls(endpoint, monkeypatch):
    monkeypatch.setattr(api_http, "get_env_start_args", lambda: SimpleNamespace(run_mode="normal"))
    monkeypatch.setattr(api_http.g_objs, "metric_client", Mock())
    open_file = Mock(side_effect=AssertionError("Image URL must not open a local file"))
    monkeypatch.setattr(api_openai, "open", open_file, raising=False)

    image_url = "file:///unused.png"
    payload = {"model": "test-model"}
    if endpoint == "/v1/responses":
        payload["input"] = [{"role": "user", "content": [{"type": "input_image", "image_url": image_url}]}]
    elif endpoint.startswith("/v1/messages"):
        pytest.importorskip("litellm")
        payload["messages"] = [
            {"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": image_url}}]}
        ]
        if endpoint == "/v1/messages":
            payload["max_tokens"] = 1
    else:
        payload["messages"] = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}}]}]

    async def post():
        transport = httpx.ASGITransport(app=api_http.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(endpoint, json=payload)

    response = asyncio.run(post())
    open_file.assert_not_called()
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Image input must be an HTTP(S) URL or a base64 image data URL."


@pytest.mark.parametrize(
    ("url", "image_type", "data"),
    [
        ("http://example.com/image.png", "url", "http://example.com/image.png"),
        ("https://example.com/image.png", "url", "https://example.com/image.png"),
        ("data:image/png;base64,aW1hZ2U=", "base64", "aW1hZ2U="),
    ],
)
def test_build_multimodal_params_preserves_supported_image_inputs(url, image_type, data):
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}],
    )

    (image,) = api_openai._build_multimodal_params(request).images

    assert (image._type, image._data) == (image_type, data)
