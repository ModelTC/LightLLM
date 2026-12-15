import pytest

from lightllm.server.api_models import ChatCompletionRequest
from lightllm.server.api_openai import _build_multimodal_params


def _request(part: dict) -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[{"role": "user", "content": [part]}])


def _image(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _audio(url: str) -> dict:
    return {"type": "audio_url", "audio_url": {"url": url}}


def test_base64_data_urls_are_collected():
    params = _build_multimodal_params(_request(_image("data:image/png;base64,AAAA")))
    assert [item.to_origin_dict() for item in params.images] == [{"type": "base64", "data": "AAAA"}]
    params = _build_multimodal_params(_request(_audio("data:audio/wav;base64,BBBB")))
    assert [item.to_origin_dict() for item in params.audios] == [{"type": "base64", "data": "BBBB"}]


@pytest.mark.parametrize(
    "part, message",
    [
        (_image("data:image/png,AAAA"), "Unrecognized image input"),
        (_image("data:image"), "Unrecognized image input"),
        (_audio("data:audio/wav,BBBB"), "Unrecognized audio input"),
        (_audio("data:audio"), "Unrecognized audio input"),
    ],
)
def test_data_url_without_base64_marker_is_a_value_error(part, message):
    # The route turns ValueError into HTTP 400; any other exception becomes a 500.
    with pytest.raises(ValueError, match=message):
        _build_multimodal_params(_request(part))
