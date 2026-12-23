import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional

import pytest
import ujson as json

from lightllm.server import api_anthropic, api_openai, api_responses, api_stream_obj
from lightllm.server.api_stream_obj import CustomStreamingResponse


@pytest.mark.parametrize("disable_delay_response_start", [False, True])
def test_stream_response_closes_body_iterator_when_send_raises(
    monkeypatch: pytest.MonkeyPatch, disable_delay_response_start: bool
) -> None:
    monkeypatch.setattr(
        api_stream_obj,
        "get_env_start_args",
        lambda: SimpleNamespace(disable_delay_response_start=disable_delay_response_start),
    )
    body = _TrackedStream([b"first", b"second"])
    response = CustomStreamingResponse(body, media_type="text/event-stream")
    messages: List[Dict[str, Any]] = []

    with pytest.raises(ConnectionError, match="client disconnected"):
        asyncio.run(response.stream_response(_send_collector(messages=messages, fail_on_body=True)))
    assert body.close_calls == 1


@pytest.mark.parametrize("disable_delay_response_start", [False, True])
def test_stream_response_shields_aclose_on_starlette_disconnect(
    monkeypatch: pytest.MonkeyPatch, disable_delay_response_start: bool
) -> None:
    monkeypatch.setattr(
        api_stream_obj,
        "get_env_start_args",
        lambda: SimpleNamespace(disable_delay_response_start=disable_delay_response_start),
    )

    async def main() -> List[str]:
        events: List[str] = []
        send_entered = asyncio.Event()
        send_block = asyncio.Event()

        async def child() -> None:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                events.append("child_cancelled")
                await asyncio.sleep(0)
                events.append("child_cleanup_done")
                raise

        async def backend_stream():
            task = asyncio.create_task(child())
            try:
                yield b"first"
                await asyncio.sleep(10)
            finally:
                events.append("backend_finally_enter")
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                events.append("backend_gather_done")

        response = CustomStreamingResponse(backend_stream(), media_type="text/event-stream")

        async def receive() -> Dict[str, Any]:
            await send_entered.wait()
            events.append("http_disconnect")
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("more_body"):
                send_entered.set()
                await send_block.wait()

        await asyncio.wait_for(response(scope={}, receive=receive, send=send), timeout=5.0)
        return events

    assert asyncio.run(main()) == [
        "http_disconnect",
        "backend_finally_enter",
        "child_cancelled",
        "child_cleanup_done",
        "backend_gather_done",
    ]


def test_stream_response_accepts_body_iterator_without_aclose(monkeypatch: pytest.MonkeyPatch) -> None:
    class _PlainStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_PlainStream":
            return self

        async def __anext__(self) -> bytes:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return b"chunk"

    monkeypatch.setattr(
        api_stream_obj,
        "get_env_start_args",
        lambda: SimpleNamespace(disable_delay_response_start=False),
    )
    response = CustomStreamingResponse(_PlainStream(), media_type="text/event-stream")
    messages: List[Dict[str, Any]] = []

    asyncio.run(response.stream_response(_send_collector(messages)))
    assert messages[-1]["more_body"] is False


@pytest.mark.parametrize("adapter", ["anthropic", "responses"])
def test_adapter_closes_source_immediately_on_sse_error_event(monkeypatch: pytest.MonkeyPatch, adapter: str) -> None:
    async def main() -> int:
        error_chunk = f"data: {json.dumps({'error': {'message': 'boom', 'type': 'server_error'}})}\n\n"
        source = _TrackedStream([error_chunk, "data: [DONE]\n\n"])
        downstream = CustomStreamingResponse(source, media_type="text/event-stream")
        response = await _adapter_response(monkeypatch=monkeypatch, adapter=adapter, downstream=downstream)
        async for chunk in response.body_iterator:
            if b"event: error\n" in chunk or b"event: response.failed\n" in chunk:
                # Stop reading immediately without draining past the error event.
                break
        return source.close_calls

    assert asyncio.run(main()) == 1


@pytest.mark.parametrize("adapter", ["anthropic", "responses"])
def test_adapter_accepts_source_without_aclose_on_sse_error_event(
    monkeypatch: pytest.MonkeyPatch, adapter: str
) -> None:
    class _PlainErrorStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_PlainErrorStream":
            return self

        async def __anext__(self) -> str:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return f"data: {json.dumps({'error': {'message': 'boom', 'type': 'server_error'}})}\n\n"

    async def main() -> List[bytes]:
        downstream = CustomStreamingResponse(_PlainErrorStream(), media_type="text/event-stream")
        response = await _adapter_response(monkeypatch=monkeypatch, adapter=adapter, downstream=downstream)
        return [chunk async for chunk in response.body_iterator]

    chunks = asyncio.run(main())
    assert any(b"error" in chunk or b"response.failed" in chunk for chunk in chunks)


# --- 测试辅助类与函数 ---


class _TrackedStream:
    def __init__(self, items: Iterable[Any] = ()) -> None:
        self._items = list(items)
        self._index = 0
        self.close_calls = 0

    def __aiter__(self) -> "_TrackedStream":
        return self

    async def __anext__(self) -> Any:
        if self._index >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._index]
        self._index += 1
        return item

    async def aclose(self) -> None:
        self.close_calls += 1


class _FakeRequest:
    def __init__(self, body: Dict[str, Any]) -> None:
        self._body = body

    async def json(self) -> Dict[str, Any]:
        return self._body


def _send_collector(
    messages: List[Dict[str, Any]],
    fail_on_body: bool = False,
) -> Callable[[Dict[str, Any]], Any]:
    async def send(message: Dict[str, Any]) -> None:
        messages.append(message)
        if fail_on_body and message["type"] == "http.response.body" and message.get("more_body"):
            raise ConnectionError("client disconnected")

    return send


async def _adapter_response(
    monkeypatch: pytest.MonkeyPatch,
    adapter: str,
    downstream: CustomStreamingResponse,
) -> Any:
    async def fake_chat_completions_impl(*_args: Any, **_kwargs: Any) -> CustomStreamingResponse:
        return downstream

    monkeypatch.setattr(api_openai, "chat_completions_impl", fake_chat_completions_impl)
    if adapter == "anthropic":
        monkeypatch.setattr(
            api_anthropic,
            "_anthropic_to_chat_request",
            lambda _body: (
                {"model": "test", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                {},
            ),
        )
        request = _FakeRequest({"model": "test", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        return await api_anthropic.anthropic_messages_impl(request)
    request = _FakeRequest({"model": "test", "input": "hi", "stream": True})
    return await api_responses.responses_impl(request)
