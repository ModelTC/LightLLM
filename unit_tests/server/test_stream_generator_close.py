import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List

import pytest

from lightllm.server import api_stream_obj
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


def _send_collector(
    messages: List[Dict[str, Any]],
    fail_on_body: bool = False,
) -> Callable[[Dict[str, Any]], Any]:
    async def send(message: Dict[str, Any]) -> None:
        messages.append(message)
        if fail_on_body and message["type"] == "http.response.body" and message.get("more_body"):
            raise ConnectionError("client disconnected")

    return send
