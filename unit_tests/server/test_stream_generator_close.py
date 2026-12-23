import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from unittest.mock import AsyncMock, Mock

import pytest
import ujson as json

from lightllm.server import api_anthropic, api_lightllm, api_openai, api_responses, api_stream_obj, api_tgi
from lightllm.server.api_http import g_objs
from lightllm.server.api_models import ChatCompletionRequest, CompletionRequest
from lightllm.server.api_stream_obj import CustomStreamingResponse
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.utils.error_utils import ClientDisconnected, GenerationError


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

        body = backend_stream()
        response = CustomStreamingResponse(
            api_stream_obj.close_on_exit(body),
            media_type="text/event-stream",
        )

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


def test_stream_response_closes_outer_and_inner_on_cancel_before_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        api_stream_obj,
        "get_env_start_args",
        lambda: SimpleNamespace(disable_delay_response_start=False),
    )

    async def main() -> Tuple[int, int]:
        gate = asyncio.Event()
        inner = _TrackedStream(["source"])
        outer = _TrackedStream([b"first"], wait_event=gate)
        response = CustomStreamingResponse(api_stream_obj.close_on_exit(outer, inner), media_type="text/event-stream")
        task = asyncio.create_task(response.stream_response(_send_collector([])))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return outer.close_calls, inner.close_calls

    assert asyncio.run(main()) == (1, 1)


def test_close_on_exit_closes_inner_when_outer_fails() -> None:
    async def main() -> Tuple[List[bool], int]:
        outer_closed: List[bool] = []
        inner = _TrackedStream(["source"])

        async def outer():
            try:
                yield "first"
                raise RuntimeError("outer failed")
            finally:
                outer_closed.append(True)

        with pytest.raises(RuntimeError, match="outer failed"):
            async for _ in api_stream_obj.close_on_exit(outer(), inner):
                pass
        return outer_closed, inner.close_calls

    assert asyncio.run(main()) == ([True], 1)


def test_close_on_exit_closes_remaining_generators_when_close_fails() -> None:
    async def main() -> Tuple[int, int]:
        inner = _FailingCloseStream(["source"])
        other = _TrackedStream(["other"])

        async def outer():
            yield "first"

        with pytest.raises(RuntimeError, match="close failed"):
            async for _ in api_stream_obj.close_on_exit(outer(), inner, other):
                pass
        return inner.close_calls, other.close_calls

    assert asyncio.run(main()) == (1, 1)


@pytest.mark.parametrize("adapter", ["anthropic", "responses"])
def test_adapter_stream_closes_inner_once_on_early_exit(monkeypatch: pytest.MonkeyPatch, adapter: str) -> None:
    async def main() -> int:
        inner = _TrackedStream([_sse_chunk("hello"), _sse_chunk("world")])
        downstream = CustomStreamingResponse(inner, media_type="text/event-stream")
        response = await _adapter_response(monkeypatch=monkeypatch, adapter=adapter, downstream=downstream)
        assert await response.body_iterator.__anext__()
        await response.body_iterator.aclose()
        await response.body_iterator.aclose()
        return inner.close_calls

    assert asyncio.run(main()) == 1


@pytest.mark.parametrize("adapter", ["anthropic", "responses"])
def test_adapter_stream_closes_inner_once_on_normal_completion(monkeypatch: pytest.MonkeyPatch, adapter: str) -> None:
    async def main() -> int:
        inner = _TrackedStream([_sse_chunk("hello")])
        downstream = CustomStreamingResponse(inner, media_type="text/event-stream")
        response = await _adapter_response(monkeypatch=monkeypatch, adapter=adapter, downstream=downstream)
        assert [chunk async for chunk in response.body_iterator]
        await response.body_iterator.aclose()
        return inner.close_calls

    assert asyncio.run(main()) == 1


@pytest.mark.parametrize("adapter", ["anthropic", "responses"])
def test_adapter_stream_closes_inner_when_upstream_fails(monkeypatch: pytest.MonkeyPatch, adapter: str) -> None:
    class _FailingStream(_TrackedStream):
        async def __anext__(self) -> Any:
            raise RuntimeError("upstream failed")

    async def main() -> int:
        inner = _FailingStream()
        downstream = CustomStreamingResponse(inner, media_type="text/event-stream")
        response = await _adapter_response(monkeypatch=monkeypatch, adapter=adapter, downstream=downstream)
        with pytest.raises(RuntimeError, match="upstream failed"):
            async for _ in response.body_iterator:
                pass
        return inner.close_calls

    assert asyncio.run(main()) == 1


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


@pytest.mark.parametrize("endpoint", ["chat", "completions", "anthropic", "responses", "lightllm", "tgi"])
def test_real_endpoint_closes_backend_generator_on_send_disconnect(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    tracker = _make_backend_tracker()
    generate = _make_backend_generate(tracker, tokens=("hello", "world", "!"))
    messages: List[Dict[str, Any]] = []

    async def main() -> None:
        response = await _call_real_endpoint(monkeypatch=monkeypatch, endpoint=endpoint, generate=generate)
        with pytest.raises(ConnectionError, match="client disconnected"):
            await response.stream_response(
                _send_collector(
                    messages=messages,
                    fail_on_body=True,
                    fail_when=lambda: tracker["yielded"] >= 1,
                )
            )
        # Assert before asyncio.run() calls shutdown_asyncgens().
        assert tracker["yielded"] >= 1
        assert tracker["generator_exit"] == 1
        assert tracker["finally"] == 1
        assert tracker["cancelled"] == 0
        assert tracker["exceptions"] == 0

    asyncio.run(main())


@pytest.mark.parametrize("endpoint", ["chat", "completions", "anthropic", "responses", "lightllm", "tgi"])
def test_real_endpoint_closes_backend_generator_on_early_aclose(monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    tracker = _make_backend_tracker()
    generate = _make_backend_generate(tracker, tokens=("hello", "world", "!"))

    async def main() -> None:
        response = await _call_real_endpoint(monkeypatch=monkeypatch, endpoint=endpoint, generate=generate)
        while tracker["yielded"] < 1:
            assert await response.body_iterator.__anext__()
        await response.body_iterator.aclose()
        assert tracker["generator_exit"] == 1
        assert tracker["finally"] == 1
        await response.body_iterator.aclose()
        assert tracker["generator_exit"] == 1
        assert tracker["finally"] == 1

    asyncio.run(main())


@pytest.mark.parametrize("endpoint", ["chat", "completions", "anthropic", "responses", "lightllm", "tgi"])
def test_real_endpoint_closes_backend_generator_on_cancel_before_first_chunk(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    tracker = _make_backend_tracker()

    async def main() -> None:
        gate = asyncio.Event()
        generate = _make_backend_generate(tracker=tracker, tokens=("hello",), wait_event=gate)
        response = await _call_real_endpoint(monkeypatch=monkeypatch, endpoint=endpoint, generate=generate)
        task = asyncio.create_task(response.stream_response(_send_collector([])))
        while not gate._waiters:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tracker["cancelled"] == 1
        assert tracker["finally"] == 1
        assert tracker["yielded"] == 0

    asyncio.run(main())


@pytest.mark.parametrize("endpoint", ["chat", "completions", "anthropic", "responses", "lightllm", "tgi"])
def test_real_endpoint_closes_backend_generator_on_normal_completion(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    tracker = _make_backend_tracker()
    generate = _make_backend_generate(tracker, tokens=("hello", "world"))
    messages: List[Dict[str, Any]] = []

    async def main() -> None:
        response = await _call_real_endpoint(monkeypatch=monkeypatch, endpoint=endpoint, generate=generate)
        await response.stream_response(_send_collector(messages))
        assert messages[-1]["more_body"] is False
        assert tracker["yielded"] == 2
        assert tracker["generator_exit"] == 0
        assert tracker["finally"] == 1

    asyncio.run(main())


@pytest.mark.parametrize("endpoint", ["chat", "completions", "anthropic", "responses", "lightllm", "tgi"])
def test_real_endpoint_closes_backend_generator_on_upstream_error(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    tracker = _make_backend_tracker()
    generate = _make_backend_generate(
        tracker=tracker,
        tokens=("hello",),
        error=RuntimeError("boom"),
        error_after=0,
    )

    async def main() -> None:
        response = await _call_real_endpoint(monkeypatch=monkeypatch, endpoint=endpoint, generate=generate)
        with pytest.raises(RuntimeError, match="boom"):
            await response.stream_response(_send_collector([]))
        assert tracker["exceptions"] == 1
        assert tracker["finally"] == 1

    asyncio.run(main())


@pytest.mark.parametrize("endpoint", ["chat", "completions", "anthropic", "responses", "lightllm", "tgi"])
def test_real_endpoint_closes_backend_generator_on_client_disconnected(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    tracker = _make_backend_tracker()
    error = ClientDisconnected(group_request_id=1, reason="gone")
    generate = _make_backend_generate(
        tracker=tracker,
        tokens=("hello", "world"),
        error=error,
        error_after=1,
    )
    messages: List[Dict[str, Any]] = []

    async def main() -> None:
        response = await _call_real_endpoint(monkeypatch=monkeypatch, endpoint=endpoint, generate=generate)
        await response.stream_response(_send_collector(messages))
        assert messages[-1]["more_body"] is False
        assert tracker["exceptions"] == 1
        assert tracker["finally"] == 1

    asyncio.run(main())


@pytest.mark.parametrize("early_headers", [False, True])
def test_safe_stream_wrapper_closes_inner_once_and_preserves_error_semantics(
    monkeypatch: pytest.MonkeyPatch, early_headers: bool
) -> None:
    args = StartArgs(disable_delay_response_start=early_headers)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)

    class _FailingAfterNothing(_TrackedStream):
        async def __anext__(self) -> Any:
            raise GenerationError("gen failed")

    async def main() -> None:
        inner = _FailingAfterNothing()
        wrapper = api_openai._safe_stream_wrapper(inner)
        if early_headers:
            chunks = [chunk async for chunk in wrapper]
            assert len(chunks) == 2
            assert chunks[1] == "data: [DONE]\n\n"
        else:
            with pytest.raises(GenerationError, match="gen failed"):
                async for _ in wrapper:
                    pass
        assert inner.close_calls == 1
        await wrapper.aclose()
        assert inner.close_calls == 1

    asyncio.run(main())


def test_safe_stream_wrapper_closes_inner_once_on_early_exit() -> None:
    async def main() -> None:
        inner = _TrackedStream(["data: 1\n\n", "data: 2\n\n"])
        wrapper = api_openai._safe_stream_wrapper(inner)
        assert await wrapper.__anext__() == "data: 1\n\n"
        await wrapper.aclose()
        assert inner.close_calls == 1
        await wrapper.aclose()
        assert inner.close_calls == 1

    asyncio.run(main())


# --- 测试辅助类与函数 ---


class _TrackedStream:
    def __init__(self, items: Iterable[Any] = (), wait_event: Optional[asyncio.Event] = None) -> None:
        self._items = list(items)
        self._index = 0
        self._wait_event = wait_event
        self.close_calls = 0

    def __aiter__(self) -> "_TrackedStream":
        return self

    async def __anext__(self) -> Any:
        if self._index == 0 and self._wait_event is not None:
            await self._wait_event.wait()
        if self._index >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._index]
        self._index += 1
        return item

    async def aclose(self) -> None:
        self.close_calls += 1


class _FailingCloseStream(_TrackedStream):
    async def aclose(self) -> None:
        await super().aclose()
        raise RuntimeError("close failed")


class _FakeRequest:
    def __init__(self, body: Dict[str, Any]) -> None:
        self._body = body

    async def json(self) -> Dict[str, Any]:
        return self._body


def _send_collector(
    messages: List[Dict[str, Any]],
    fail_on_body: bool = False,
    fail_when: Optional[Callable[[], bool]] = None,
) -> Callable[[Dict[str, Any]], Any]:
    async def send(message: Dict[str, Any]) -> None:
        messages.append(message)
        if fail_on_body and message["type"] == "http.response.body" and message.get("more_body"):
            if fail_when is None or fail_when():
                raise ConnectionError("client disconnected")

    return send


def _sse_chunk(text: str) -> str:
    return f"data: {json.dumps({'choices': [{'delta': {'content': text}, 'finish_reason': 'stop'}]})}\n\n"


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


def _make_backend_tracker() -> Dict[str, int]:
    return {"yielded": 0, "generator_exit": 0, "cancelled": 0, "exceptions": 0, "finally": 0}


def _make_backend_generate(
    tracker: Dict[str, int],
    tokens: Tuple[str, ...] = ("hello", "world"),
    wait_event: Optional[asyncio.Event] = None,
    error: Optional[BaseException] = None,
    error_after: int = 0,
) -> Callable[..., Any]:
    async def generate(*_args: Any, **_kwargs: Any):
        try:
            for idx, text in enumerate(tokens):
                if idx == 0 and wait_event is not None:
                    await wait_event.wait()
                if error is not None and idx == error_after:
                    raise error
                tracker["yielded"] += 1
                is_last = idx == len(tokens) - 1
                finish_status = FinishStatus(FinishStatus.FINISHED_STOP if is_last else FinishStatus.NO_FINISH)
                metadata = {
                    "prompt_tokens": 2,
                    "prompt_cache_len": 0,
                    "id": idx + 1,
                    "logprob": -0.1,
                    "logprobs": [],
                    "count_output_tokens": idx + 1,
                }
                yield 0, text, metadata, finish_status
            if error is not None and error_after >= len(tokens):
                raise error
        except GeneratorExit:
            tracker["generator_exit"] += 1
            raise
        except asyncio.CancelledError:
            tracker["cancelled"] += 1
            raise
        except BaseException:
            tracker["exceptions"] += 1
            raise
        finally:
            tracker["finally"] += 1

    return generate


async def _call_real_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    generate: Callable[..., Any],
    early_headers: bool = False,
) -> Any:
    args = StartArgs(disable_delay_response_start=early_headers)
    manager = SimpleNamespace(tokenizer=Mock(), output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(g_objs, "args", args)
    monkeypatch.setattr(g_objs, "httpserver_manager", manager)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_stream_obj, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))

    def fake_init(self: SamplingParams, *_args: Any, **_kwargs: Any) -> None:
        self.best_of = 1

    monkeypatch.setattr(SamplingParams, "init", fake_init)
    monkeypatch.setattr(SamplingParams, "verify_cpu_async", AsyncMock())

    if endpoint == "chat":
        request = ChatCompletionRequest(model="test", messages=[{"role": "user", "content": "hi"}], stream=True)
        return await api_openai.chat_completions_impl(request, _FakeRequest({}))
    if endpoint == "completions":
        request = CompletionRequest(model="test", prompt="hi", stream=True)
        return await api_openai.completions_impl(request, _FakeRequest({}))
    if endpoint == "anthropic":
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
    if endpoint == "responses":
        request = _FakeRequest({"model": "test", "input": "hi", "stream": True})
        return await api_responses.responses_impl(request)
    if endpoint == "lightllm":
        request = _FakeRequest({"inputs": "hi", "parameters": {"max_new_tokens": 4}})
        return await api_lightllm.lightllm_generate_stream(request, manager)
    if endpoint == "tgi":
        request = _FakeRequest({"inputs": "hi", "parameters": {"max_new_tokens": 4}})
        return await api_tgi.tgi_generate_stream_impl(request, manager)
    raise AssertionError(f"Unknown endpoint: {endpoint}")
