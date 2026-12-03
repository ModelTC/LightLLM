import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lightllm.server import api_http, build_prompt


@pytest.mark.parametrize("finish", ["complete", "cancel", "error"])
def test_admission_covers_the_entire_response_and_releases_capacity(monkeypatch, finish):
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def app(scope, receive, send):
            if scope["path"] == "/health":
                return
            await receive()
            started.set()
            await release.wait()
            if finish == "error":
                raise ValueError("failed")

        gate = api_http._PDRequestAdmission(app)
        monkeypatch.setattr(
            api_http,
            "g_objs",
            SimpleNamespace(args=SimpleNamespace(run_mode="pd_master", running_max_req_size=1), metric_client=Mock()),
        )
        chat = dict(type="http", method="POST", path="/v1/chat/completions")
        task = asyncio.create_task(gate(chat, AsyncMock(), AsyncMock()))
        await asyncio.wait_for(started.wait(), 1)
        incoming = AsyncMock(side_effect=[dict(type="http.request", more_body=True), dict(type="http.request")])
        send = AsyncMock()
        await gate(chat, incoming, send)
        assert incoming.await_count == 2
        assert send.await_args_list[0].args[0]["status"] == 429
        assert json.loads(send.await_args_list[1].args[0]["body"])["error"]["type"] == "RateLimitError"
        await gate(dict(chat, method="GET", path="/health"), incoming, send)
        if finish == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif finish == "error":
            release.set()
            with pytest.raises(ValueError):
                await task
        else:
            release.set()
            await task
        assert gate.in_flight == 0

    asyncio.run(run())


def test_pd_template_render_runs_outside_the_event_loop(monkeypatch):
    monkeypatch.setattr(build_prompt, "_pd_master", True)
    monkeypatch.setattr(build_prompt, "_render_prompt", lambda *_: threading.get_ident())
    assert asyncio.run(build_prompt.build_prompt(None, None)) != threading.get_ident()


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_http1_rejected_tokens_upload_finishes_before_429(monkeypatch, method):
    gate = api_http._PDRequestAdmission(AsyncMock())
    gate.in_flight = 1
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(args=SimpleNamespace(run_mode="pd_master", running_max_req_size=1), metric_client=Mock()),
    )
    body = json.dumps({"text": "a" * (65536 - len('{"text": ""}'))}).encode()
    remaining = [
        {"type": "http.request", "body": body[i : i + 4096], "more_body": i + 4096 < len(body)}
        for i in range(0, len(body), 4096)
    ]

    async def receive():
        return remaining.pop(0)

    sent = []

    async def send(message):
        sent.append(message["type"])
        assert not remaining
        if message["type"] == "http.response.start":
            assert message["status"] == 429
        else:
            assert json.loads(message["body"])["error"]["type"] == "RateLimitError"

    asyncio.run(gate(dict(type="http", http_version="1.1", path="/tokens", method=method), receive, send))
    assert sent == ["http.response.start", "http.response.body"]
    gate.app.assert_not_awaited()


@pytest.mark.parametrize("last", [{"type": "http.disconnect"}, {"type": "http.request", "more_body": False}])
def test_http2_rejection_releases_input_queue_and_sibling_before_upload_finishes(monkeypatch, last):
    async def run():
        gate = api_http._PDRequestAdmission(AsyncMock())
        gate.in_flight = 1
        monkeypatch.setattr(
            api_http,
            "g_objs",
            SimpleNamespace(args=SimpleNamespace(run_mode="pd_master", running_max_req_size=1), metric_client=Mock()),
        )
        queue = asyncio.Queue(maxsize=1)
        chunk = {"type": "http.request", "body": b"part", "more_body": True}
        queue.put_nowait(chunk)
        replied = asyncio.Event()
        sibling_done = asyncio.Event()
        scope = dict(type="http", http_version="2", method="POST", path="/tokens")

        async def deliver():
            # A single connection reader must deliver this chunk before it can
            # dispatch the next stream. The rejected upload is still open.
            await queue.put(chunk)
            await gate(dict(scope, method="GET", path="/liveness"), AsyncMock(), AsyncMock())
            sibling_done.set()
            await replied.wait()
            await queue.put(last)

        async def send(message):
            if message["type"] == "http.response.start":
                assert message["status"] == 429
            else:
                assert json.loads(message["body"])["error"]["type"] == "RateLimitError"
                replied.set()
                await sibling_done.wait()

        await asyncio.gather(deliver(), gate(scope, queue.get, send))
        assert replied.is_set() and queue.empty()
        gate.app.assert_awaited_once()
        assert gate.app.await_args.args[0]["path"] == "/liveness"
        assert gate.in_flight == 1

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_http1_client_disconnect_while_shedding_returns_without_response(monkeypatch, method):
    gate = api_http._PDRequestAdmission(AsyncMock())
    gate.in_flight = 1
    monkeypatch.setattr(
        api_http, "g_objs", SimpleNamespace(args=SimpleNamespace(run_mode="pd_master", running_max_req_size=1))
    )
    send = AsyncMock()
    receive = AsyncMock(return_value={"type": "http.disconnect"})
    asyncio.run(gate(dict(type="http", path="/tokens", method=method), receive, send))
    gate.app.assert_not_awaited()
    send.assert_not_awaited()
    assert gate.in_flight == 1


def test_anthropic_overload_keeps_native_error_and_counts_it_once(monkeypatch):
    gate = api_http._PDRequestAdmission(AsyncMock())
    gate.in_flight = 1
    metric_client = Mock()
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(
            args=SimpleNamespace(run_mode="pd_master", running_max_req_size=1), metric_client=metric_client
        ),
    )
    send = AsyncMock()
    receive = AsyncMock(return_value={"type": "http.request"})
    asyncio.run(gate(dict(type="http", path="/v1/messages", method="POST"), receive, send))
    assert send.await_args_list[0].args[0]["status"] == 429
    body = json.loads(send.await_args_list[1].args[0]["body"])
    assert body["type"] == "error" and body["error"]["type"] == "rate_limit_error"
    metric_client.counter_inc.assert_called_once_with("lightllm_request_failure")


@pytest.mark.parametrize("unified", [True, False])
def test_prompt_executor_obeys_leaf_parent_and_mount_root_quotas(monkeypatch, tmp_path, unified):
    from lightllm.server.httpserver_for_pd_master import prompt_processing

    monkeypatch.setattr(prompt_processing.os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    membership = tmp_path / "membership"
    membership.write_text("0::/pod/server\n" if unified else "2:cpu,cpuacct:/pod/server\n")
    mount = tmp_path if unified else tmp_path / "cpu"
    leaf = mount / "pod" / "server"
    leaf.mkdir(parents=True)

    def set_quota(directory, value):
        if unified:
            (directory / "cpu.max").write_text(f"{value} 100000")
        else:
            (directory / "cpu.cfs_quota_us").write_text(str(value))
            (directory / "cpu.cfs_period_us").write_text("100000")

    set_quota(leaf, "max" if unified else -1)
    assert prompt_processing._cpu_budget(tmp_path, membership) == 16
    set_quota(mount / "pod", 300000)
    assert prompt_processing._cpu_budget(tmp_path, membership) == 3
    set_quota(leaf, 7500)
    assert prompt_processing._cpu_budget(tmp_path, membership) == 0.075
    leaf.rename(mount / "pod" / "hidden")
    set_quota(mount, 5000)
    assert prompt_processing._cpu_budget(tmp_path, membership) == 0.05


def test_preprocessing_backpressure_ignores_bursts_and_clears_after_drain(monkeypatch):
    from lightllm.server.httpserver_for_pd_master import prompt_processing

    pool = prompt_processing.PDPromptPool(1)
    monkeypatch.setattr(prompt_processing, "time", SimpleNamespace(monotonic=lambda: 10))
    pool.pending = {"executing": 1, "buffered": 2, "excess": 9.5}
    assert not pool.backed_up()
    pool.pending["excess"] = 8
    assert pool.backed_up()
    del pool.pending["executing"]
    assert not pool.backed_up()


def test_backed_up_prompt_pool_rejects_before_dispatch(monkeypatch):
    gate = api_http._PDRequestAdmission(AsyncMock())
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(args=SimpleNamespace(run_mode="pd_master", running_max_req_size=128), metric_client=Mock()),
    )
    monkeypatch.setattr(api_http, "get_pd_prompt_pool", lambda: SimpleNamespace(backed_up=lambda: True, subcore=True))
    send = AsyncMock()
    asyncio.run(
        gate(
            dict(type="http", method="POST", path="/v1/completions"),
            AsyncMock(return_value={"type": "http.request"}),
            send,
        )
    )
    assert send.await_args_list[0].args[0]["status"] == 429
    gate.app.assert_not_awaited()


@pytest.mark.parametrize("delayed", [False, True])
def test_full_cpu_worker_sheds_backlog_only_when_scheduling_is_delayed(monkeypatch, delayed):
    app, send = AsyncMock(), AsyncMock()
    gate = api_http._PDRequestAdmission(app)
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(
            args=SimpleNamespace(run_mode="pd_master", running_max_req_size=128),
            metric_client=Mock(),
            pd_heartbeat_monitor=SimpleNamespace(recently_delayed=lambda: delayed),
        ),
    )
    monkeypatch.setattr(api_http, "get_pd_prompt_pool", lambda: SimpleNamespace(backed_up=lambda: True, subcore=False))
    asyncio.run(
        gate(
            dict(type="http", method="POST", path="/v1/completions"),
            AsyncMock(return_value={"type": "http.request"}),
            send,
        )
    )
    assert app.await_count == int(not delayed)
    if delayed:
        assert send.await_args_list[0].args[0]["status"] == 429
