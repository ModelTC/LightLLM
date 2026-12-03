import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lightllm.server import build_prompt
from lightllm.server.httpserver_for_pd_master import prompt_processing


@pytest.mark.parametrize("mode", [None, "normal", "pd_master"])
def test_template_render_uses_the_configured_worker(mode, monkeypatch):
    monkeypatch.setattr(prompt_processing, "_use_pd_prompt_pool", False)
    if mode is not None:
        prompt_processing.configure_prompt_processing(mode)
    monkeypatch.setattr(build_prompt, "_render_prompt", lambda *_: threading.get_ident())
    render_thread = asyncio.run(build_prompt.build_prompt(None, None))
    assert (render_thread != threading.get_ident()) == (mode == "pd_master")


@pytest.mark.parametrize("unified", [True, False])
def test_prompt_executor_obeys_leaf_parent_and_mount_root_quotas(monkeypatch, tmp_path, unified):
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
    pool = prompt_processing.PDPromptPool(1)
    monkeypatch.setattr(prompt_processing, "time", SimpleNamespace(monotonic=lambda: 10))
    pool.pending = {"executing": 1, "buffered": 2, "excess": 9.5}
    assert not pool.backed_up()
    pool.pending["excess"] = 8
    assert pool.backed_up()
    del pool.pending["executing"]
    assert not pool.backed_up()


def test_cancelled_request_tracks_running_work_and_drops_queued_work():
    pool = prompt_processing.PDPromptPool(cpu_budget=1)
    release = threading.Event()
    queued_call = Mock()

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def hold_worker():
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=5)

        running = asyncio.create_task(pool.run(hold_worker))
        await asyncio.wait_for(started.wait(), timeout=2)
        queued = asyncio.create_task(pool.run(queued_call))
        await asyncio.sleep(0)
        assert len(pool.pending) == 2
        queued.cancel()
        running.cancel()
        for task in (queued, running):
            with pytest.raises(asyncio.CancelledError):
                await task
        assert len(pool.pending) == 1

    try:
        asyncio.run(run())
    finally:
        release.set()
        pool.executor.shutdown()
    queued_call.assert_not_called()
    assert not pool.pending
