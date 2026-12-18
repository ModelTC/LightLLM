"""CPU-only PD Master memory/lifetime tests; no network or model required."""

import asyncio
import base64
import pickle
from contextlib import asynccontextmanager
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from lightllm.server import multimodal_params as mm
from lightllm.server.core.objs import SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster as Master
from lightllm.utils import multimodal_utils as utils
from lightllm.utils.error_utils import InvalidRequestError


@pytest.fixture(autouse=True)
def config(monkeypatch):
    args = SimpleNamespace(
        cache_capacity=256, disable_vision=False, disable_audio=False, disable_image_resize=True,
        max_image_pixels=1024, enable_multimodal_url_cache=False,
    )
    monkeypatch.setattr(utils, "get_env_start_args", lambda: args)
    monkeypatch.setattr(mm, "get_env_start_args", lambda: args)
    return args


def picture(color="red"):
    buf = BytesIO()
    Image.new("RGB", (3, 4), color).save(buf, "PNG")
    return buf.getvalue()


def images(count=1):
    data = base64.b64encode(picture()).decode()
    return mm.MultimodalParams(images=[dict(type="base64", data=data)] * count)


def worker(media):
    manager = Master.__new__(Master)
    manager._active_media = {id(media): media}
    manager._media_slots = asyncio.Semaphore(1)
    manager._media_owners = set()
    manager._replay_digests = {}
    manager._media_bytes_peak = manager._media_bytes_total = 0
    return manager


def test_item_and_aggregate_limits(monkeypatch):
    size = len(picture())
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_MAX_BYTES", str(size))
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES", str(size * 2 - 1))
    media = images(2)
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(media.verify_and_preload(None))
    assert media.preloaded_bytes() == 0
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES", str(size * 2))
    asyncio.run(media.verify_and_preload(None))
    assert media.preloaded_bytes() == 2 * size
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_MAX_BYTES", str(size - 1))
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(images().verify_and_preload(None))


def test_pixel_limit_before_load(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_MAX_DECODE_PIXELS", "11")
    with pytest.raises(ValueError, match="pixel limit"):
        asyncio.run(images().verify_and_preload(None))


@pytest.mark.parametrize("declared", [None, "12", "1"])
def test_stream_limit_and_close(monkeypatch, declared):
    closed = []
    consumed = []

    async def chunks(chunk_size):
        for data in [b"ab", b"cd", b"ef"]:
            consumed.append(data)
            yield data

    @asynccontextmanager
    async def stream(*args, **kwargs):
        try:
            yield SimpleNamespace(headers={"content-length": declared}, raise_for_status=lambda: None, aiter_bytes=chunks)
        finally:
            closed.append(True)

    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_MAX_BYTES", "3")
    monkeypatch.setattr(utils, "_get_xhttp_client", lambda proxy: SimpleNamespace(stream=stream))
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(utils.fetch_resource("test", None, 1))
    assert closed == [True]
    assert len(consumed) == (0 if declared == "12" else 2)


def test_pool_accounting_and_cache_hit_budget(config, monkeypatch):
    config.enable_multimodal_url_cache = True
    pool = utils.UrlResourcePool(maxsize=10, max_bytes=5, ttl_seconds=2)
    monkeypatch.setattr(utils, "URL_RESOURCE_POOL", pool)
    now = [100.0]
    monkeypatch.setattr(utils, "time", SimpleNamespace(monotonic=lambda: now[0]))
    pool.put("a", None, b"aa")
    pool.put("b", None, b"abc")
    pool.put("b", None, b"abcd")
    assert pool.total_bytes == 4 and pool.get("a", None) is None
    with pytest.raises(ValueError, match="request limit"):
        asyncio.run(utils.fetch_resource("b", None, 1, byte_budget=mm._RequestByteBudget(3)))
    now[0] += 3
    assert pool.get("b", None) is None and pool.total_bytes == 0


def test_concurrency_shared_across_requests(monkeypatch):
    active = peak = 0

    async def preload(self, request, *, byte_budget):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1

    async def run():
        await asyncio.gather(*(images(6).verify_and_preload(None) for _ in range(4)))

    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_MAX_CONCURRENT_FETCHES", "2")
    monkeypatch.setattr(mm.ImageItem, "preload", preload)
    asyncio.run(run())
    assert peak == 2 and active == 0


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_or_failure_drains_siblings(cancel, monkeypatch):
    media = images(3)
    exited = []

    async def run():
        started = asyncio.Event()

        async def preload(self, request, *, byte_budget):
            self._preload_data = b"held"
            try:
                if self is media.images[0]:
                    await started.wait()
                    if not cancel:
                        raise ValueError("download failed")
                started.set()
                await asyncio.Event().wait()
            finally:
                exited.append(self)

        monkeypatch.setattr(mm.ImageItem, "preload", preload)
        task = asyncio.create_task(media.verify_and_preload(None))
        await started.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else ValueError):
            await task
        assert len(exited) == 3
        assert not media.preloaded_bytes()

    asyncio.run(run())


def test_prefill_sends_original_and_releases_before_decode():
    async def run():
        media = images()
        master = worker(media)
        await master._load_media(media, None)
        master._replay_digests[id(media)] = master._media_digest(media)
        node = SimpleNamespace(send_control_message=AsyncMock())
        for _ in range(2):
            await master._send_prefill(node, "input", None, media, None)
            _, (_, _, received) = pickle.loads(node.send_control_message.await_args.args[0])
            assert received.images[0].read() == picture()
            assert media.preloaded_bytes() == 0
        assert master._media_bytes_peak == len(picture())
        assert master._media_bytes_total == len(picture()) * 2
        media.images[0]._data = base64.b64encode(picture("blue")).decode()
        with pytest.raises(InvalidRequestError, match="changed"):
            await master._send_prefill(node, "input", None, media, None)
        assert not media.preloaded_bytes()
        assert node.send_control_message.await_count == 2

    asyncio.run(run())


def test_shared_choices_release_at_request_close():
    async def run():
        media = images()
        master = worker(media)
        master._active_media.clear()
        master.running_request_count = 0
        master.args = SimpleNamespace(running_max_req_size=1)
        node = SimpleNamespace(send_control_message=AsyncMock())

        async def generate(*args):
            await master._load_media(media, None)
            for _ in range(2):
                await master._send_prefill(node, "input", None, media, None)
                assert media.preloaded_bytes() == len(picture())
            yield True

        master._generate_choices = generate
        stream = master._generate("input", None, media, None)
        assert await anext(stream)
        await stream.aclose()
        assert not master._active_media and not media.preloaded_bytes() and not master.running_request_count
        assert not master._media_slots.locked()

    asyncio.run(run())


def test_decode_send_failure_releases_prompt_ids():
    async def run():
        master = worker(None)
        master.args = SimpleNamespace(pd_node_id=1, pd_decode_allocation_policy="early")
        master.req_id_to_out_inf = {}
        master.next_pd_handshake_metric_time = 0
        params = SamplingParams()
        params.group_request_id = 128
        params.max_new_tokens = 3

        async def send_p(payload):
            event = master.req_id_to_out_inf[128].prefill_prompt_ids_event
            event.prompt_ids = [3, 2**32]
            event.set()

        async def send_d(payload):
            assert pickle.loads(payload)[1][0] == [3, 2**32]
            raise RuntimeError("transport failed")

        stream = master.fetch_pd_stream(
            SimpleNamespace(send_control_message=send_p), SimpleNamespace(send_control_message=send_d),
            "input", params, mm.MultimodalParams(), SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        )
        with pytest.raises(RuntimeError, match="transport failed"):
            await anext(stream)
        assert master.req_id_to_out_inf[128].prefill_prompt_ids_event.prompt_ids is None

    asyncio.run(run())


def test_completed_media_keeps_slot_until_send_or_cancel():
    async def run():
        first, other = images(), images()
        master = worker(first)
        master._active_media[id(other)] = other
        await master._load_media(first, None)
        pending = asyncio.create_task(master._load_media(other, None))
        await asyncio.sleep(0)
        assert not pending.done() and not other.preloaded_bytes()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        master._release_media(other)
        assert master._media_slots.locked()
        master._release_media(first)
        assert not master._media_slots.locked()
        await master._load_media(other, None)
        master._replay_digests[id(other)] = master._media_digest(other)
        node = SimpleNamespace(send_control_message=AsyncMock(side_effect=RuntimeError("send failed")))
        with pytest.raises(RuntimeError, match="send failed"):
            await master._send_prefill(node, "input", None, other, None)
        assert not master._media_slots.locked()
        assert not master._media_owners and not other.preloaded_bytes()

    asyncio.run(run())
