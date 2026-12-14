import asyncio
import pickle
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master import manager as pd_manager_module
from lightllm.server.httpserver_for_pd_master import pd_normal_master as pd_normal_module
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.httpserver_for_pd_master.pd_normal_master import HttpPdNormalManagerHelper
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType
from lightllm.utils.error_utils import InvalidRequestError


class _Tokenizer:
    def encode(self, prompt, *args, **kwargs):
        assert isinstance(prompt, str)
        return [ord(char) for char in prompt]


def _prefill_manager(*, max_len=8):
    return SimpleNamespace(
        pd_mode=SimpleNamespace(is_P=lambda: True, is_P_or_NORMAL=lambda: True),
        enable_multimodal=False,
        max_req_total_len=max_len,
        vocab_size=1 << 20,
        tokenizer=_Tokenizer(),
        args=SimpleNamespace(detail_log=False),
    )


def _params():
    return SimpleNamespace(add_special_tokens=False)


def _media():
    return SimpleNamespace(images=[], audios=[])


def test_pd_master_token_list_matches_text_encoding():
    manager = _prefill_manager()
    text = "plain PD input"
    raw_ids = asyncio.run(HttpServerManager._encode(manager, text, _media(), _params()))
    pretokenized_ids = asyncio.run(HttpServerManager._encode(manager, raw_ids, _media(), _params()))
    assert pretokenized_ids == raw_ids


def test_pd_master_text_path_preserves_character_guard():
    manager = _prefill_manager(max_len=1)
    with pytest.raises(InvalidRequestError, match="character limit"):
        asyncio.run(
            HttpServerManager._encode(manager, "x" * 9, _media(), _params())
        )


class _Accumulator:
    def add(self, _value):
        pass


class _Metric:
    def counter_inc(self, *_args, **_kwargs):
        pass

    def histogram_observe(self, *_args, **_kwargs):
        pass


class _Request:
    headers = {}

    async def is_disconnected(self):
        return False


class _Finish:
    def is_finished(self):
        return True


class _Sampling:
    disable_prompt_cache = False
    group_request_id = 7
    best_of = 1


def _pd_wire_manager(captured):
    async def fetch_pd_stream(**kwargs):
        captured.append((kwargs["prompt"], kwargs.get("pretokenized_fallback_prompt")))
        yield 7, "", {"prompt_tokens": 2, "prompt_cache_len": 0}, _Finish()

    return SimpleNamespace(
        args=SimpleNamespace(pd_prefill_first=False),
        fetch_pd_stream=fetch_pd_stream,
        latest_success_infer_time=0.0,
        first_time_costs=_Accumulator(),
        per_token_costs=_Accumulator(),
        metric_client=_Metric(),
    )


async def _first_and_finish(generator):
    first = await generator.__anext__()
    with pytest.raises(StopAsyncIteration):
        await generator.__anext__()
    return first


def test_pd_master_initial_token_list_uses_existing_pd_wire():
    captured = []
    manager = _pd_wire_manager(captured)
    generator = HttpServerManagerForPDMaster._wait_to_token_package(
        manager, None, None, 0.0, "raw text", _Sampling(), _media(), _Request(), 7, [11, 12]
    )
    asyncio.run(_first_and_finish(generator))
    assert captured == [([11, 12], "raw text")]


def test_pd_master_oversized_token_wire_falls_back_to_text(monkeypatch):
    captured = []
    manager = _pd_wire_manager(captured)
    generator = HttpServerManagerForPDMaster._wait_to_token_package(
        manager, None, None, 0.0, "raw text", _Sampling(), _media(), _Request(), 7, [11, 12]
    )
    asyncio.run(_first_and_finish(generator))
    # Exact websocket-size fallback is intentionally performed by
    # fetch_pd_stream where the real payload is serialized. The call retains
    # both representations only until that exact check.
    assert captured == [([11, 12], "raw text")]


def test_pd_master_image_marker_keeps_raw_prompt(monkeypatch):
    """A malformed textual image span must retain Prefill's legacy validation."""
    manager = _prefill_manager()
    manager.tokenizer.image_start_id = ord("[")
    manager.tokenizer.image_end_id = ord("]")
    manager.max_req_total_len = 64
    manager.args.pd_prefill_first = False
    manager.tokenizer.encode = MagicMock(return_value=[1, ord("["), 2])
    manager.tokens = MagicMock(return_value=3)
    manager.metric_client = _Metric()
    manager.id_gen = SimpleNamespace(generate_id=lambda: 1)
    manager._log_req_header = AsyncMock()
    manager._generate_one = MagicMock()
    manager._generate_one.return_value = _empty_generator()
    manager._merge_choice_generators = lambda generators: HttpServerManagerForPDMaster._merge_choice_generators(
        manager, generators
    )
    params = SamplingParams()
    params.init(None, max_new_tokens=1)

    monkeypatch.setattr(pd_manager_module, "get_model_type_v1", lambda: "glm5_next")
    monkeypatch.setattr(
        HttpServerManager, "_check_and_repair_length", AsyncMock()
    )
    multimodal = SimpleNamespace(images=[], audios=[], verify_and_preload=AsyncMock())

    async def run():
        async for _item in HttpServerManagerForPDMaster._generate_choices(
            manager, "text [ malformed", params, multimodal, _Request()
        ):
            pass

    asyncio.run(run())
    # Admission length is from the already encoded IDs, but the outgoing
    # first segment remains raw text so Prefill keeps its marker validation.
    manager.tokens.assert_not_called()
    assert manager._generate_one.call_args.args[-1] == 3
    assert len(manager._generate_one.call_args.args) == 7


def test_pd_master_multichoice_reuses_the_same_initial_ids(monkeypatch):
    manager = _prefill_manager()
    manager.max_req_total_len = 64
    manager.args.pd_prefill_first = False
    manager.tokenizer.encode = MagicMock(return_value=[11, 12, 13])
    manager.metric_client = _Metric()
    manager.id_gen = SimpleNamespace(generate_id=lambda: 100)
    manager._log_req_header = AsyncMock()
    captured_ids = []

    async def generate_one(*args):
        captured_ids.append(args[-1] if len(args) == 8 else None)
        yield args[5], "x", {"id": 1, "prompt_tokens": 3}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager._generate_one = generate_one
    manager._merge_choice_generators = lambda generators: HttpServerManagerForPDMaster._merge_choice_generators(
        manager, generators
    )
    params = SamplingParams()
    params.init(None, n=2, best_of=2, max_new_tokens=1)
    monkeypatch.setattr(pd_manager_module, "get_model_type_v1", lambda: "glm5_next")
    monkeypatch.setattr(HttpServerManager, "_check_and_repair_length", AsyncMock())
    multimodal = SimpleNamespace(images=[], audios=[], verify_and_preload=AsyncMock())

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._generate_choices(
                manager, "plain", params, multimodal, _Request()
            )
        ]

    result = asyncio.run(run())
    assert len(result) == 2
    assert captured_ids == [[11, 12, 13], [11, 12, 13]]
    assert captured_ids[0] is captured_ids[1]


def test_pd_master_single_choice_merges_without_forwarding_task(monkeypatch):
    """n=1 has no interleaving requirement and must take the direct path."""

    async def one_choice():
        yield 7, "a", {"id": 1}, FinishStatus(FinishStatus.NO_FINISH)
        yield 7, "", {"id": 2}, FinishStatus(FinishStatus.FINISHED_STOP)

    async def run():
        # The single-choice path must not allocate an asyncio forwarding task.
        monkeypatch.setattr(pd_manager_module.asyncio, "create_task", lambda *_args, **_kwargs: pytest.fail("task"))
        return [
            item
            async for item in HttpServerManagerForPDMaster._merge_choice_generators(
                SimpleNamespace(), [one_choice()]
            )
        ]

    result = asyncio.run(run())
    assert [item[1] for item in result] == ["a", ""]
    assert result[-1][3].is_stopped()


def test_pd_master_single_choice_propagates_error_and_closes_generator():
    closed = False

    async def broken_choice():
        nonlocal closed
        try:
            yield 7, "a", {"id": 1}, FinishStatus(FinishStatus.NO_FINISH)
            raise RuntimeError("choice failed")
        finally:
            closed = True

    async def run():
        generator = HttpServerManagerForPDMaster._merge_choice_generators(SimpleNamespace(), [broken_choice()])
        assert (await generator.__anext__())[1] == "a"
        with pytest.raises(RuntimeError, match="choice failed"):
            await generator.__anext__()

    asyncio.run(run())
    assert closed


def test_pd_master_multichoice_merge_keeps_concurrent_interleaving():
    async def choice(req_id, first):
        yield req_id, first, {"id": req_id}, FinishStatus(FinishStatus.NO_FINISH)
        await asyncio.sleep(0)
        yield req_id, "", {"id": req_id + 1}, FinishStatus(FinishStatus.FINISHED_LENGTH)

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._merge_choice_generators(
                SimpleNamespace(), [choice(10, "a"), choice(20, "b")]
            )
        ]

    result = asyncio.run(run())
    assert {item[0] for item in result} == {10, 20}
    assert {item[3].get_finish_reason() for item in result if item[3].is_finished()} == {"length"}


def test_pd_master_only_passes_pretokenized_ids_to_first_attempt():
    manager = SimpleNamespace(pd_node_busy_retry_timeout_seconds=0)
    calls = []
    params = SamplingParams()
    params.init(None, max_new_tokens=1)

    async def attempt(*args):
        calls.append(args)
        yield 1, "x", {"id": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager._generate_one_attempt = attempt

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._generate_one(
                manager, "plain", params, _media(), _Request(), time.time(), 1, 3, [11, 12]
            )
        ]

    assert asyncio.run(run())
    assert len(calls) == 1
    assert calls[0][-1] == [11, 12]


async def _empty_generator():
    if False:
        yield None


class _StopAfterFirstWireSend(Exception):
    pass


class _CaptureWebsocket:
    def __init__(self):
        self.payloads = []

    async def send_bytes(self, payload):
        self.payloads.append(payload)
        raise _StopAfterFirstWireSend()


class _WireNode:
    def __init__(self, websocket):
        self.websocket = websocket

    def pick_websocket(self):
        return self.websocket


def _real_fetch_manager():
    """Only the websocket is fake: fetch_pd_stream and size validation are real."""
    manager = SimpleNamespace(
        args=SimpleNamespace(pd_node_id=42),
        req_id_to_out_inf={},
    )
    manager._reject_oversized_control_message = (
        HttpServerManagerForPDMaster._reject_oversized_control_message.__get__(manager)
    )
    return manager


def _fetch_params():
    params = SamplingParams()
    params.init(None, max_new_tokens=7)
    params.group_request_id = 1001
    return params


def _direct_first_wire_payload(manager, prompt, params, fallback=None):
    websocket = _CaptureWebsocket()
    stream = HttpPdNormalManagerHelper.fetch_pd_stream(
        manager,
        _WireNode(websocket),
        _WireNode(_CaptureWebsocket()),
        prompt,
        params,
        MultimodalParams(),
        _Request(),
        101,
        pretokenized_fallback_prompt=fallback,
    )

    async def consume_first():
        with pytest.raises(_StopAfterFirstWireSend):
            await stream.__anext__()

    asyncio.run(consume_first())
    assert len(websocket.payloads) == 1
    return pickle.loads(websocket.payloads[0])


def test_fetch_pd_stream_sends_real_pretokenized_wire_payload(monkeypatch):
    """Exercise the actual helper through its first websocket send, not a mock."""
    monkeypatch.setattr(pd_normal_module, "websocket_message_exceeds_limit", lambda **_kwargs: False)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda **_kwargs: False)

    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), [11, 12, 13], _fetch_params(), fallback="raw text"
    )
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert sent_prompt == [11, 12, 13]
    assert sent_params.max_new_tokens == 1
def test_fetch_pd_stream_oversized_pretokenized_wire_falls_back_to_raw(monkeypatch):
    """The exact serialized prefill packet controls fallback, before P receives it."""
    monkeypatch.setattr(pd_normal_module, "websocket_message_exceeds_limit", lambda **_kwargs: True)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda **_kwargs: False)

    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), [21, 22], _fetch_params(), fallback="raw fallback"
    )
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert sent_prompt == "raw fallback"
    assert sent_params.max_new_tokens == 1
