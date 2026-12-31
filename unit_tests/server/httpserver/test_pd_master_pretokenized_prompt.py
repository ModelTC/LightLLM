import asyncio
import gc
import json
import pickle
import time
import weakref
from contextvars import ContextVar
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from lightllm.models.glm5_next.tokenizer import Glm5NextTokenizer
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.server.httpserver import pd_loop
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.httpserver.pd_loop import _pd_process_generate
from lightllm.server.httpserver_for_pd_master import manager as pd_manager_module
from lightllm.server.httpserver_for_pd_master import pd_normal_master as pd_normal_module
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_normal_master import HttpPdNormalManagerHelper
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import NodeRole, ObjType, PD_Client_Obj, PD_Master_Obj
from lightllm.utils.error_utils import InvalidRequestError, ServerBusyError
from unit_tests.server.httpserver.test_pd_master_cached_tokens import _make_manager


def _tiny_glm_tokenizer(token_id: int = 1, *, split_special_tokens: bool = False) -> Glm5NextTokenizer:
    base = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "text": token_id, "other": 3 - token_id, "pad": 3, "[TAG]": 4},
            unk_token="[UNK]",
        )
    )
    base.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base,
        unk_token="[UNK]",
        additional_special_tokens=["[TAG]"],
        split_special_tokens=split_special_tokens,
    )
    wrapper = object.__new__(Glm5NextTokenizer)
    wrapper.tokenizer = tokenizer
    wrapper.image_start_id = 11
    wrapper.image_end_id = 4
    wrapper.image_token_id = 12
    return wrapper


class _Tokenizer:
    image_start_id = ord("[")
    image_end_id = ord("]")
    can_reuse_pd_text_ids = Glm5NextTokenizer.can_reuse_pd_text_ids

    def encode(self, prompt: str, *args, **kwargs) -> np.ndarray:
        assert isinstance(prompt, str)
        return np.array([ord(char) for char in prompt], dtype=np.int64)


def _prefill_manager(*, max_len: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        pd_mode=SimpleNamespace(is_P=lambda: True, is_D=lambda: False, is_P_or_NORMAL=lambda: True),
        enable_multimodal=False,
        max_req_total_len=max_len,
        vocab_size=1 << 20,
        tokenizer=_Tokenizer(),
        args=SimpleNamespace(detail_log=False),
    )


def _params() -> SimpleNamespace:
    return SimpleNamespace(add_special_tokens=False)


def _media() -> SimpleNamespace:
    return SimpleNamespace(images=[], audios=[])


def _pd_node(*, websocket: object = None, start_args: dict | None = None) -> PD_Client_Obj:
    ws = object() if websocket is None else websocket
    return PD_Client_Obj(
        node_id=1,
        client_ip_port="prefill:8000",
        mode="prefill",
        start_args={} if start_args is None else start_args,
        sub_connections={"conn": ws},
    )


class _Accumulator:
    def add(self, _value: float) -> None:
        pass


class _Metric:
    def counter_inc(self, *_args, **_kwargs) -> None:
        pass

    def histogram_observe(self, *_args, **_kwargs) -> None:
        pass


class _Request:
    headers: dict = {}

    async def is_disconnected(self) -> bool:
        return False


class _Finish:
    def is_finished(self) -> bool:
        return True


class _Sampling:
    disable_prompt_cache = False
    group_request_id = 7
    best_of = 1


def _pd_wire_manager(captured: list) -> SimpleNamespace:
    async def fetch_pd_stream(**kwargs):
        captured.append((kwargs["prompt"], kwargs["prefill_prompt_ids"]))
        yield 7, "", {"prompt_tokens": 2, "prompt_cache_len": 0}, _Finish()

    return SimpleNamespace(
        args=SimpleNamespace(pd_prefill_first=False),
        fetch_pd_stream=fetch_pd_stream,
        _record_inference_progress=lambda _: None,
        first_time_costs=_Accumulator(),
        per_token_costs=_Accumulator(),
        metric_client=_Metric(),
    )


async def _first_and_finish(generator):
    first = await generator.__anext__()
    with pytest.raises(StopAsyncIteration):
        await generator.__anext__()
    return first


class _StopAfterFirstWireSend(Exception):
    pass


class _CaptureWebsocket:
    def __init__(self):
        self.payloads: list[bytes] = []
        self.state = SimpleNamespace()

    async def send_bytes(self, payload: bytes) -> None:
        self.payloads.append(payload)
        raise _StopAfterFirstWireSend()


def _real_fetch_manager() -> SimpleNamespace:
    """Only the websocket is fake: fetch_pd_stream and size validation are real."""
    manager = SimpleNamespace(
        args=SimpleNamespace(pd_node_id=42),
        req_id_to_out_inf={},
    )
    manager._reject_oversized_control_message = HttpServerManagerForPDMaster._reject_oversized_control_message.__get__(
        manager
    )
    return manager


def _fetch_params() -> SamplingParams:
    params = SamplingParams()
    params.init(None, max_new_tokens=7)
    params.group_request_id = 1001
    return params


def _direct_first_wire_payload(
    manager: SimpleNamespace,
    prompt_text: str,
    params: SamplingParams,
    token_ids: list[int] | np.ndarray,
    *,
    p_start_args: dict | None = None,
):
    prompt_ids = np.asarray(token_ids, dtype=np.int64)
    websocket = _CaptureWebsocket()
    p_node = _pd_node(websocket=websocket, start_args=p_start_args)
    d_node = _pd_node(websocket=_CaptureWebsocket())
    stream = HttpPdNormalManagerHelper.fetch_pd_stream(
        manager,
        p_node,
        d_node,
        prompt_text,
        params,
        MultimodalParams(),
        _Request(),
        101,
        prefill_prompt_ids=prompt_ids,
    )

    async def consume_first():
        with pytest.raises(_StopAfterFirstWireSend):
            await stream.__anext__()

    asyncio.run(consume_first())
    assert len(websocket.payloads) == 1
    return pickle.loads(websocket.payloads[0])


async def _empty_generator():
    for _ in ():
        yield None


def test_pd_master_token_array_matches_text_encoding():
    manager = _prefill_manager()
    text = "plain PD input"
    raw_ids = asyncio.run(HttpServerManager._encode(manager, text, _media(), _params()))
    pretokenized_ids = asyncio.run(HttpServerManager._encode(manager, raw_ids, _media(), _params()))
    assert pretokenized_ids is raw_ids
    assert raw_ids.dtype == np.int64 and raw_ids.tolist() == [ord(c) for c in text]


def test_pd_master_text_path_preserves_character_guard():
    manager = _prefill_manager(max_len=1)
    with pytest.raises(InvalidRequestError, match="character limit"):
        asyncio.run(HttpServerManager._encode(manager, "x" * 9, _media(), _params()))


def test_pd_master_initial_token_array_uses_existing_pd_wire():
    captured = []
    manager = _pd_wire_manager(captured)
    initial_ids = np.array([11, 12], dtype=np.int64)
    generator = HttpServerManagerForPDMaster._wait_to_token_package(
        manager,
        None,
        None,
        0.0,
        "raw text",
        _Sampling(),
        _media(),
        _Request(),
        7,
        prefill_prompt_ids=initial_ids,
    )
    asyncio.run(_first_and_finish(generator))
    assert captured == [("raw text", initial_ids)]


def test_pd_master_image_marker_keeps_raw_prompt():
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=False, max_req_total_len=64)
    manager.max_req_total_len = 64
    manager.tokenizer = _tiny_glm_tokenizer()
    # A reserved end marker can appear as text. Leave it to the existing raw path.
    try:
        length, prompt_ids = asyncio.run(manager._prepare_prompt("text [TAG]", MultimodalParams(), _params()))
        assert length == 2 and prompt_ids is None
    finally:
        manager._tokenizer_pool.shutdown()


@pytest.mark.parametrize(
    "prefill_first, images, audio", [(True, [], []), (False, [object()], []), (False, [], [object()])]
)
def test_pd_master_skips_token_reuse_for_other_prompt_modes(prefill_first: bool, images: list, audio: list):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=prefill_first)
    manager.tokenizer = _Tokenizer()
    manager._async_count_tokens = AsyncMock(return_value=3)
    manager._run_tokenizer = AsyncMock()
    media = SimpleNamespace(images=images, audios=audio)
    assert asyncio.run(manager._prepare_prompt("plain", media, _params())) == (3, None)
    manager._run_tokenizer.assert_not_called()


def test_pd_master_multichoice_reuses_the_same_initial_ids(monkeypatch):
    manager = _prefill_manager()
    manager.max_req_total_len = 64
    manager.args.pd_prefill_first = False
    manager._run_tokenizer = HttpServerManagerForPDMaster._run_tokenizer.__get__(manager)
    manager._prepare_prompt = HttpServerManagerForPDMaster._prepare_prompt.__get__(manager)
    manager.tokenizer.encode = MagicMock(return_value=np.array([11, 12, 13], dtype=np.int64))
    manager.metric_client = _Metric()
    manager.id_gen = SimpleNamespace(generate_id=lambda: 100)
    manager._log_req_header = AsyncMock()
    captured = []

    async def generate_one(
        prompt,
        origin_sampling_params,
        multimodal_params,
        request,
        start_time,
        origin_request_id,
        input_token_num,
        prefill_prompt_ids=None,
    ):
        captured.append((prompt, prefill_prompt_ids))
        yield origin_request_id, "x", {"id": 1, "prompt_tokens": 3}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager._generate_one = generate_one
    manager._merge_choice_generators = lambda generators: HttpServerManagerForPDMaster._merge_choice_generators(
        manager, generators
    )
    params = SamplingParams()
    params.init(None, n=2, best_of=2, max_new_tokens=1)
    monkeypatch.setattr(HttpServerManager, "_check_and_repair_length", AsyncMock())
    multimodal = SimpleNamespace(images=[], audios=[], verify_and_preload=AsyncMock())

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._generate_choices(
                manager, "plain text", params, multimodal, _Request()
            )
        ]

    try:
        result = asyncio.run(run())
    finally:
        manager._tokenizer_pool.shutdown()
    assert len(result) == 2
    assert len(captured) == 2
    assert captured[0][0] == "plain text" and captured[1][0] == "plain text"
    assert captured[0][1].tolist() == [11, 12, 13]
    manager.tokenizer.encode.assert_called_once()
    assert captured[0][1] is captured[1][1]


def test_pd_master_reuses_initial_ids_on_busy_retry():
    manager = SimpleNamespace(enable_pd_node_self_request_limit=True, pd_node_busy_retry_timeout_seconds=5)
    calls = []
    params = SamplingParams()
    params.init(None, max_new_tokens=1)
    initial_ids = np.array([11, 12], dtype=np.int64)

    async def attempt(
        prompt,
        origin_sampling_params,
        multimodal_params,
        request,
        start_time,
        origin_request_id,
        input_token_num,
        prefill_prompt_ids=None,
    ):
        calls.append((prompt, prefill_prompt_ids))
        if len(calls) == 1:
            raise ServerBusyError("busy before output")
        yield 1, "x", {"id": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager._generate_one_attempt = attempt

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._generate_one(
                manager,
                "plain",
                params,
                _media(),
                _Request(),
                time.time(),
                1,
                2,
                prefill_prompt_ids=initial_ids,
            )
        ]

    assert asyncio.run(run())
    assert len(calls) == 2
    assert calls[0][0] == "plain" and calls[1][0] == "plain"
    assert calls[0][1] is calls[1][1] and calls[1][1] is initial_ids


def test_fetch_pd_stream_sends_real_int64_wire_payload(monkeypatch):
    """Exercise the actual helper through its first websocket send, not a mock."""
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: 1024 * 1024)

    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), "plain text", _fetch_params(), [11, 12, 13]
    )
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert isinstance(sent_prompt, np.ndarray)
    assert sent_prompt.dtype == np.int64 and sent_prompt.tolist() == [11, 12, 13]

    prefill = _prefill_manager()
    received = []

    async def generate(prompt, **kwargs):
        received.append(await HttpServerManager._encode(prefill, prompt, _media(), _params()))
        yield 0, "x", {}, FinishStatus()

    prefill.generate = generate
    prefill.args.run_mode = "prefill"
    upload = AsyncMock()
    asyncio.run(
        _pd_process_generate(prefill, sent_prompt, sent_params, _sent_media, AsyncMock(), upload, asyncio.Event())
    )
    upload.send.assert_not_called()
    assert received[0].dtype == np.int64 and received[0].tolist() == [11, 12, 13]
    assert sent_params.max_new_tokens == 1


def test_fetch_pd_stream_oversized_ids_falls_back_to_raw(monkeypatch):
    raw = "raw fallback"
    ids = np.arange(16384, dtype=np.int64)
    limit = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: limit)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > limit)

    real_dumps = pickle.dumps
    pickled_prompts = []

    def tracking_dumps(obj, *args, **kwargs):
        if isinstance(obj, tuple) and obj and obj[0] is ObjType.REQ:
            pickled_prompts.append(type(obj[1][0]))
        return real_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(pd_normal_module.pickle, "dumps", tracking_dumps)
    message_type, request_payload = _direct_first_wire_payload(_real_fetch_manager(), raw, _fetch_params(), ids)
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert sent_prompt == raw
    assert sent_params.max_new_tokens == 1
    # nbytes (131072) >= limit, so pickle.dumps must be skipped for the int64 array.
    assert pickled_prompts == [str]


def test_fetch_pd_stream_respects_smaller_peer_websocket_limit(monkeypatch):
    raw = "raw fallback"
    ids = np.arange(128, dtype=np.int64)
    raw_size = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    ids_size = len(pickle.dumps((ObjType.REQ, (ids, _fetch_params(), MultimodalParams()))))
    assert raw_size < ids_size
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: ids_size * 4)
    monkeypatch.setattr(
        pd_manager_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > ids_size * 4
    )

    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(),
        raw,
        _fetch_params(),
        ids,
        p_start_args={"websocket_max_message_size": raw_size},
    )
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert sent_prompt == raw
    assert sent_params.max_new_tokens == 1

    # Missing peer limit falls back cleanly to Master's local limit.
    message_type2, request_payload2 = _direct_first_wire_payload(
        _real_fetch_manager(), raw, _fetch_params(), ids, p_start_args={}
    )
    assert message_type2 is ObjType.REQ
    assert isinstance(request_payload2[0], np.ndarray)
    assert request_payload2[0].tolist() == ids.tolist()


@pytest.mark.parametrize("count", [0, 4096, 4097])
def test_rejected_prompt_skips_reuse_but_keeps_admission_error(count: int):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=False, max_req_total_len=4096)
    manager.max_req_total_len = 4096
    manager.tokenizer = _tiny_glm_tokenizer()
    manager.tokenizer.can_reuse_pd_text_ids = MagicMock(
        side_effect=AssertionError("rejected input must not be scanned")
    )
    prompt = "text " * count
    try:
        assert asyncio.run(manager._prepare_prompt(prompt, MultimodalParams(), _params())) == (count, None)
    finally:
        manager._tokenizer_pool.shutdown()
    with pytest.raises(InvalidRequestError, match="must not be empty|maximum context length"):
        asyncio.run(HttpServerManager._check_and_repair_length(manager, range(count), _fetch_params()))


def test_pd_prompt_preparation_runs_on_master_tokenizer_pool(monkeypatch):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=False)
    manager.max_req_total_len = 4096
    manager.metric_client = _Metric()
    manager.id_gen = SimpleNamespace(generate_id=lambda: 0)
    manager._log_req_header = AsyncMock()
    manager._generate_one = lambda *_, **__: _empty_generator()
    params = SamplingParams()
    params.init(None, max_new_tokens=1, add_special_tokens=False)
    values = []
    scan_threads = []
    context = ContextVar("tokenizer_probe")

    def encode(prompt: str, add_special_tokens: bool) -> np.ndarray:
        values.append((current_thread().name, context.get(), prompt, add_special_tokens))
        return np.array([1], dtype=np.int64)

    def can_reuse(ids: np.ndarray) -> bool:
        scan_threads.append((current_thread().name, context.get(), ids.tolist()))
        return True

    manager.tokenizer = SimpleNamespace(encode=encode, can_reuse_pd_text_ids=can_reuse)
    monkeypatch.setattr(HttpServerManager, "_check_and_repair_length", AsyncMock())
    monkeypatch.setattr(
        pd_manager_module,
        "encode_to_numpy",
        lambda tokenizer, prompt, add_special_tokens: tokenizer.encode(prompt, add_special_tokens=add_special_tokens),
    )

    async def run():
        context.set("pd-request")
        return [item async for item in manager._generate_choices("probe", params, MultimodalParams(), _Request())]

    try:
        assert asyncio.run(run()) == []
        assert len(values) == 1
        assert values[0][0].startswith("pd-tokenizer")
        assert values[0][1:] == ("pd-request", "probe", False)
        assert len(scan_threads) == 1
        assert scan_threads[0][0] == values[0][0]
        assert scan_threads[0][1:] == ("pd-request", [1])
    finally:
        manager._tokenizer_pool.shutdown()


def test_pd_capacity_continuation_rebuilds_raw_prompt(monkeypatch):
    manager = _make_manager(monkeypatch)
    params = SamplingParams()
    params.init(None, max_new_tokens=3)
    seen = []
    initial_ids = np.array([11, 12], dtype=np.int64)

    async def wait(
        p_node,
        d_node,
        start_time,
        prompt,
        sampling_params,
        multimodal_params,
        request,
        origin_request_id,
        prefill_prompt_ids=None,
    ):
        seen.append((prompt, prefill_prompt_ids))
        metadata = {"prompt_tokens": 2, "id": 123, "prompt_cache_len": 0}
        if len(seen) == 1:
            yield sampling_params.group_request_id, " more", dict(metadata), FinishStatus()
            yield (
                sampling_params.group_request_id,
                "",
                dict(metadata),
                FinishStatus(FinishStatus.FINISHED_PD_DECODE_CAPACITY),
            )
        else:
            yield sampling_params.group_request_id, " end", dict(metadata), FinishStatus(FinishStatus.FINISHED_STOP)

    manager._wait_to_token_package = wait

    async def run():
        return [
            item
            async for item in manager._generate_one_attempt(
                "plain", params, _media(), _Request(), 0, 8, 2, prefill_prompt_ids=initial_ids
            )
        ]

    result = asyncio.run(run())
    assert [entry[1] for entry in result] == [" more", " end"]
    assert seen == [("plain", initial_ids), ("plain more", None)]


def test_prefill_prompt_ids_and_payload_released_during_streaming(monkeypatch):
    manager = _real_fetch_manager()
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: 1024 * 1024)
    sent_payloads = []
    sent_event = asyncio.Event()
    resume_event = asyncio.Event()

    class _PausingWebsocket:
        async def send_bytes(self, payload: bytes) -> None:
            sent_payloads.append(payload)
            sent_event.set()

    async def fake_wait_event(*_args, **_kwargs):
        await resume_event.wait()
        raise _StopAfterFirstWireSend()

    manager._wait_for_event_or_disconnect = fake_wait_event
    initial_ids = np.array([11, 12, 13], dtype=np.int64)
    p_node = _pd_node(websocket=_PausingWebsocket())
    d_node = _pd_node(websocket=_CaptureWebsocket())

    async def check_fetch_release():
        stream = HttpPdNormalManagerHelper.fetch_pd_stream(
            manager,
            p_node,
            d_node,
            "plain text",
            _fetch_params(),
            MultimodalParams(),
            _Request(),
            101,
            prefill_prompt_ids=initial_ids,
        )
        task = asyncio.create_task(stream.__anext__())
        await asyncio.wait_for(sent_event.wait(), timeout=5)
        # While suspended in handshake/streaming after send_bytes, both references must be cleared.
        assert stream.ag_frame.f_locals["prefill_prompt_ids"] is None
        assert stream.ag_frame.f_locals["prefill_payload"] is None
        resume_event.set()
        with pytest.raises(_StopAfterFirstWireSend):
            await task

    asyncio.run(check_fetch_release())
    assert len(sent_payloads) == 1

    # Also verify _generate_one releases prefill_prompt_ids right after yielding the first token.
    gen_manager = SimpleNamespace(enable_pd_node_self_request_limit=True, pd_node_busy_retry_timeout_seconds=5)
    params = SamplingParams()
    params.init(None, max_new_tokens=2)

    async def two_token_attempt(**_kwargs):
        yield 1, "a", {"id": 1}, FinishStatus()
        yield 1, "b", {"id": 2}, FinishStatus(FinishStatus.FINISHED_STOP)

    gen_manager._generate_one_attempt = two_token_attempt

    async def check_generate_one_release():
        gen = HttpServerManagerForPDMaster._generate_one(
            gen_manager,
            "plain",
            params,
            _media(),
            _Request(),
            time.time(),
            1,
            3,
            prefill_prompt_ids=initial_ids,
        )
        first = await gen.__anext__()
        assert first[1] == "a"
        assert gen.ag_frame.f_locals["prefill_prompt_ids"] is None
        second = await gen.__anext__()
        assert second[1] == "b"

    asyncio.run(check_generate_one_release())


def test_prefill_encode_detail_log_supports_pretokenized_array(caplog):
    manager = _prefill_manager()
    manager.args.detail_log = True
    params = SamplingParams()
    params.init(None, max_new_tokens=1, add_special_tokens=False)
    params.group_request_id = 77
    ids = np.array([11, 12, 13], dtype=np.int64)

    caplog.set_level("DEBUG", logger="lightllm.server.httpserver.manager")
    out = asyncio.run(HttpServerManager._encode(manager, ids, _media(), params))
    assert out is ids
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "req_id: 77 pretokenized_prompt_tokens: 3" in msg
        and "samplingparmas:" in msg
        and "token_ids: [11 12 13]" in msg
        for msg in messages
    )

    # Raw string path preserves the original prompt + samplingparmas + token_ids format.
    caplog.clear()
    asyncio.run(HttpServerManager._encode(manager, "abc", _media(), params))
    str_messages = [record.getMessage() for record in caplog.records]
    assert any(
        "req_id: 77 prompt: abc" in msg and "samplingparmas:" in msg and "token_ids: [97 98 99]" in msg
        for msg in str_messages
    )

    # detail_log=False emits no debug record.
    caplog.clear()
    manager.args.detail_log = False
    asyncio.run(HttpServerManager._encode(manager, ids, _media(), params))
    assert caplog.records == []

    # NodeRole.NORMAL + np.ndarray must short-circuit without touching args.detail_log.
    normal_manager = SimpleNamespace(
        pd_mode=NodeRole.NORMAL,
        enable_multimodal=False,
        max_req_total_len=8,
        vocab_size=1 << 20,
        tokenizer=_Tokenizer(),
        args=SimpleNamespace(),
    )
    assert asyncio.run(HttpServerManager._encode(normal_manager, ids, _media(), params)) is ids


def test_pd_registration_reports_websocket_max_message_size(monkeypatch):
    args = StartArgs(run_mode="prefill", host="10.0.0.1", port=8000, dp=1, nnodes=1)
    manager = SimpleNamespace(args=args, host_ip="10.0.0.1", pd_mode=pd_loop.NodeRole.P, abort=AsyncMock())
    sent = []

    async def send(payload):
        if isinstance(payload, str):
            sent.append(json.loads(payload))

    async def recv():
        raise asyncio.CancelledError()

    websocket = SimpleNamespace(
        send=send, recv=recv, transport=SimpleNamespace(get_extra_info=lambda _key: MagicMock())
    )

    class _Conn:
        async def __aenter__(self):
            return websocket

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(pd_loop, "get_lightllm_websocket_max_message_size", lambda: 1234567)
    monkeypatch.setattr(pd_loop, "get_shm_port_args", lambda: SimpleNamespace(port=8000))
    monkeypatch.setattr(pd_loop.websockets, "connect", lambda *_args, **_kwargs: _Conn())

    asyncio.run(pd_loop._pd_handle_task(manager, PD_Master_Obj(1, "master:8000"), None))
    assert len(sent) == 1
    assert sent[0]["start_args"]["websocket_max_message_size"] == 1234567
    assert not hasattr(args, "websocket_max_message_size")


def _pd_reg_info(
    node_id: int,
    client_ip_port: str,
    connection_id: str,
    args: StartArgs,
    *,
    ws_limit: int | None = None,
    include_ws_limit: bool = True,
) -> dict:
    start_args = {
        "max_req_total_len": args.max_req_total_len,
        "max_image_pixels": args.max_image_pixels,
        "disable_image_resize": args.disable_image_resize,
    }
    if include_ws_limit:
        start_args["websocket_max_message_size"] = ws_limit
    return {
        "node_id": node_id,
        "client_ip_port": client_ip_port,
        "mode": "prefill",
        "start_args": start_args,
        "dp_index": None,
        "connection_id": connection_id,
    }


def _send_first_on_node(manager: SimpleNamespace, p_node: PD_Client_Obj, raw: str, ids: np.ndarray):
    d_node = _pd_node(websocket=_CaptureWebsocket())
    stream = HttpPdNormalManagerHelper.fetch_pd_stream(
        manager,
        p_node,
        d_node,
        raw,
        _fetch_params(),
        MultimodalParams(),
        _Request(),
        101,
        prefill_prompt_ids=ids,
    )

    async def consume():
        with pytest.raises(_StopAfterFirstWireSend):
            await stream.__anext__()

    asyncio.run(consume())


def test_register_pd_binds_ws_limit_per_connection_and_survives_replacement(monkeypatch):
    raw = "raw fallback"
    ids = np.arange(128, dtype=np.int64)
    raw_size = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    ids_size = len(pickle.dumps((ObjType.REQ, (ids, _fetch_params(), MultimodalParams()))))
    big_limit = ids_size * 4
    tight_limit = raw_size
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: big_limit)
    monkeypatch.setattr(pd_manager_module, "get_lightllm_websocket_max_message_size", lambda: big_limit)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > big_limit)

    args = StartArgs(max_req_total_len=4096, select_p_d_node_strategy="round_robin")
    pd_mgr = PDManager(args)
    ws_a, ws_b = _CaptureWebsocket(), _CaptureWebsocket()
    node = pd_mgr.register_pd(_pd_reg_info(1, "10.0.0.1:8000", "conn-a", args, ws_limit=big_limit), ws_a)
    pd_mgr.register_pd(_pd_reg_info(1, "10.0.0.1:8000", "conn-b", args, ws_limit=tight_limit), ws_b)

    # 1) Picking B while A is still connected must use B's tighter limit and fall back to raw.
    monkeypatch.setattr(node, "pick_websocket", lambda: ws_b)
    _send_first_on_node(_real_fetch_manager(), node, raw, ids)
    assert pickle.loads(ws_b.payloads[-1])[1][0] == raw

    # 2) Removing A leaves only B; B must still enforce tight_limit.
    pd_mgr.remove_pd(node, ws_a)
    ws_b.payloads.clear()
    _send_first_on_node(_real_fetch_manager(), node, raw, ids)
    assert pickle.loads(ws_b.payloads[-1])[1][0] == raw

    # 3) Reverse order: first tight A, then large B; A stays protected, B allows int64, old C uses local limit.
    pd_mgr2 = PDManager(args)
    ws_small, ws_large, ws_old = _CaptureWebsocket(), _CaptureWebsocket(), _CaptureWebsocket()
    node2 = pd_mgr2.register_pd(_pd_reg_info(2, "10.0.0.2:8000", "small", args, ws_limit=tight_limit), ws_small)
    pd_mgr2.register_pd(_pd_reg_info(2, "10.0.0.2:8000", "large", args, ws_limit=big_limit), ws_large)
    pd_mgr2.register_pd(_pd_reg_info(2, "10.0.0.2:8000", "old", args, include_ws_limit=False), ws_old)

    monkeypatch.setattr(node2, "pick_websocket", lambda: ws_small)
    _send_first_on_node(_real_fetch_manager(), node2, raw, ids)
    assert pickle.loads(ws_small.payloads[-1])[1][0] == raw

    monkeypatch.setattr(node2, "pick_websocket", lambda: ws_large)
    _send_first_on_node(_real_fetch_manager(), node2, raw, ids)
    assert isinstance(pickle.loads(ws_large.payloads[-1])[1][0], np.ndarray)

    monkeypatch.setattr(node2, "pick_websocket", lambda: ws_old)
    _send_first_on_node(_real_fetch_manager(), node2, raw, ids)
    assert isinstance(pickle.loads(ws_old.payloads[-1])[1][0], np.ndarray)


def test_fetch_pd_stream_ws_limit_boundaries_and_rejects_oversized_raw_without_sending(monkeypatch):
    raw = "raw fallback"
    ids = np.arange(128, dtype=np.int64)
    raw_size = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    ids_size = len(pickle.dumps((ObjType.REQ, (ids, _fetch_params(), MultimodalParams()))))
    assert raw_size < ids_size
    local_limit = ids_size * 4
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: local_limit)
    monkeypatch.setattr(pd_manager_module, "get_lightllm_websocket_max_message_size", lambda: local_limit)
    monkeypatch.setattr(
        pd_manager_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > local_limit
    )

    # Exact boundary: len(ids_payload) == effective_ws_limit sends int64 array.
    msg_exact, req_exact = _direct_first_wire_payload(
        _real_fetch_manager(), raw, _fetch_params(), ids, p_start_args={"websocket_max_message_size": ids_size}
    )
    assert msg_exact is ObjType.REQ and isinstance(req_exact[0], np.ndarray)

    # One byte smaller: len(ids_payload) == effective_ws_limit + 1 falls back to raw.
    msg_over1, req_over1 = _direct_first_wire_payload(
        _real_fetch_manager(), raw, _fetch_params(), ids, p_start_args={"websocket_max_message_size": ids_size - 1}
    )
    assert msg_over1 is ObjType.REQ and req_over1[0] == raw

    # Both array and raw exceed peer limit -> raise InvalidRequestError before send_bytes is ever called.
    ws = SimpleNamespace(send_bytes=AsyncMock())
    p_node = _pd_node(websocket=ws, start_args={"websocket_max_message_size": raw_size - 1})
    d_node = _pd_node(websocket=_CaptureWebsocket())
    stream = HttpPdNormalManagerHelper.fetch_pd_stream(
        _real_fetch_manager(),
        p_node,
        d_node,
        raw,
        _fetch_params(),
        MultimodalParams(),
        _Request(),
        101,
        prefill_prompt_ids=ids,
    )

    async def run_reject():
        with pytest.raises(InvalidRequestError, match="websocket limit"):
            await stream.__anext__()

    asyncio.run(run_reject())
    ws.send_bytes.assert_not_awaited()


def test_busy_retry_reselecting_prefill_applies_new_connection_ws_limit(monkeypatch):
    raw = "raw fallback"
    ids = np.arange(128, dtype=np.int64)
    raw_size = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    ids_size = len(pickle.dumps((ObjType.REQ, (ids, _fetch_params(), MultimodalParams()))))
    big_limit = ids_size * 4
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: big_limit)
    monkeypatch.setattr(pd_manager_module, "get_lightllm_websocket_max_message_size", lambda: big_limit)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > big_limit)

    args = StartArgs(max_req_total_len=4096, select_p_d_node_strategy="round_robin")
    pd_mgr = PDManager(args)
    ws_big = _CaptureWebsocket()
    ws_tight = _CaptureWebsocket()
    p_big = pd_mgr.register_pd(_pd_reg_info(1, "10.0.0.1:8000", "c1", args, ws_limit=big_limit), ws_big)
    p_tight = pd_mgr.register_pd(_pd_reg_info(2, "10.0.0.2:8000", "c2", args, ws_limit=raw_size), ws_tight)
    d_node = _pd_node(websocket=_CaptureWebsocket())

    manager = _real_fetch_manager()
    manager.enable_pd_node_self_request_limit = True
    manager.pd_node_busy_retry_timeout_seconds = 5
    nodes_iter = iter((p_big, p_tight))

    async def attempt(
        prompt,
        origin_sampling_params,
        multimodal_params,
        request,
        start_time,
        origin_request_id,
        input_token_num,
        prefill_prompt_ids=None,
    ):
        p_node = next(nodes_iter)
        stream = HttpPdNormalManagerHelper.fetch_pd_stream(
            manager,
            p_node,
            d_node,
            prompt,
            SamplingParams.from_buffer_copy(origin_sampling_params),
            multimodal_params,
            request,
            origin_request_id,
            prefill_prompt_ids=prefill_prompt_ids,
        )
        try:
            await stream.__anext__()
        except _StopAfterFirstWireSend:
            if p_node is p_big:
                raise ServerBusyError("p_big busy before first token") from None
        yield origin_request_id, "ok", {"id": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager._generate_one_attempt = attempt

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._generate_one(
                manager,
                raw,
                _fetch_params(),
                MultimodalParams(),
                _Request(),
                time.time(),
                101,
                len(ids),
                prefill_prompt_ids=ids,
            )
        ]

    out = asyncio.run(run())
    assert [item[1] for item in out] == ["ok"]
    assert isinstance(pickle.loads(ws_big.payloads[0])[1][0], np.ndarray)
    assert pickle.loads(ws_tight.payloads[0])[1][0] == raw


def test_multichoice_and_retry_prompt_ids_gc_collectable_after_first_tokens(monkeypatch):
    class _TrackableInt64Array(np.ndarray):
        pass

    weak_holder: dict[str, weakref.ref] = {}
    seen_ids: list[tuple[int, int]] = []
    choice0_first = asyncio.Event()
    choice1_retried = asyncio.Event()
    allow_finish = asyncio.Event()

    manager = _make_manager(monkeypatch)
    manager.args.pd_prefill_first = False
    manager.max_req_total_len = 64
    manager.enable_pd_node_self_request_limit = True
    manager.pd_node_busy_retry_timeout_seconds = 5

    def encode_fresh(prompt: str, add_special_tokens: bool) -> np.ndarray:
        arr = np.array([11, 12, 13], dtype=np.int64).view(_TrackableInt64Array)
        weak_holder["ref"] = weakref.ref(arr)
        return arr

    manager.tokenizer = SimpleNamespace(encode=encode_fresh, can_reuse_pd_text_ids=lambda ids: True)
    monkeypatch.setattr(
        pd_manager_module,
        "encode_to_numpy",
        lambda tokenizer, prompt, add_special_tokens: tokenizer.encode(prompt, add_special_tokens=add_special_tokens),
    )
    monkeypatch.setattr(HttpServerManager, "_check_and_repair_length", AsyncMock())

    attempts_by_choice: dict[int, int] = {}

    async def fake_wait(
        p_node,
        d_node,
        start_time,
        prompt,
        sampling_params,
        multimodal_params,
        request,
        origin_request_id,
        prefill_prompt_ids=None,
    ):
        attempts_by_choice[origin_request_id] = attempts_by_choice.get(origin_request_id, 0) + 1
        assert prefill_prompt_ids is not None
        seen_ids.append((origin_request_id, id(prefill_prompt_ids)))
        prefill_prompt_ids = None
        if len(attempts_by_choice) == 2 and attempts_by_choice[origin_request_id] == 1:
            await choice0_first.wait()
            raise ServerBusyError("busy before first token")
        if attempts_by_choice[origin_request_id] == 2:
            choice1_retried.set()
        metadata = {"prompt_tokens": 3, "prompt_cache_len": 0, "id": 1}
        yield sampling_params.group_request_id, "first", dict(metadata), FinishStatus()
        await allow_finish.wait()
        yield sampling_params.group_request_id, "second", dict(metadata), FinishStatus(FinishStatus.FINISHED_STOP)

    manager._wait_to_token_package = fake_wait
    params = SamplingParams()
    params.init(None, n=2, best_of=2, max_new_tokens=2)
    multimodal = SimpleNamespace(images=[], audios=[], verify_and_preload=AsyncMock())
    request = SimpleNamespace(headers={}, is_disconnected=AsyncMock(return_value=False))

    async def run():
        stream = manager._generate_choices("plain text", params, multimodal, request)
        first_0 = await stream.__anext__()
        assert first_0[1] == "first"
        choice0_first.set()
        # Choice 1 still needs the shared array for its busy retry, so it must stay alive here.
        gc.collect()
        assert weak_holder["ref"]() is not None

        first_1 = await stream.__anext__()
        assert first_1[1] == "first"
        assert choice1_retried.is_set()
        # Both choices have yielded their first token; no frame should pin the initial array anymore.
        gc.collect()
        assert weak_holder["ref"]() is None

        allow_finish.set()
        rest = [item async for item in stream]
        assert len(rest) == 2

    try:
        asyncio.run(asyncio.wait_for(run(), timeout=5))
    finally:
        manager._tokenizer_pool.shutdown()
    # All 3 attempts (choice 0 + choice 1 initial + choice 1 retry) shared the exact same array object.
    assert len(seen_ids) == 3
    assert len({arr_id for _, arr_id in seen_ids}) == 1
