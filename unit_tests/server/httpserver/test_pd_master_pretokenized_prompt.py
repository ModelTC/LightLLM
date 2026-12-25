import asyncio
import pickle
import time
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
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.httpserver.pd_loop import _pd_process_generate
from lightllm.server.httpserver_for_pd_master import manager as pd_manager_module
from lightllm.server.httpserver_for_pd_master import pd_normal_master as pd_normal_module
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.httpserver_for_pd_master.pd_normal_master import HttpPdNormalManagerHelper
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType, PD_Client_Obj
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


def _pd_node(*, websocket: object = None) -> PD_Client_Obj:
    ws = object() if websocket is None else websocket
    return PD_Client_Obj(
        node_id=1,
        client_ip_port="prefill:8000",
        mode="prefill",
        start_args={},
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
):
    prompt_ids = np.asarray(token_ids, dtype=np.int64)
    websocket = _CaptureWebsocket()
    p_node = _pd_node(websocket=websocket)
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
    if False:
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

    async def generate_one(*args, prefill_prompt_ids=None):
        captured.append((args[0], prefill_prompt_ids))
        yield args[5], "x", {"id": 1, "prompt_tokens": 3}, FinishStatus(FinishStatus.FINISHED_STOP)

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

    async def attempt(*args, prefill_prompt_ids=None):
        calls.append((args[0], prefill_prompt_ids))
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
    monkeypatch.setattr(pd_normal_module, "websocket_message_exceeds_limit", lambda payload: False)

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
    monkeypatch.setattr(pd_normal_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > limit)

    message_type, request_payload = _direct_first_wire_payload(_real_fetch_manager(), raw, _fetch_params(), ids)
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert sent_prompt == raw
    assert sent_params.max_new_tokens == 1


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
    manager._generate_one = lambda *_, prefill_prompt_ids=None: _empty_generator()
    params = SamplingParams()
    params.init(None, max_new_tokens=1, add_special_tokens=False)
    values = []
    context = ContextVar("tokenizer_probe")

    def encode(prompt: str, add_special_tokens: bool) -> np.ndarray:
        values.append((current_thread().name, context.get(), prompt, add_special_tokens))
        return np.array([1], dtype=np.int64)

    manager.tokenizer = SimpleNamespace(encode=encode, can_reuse_pd_text_ids=lambda ids: True)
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
    finally:
        manager._tokenizer_pool.shutdown()


def test_pd_capacity_continuation_rebuilds_raw_prompt(monkeypatch):
    manager = _make_manager(monkeypatch)
    params = SamplingParams()
    params.init(None, max_new_tokens=3)
    seen = []
    initial_ids = np.array([11, 12], dtype=np.int64)

    async def wait(_p, _d, _start, prompt, sp, _media, _request, _origin, prefill_prompt_ids=None):
        seen.append((prompt, prefill_prompt_ids))
        metadata = {"prompt_tokens": 2, "id": 123, "prompt_cache_len": 0}
        if len(seen) == 1:
            yield sp.group_request_id, " more", dict(metadata), FinishStatus()
            yield sp.group_request_id, "", dict(metadata), FinishStatus(FinishStatus.FINISHED_PD_DECODE_CAPACITY)
        else:
            yield sp.group_request_id, " end", dict(metadata), FinishStatus(FinishStatus.FINISHED_STOP)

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
