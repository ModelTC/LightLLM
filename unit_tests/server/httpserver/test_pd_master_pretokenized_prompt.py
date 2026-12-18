import asyncio
import pickle
import time
from contextvars import ContextVar
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.models.glm5_next.tokenizer import Glm5NextTokenizer
from lightllm.server.httpserver_for_pd_master import manager as pd_manager_module
from lightllm.server.httpserver_for_pd_master import pd_normal_master as pd_normal_module
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_normal_master import HttpPdNormalManagerHelper, PDTextPrompt
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType, PD_Client_Obj, PDPrefillTextCapability
from lightllm.utils.error_utils import InvalidRequestError, ServerBusyError
from unit_tests.server.httpserver.test_pd_master_cached_tokens import _make_manager


def _tiny_glm_tokenizer(token_id=1, *, split_special_tokens=False):
    base = Tokenizer(
        WordLevel({"[UNK]": 0, "text": token_id, "other": 3 - token_id, "pad": 3, "[TAG]": 4}, unk_token="[UNK]")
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


def test_pd_tokenizer_signature_matches_loaded_fast_tokenizer_configuration():
    first = _tiny_glm_tokenizer()
    second = _tiny_glm_tokenizer()
    different = _tiny_glm_tokenizer(2)
    split = _tiny_glm_tokenizer(split_special_tokens=True)
    assert first.pd_text_tokenizer_signature == second.pd_text_tokenizer_signature
    assert first.pd_text_tokenizer_signature != different.pd_text_tokenizer_signature
    assert first.pd_text_tokenizer_signature != split.pd_text_tokenizer_signature
    assert first.encode_pd_text_prompt("text", False) == (1, [1])
    assert different.encode_pd_text_prompt("text", False) == (1, [2])
    assert first.encode("[TAG]", add_special_tokens=False) != split.encode("[TAG]", add_special_tokens=False)


class _Tokenizer:
    image_start_id = ord("[")
    image_end_id = ord("]")
    encode_pd_text_prompt = Glm5NextTokenizer.encode_pd_text_prompt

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
        asyncio.run(HttpServerManager._encode(manager, "x" * 9, _media(), _params()))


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
        captured.append(kwargs["prompt"])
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


def test_pd_master_initial_token_list_uses_existing_pd_wire():
    captured = []
    manager = _pd_wire_manager(captured)
    generator = HttpServerManagerForPDMaster._wait_to_token_package(
        manager,
        None,
        None,
        0.0,
        PDTextPrompt("raw text", [11, 12], "test-signature"),
        _Sampling(),
        _media(),
        _Request(),
        7,
    )
    asyncio.run(_first_and_finish(generator))
    assert captured == [PDTextPrompt("raw text", [11, 12], "test-signature")]


def test_pd_master_image_marker_keeps_raw_prompt():
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=False, max_req_total_len=64)
    manager.max_req_total_len = 64
    manager.tokenizer = _tiny_glm_tokenizer()
    manager.pd_text_tokenizer_signature = manager.tokenizer.pd_text_tokenizer_signature
    # A reserved end marker can appear as text. Leave it to the existing raw path.
    try:
        length, prompt = asyncio.run(manager._prepare_prompt("text [TAG]", MultimodalParams(), _params()))
        assert (length, prompt) == (2, "text [TAG]")
    finally:
        manager._tokenizer_pool.shutdown()


@pytest.mark.parametrize(
    "prefill_first, images, audio", [(True, [], []), (False, [object()], []), (False, [], [object()])]
)
def test_pd_master_skips_token_reuse_for_other_prompt_modes(prefill_first, images, audio):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=prefill_first)
    manager.pd_text_tokenizer_signature = "test-signature"
    manager._async_count_tokens = AsyncMock(return_value=3)
    manager._run_tokenizer = AsyncMock()
    media = SimpleNamespace(images=images, audios=audio)
    assert asyncio.run(manager._prepare_prompt("plain", media, _params())) == (3, "plain")
    manager._run_tokenizer.assert_not_called()


def test_pd_master_multichoice_reuses_the_same_initial_ids(monkeypatch):
    manager = _prefill_manager()
    manager.max_req_total_len = 64
    manager.args.pd_prefill_first = False
    manager.pd_text_tokenizer_signature = "test-signature"
    manager._run_tokenizer = HttpServerManagerForPDMaster._run_tokenizer.__get__(manager)
    manager._prepare_prompt = HttpServerManagerForPDMaster._prepare_prompt.__get__(manager)
    manager.tokenizer.encode = MagicMock(return_value=[11, 12, 13])
    manager.metric_client = _Metric()
    manager.id_gen = SimpleNamespace(generate_id=lambda: 100)
    manager._log_req_header = AsyncMock()
    captured_ids = []

    async def generate_one(*args):
        captured_ids.append(args[0])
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
                manager, "plain", params, multimodal, _Request()
            )
        ]

    result = asyncio.run(run())
    assert len(result) == 2
    assert captured_ids == [PDTextPrompt("plain", [11, 12, 13], "test-signature")] * 2
    assert captured_ids[0] is captured_ids[1]


def test_pd_master_reuses_initial_ids_on_busy_retry():
    manager = SimpleNamespace(enable_pd_node_self_request_limit=True, pd_node_busy_retry_timeout_seconds=5)
    calls = []
    params = SamplingParams()
    params.init(None, max_new_tokens=1)

    async def attempt(*args):
        calls.append(args)
        if len(calls) == 1:
            raise ServerBusyError("busy before output")
        yield 1, "x", {"id": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager._generate_one_attempt = attempt

    async def run():
        return [
            item
            async for item in HttpServerManagerForPDMaster._generate_one(
                manager,
                PDTextPrompt("plain", [11, 12], "test-signature"),
                params,
                _media(),
                _Request(),
                time.time(),
                1,
                2,
            )
        ]

    assert asyncio.run(run())
    assert len(calls) == 2
    assert calls[0][0] is calls[1][0]
    assert calls[1][0] == PDTextPrompt("plain", [11, 12], "test-signature")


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


def _wire_node(websocket, signature=None, max_message_size=256 * 1024 * 1024):
    capabilities = {"conn": PDPrefillTextCapability(signature, max_message_size)} if signature else {}
    return PD_Client_Obj(
        1, "prefill:8000", "prefill", {}, sub_connections={"conn": websocket}, text_prompt_capabilities=capabilities
    )


def _real_fetch_manager():
    """Only the websocket is fake: fetch_pd_stream and size validation are real."""
    manager = SimpleNamespace(
        args=SimpleNamespace(pd_node_id=42),
        pd_text_tokenizer_signature="test-signature",
        req_id_to_out_inf={},
    )
    manager._reject_oversized_control_message = HttpServerManagerForPDMaster._reject_oversized_control_message.__get__(
        manager
    )
    return manager


def _fetch_params():
    params = SamplingParams()
    params.init(None, max_new_tokens=7)
    params.group_request_id = 1001
    return params


def _direct_first_wire_payload(
    manager, prompt, params, token_ids, signature="test-signature", max_message_size=256 * 1024 * 1024
):
    websocket = _CaptureWebsocket()
    prompt = PDTextPrompt(prompt, token_ids, "test-signature")
    stream = HttpPdNormalManagerHelper.fetch_pd_stream(
        manager,
        _wire_node(websocket, signature, max_message_size),
        _wire_node(_CaptureWebsocket()),
        prompt,
        params,
        MultimodalParams(),
        _Request(),
        101,
    )

    async def consume_first():
        with pytest.raises(_StopAfterFirstWireSend):
            await stream.__anext__()

    asyncio.run(consume_first())
    assert len(websocket.payloads) == 1
    assert len(websocket.payloads[0]) <= max_message_size
    return pickle.loads(websocket.payloads[0])


def test_fetch_pd_stream_sends_real_pretokenized_wire_payload(monkeypatch):
    """Exercise the actual helper through its first websocket send, not a mock."""
    monkeypatch.setattr(pd_normal_module, "websocket_message_exceeds_limit", lambda **_kwargs: False)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda **_kwargs: False)

    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), "raw text", _fetch_params(), [11, 12, 13]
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
        _real_fetch_manager(), "raw fallback", _fetch_params(), [21, 22]
    )
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert sent_prompt == "raw fallback"
    assert sent_params.max_new_tokens == 1


@pytest.mark.parametrize("signature", [None, "another-tokenizer"])
def test_fetch_pd_stream_uses_text_for_unknown_or_different_tokenizer(signature):
    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), "raw text", _fetch_params(), [1, 2], signature=signature
    )
    assert message_type is ObjType.REQ
    assert request_payload[0] == "raw text"


def test_prefill_connection_byte_limit_preserves_text_that_still_fits():
    raw = "raw fallback"
    raw_bytes = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    mode, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), raw, _fetch_params(), list(range(1024)), max_message_size=raw_bytes
    )
    assert mode is ObjType.REQ
    assert request_payload[0] == raw


def test_pd_registration_tracks_tokenizer_signature_per_live_connection():
    args = StartArgs(max_req_total_len=4096)
    manager = PDManager(args)
    info = dict(node_id=3, client_ip_port="prefill:8000", mode="prefill")

    def register(connection, signature):
        remote_args = dict(vars(args))
        if signature is not None:
            remote_args["pd_text_prompt"] = {"tokenizer_signature": signature, "max_message_size": 8192}
        websocket = object()
        node = manager.register_pd(dict(info, connection_id=connection, start_args=remote_args), websocket)
        return node, websocket

    node, first = register("first", "test-signature")
    existing, old_second = register("second", "another-tokenizer")
    assert existing is node
    assert node.get_text_prompt_capability(first) == PDPrefillTextCapability("test-signature", 8192)
    assert node.get_text_prompt_capability(old_second).tokenizer_signature == "another-tokenizer"

    _, new_second = register("second", "test-signature")
    manager.remove_pd(node, old_second)
    assert node.get_text_prompt_capability(old_second) is None
    assert node.get_text_prompt_capability(new_second).tokenizer_signature == "test-signature"

    _, legacy = register("second", None)
    assert node.get_text_prompt_capability(legacy) is None
    manager.remove_pd(node, legacy)
    assert "second" not in node.text_prompt_capabilities
    assert node.get_text_prompt_capability(first) == PDPrefillTextCapability("test-signature", 8192)


def test_pd_prompt_preparation_runs_on_master_tokenizer_pool(monkeypatch):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.pd_text_tokenizer_signature = "test-signature"
    manager.args = StartArgs(pd_prefill_first=False)
    manager.max_req_total_len = 4096
    manager.metric_client = _Metric()
    manager.id_gen = SimpleNamespace(generate_id=lambda: 0)
    manager._log_req_header = AsyncMock()
    manager._generate_one = lambda *_: _empty_generator()
    params = SamplingParams()
    params.init(None, max_new_tokens=1, add_special_tokens=False)
    values = []
    context = ContextVar("tokenizer_probe")

    def encode(prompt, add_special_tokens):
        values.append((current_thread().name, context.get(), prompt, add_special_tokens))
        return 2, [1, 2]

    manager.tokenizer = SimpleNamespace(encode_pd_text_prompt=encode)
    monkeypatch.setattr(HttpServerManager, "_check_and_repair_length", AsyncMock())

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
    initial = PDTextPrompt("plain", [11, 12], "test-signature")

    async def wait(_p, _d, _start, prompt, sp, _media, _request, _origin):
        seen.append(prompt)
        metadata = {"prompt_tokens": 2, "id": 123, "prompt_cache_len": 0}
        if len(seen) == 1:
            yield sp.group_request_id, " more", dict(metadata), FinishStatus()
            yield sp.group_request_id, "", dict(metadata), FinishStatus(FinishStatus.FINISHED_PD_DECODE_CAPACITY)
        else:
            yield sp.group_request_id, " end", dict(metadata), FinishStatus(FinishStatus.FINISHED_STOP)

    manager._wait_to_token_package = wait

    async def run():
        return [item async for item in manager._generate_one_attempt(initial, params, _media(), _Request(), 0, 8, 2)]

    result = asyncio.run(run())
    assert [entry[1] for entry in result] == [" more", " end"]
    assert seen == [initial, "plain more"]
