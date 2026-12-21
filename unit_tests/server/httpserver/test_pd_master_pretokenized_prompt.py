import asyncio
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

from lightllm.server import pd_io_struct
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.httpserver.pd_loop import _pd_process_generate
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.models.glm5_next.tokenizer import Glm5NextTokenizer
from lightllm.server.httpserver_for_pd_master import manager as pd_manager_module
from lightllm.server.httpserver_for_pd_master import pd_normal_master as pd_normal_module
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_normal_master import HttpPdNormalManagerHelper
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType, PD_Client_Obj, PDPrefillTextCapability, PDTextPrompt
from lightllm.server.tokenizer import encode_to_numpy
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
    for wrapper, expected in ((first, 1), (different, 2)):
        count, ids = PDTextPrompt.prepare(
            wrapper, prompt="text", add_special_tokens=False, max_message_size=1024 * 1024, max_req_total_len=4096
        )
        assert count == 1 and PDTextPrompt.unpack(ids).tolist() == [expected]
    assert not np.array_equal(
        first.encode("[TAG]", add_special_tokens=False), split.encode("[TAG]", add_special_tokens=False)
    )


class _Tokenizer:
    pd_text_tokenizer_signature = "test-signature"
    image_start_id = ord("[")
    image_end_id = ord("]")
    can_reuse_pd_text_ids = Glm5NextTokenizer.can_reuse_pd_text_ids

    def encode_pd_text_ids(self, prompt, add_special_tokens):
        return self.encode(prompt, add_special_tokens=add_special_tokens)

    def encode(self, prompt, *args, **kwargs):
        assert isinstance(prompt, str)
        return np.array([ord(char) for char in prompt], dtype=np.int64)


def _prefill_manager(*, max_len=8):
    return SimpleNamespace(
        pd_mode=SimpleNamespace(is_P=lambda: True, is_D=lambda: False, is_P_or_NORMAL=lambda: True),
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
    assert pretokenized_ids is raw_ids
    assert raw_ids.dtype == np.int64 and raw_ids.tolist() == [ord(c) for c in text]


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
    initial = PDTextPrompt(
        text="raw text",
        packed_ids=PDTextPrompt.pack(np.array([11, 12], dtype=np.int64)),
        tokenizer_signature="test-signature",
    )
    generator = HttpServerManagerForPDMaster._wait_to_token_package(
        manager,
        None,
        None,
        0.0,
        initial,
        _Sampling(),
        _media(),
        _Request(),
        7,
    )
    asyncio.run(_first_and_finish(generator))
    assert captured == [initial]


def test_pd_master_image_marker_keeps_raw_prompt():
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=False, max_req_total_len=64)
    manager.max_req_total_len = 64
    manager.tokenizer = _tiny_glm_tokenizer()
    manager.pd_text_tokenizer_signature = manager.tokenizer.pd_text_tokenizer_signature
    manager.pd_manager = SimpleNamespace(
        prefill_text_capability=PDPrefillTextCapability(manager.pd_text_tokenizer_signature, 1024 * 1024)
    )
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
    manager.pd_manager = SimpleNamespace(prefill_text_capability=PDPrefillTextCapability("test-signature", 1024 * 1024))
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
    manager.pd_manager = SimpleNamespace(prefill_text_capability=PDPrefillTextCapability("test-signature", 1024 * 1024))
    manager._run_tokenizer = HttpServerManagerForPDMaster._run_tokenizer.__get__(manager)
    manager._prepare_prompt = HttpServerManagerForPDMaster._prepare_prompt.__get__(manager)
    manager.tokenizer.encode = MagicMock(return_value=np.array([11, 12, 13], dtype=np.int64))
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
                manager, "plain text", params, multimodal, _Request()
            )
        ]

    result = asyncio.run(run())
    assert len(result) == 2
    assert len(captured_ids) == 2
    assert captured_ids[0].text == "plain text" and captured_ids[0].tokenizer_signature == "test-signature"
    assert PDTextPrompt.unpack(captured_ids[0].packed_ids).tolist() == [11, 12, 13]
    manager.tokenizer.encode.assert_called_once()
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
                PDTextPrompt(
                    text="plain",
                    packed_ids=PDTextPrompt.pack(np.array([11, 12], dtype=np.int64)),
                    tokenizer_signature="test-signature",
                ),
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
    assert calls[1][0].text == "plain" and calls[1][0].tokenizer_signature == "test-signature"
    assert PDTextPrompt.unpack(calls[1][0].packed_ids).tolist() == [11, 12]


async def _empty_generator():
    if False:
        yield None


class _StopAfterFirstWireSend(Exception):
    pass


class _CaptureWebsocket:
    def __init__(self, prompt):
        self.prompt_ref = weakref.ref(prompt)
        self.payloads = []

    async def send_bytes(self, payload):
        # The streaming generator must not retain reusable IDs after serialization.
        assert self.prompt_ref() is None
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
    prompt = PDTextPrompt(
        text=prompt,
        packed_ids=PDTextPrompt.pack(np.asarray(token_ids, dtype=np.int64)),
        tokenizer_signature=manager.pd_text_tokenizer_signature,
    )
    websocket = _CaptureWebsocket(prompt)
    stream = HttpPdNormalManagerHelper.fetch_pd_stream(
        manager,
        _wire_node(websocket, signature, max_message_size),
        _wire_node(_CaptureWebsocket(prompt)),
        prompt,
        params,
        MultimodalParams(),
        _Request(),
        101,
    )

    del prompt

    async def consume_first():
        with pytest.raises(_StopAfterFirstWireSend):
            await stream.__anext__()

    asyncio.run(consume_first())
    assert len(websocket.payloads) == 1
    assert len(websocket.payloads[0]) <= max_message_size
    return pickle.loads(websocket.payloads[0])


def test_fetch_pd_stream_sends_real_pretokenized_wire_payload(monkeypatch):
    """Exercise the actual helper through its first websocket send, not a mock."""
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda **_kwargs: False)

    message_type, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), "plain text", _fetch_params(), [11, 12, 13]
    )
    sent_prompt, sent_params, _sent_media = request_payload
    assert message_type is ObjType.REQ
    assert isinstance(sent_prompt, bytes) and len(sent_prompt) == 9
    prefill = _prefill_manager()
    prefill.pd_text_tokenizer_signature = "test-signature"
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


def test_fetch_pd_stream_oversized_pretokenized_wire_falls_back_to_raw(monkeypatch):
    """The exact serialized prefill packet controls fallback, before P receives it."""
    raw_size = len(pickle.dumps((ObjType.REQ, ("raw fallback", _fetch_params(), MultimodalParams()))))
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: raw_size)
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


def test_prefill_with_legacy_list_signature_receives_text():
    manager = _real_fetch_manager()
    manager.pd_text_tokenizer_signature = PDTextPrompt.signature_for(_tiny_glm_tokenizer())
    wire_format, separator, legacy_digest = manager.pd_text_tokenizer_signature.partition(":")
    assert wire_format == "uint24-v1" and separator and len(legacy_digest) == 64
    kind, (prompt, _, _) = _direct_first_wire_payload(
        manager=manager, prompt="text", params=_fetch_params(), token_ids=[1], signature=legacy_digest
    )
    assert kind is ObjType.REQ
    assert prompt == "text"


@pytest.mark.parametrize("limited_by", ["prefill", "master"])
def test_oversized_token_array_is_not_serialized(monkeypatch, limited_by):
    raw = "raw fallback"
    token_ids = np.arange(16384, dtype=np.int64)
    limit = 3 * len(token_ids)
    local_limit = limit if limited_by == "master" else 2 * limit
    peer_limit = limit if limited_by == "prefill" else 2 * limit
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: local_limit)
    PDTextPrompt._empty_request_size()  # Exclude the cached envelope estimate from wire serialization counts.
    dumps = MagicMock(wraps=pickle.dumps)
    monkeypatch.setattr(pd_io_struct, "pickle", SimpleNamespace(dumps=dumps))
    mode, payload = _direct_first_wire_payload(
        _real_fetch_manager(), raw, _fetch_params(), token_ids, max_message_size=peer_limit
    )
    assert mode is ObjType.REQ and payload[0] == raw
    dumps.assert_called_once()
    assert dumps.call_args.args[0][1][0] == raw


def test_prefill_connection_byte_limit_preserves_text_that_still_fits():
    raw = "raw fallback"
    raw_bytes = len(pickle.dumps((ObjType.REQ, (raw, _fetch_params(), MultimodalParams()))))
    mode, request_payload = _direct_first_wire_payload(
        _real_fetch_manager(), raw, _fetch_params(), np.arange((raw_bytes - 1) // 3), max_message_size=raw_bytes
    )
    assert mode is ObjType.REQ
    assert request_payload[0] == raw


def test_pd_registration_tracks_tokenizer_signature_per_live_connection():
    args = StartArgs(max_req_total_len=4096)
    manager = PDManager(args)
    info = dict(node_id=3, client_ip_port="prefill:8000", mode="prefill")

    def register(connection, signature, *, detail_log=False, dp=1, nnodes=1):
        remote_args = dict(vars(args), detail_log=detail_log, dp=dp, nnodes=nnodes)
        if signature is not None:
            remote_args["pd_text_prompt"] = {"tokenizer_signature": signature, "max_message_size": 1024 * 1024}
        websocket = object()
        node = manager.register_pd(dict(info, connection_id=connection, start_args=remote_args), websocket)
        return node, websocket

    assert manager.prefill_text_capability is None
    node, first = register("first", "test-signature")
    assert manager.prefill_text_capability == PDPrefillTextCapability("test-signature", 1024 * 1024)
    existing, old_second = register("second", "another-tokenizer")
    assert existing is node
    assert manager.prefill_text_capability is None
    assert node.get_text_prompt_capability(first) == PDPrefillTextCapability("test-signature", 1024 * 1024)
    assert node.get_text_prompt_capability(old_second).tokenizer_signature == "another-tokenizer"

    _, new_second = register("second", "test-signature")
    manager.remove_pd(node, old_second)
    assert manager.prefill_text_capability == PDPrefillTextCapability("test-signature", 1024 * 1024)
    assert node.get_text_prompt_capability(old_second) is None
    assert node.get_text_prompt_capability(new_second).tokenizer_signature == "test-signature"

    _, logging_connection = register("second", "test-signature", detail_log=True)
    assert manager.prefill_text_capability is None
    assert node.get_text_prompt_capability(logging_connection) is None

    _, tp = register("second", "test-signature", nnodes=2)
    assert manager.prefill_text_capability is None
    assert node.get_text_prompt_capability(tp) is None
    _, dp = register("second", "test-signature", dp=2, nnodes=2)
    assert manager.prefill_text_capability == node.get_text_prompt_capability(dp)
    assert manager.prefill_text_capability is not None

    _, legacy = register("second", None)
    assert node.get_text_prompt_capability(legacy) is None
    assert manager.prefill_text_capability is None
    manager.remove_pd(node, legacy)
    assert manager.prefill_text_capability == PDPrefillTextCapability("test-signature", 1024 * 1024)
    assert "second" not in node.text_prompt_capabilities
    assert node.get_text_prompt_capability(first) == PDPrefillTextCapability("test-signature", 1024 * 1024)
    manager.remove_pd(node, first)
    assert manager.prefill_text_capability is None


@pytest.mark.parametrize("other_signature", [None, "another-tokenizer"])
def test_mixed_prefill_uses_text_until_all_live_connections_are_compatible(other_signature: str | None):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(pd_prefill_first=False)
    manager.max_req_total_len = 64
    manager.tokenizer = _Tokenizer()
    manager.pd_text_tokenizer_signature = manager.tokenizer.pd_text_tokenizer_signature
    manager.pd_manager = PDManager(manager.args)
    for index, signature in enumerate((manager.pd_text_tokenizer_signature, other_signature)):
        remote = dict(vars(manager.args))
        if signature:
            remote["pd_text_prompt"] = {"tokenizer_signature": signature, "max_message_size": 1024 * 1024}
        info = dict(node_id=index, client_ip_port=f"prefill:{8000 + index}", mode="prefill", start_args=remote)
        node = manager.pd_manager.register_pd(info, object())
    try:
        assert asyncio.run(manager._prepare_prompt("中文本", _media(), _params())) == (3, "中文本")
        manager.pd_manager.remove_pd(node)
        count, prepared = asyncio.run(manager._prepare_prompt("中文本", _media(), _params()))
        assert count == 3 and isinstance(prepared, PDTextPrompt)
        assert PDTextPrompt.unpack(prepared.packed_ids).tolist() == list(map(ord, "中文本"))
    finally:
        manager._tokenizer_pool.shutdown()


def test_oversized_token_array_skips_marker_scan():
    tokenizer = _Tokenizer()
    ids = MagicMock(nbytes=65536)
    ids.__len__.return_value = 8192
    tokenizer.encode = MagicMock(return_value=ids)
    assert PDTextPrompt.prepare(tokenizer, "abc", False, max_message_size=65536, max_req_total_len=16384) == (
        8192,
        None,
    )
    ids.__contains__.assert_not_called()


@pytest.mark.parametrize("method", ["encode", "_encode_plus"])
def test_custom_fast_tokenizer_cannot_advertise_reuse(method):
    wrapper = _tiny_glm_tokenizer()
    setattr(wrapper.tokenizer, method, lambda *args, **kwargs: [2])
    assert wrapper.pd_text_tokenizer_signature is None


def test_custom_fast_tokenizer_with_instance_specific_encoding_uses_text():
    class CustomTokenizer(PreTrainedTokenizerFast):
        def encode(self, *args, **kwargs):
            return [self.prefix_id, *super().encode(*args, **kwargs)]

    a, b = _tiny_glm_tokenizer(), _tiny_glm_tokenizer()
    for prefix, wrapper in enumerate((a, b)):
        wrapper.tokenizer = CustomTokenizer(tokenizer_object=wrapper.tokenizer.backend_tokenizer)
        wrapper.tokenizer.prefix_id = prefix
        assert wrapper.pd_text_tokenizer_signature is None
    assert a.tokenizer.encode("text") != b.tokenizer.encode("text")


def test_pd_prompt_preparation_runs_on_master_tokenizer_pool(monkeypatch):
    manager = object.__new__(HttpServerManagerForPDMaster)
    manager.pd_text_tokenizer_signature = "test-signature"
    manager.pd_manager = SimpleNamespace(prefill_text_capability=PDPrefillTextCapability("test-signature", 1024 * 1024))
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

    def encode(prompt: str, add_special_tokens: bool):
        values.append((current_thread().name, context.get(), prompt, add_special_tokens))
        return np.array([1], dtype=np.int64)

    manager.tokenizer = SimpleNamespace(encode_pd_text_ids=encode, can_reuse_pd_text_ids=lambda ids: True)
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
    initial = PDTextPrompt(
        text="plain",
        packed_ids=PDTextPrompt.pack(np.array([11, 12], dtype=np.int64)),
        tokenizer_signature="test-signature",
    )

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


@pytest.mark.parametrize("values", [[0, 255, 256, 65535, 65536, 154879, 16777215], [123456]])
def test_pd_packed_prompt_preserves_token_ids(values):
    packed = PDTextPrompt.pack(np.asarray(values, dtype=np.int64))
    assert len(packed) == 3 * len(values)
    ids = PDTextPrompt.unpack(packed)
    assert ids.dtype == np.int64 and ids.tolist() == values


@pytest.mark.parametrize("values", [[], [-1], [1 << 24]])
def test_pd_packed_prompt_never_truncates(values):
    assert PDTextPrompt.pack(np.asarray(values, dtype=np.int64)) is None


@pytest.mark.parametrize("payload", [b"", b"x", b"xxxx"])
def test_pd_packed_prompt_rejects_partial_ids(payload):
    with pytest.raises(ValueError):
        PDTextPrompt.unpack(payload)


@pytest.mark.parametrize("text, use_ids", [("short", False), ("中文本", True), ("中a", False), ("🙂", True)])
def test_pd_prompt_falls_back_before_increasing_wire_size(text, use_ids):
    count, packed = PDTextPrompt.prepare(_Tokenizer(), text, False, 1024 * 1024, 65536)
    assert count == len(text)
    assert (packed is not None) == use_ids
    if use_ids:
        assert len(pickle.dumps(packed)) <= len(pickle.dumps(text))
        assert PDTextPrompt.unpack(packed).tolist() == list(map(ord, text))


@pytest.mark.parametrize("size", [84, 85, 86, 21845, 21846, 32768])
def test_pd_prompt_wire_size_at_pickle_frame_boundaries(size):
    text = "中" * size
    count, packed = PDTextPrompt.prepare(_Tokenizer(), text, False, 1024 * 1024, 65536)
    assert count == size and packed is not None
    params, media = _fetch_params(), MultimodalParams()
    assert len(pickle.dumps((ObjType.REQ, (packed, params, media)))) <= len(
        pickle.dumps((ObjType.REQ, (text, params, media)))
    )


def test_compact_request_does_not_bypass_original_message_rejection(monkeypatch):
    text = "text " * 15000
    ids = _tiny_glm_tokenizer().encode(text, add_special_tokens=False)
    limit = 100 * 1024
    params, media = _fetch_params(), MultimodalParams()
    packed = PDTextPrompt.pack(ids)
    assert len(ids) == 15000
    assert len(pickle.dumps((ObjType.REQ, (packed, params, media)))) < limit
    assert len(pickle.dumps((ObjType.REQ, (text, params, media)))) > limit
    assert len(pickle.dumps((ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS, 1001, ids))) > limit
    assert PDTextPrompt.prepare(_tiny_glm_tokenizer(), text, False, limit, 32768) == (len(ids), None)

    # The selected connection can have a lower limit than the one at preparation.
    monkeypatch.setattr(pd_normal_module, "get_lightllm_websocket_max_message_size", lambda: limit)
    monkeypatch.setattr(pd_manager_module, "websocket_message_exceeds_limit", lambda payload: len(payload) > limit)
    with pytest.raises(InvalidRequestError, match="above the websocket limit"):
        _direct_first_wire_payload(_real_fetch_manager(), text, params, ids, max_message_size=limit)


@pytest.mark.parametrize("count,limit_kib", [(3000, 64), (6000, 90), (7000, 100)])
def test_tight_limit_skips_unusable_packing_and_serialization(monkeypatch, count, limit_kib):
    tokenizer = _tiny_glm_tokenizer()
    text, limit = "text " * count, limit_kib * 1024
    ids = tokenizer.encode(text, add_special_tokens=False)
    params, media = _fetch_params(), MultimodalParams()
    assert len(pickle.dumps((ObjType.REQ, (text, params, media)))) < limit
    assert len(pickle.dumps((ObjType.REQ, (ids, params, media)))) < limit
    assert len(pickle.dumps((ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS, 1001, ids))) < limit
    tokenizer.can_reuse_pd_text_ids = MagicMock(side_effect=AssertionError("unnecessary scan"))
    assert PDTextPrompt.prepare(tokenizer, text, False, limit, 32768) == (count, None)

    # An already prepared prompt may encounter a tighter connection after re-registration.
    PDTextPrompt._empty_request_size()  # Exclude the cached envelope estimate from wire serialization counts.
    dumps = MagicMock(wraps=pickle.dumps)
    monkeypatch.setattr(pd_io_struct, "pickle", SimpleNamespace(dumps=dumps))
    _, payload = _direct_first_wire_payload(_real_fetch_manager(), text, params, ids, max_message_size=limit)
    assert payload[0] == text
    dumps.assert_called_once()


@pytest.mark.parametrize("count", [0, 4096, 4097])
def test_rejected_prompt_skips_packing_but_keeps_admission_error(count):
    tokenizer = _tiny_glm_tokenizer()
    tokenizer.can_reuse_pd_text_ids = MagicMock(side_effect=AssertionError("rejected input must not be scanned"))
    assert PDTextPrompt.prepare(tokenizer, "text " * count, False, 1024 * 1024, 4096) == (count, None)
    master = object.__new__(HttpServerManagerForPDMaster)
    master.max_req_total_len = 4096
    with pytest.raises(InvalidRequestError, match="must not be empty|maximum context length"):
        asyncio.run(HttpServerManager._check_and_repair_length(master, range(count), _fetch_params()))


@pytest.mark.parametrize("count", [3000, 6000])
def test_ascii_budget_uses_actual_byte_length(count):
    tokenizer = _tiny_glm_tokenizer()
    text = "text " * count
    n, packed = PDTextPrompt.prepare(tokenizer, text, False, 100 * 1024, 32768)
    assert n == count and packed is not None
    np.testing.assert_array_equal(PDTextPrompt.unpack(packed), tokenizer.encode(text, add_special_tokens=False))


@pytest.mark.parametrize("special", [True, False])
@pytest.mark.parametrize("text", ["", "text other text", "text [TAG] other", "é中文🚀e\u0301", "text " * 3000])
def test_glm_master_ids_match_prefill_text_encoding(special, text):
    tokenizer = _tiny_glm_tokenizer()
    expected = encode_to_numpy(tokenizer, text, add_special_tokens=special)
    ids = tokenizer.encode_pd_text_ids(text, add_special_tokens=special)
    assert ids.dtype == np.int64 and ids.flags.c_contiguous
    np.testing.assert_array_equal(ids, expected)


@pytest.mark.parametrize("length", [9, 10, 11])
def test_glm_short_and_cached_prompts_look_up_accelerator_once(monkeypatch, length):
    from lightllm.server import fast_tokenizer

    monkeypatch.setattr(fast_tokenizer, "_DISABLE_ACCEL", False)
    monkeypatch.setattr(fast_tokenizer, "_MIN_SEGMENT_CHARS", 10)
    tokenizer = _tiny_glm_tokenizer()
    accel_cls = fast_tokenizer.FastTokenizerAccelerator
    accelerator = accel_cls.get_or_create(tokenizer.tokenizer)
    cached = MagicMock(wraps=accelerator.encode_to_numpy)
    monkeypatch.setattr(accelerator, "encode_to_numpy", cached)
    lookup = MagicMock(wraps=accel_cls.get_or_create)
    monkeypatch.setattr(accel_cls, "get_or_create", lookup)
    text = "text".ljust(length)
    for _ in range(2):
        np.testing.assert_array_equal(tokenizer.encode_pd_text_ids(text, False), [1])
    assert lookup.call_count == 2
    assert cached.call_count == (2 if length >= 10 else 0)


def test_glm_uncached_path_preserves_unsupported_and_disabled_options(monkeypatch):
    from lightllm.server import fast_tokenizer

    monkeypatch.setattr(fast_tokenizer, "_DISABLE_ACCEL", False)
    monkeypatch.setattr(fast_tokenizer, "_MIN_SEGMENT_CHARS", 10)
    tokenizer = _tiny_glm_tokenizer()
    accelerator = fast_tokenizer.FastTokenizerAccelerator.get_or_create(tokenizer.tokenizer)
    tokenizer.tokenizer.backend_tokenizer.enable_truncation(max_length=1)
    assert accelerator.encode_ids_only("text text", False) is None
    tokenizer.tokenizer.backend_tokenizer.no_truncation()
    monkeypatch.setattr(fast_tokenizer, "_DISABLE_ACCEL", True)
    monkeypatch.setattr(accelerator, "encode_ids_only", MagicMock(side_effect=AssertionError("disabled")))
    np.testing.assert_array_equal(tokenizer.encode_pd_text_ids("text text", False), [1, 1])
