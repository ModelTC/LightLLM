"""Unit tests for PD-mode legacy metadata['logprobs'] gating and wire propagation (Bug #7)."""

import asyncio
from collections import deque
import ctypes
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightllm.server import api_lightllm, api_tgi
from lightllm.server.core.objs.req import FinishStatus, Req
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.httpserver.manager import (
    HttpServerManager,
    ReqStatus,
    needs_output_logprobs_metadata,
)
from lightllm.server.httpserver_for_pd_master import manager as pd_master_mod
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import NodeRole, ObjType, PDDecodeNodeInfo, PdPfPrefillPromptIds
from lightllm.utils.pd_wire_codec import pd_wire_dumps, pd_wire_loads


class _FakeTokenizer:
    def __init__(self):
        self.decode_calls = []

    def encode(self, text, *args, **kwargs):
        return [10, 11]

    def decode(self, token_ids, *args, **kwargs):
        self.decode_calls.append(list(token_ids))
        return "".join(f"tok_{tid}" for tid in token_ids)


class _FakeRequest:
    def __init__(self, path: str, body: dict | None = None):
        self.url = SimpleNamespace(path=path)
        self.headers = {}
        self._body = body or {}

    async def json(self):
        return json.loads(json.dumps(self._body))

    async def is_disconnected(self):
        return False


def _make_worker_manager(pd_mode: NodeRole, tokenizer=None) -> HttpServerManager:
    mgr = HttpServerManager.__new__(HttpServerManager)
    mgr.args = SimpleNamespace(use_reward_model=False, enable_return_routed_experts=False)
    mgr.pd_mode = pd_mode
    mgr.tokenizer = tokenizer if tokenizer is not None else _FakeTokenizer()
    mgr._skip_output_logprobs_override = None
    mgr.req_id_to_out_inf = {}
    return mgr


async def _drain_single_token_async(
    mgr: HttpServerManager,
    sampling_params: SamplingParams,
    request=None,
    *,
    token_id=42,
    logprob=-0.25,
    rank=3,
    text="tok_42",
):
    need_meta = mgr._needs_output_logprobs_metadata(sampling_params, request)
    req = Req()
    req.request_id = 100
    req.group_req_id = 100
    req.input_len = 1
    req.sample_params = SamplingParams.from_buffer_copy(sampling_params)
    req.shm_prompt_ids = SimpleNamespace(arr=np.array([7, token_id], dtype=np.int64))
    req.shm_logprobs = SimpleNamespace(
        arr=np.array([(0.0, -1), (logprob, rank)], dtype=[("logprob", np.float32), ("rank", np.int32)])
    )
    req.finish_status.set_status(FinishStatus.FINISHED_LENGTH)
    req.finish_token_index = 1
    req.out_tokens_queue.push(text, 1, False, 1)
    req.merge_final_token_metadata = AsyncMock()
    if sampling_params.output_top_logprobs > 0:
        req.output_topk_logprobs_row = lambda output_index: ([token_id], [logprob])

    status = ReqStatus(100, None, [req], 0.0, need_output_logprobs_meta=need_meta)
    mgr.req_id_to_out_inf = {100: status}
    await mgr._drain_group_req_tokens(100)
    assert len(status.out_token_info_list) == 1
    return status.out_token_info_list[0]


def _drain_single_token(
    mgr: HttpServerManager,
    sampling_params: SamplingParams,
    request=None,
    *,
    token_id=42,
    logprob=-0.25,
    rank=3,
    text="tok_42",
):
    return asyncio.run(
        _drain_single_token_async(
            mgr,
            sampling_params,
            request,
            token_id=token_id,
            logprob=logprob,
            rank=rank,
            text=text,
        )
    )


def test_sampling_params_skip_flag_layout_copy_and_init_isolation():
    """skip_output_logprobs_metadata fits in tail padding, survives copies/wire, and ignores external kwargs."""
    assert ctypes.sizeof(SamplingParams) == 34872

    sp = SamplingParams()
    assert sp.skip_output_logprobs_metadata is False

    # External user parameters passed to init() must not be able to toggle the internal flag.
    sp.init(tokenizer=_FakeTokenizer(), max_new_tokens=4, skip_output_logprobs_metadata=True)
    assert sp.skip_output_logprobs_metadata is False

    sp.skip_output_logprobs_metadata = True
    copied = SamplingParams.from_buffer_copy(sp)
    assert copied.skip_output_logprobs_metadata is True

    wire_roundtrip = pd_wire_loads(pd_wire_dumps((ObjType.REQ, ([1, 2], sp, MultimodalParams()))))
    assert wire_roundtrip[0] == ObjType.REQ
    assert wire_roundtrip[1][1].skip_output_logprobs_metadata is True


@pytest.mark.parametrize("role", [NodeRole.NORMAL, NodeRole.P, NodeRole.D])
@pytest.mark.parametrize("path", ["/generate", "/generate_stream", "/"])
def test_normal_and_pd_populate_legacy_logprobs_for_legacy_and_tgi_paths(monkeypatch, role, path):
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    tok = _FakeTokenizer()
    mgr = _make_worker_manager(role, tokenizer=tok)

    sp = SamplingParams()
    sp.output_top_logprobs = -1
    sp.prompt_logprobs = -1
    sp.skip_output_logprobs_metadata = False

    # Workers in PD mode receive request=None from pd_loop; Normal mode receives the HTTP Request.
    req_arg = None if role.is_P_or_D() else _FakeRequest(path)
    assert mgr._needs_output_logprobs_metadata(sp, req_arg) is True

    _, out_text, metadata, _ = _drain_single_token(mgr, sp, req_arg, token_id=42, logprob=-0.25, rank=3, text="hello")
    assert out_text == "hello"
    assert metadata["logprobs"] == {
        42: {
            "logprob": pytest.approx(-0.25),
            "rank": 3,
            "decoded_token": "tok_42",
        }
    }


@pytest.mark.parametrize("role", [NodeRole.NORMAL, NodeRole.P, NodeRole.D])
@pytest.mark.parametrize(
    "path",
    ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"],
)
def test_openai_compat_paths_skip_legacy_logprobs_in_normal_and_pd(monkeypatch, role, path):
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    tok = _FakeTokenizer()
    mgr = _make_worker_manager(role, tokenizer=tok)

    sp = SamplingParams()
    sp.output_top_logprobs = -1
    sp.prompt_logprobs = -1
    if role.is_P_or_D():
        # Propagated from PD Master over the wire.
        sp.skip_output_logprobs_metadata = True
        req_arg = None
    else:
        req_arg = _FakeRequest(path)

    assert mgr._needs_output_logprobs_metadata(sp, req_arg) is False

    _, out_text, metadata, _ = _drain_single_token(mgr, sp, req_arg, token_id=55, logprob=-0.75, rank=1, text="world")
    assert out_text == "world"
    assert metadata["logprobs"] == {}
    assert metadata["id"] == 55
    assert metadata["logprob"] == pytest.approx(-0.75)
    assert tok.decode_calls == []


@pytest.mark.parametrize(
    ("output_top_logprobs", "prompt_logprobs"),
    [(0, -1), (5, -1), (-1, 0), (-1, 2)],
)
def test_explicit_logprobs_params_always_enable_metadata_in_pd(monkeypatch, output_top_logprobs, prompt_logprobs):
    monkeypatch.setenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", "1")
    tok = _FakeTokenizer()
    mgr = _make_worker_manager(NodeRole.D, tokenizer=tok)

    sp = SamplingParams()
    sp.output_top_logprobs = output_top_logprobs
    sp.prompt_logprobs = prompt_logprobs
    sp.skip_output_logprobs_metadata = True

    assert mgr._needs_output_logprobs_metadata(sp, None) is True
    _, _, metadata, _ = _drain_single_token(mgr, sp, None, token_id=77, logprob=-0.125, rank=0)
    assert 77 in metadata["logprobs"]
    assert metadata["logprobs"][77]["logprob"] == pytest.approx(-0.125)
    assert metadata["logprobs"][77]["rank"] == 0
    assert metadata["logprobs"][77]["decoded_token"] == "tok_77"


def test_env_override_controls_gate_on_worker_and_pd_master(monkeypatch):
    mgr_d = _make_worker_manager(NodeRole.D)
    sp_legacy = SamplingParams()
    sp_legacy.output_top_logprobs = -1
    sp_legacy.prompt_logprobs = -1
    sp_legacy.skip_output_logprobs_metadata = False

    sp_openai = SamplingParams()
    sp_openai.output_top_logprobs = -1
    sp_openai.prompt_logprobs = -1
    sp_openai.skip_output_logprobs_metadata = True

    # LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA=1 forces skip even for legacy requests.
    monkeypatch.setenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", "1")
    assert mgr_d._needs_output_logprobs_metadata(sp_legacy, None) is False
    assert needs_output_logprobs_metadata(sp_legacy, _FakeRequest("/generate")) is False

    # LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA=0 forces populate even when skip flag or OpenAI path is set.
    monkeypatch.setenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", "0")
    assert mgr_d._needs_output_logprobs_metadata(sp_openai, None) is True
    assert needs_output_logprobs_metadata(sp_openai, _FakeRequest("/v1/chat/completions")) is True

    # Legacy object / omitted field defaults safely to populating metadata['logprobs'].
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    legacy_stub = SimpleNamespace(output_top_logprobs=-1, prompt_logprobs=-1)
    assert mgr_d._needs_output_logprobs_metadata(legacy_stub, None) is True

    # Legacy Python attribute `_skip_output_logprobs_metadata` remains honored.
    legacy_skip_stub = SimpleNamespace(
        output_top_logprobs=-1,
        prompt_logprobs=-1,
        _skip_output_logprobs_metadata=True,
    )
    assert mgr_d._needs_output_logprobs_metadata(legacy_skip_stub, None) is False


@pytest.mark.parametrize(
    ("path", "expected_skip"),
    [
        ("/generate", False),
        ("/generate_stream", False),
        ("/", False),
        ("/v1/chat/completions", True),
        ("/v1/completions", True),
        ("/v1/responses", True),
        ("/v1/messages", True),
    ],
)
def test_pd_master_generate_choices_propagates_skip_flag_across_choices(monkeypatch, path, expected_skip):
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    captured_params = []

    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_node_id=1)
    mgr.max_req_total_len = 128
    mgr.tokenizer = _FakeTokenizer()
    mgr.id_gen = SimpleNamespace(generate_id=lambda: 1000)
    mgr.metric_client = SimpleNamespace(counter_inc=lambda *a, **k: None, histogram_observe=lambda *a, **k: None)
    mgr._log_req_header = AsyncMock()
    mgr._skip_output_logprobs_override = None

    async def fake_generate_one(prompt, origin_sampling_params, *args, **kwargs):
        captured_params.append(SamplingParams.from_buffer_copy(origin_sampling_params))
        yield 1000, "ok", {"id": 1, "logprob": -0.1, "logprobs": {}}, FinishStatus(FinishStatus.FINISHED_LENGTH)

    mgr._generate_one = fake_generate_one

    sp = SamplingParams()
    sp.init(tokenizer=mgr.tokenizer, max_new_tokens=4, best_of=2, n=2)
    req = _FakeRequest(path)

    async def _run():
        return [item async for item in mgr._generate_choices("hello", sp, MultimodalParams(), req)]

    results = asyncio.run(_run())
    assert len(results) == 2
    assert len(captured_params) == 2
    assert all(p.skip_output_logprobs_metadata is expected_skip for p in captured_params)


@pytest.mark.parametrize(
    ("path", "expected_skip"),
    [
        ("/generate", False),
        ("/generate_stream", False),
        ("/v1/chat/completions", True),
        ("/v1/responses", True),
        ("/v1/messages", True),
    ],
)
def test_pd_normal_wire_propagation_from_master_to_prefill_and_decode(monkeypatch, path, expected_skip):
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    prompt_ids = [10, 11]
    decode_info = PDDecodeNodeInfo(
        decode_node_id=2,
        pd_master_node_id=1,
        agent_name="decode_agent",
        agent_metadata=b"",
        num_pages=1,
        page_reg_desc=b"",
        request_id=42,
        ready_kv_len=0,
    )
    decode_info_bytes = pd_wire_dumps(decode_info)
    sent_to_p = []
    sent_to_d = []

    p_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=lambda payload: sent_to_p.append(payload)))
    d_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=lambda payload: sent_to_d.append(payload)))
    p_node = SimpleNamespace(pick_websocket=lambda: p_ws, start_args={})
    d_node = SimpleNamespace(pick_websocket=lambda: d_ws, start_args={})

    batches = deque(
        [
            [
                (
                    42,
                    "tok_42",
                    {"count_output_tokens": 1, "node_mode": "prefill", "logprobs": {}},
                    FinishStatus(FinishStatus.FINISHED_LENGTH),
                )
            ]
        ]
    )
    req_status = SimpleNamespace(
        prefill_prompt_ids_event=SimpleNamespace(prompt_ids=prompt_ids),
        up_status_event=SimpleNamespace(upkv_status=SimpleNamespace(pd_kv_trans_params=decode_info_bytes)),
        wait_to_ready=AsyncMock(),
        raise_if_error=lambda: None,
        can_read=AsyncMock(side_effect=[True, False]),
        pop_all_tokens=AsyncMock(side_effect=batches.popleft),
    )
    monkeypatch.setattr(pd_master_mod, "ReqStatus", lambda *args, **kwargs: req_status)

    master = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    master.args = SimpleNamespace(pd_node_id=1)
    master.req_id_to_out_inf = {}
    master.active_req_ids = {42}
    master._wait_for_event_or_disconnect = AsyncMock()
    master._wait_for_prefill_token_if_needed = AsyncMock(return_value=0)
    master._reject_oversized_control_message = lambda **kwargs: None
    master._skip_output_logprobs_override = None

    sp = SamplingParams()
    sp.init(tokenizer=_FakeTokenizer(), max_new_tokens=2)
    sp.group_request_id = 42

    async def _run():
        stream = master.fetch_pd_stream(
            p_node=p_node,
            d_node=d_node,
            prompt="hello",
            sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=_FakeRequest(path),
            origin_request_id=42,
        )
        try:
            await stream.__anext__()
        finally:
            await stream.aclose()

    asyncio.run(_run())

    p_obj = pd_wire_loads(sent_to_p[0])
    d_obj = pd_wire_loads(sent_to_d[0])
    assert p_obj[0] == ObjType.REQ
    assert d_obj[0] == ObjType.REQ
    p_sp = p_obj[1][1]
    d_sp = d_obj[1][1]
    assert p_sp.skip_output_logprobs_metadata is expected_skip
    assert d_sp.skip_output_logprobs_metadata is expected_skip

    # Verify both P and D workers honor the wire-propagated flag identically.
    p_worker = _make_worker_manager(NodeRole.P)
    d_worker = _make_worker_manager(NodeRole.D)
    assert p_worker._needs_output_logprobs_metadata(p_sp, None) is (not expected_skip)
    assert d_worker._needs_output_logprobs_metadata(d_sp, None) is (not expected_skip)


@pytest.mark.parametrize(
    ("path", "expected_skip"),
    [
        ("/generate", False),
        ("/v1/chat/completions", True),
    ],
)
def test_pd_prefill_first_wire_propagation_to_prefill_and_decode(monkeypatch, path, expected_skip):
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    decode_info = PDDecodeNodeInfo(
        decode_node_id=2,
        pd_master_node_id=1,
        agent_name="decode_agent",
        agent_metadata=b"",
        num_pages=1,
        page_reg_desc=b"",
        request_id=55,
        ready_kv_len=0,
    )
    decode_info_bytes = pd_wire_dumps(decode_info)
    sent_to_p = []
    sent_to_d = []

    p_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=lambda payload: sent_to_p.append(payload)))
    d_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=lambda payload: sent_to_d.append(payload)))
    p_node = SimpleNamespace(pick_websocket=lambda: p_ws, start_args={})
    d_node = SimpleNamespace(pick_websocket=lambda: d_ws, start_args={})

    reported = PdPfPrefillPromptIds(group_request_id=55, pd_master_node_id=1, prompt_ids=np.array([10, 11], dtype=np.int64))
    req_status = SimpleNamespace(
        pf_prefill_prompt_ids_event=SimpleNamespace(reported=reported),
        up_status_event=SimpleNamespace(upkv_status=SimpleNamespace(pd_kv_trans_params=decode_info_bytes)),
        d_node=None,
        d_websocket=None,
        wait_to_ready=AsyncMock(),
        raise_if_error=lambda: None,
        can_read=AsyncMock(return_value=False),
    )
    monkeypatch.setattr(pd_master_mod, "ReqStatus", lambda *args, **kwargs: req_status)

    master = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    master.args = SimpleNamespace(pd_node_id=1)
    master.pd_manager = SimpleNamespace(selector=SimpleNamespace(tracks_decode_load=lambda: False))
    master.req_id_to_out_inf = {}
    master.active_req_ids = {55}
    master._wait_for_event_or_disconnect = AsyncMock()
    master.select_decode_node = AsyncMock(return_value=d_node)
    master._reject_oversized_control_message = lambda **kwargs: None
    master._wait_prefill_first_token = AsyncMock(
        return_value=(55, "tok_1", {"count_output_tokens": 1, "node_mode": "prefill", "logprobs": {}}, FinishStatus(FinishStatus.FINISHED_STOP))
    )
    master.abort = AsyncMock()
    master._skip_output_logprobs_override = None

    sp = SamplingParams()
    sp.init(tokenizer=_FakeTokenizer(), max_new_tokens=4)
    sp.group_request_id = 55

    async def _run():
        stream = master.fetch_prefill_first_stream(
            p_node=p_node,
            prompt="hello",
            sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=_FakeRequest(path),
            origin_request_id=55,
        )
        return [item async for item in stream]

    asyncio.run(_run())

    p_obj = pd_wire_loads(sent_to_p[0])
    d_obj = pd_wire_loads(sent_to_d[0])
    assert p_obj[0] == ObjType.PD_PF_PREFILL_REQ
    assert d_obj[0] == ObjType.REQ
    assert p_obj[1][1].skip_output_logprobs_metadata is expected_skip
    assert d_obj[1][1].skip_output_logprobs_metadata is expected_skip


def test_legacy_and_tgi_endpoints_receive_populated_logprobs_in_pd_mode(monkeypatch):
    """End-to-end check: /generate, /generate_stream, and --use_tgi_api return legacy logprobs via PD decode worker."""
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    tok = _FakeTokenizer()
    decode_worker = _make_worker_manager(NodeRole.D, tokenizer=tok)

    class _FakePDMasterManager:
        def __init__(self):
            self.tokenizer = tok
            self.output_grammar_compiler = None
            self.args = SimpleNamespace(enable_return_routed_experts=False)

        async def generate(self, prompt, sampling_params, multimodal_params, request):
            wire_sp = SamplingParams.from_buffer_copy(sampling_params)
            wire_sp.skip_output_logprobs_metadata = not needs_output_logprobs_metadata(sampling_params, request)
            _, (_, recv_sp, _) = pd_wire_loads(pd_wire_dumps((ObjType.REQ, ([1, 2], wire_sp, MultimodalParams()))))
            _, text, metadata, finish_status = await _drain_single_token_async(
                decode_worker, recv_sp, None, token_id=99, logprob=-0.5, rank=2, text="tok_99"
            )
            metadata["prompt_tokens"] = 2
            yield 100, text, metadata, finish_status

    pd_mgr = _FakePDMasterManager()
    expected_token_logprobs = {
        "99": {
            "logprob": pytest.approx(-0.5),
            "rank": 2,
            "decoded_token": "tok_99",
        }
    }

    # 1. /generate (LightLLM)
    gen_resp = asyncio.run(
        api_lightllm.lightllm_generate(
            _FakeRequest("/generate", {"inputs": "hi", "parameters": {"max_new_tokens": 1}}),
            pd_mgr,
        )
    )
    gen_body = json.loads(gen_resp.body.decode("utf-8"))
    assert gen_body["logprobs"] == [expected_token_logprobs]

    # 2. /generate_stream (LightLLM)
    async def _collect_stream(resp):
        chunks = []
        async for chunk in resp.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8")
            for line in chunk.splitlines():
                if line.startswith("data:"):
                    chunks.append(json.loads(line[5:]))
        return chunks

    stream_resp = asyncio.run(
        api_lightllm.lightllm_generate_stream(
            _FakeRequest("/generate_stream", {"inputs": "hi", "parameters": {"max_new_tokens": 1}}),
            pd_mgr,
        )
    )
    stream_chunks = asyncio.run(_collect_stream(stream_resp))
    assert len(stream_chunks) == 1
    assert stream_chunks[0]["token"]["logprobs"] == expected_token_logprobs

    # 3. --use_tgi_api non-streaming
    tgi_resp = asyncio.run(
        api_tgi.tgi_generate_impl(
            _FakeRequest("/generate", {"inputs": "hi", "parameters": {"max_new_tokens": 1}}),
            pd_mgr,
        )
    )
    tgi_body = json.loads(tgi_resp.body.decode("utf-8"))
    assert tgi_body["logprobs"] == [expected_token_logprobs]

    # 4. --use_tgi_api streaming
    tgi_stream_resp = asyncio.run(
        api_tgi.tgi_generate_stream_impl(
            _FakeRequest("/generate_stream", {"inputs": "hi", "parameters": {"max_new_tokens": 1}}),
            pd_mgr,
        )
    )
    tgi_stream_chunks = asyncio.run(_collect_stream(tgi_stream_resp))
    assert len(tgi_stream_chunks) == 1
    assert tgi_stream_chunks[0]["token"]["logprobs"] == expected_token_logprobs


def test_openai_handlers_set_wire_propagated_skip_flag_and_decode_skips_decode_call(monkeypatch):
    """OpenAI chat/completions handlers set the ctypes skip flag, surviving copy+wire so Decode skips decode()."""
    from lightllm.server import api_http, api_openai
    from lightllm.server.api_models import ChatCompletionRequest, CompletionRequest

    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    tok = _FakeTokenizer()
    decode_worker = _make_worker_manager(NodeRole.D, tokenizer=tok)
    observed_wire_flags = []

    async def fake_build_prompt(*args, **kwargs):
        return "prompt"

    async def fake_generate(prompt, sampling_params, multimodal_params, request):
        copied = SamplingParams.from_buffer_copy(sampling_params)
        _, (_, recv_sp, _) = pd_wire_loads(pd_wire_dumps((ObjType.REQ, ([1, 2], copied, MultimodalParams()))))
        observed_wire_flags.append(bool(recv_sp.skip_output_logprobs_metadata))
        _, text, metadata, finish_status = await _drain_single_token_async(
            decode_worker, recv_sp, None, token_id=88, logprob=-0.2, rank=1, text="ok"
        )
        metadata["prompt_tokens"] = 2
        yield 100, text, metadata, finish_status

    monkeypatch.setattr(api_openai, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(
        api_openai,
        "get_env_start_args",
        lambda: SimpleNamespace(
            reasoning_parser=None,
            tool_call_parser=None,
            disable_delay_response_start=False,
        ),
    )
    monkeypatch.setattr(
        api_http.g_objs,
        "httpserver_manager",
        SimpleNamespace(tokenizer=tok, generate=fake_generate, output_grammar_compiler=None),
        raising=False,
    )
    monkeypatch.setattr(
        api_http.g_objs,
        "args",
        SimpleNamespace(tool_call_parser=None, reasoning_parser=None),
        raising=False,
    )

    chat_req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        max_completion_tokens=1,
        stream=False,
    )
    chat_resp = asyncio.run(api_openai.chat_completions_impl(chat_req, _FakeRequest("/v1/chat/completions")))
    assert chat_resp.choices[0].message.content == "ok"

    comp_req = CompletionRequest(model="test", prompt="hi", max_tokens=1, stream=False)
    comp_resp = asyncio.run(api_openai.completions_impl(comp_req, _FakeRequest("/v1/completions")))
    assert comp_resp.choices[0].text == "ok"

    comp_stream_req = CompletionRequest(model="test", prompt="hi", max_tokens=1, stream=True)
    comp_stream_resp = asyncio.run(api_openai.completions_impl(comp_stream_req, _FakeRequest("/v1/completions")))

    async def _drain_sse(resp):
        return [chunk async for chunk in resp.body_iterator]

    assert len(asyncio.run(_drain_sse(comp_stream_resp))) >= 1

    assert observed_wire_flags == [True, True, True]
    assert tok.decode_calls == []


def test_old_master_zero_padded_sampling_params_defaults_safely_to_populating_logprobs(monkeypatch):
    """Older PD Masters leave the tail-padding byte at 0, which safely decodes as skip=False on new workers."""
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    sp = SamplingParams()
    sp.output_top_logprobs = -1
    sp.prompt_logprobs = -1
    raw = bytearray(bytes(sp))
    offset = SamplingParams.skip_output_logprobs_metadata.offset
    raw[offset] = 0
    legacy_sp = SamplingParams.from_buffer_copy(raw)

    _, (_, wire_sp, _) = pd_wire_loads(pd_wire_dumps((ObjType.REQ, ([1, 2], legacy_sp, MultimodalParams()))))
    assert wire_sp.skip_output_logprobs_metadata is False

    decode_worker = _make_worker_manager(NodeRole.D)
    assert decode_worker._needs_output_logprobs_metadata(wire_sp, None) is True
    _, _, metadata, _ = _drain_single_token(decode_worker, wire_sp, None, token_id=12, logprob=-0.3, rank=0)
    assert metadata["logprobs"] == {
        12: {"logprob": pytest.approx(-0.3), "rank": 0, "decoded_token": "tok_12"}
    }

