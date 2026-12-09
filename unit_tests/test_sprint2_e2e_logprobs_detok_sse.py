"""Sprint-2 E2E unit tests for logprobs gating, shm_logprobs, kv_cache_utils, SSE, detok, HAProxy/Hypercorn."""

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import xxhash
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lightllm.server import api_anthropic, api_openai, api_responses
from lightllm.server.api_models import (
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
    CompletionTokensDetails,
    DeltaMessage,
    FunctionResponse,
    PromptTokensDetails,
    ToolCall,
    UsageInfo,
)
from lightllm.server.core.objs.req import FinishStatus, Req
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.detokenization.decode import decode_token
from lightllm.server.detokenization.decode_req import DecodeReq
from lightllm.server.httpserver.manager import HttpServerManager, ReqStatus
from lightllm.server.httpserver_for_pd_master import multiprocess
from lightllm.server.pd_io_struct import NodeRole
from lightllm.utils.kv_cache_utils import compute_token_list_hash


def _reference_compute_token_list_hash(tokens, page_size: int):
    if len(tokens) == 0:
        return []
    out = []
    hsum = xxhash.xxh3_128()
    calcu_num = (len(tokens) - 1) // page_size
    for i in range(calcu_num):
        chunk = tokens[i * page_size : (i + 1) * page_size]
        hsum.update(np.array(chunk, dtype=np.uint64).tobytes())
        out.append(hsum.intdigest())
    return out


@pytest.mark.parametrize("page_size", [1, 16, 256])
def test_compute_token_list_hash_bit_exact_zero_copy(page_size):
    cases = [
        [],
        [42],
        list(range(page_size)),
        list(range(page_size + 1)),
        [1, 2, 3, 2**40 + 7, 128999] * 200,
        np.arange(page_size * 5 + 3, dtype=np.int64),
        np.arange(page_size * 4 + 1, dtype=np.uint64),
        np.arange(page_size * 8 + 5, dtype=np.int64)[::2],  # non-contiguous
        np.array([-5, -1, 0, 1, 2**62 - 1] * (page_size + 2), dtype=np.int64),
    ]
    for tokens in cases:
        assert compute_token_list_hash(tokens, page_size) == _reference_compute_token_list_hash(tokens, page_size)


def test_req_shm_logprobs_skips_prompt_region_when_prompt_logprobs_disabled():
    class _FakeShmArray:
        def __init__(self, name, shape, dtype):
            self.arr = np.empty(shape, dtype=dtype)
            self.arr["logprob"][:] = 99.0
            self.arr["rank"][:] = 77

        def create_shm(self):
            pass

    req = Req()
    req.index_in_shm_mem = 3
    req.input_len = 128
    req.alloc_shm_numpy_len = 200
    req.sample_params = SamplingParams()
    req.sample_params.prompt_logprobs = -1
    req.sample_params.output_top_logprobs = -1

    import lightllm.server.core.objs.req as req_mod

    orig_shm_array = req_mod.ShmArray
    req_mod.ShmArray = _FakeShmArray
    try:
        req.create_logprobs_shm_array()
        # Prompt prefix untouched; output slots cleanly zero-initialized.
        assert np.all(req.shm_logprobs.arr["logprob"][:128] == 99.0)
        assert np.all(req.shm_logprobs.arr["rank"][:128] == 77)
        assert np.all(req.shm_logprobs.arr["logprob"][128:] == 0.0)
        assert np.all(req.shm_logprobs.arr["rank"][128:] == -1)

        # When prompt_logprobs >= 0, full range must be initialized.
        req.sample_params.prompt_logprobs = 0
        req.create_logprobs_shm_array()
        assert np.all(req.shm_logprobs.arr["logprob"][:] == 0.0)
        assert np.all(req.shm_logprobs.arr["rank"][:] == -1)
    finally:
        req_mod.ShmArray = orig_shm_array


def test_httpserver_gates_legacy_output_logprobs_metadata(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_SKIP_OUTPUT_LOGPROBS_METADATA", raising=False)
    mgr = HttpServerManager.__new__(HttpServerManager)
    mgr.args = SimpleNamespace(use_reward_model=False, enable_return_routed_experts=False)
    mgr.tokenizer = MagicMock()
    mgr._skip_output_logprobs_override = None

    sp_default = SamplingParams()
    sp_default.output_top_logprobs = -1
    sp_default.prompt_logprobs = -1

    # PD mode preserves legacy logprobs unless PD Master propagated skip_output_logprobs_metadata=True.
    mgr.pd_mode = NodeRole.D
    assert mgr._needs_output_logprobs_metadata(sp_default, None) is True
    sp_pd_openai = SamplingParams()
    sp_pd_openai.output_top_logprobs = -1
    sp_pd_openai.prompt_logprobs = -1
    sp_pd_openai.skip_output_logprobs_metadata = True
    assert mgr._needs_output_logprobs_metadata(sp_pd_openai, None) is False

    # Normal mode skips for OpenAI/Responses/Anthropic paths, keeps for /generate.
    mgr.pd_mode = NodeRole.NORMAL
    openai_req = SimpleNamespace(url=SimpleNamespace(path="/v1/chat/completions"))
    resp_req = SimpleNamespace(url=SimpleNamespace(path="/v1/responses"))
    anth_req = SimpleNamespace(url=SimpleNamespace(path="/v1/messages"))
    legacy_req = SimpleNamespace(url=SimpleNamespace(path="/generate"))
    assert mgr._needs_output_logprobs_metadata(sp_default, openai_req) is False
    assert mgr._needs_output_logprobs_metadata(sp_default, resp_req) is False
    assert mgr._needs_output_logprobs_metadata(sp_default, anth_req) is False
    assert mgr._needs_output_logprobs_metadata(sp_default, legacy_req) is True

    # Explicit output_top_logprobs >= 0 or prompt_logprobs >= 0 always enables it.
    sp_lp = SamplingParams()
    sp_lp.output_top_logprobs = 0
    sp_lp.prompt_logprobs = -1
    mgr.pd_mode = NodeRole.D
    assert mgr._needs_output_logprobs_metadata(sp_lp, None) is True

    # Verify _drain_group_req_tokens does NOT invoke get_output_logprobs_metadata when gated.
    req = Req()
    req.request_id = 10
    req.group_req_id = 10
    req.input_len = 1
    req.sample_params = sp_default
    req.shm_prompt_ids = SimpleNamespace(arr=np.array([100, 101], dtype=np.int64))
    req.shm_logprobs = SimpleNamespace(arr=np.array([(0.0, -1), (-0.5, -1)], dtype=[("logprob", np.float32), ("rank", np.int32)]))
    req.finish_status.set_status(FinishStatus.NO_FINISH)
    req.finish_token_index = -1
    req.out_tokens_queue.push("hi", 1, False, 1)
    req.get_output_logprobs_metadata = MagicMock(side_effect=AssertionError("should not be called"))
    req.merge_final_token_metadata = AsyncMock()

    status = ReqStatus(10, None, [req], 0.0, need_output_logprobs_meta=False)
    mgr.req_id_to_out_inf = {10: status}

    asyncio.run(mgr._drain_group_req_tokens(10))
    assert len(status.out_token_info_list) == 1
    _, text, metadata, _ = status.out_token_info_list[0]
    assert text == "hi"
    assert metadata["logprobs"] == {}
    assert metadata["id"] == 101
    assert metadata["logprob"] == pytest.approx(-0.5)


def test_openai_direct_dict_sse_parity_with_pydantic():
    cid = "chatcmpl-test123"
    created = 1700000000
    model = "deepseek-v41"
    choice_nulls = ("logprobs", "token_ids", "finish_reason")
    first_choice_nulls = ("logprobs", "finish_reason")
    final_choice_nulls = ("logprobs", "token_ids", "stop_reason")
    first_resp_nulls = ("prompt_token_ids",)

    # 1. First role chunk
    ref_first = json.loads(
        api_openai._serialize_sse_chunk(
            ChatCompletionStreamResponse(
                id=cid,
                created=created,
                model=model,
                choices=[ChatCompletionStreamResponseChoice(index=0, delta=DeltaMessage(role="assistant", content=""))],
            ),
            first_choice_nulls,
            first_resp_nulls,
        )
    )
    fast_first = api_openai._build_chat_stream_chunk_dict(
        chat_completion_id=cid,
        created_time=created,
        model=model,
        choice_index=0,
        delta={"role": "assistant", "content": ""},
        choice_nulls=first_choice_nulls,
        response_nulls=first_resp_nulls,
    )
    assert fast_first == ref_first

    # 2. Reasoning chunk
    ref_reason = json.loads(
        api_openai._serialize_sse_chunk(
            ChatCompletionStreamResponse(
                id=cid,
                created=created,
                model=model,
                choices=[
                    ChatCompletionStreamResponseChoice(
                        index=0, delta=DeltaMessage(reasoning="think", reasoning_content="think")
                    )
                ],
            ),
            choice_nulls,
        )
    )
    fast_reason = api_openai._build_chat_stream_chunk_dict(
        chat_completion_id=cid,
        created_time=created,
        model=model,
        choice_index=0,
        delta={"reasoning": "think", "reasoning_content": "think"},
        choice_nulls=choice_nulls,
    )
    assert fast_reason == ref_reason

    # 3. Tool call head + args chunks
    ref_tc_head = json.loads(
        api_openai._serialize_sse_chunk(
            ChatCompletionStreamResponse(
                id=cid,
                created=created,
                model=model,
                choices=[
                    ChatCompletionStreamResponseChoice(
                        index=0,
                        delta=DeltaMessage(
                            tool_calls=[
                                ToolCall(
                                    id="call_abc",
                                    index=0,
                                    type="function",
                                    function=FunctionResponse(name="lookup", arguments=""),
                                )
                            ]
                        ),
                    )
                ],
            ),
            choice_nulls,
        )
    )
    fast_tc_head = api_openai._build_chat_stream_chunk_dict(
        chat_completion_id=cid,
        created_time=created,
        model=model,
        choice_index=0,
        delta={
            "tool_calls": [
                api_openai._make_tool_call_dict(
                    tool_call_id="call_abc", index=0, call_type="function", name="lookup", arguments=""
                )
            ]
        },
        choice_nulls=choice_nulls,
    )
    assert fast_tc_head == ref_tc_head

    # 4. Final merged chunk with finish_reason & logprobs
    sample_lp = {"content": [{"token": "ok", "logprob": -0.1, "bytes": [111, 107], "top_logprobs": []}]}
    ref_final = json.loads(
        api_openai._serialize_sse_chunk(
            ChatCompletionStreamResponse(
                id=cid,
                created=created,
                model=model,
                choices=[
                    ChatCompletionStreamResponseChoice(index=0, delta=DeltaMessage(content="ok"), finish_reason="stop")
                ],
            ),
            final_choice_nulls,
            logprobs=sample_lp,
        )
    )
    fast_final = api_openai._build_chat_stream_chunk_dict(
        chat_completion_id=cid,
        created_time=created,
        model=model,
        choice_index=0,
        delta={"content": "ok"},
        finish_reason="stop",
        choice_nulls=final_choice_nulls,
        logprobs=sample_lp,
    )
    assert fast_final == ref_final

    # 5. Usage chunk parity
    ref_usage = ChatCompletionStreamResponse(
        id=cid,
        created=created,
        model=model,
        choices=[],
        usage=UsageInfo(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=2),
        ),
    ).model_dump(exclude_none=True)
    fast_usage = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }
    assert fast_usage == ref_usage


def test_responses_and_anthropic_consume_structured_dicts_without_json_loads(monkeypatch):
    sample_chunks = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": {"reasoning_content": "plan"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        },
    ]

    async def dict_gen():
        for c in sample_chunks:
            yield c

    async def sse_gen():
        for c in sample_chunks:
            yield f"data: {json.dumps(c)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    async def collect(gen):
        return [item async for item in gen]

    # Forbid json.loads during structured dict consumption to prove zero double-JSON parse.
    orig_resp_loads = api_responses.json.loads
    orig_anth_loads = api_anthropic.json.loads
    monkeypatch.setattr(api_responses.json, "loads", MagicMock(side_effect=AssertionError("unexpected json.loads")))
    monkeypatch.setattr(api_anthropic.json, "loads", MagicMock(side_effect=AssertionError("unexpected json.loads")))

    resp_from_dicts = asyncio.run(collect(api_responses._openai_sse_to_responses_events(dict_gen(), {"model": "m"})))
    anth_from_dicts = asyncio.run(
        collect(api_anthropic._openai_sse_to_anthropic_events(dict_gen(), requested_model="m", message_id="msg_1"))
    )

    monkeypatch.setattr(api_responses.json, "loads", orig_resp_loads)
    monkeypatch.setattr(api_anthropic.json, "loads", orig_anth_loads)

    resp_from_sse = asyncio.run(collect(api_responses._openai_sse_to_responses_events(sse_gen(), {"model": "m"})))
    anth_from_sse = asyncio.run(
        collect(api_anthropic._openai_sse_to_anthropic_events(sse_gen(), requested_model="m", message_id="msg_1"))
    )

    # Compare parsed event types & payloads (ignoring random response/item UUIDs in Responses).
    def _parse_events(raw_list):
        parsed = []
        for raw in raw_list:
            lines = raw.decode("utf-8").strip().splitlines()
            ev = lines[0].removeprefix("event: ")
            data = json.loads(lines[1].removeprefix("data: "))
            parsed.append((ev, data))
        return parsed

    assert _parse_events(anth_from_dicts) == _parse_events(anth_from_sse)
    resp_ev_dicts = [ev for ev, _ in _parse_events(resp_from_dicts)]
    resp_ev_sse = [ev for ev, _ in _parse_events(resp_from_sse)]
    assert resp_ev_dicts == resp_ev_sse
    assert "response.output_text.delta" in resp_ev_dicts
    assert "response.completed" in resp_ev_dicts


def test_detok_single_token_prefix_cache_halves_ffi_calls_and_preserves_utf8():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)

    prompt_ids = tokenizer.encode("hi", add_special_tokens=False)
    text_out = "hello world 你好 🚀 hello world"
    output_ids = tokenizer.encode(text_out, add_special_tokens=False)

    req = SimpleNamespace(
        request_id=1,
        group_req_id=1,
        input_len=len(prompt_ids),
        shm_prompt_ids=SimpleNamespace(arr=np.array(prompt_ids + output_ids, dtype=np.int64)),
        sample_params=SimpleNamespace(
            print_eos_token=False, skip_special_tokens=True, add_spaces_between_special_tokens=False
        ),
    )
    decode_req = DecodeReq(req)

    # Count actual _decode_ids invocations.
    import lightllm.server.detokenization.decode as decode_mod

    calls = [0]
    orig_decode_ids = decode_mod._decode_ids

    def counting_decode_ids(*args, **kwargs):
        calls[0] += 1
        return orig_decode_ids(*args, **kwargs)

    decode_mod._decode_ids = counting_decode_ids
    try:
        pieces = []
        for tid in output_ids:
            decode_req.output_ids.append(tid)
            pieces.append(decode_token(tokenizer, decode_req, tid, []))
    finally:
        decode_mod._decode_ids = orig_decode_ids

    assert "".join(pieces) == text_out
    assert decode_req.read_offset == len(prompt_ids) + len(output_ids)
    assert decode_req.prefix_offset == len(prompt_ids) + len(output_ids) - 1
    # Repeated tokens hit the single-token cache, so total calls are strictly well below 2*N.
    # (N read_tokens calls + <= unique single-token misses << 2*N)
    assert calls[0] < int(len(output_ids) * 1.65)


def test_detok_split_utf8_prompt_boundary_never_corrupts_next_token():
    # Regression for Codex finding: prompt ending with incomplete UTF-8 lead byte 0xE2,
    # followed by continuation bytes 0x82 0xAC ('€') and 'x' and 'y'.
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)

    euro_ids = tokenizer.encode("€xy", add_special_tokens=False)
    prompt_ids = [euro_ids[0]]  # orphan lead byte 0xE2
    output_ids = euro_ids[1:]  # 0x82, 0xAC, 'x', 'y'

    req = SimpleNamespace(
        request_id=2,
        group_req_id=2,
        input_len=len(prompt_ids),
        shm_prompt_ids=SimpleNamespace(arr=np.array(prompt_ids + output_ids, dtype=np.int64)),
        sample_params=SimpleNamespace(
            print_eos_token=False, skip_special_tokens=True, add_spaces_between_special_tokens=False
        ),
    )
    decode_req = DecodeReq(req)
    pieces = []
    for tid in output_ids:
        decode_req.output_ids.append(tid)
        pieces.append(decode_token(tokenizer, decode_req, tid, []))
    assert "".join(pieces).endswith("xy")
    assert "\ufffd" not in "".join(pieces)


def test_haproxy_keepalive_buffers_and_hypercorn_timeout(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_MASTER_HAPROXY_HTTPLOG", raising=False)
    args = StartArgs(run_mode="pd_master", host="127.0.0.1", port=8000, httpserver_workers=4)
    cfg = multiprocess._build_haproxy_config(args, [8100, 8101, 8102, 8103], Path("/tmp/test-h.state"))
    assert "option http-keep-alive" in cfg
    assert "http-reuse safe" in cfg
    assert "option http-server-close" not in cfg
    assert "tune.bufsize 65536" in cfg
    assert "tune.rcvbuf.client 262144" in cfg
    assert "option dontlog-normal" in cfg
    assert "option httplog" not in cfg

    monkeypatch.setenv("LIGHTLLM_PD_MASTER_HAPROXY_HTTPLOG", "1")
    cfg_log = multiprocess._build_haproxy_config(args, [8100, 8101], Path("/tmp/test-h.state"))
    assert "option httplog" in cfg_log

    monkeypatch.delenv("LIGHTLLM_HYPERCORN_KEEP_ALIVE_TIMEOUT", raising=False)
    monkeypatch.delenv("LIGHTLLM_PD_MASTER_HTTP_KEEP_ALIVE_TIMEOUT", raising=False)
    import lightllm.server.hypercorn_config as hc

    importlib.reload(hc)
    assert hc.keep_alive_timeout == 300
