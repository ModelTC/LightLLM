import json
import pickle
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from lightllm.server import api_http, api_openai
from lightllm.server.api_models import CompletionRequest
from lightllm.server.core.objs import FinishStatus


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _make_tokenizer():
    vocab = {
        "hello": 0,
        "Ġworld": 1,
        "Ġthere": 2,
        "Ġfriend": 3,
        "!": 4,
        "?": 5,
        ".": 6,
        "<eos>": 7,
    }
    backend = Tokenizer(models.BPE(vocab, []))
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


@pytest.mark.parametrize("bad_logprobs", [-1, 21, 1.5, True, False])
def test_invalid_completions_logprobs_rejected(bad_logprobs):
    with pytest.raises(ValidationError):
        CompletionRequest(model="default", prompt="hello", logprobs=bad_logprobs)


@pytest.mark.parametrize("logprobs_k,expected_topk", [(None, -1), (0, 0), (1, 1), (3, 3)])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.anyio
async def test_completions_logprobs_non_stream_and_stream(monkeypatch, logprobs_k, expected_topk, stream):
    tokenizer = _make_tokenizer()

    steps = [
        (1, " world", -0.25, [(1, -0.25), (2, -1.25), (3, -2.5)]),
        (4, "!", -0.5, [(4, -0.5), (5, -1.5), (6, -2.25)]),
    ]

    async def generate(prompt, params, *args, **kwargs):
        assert params.output_top_logprobs == expected_topk
        assert pickle.loads(pickle.dumps(params)).output_top_logprobs == expected_topk
        for step_idx, (tok_id, text, lp, top_cands) in enumerate(steps):
            metadata = {
                "id": tok_id,
                "logprob": lp,
                "prompt_tokens": 1,
                "is_first_token": step_idx == 0,
                "output_top_logprobs": top_cands[: max(0, expected_topk)] if expected_topk > 0 else [],
            }
            status = FinishStatus(FinishStatus.FINISHED_STOP if step_idx == len(steps) - 1 else FinishStatus.NO_FINISH)
            yield 0, text, metadata, status

    monkeypatch.setattr(
        api_http.g_objs,
        "httpserver_manager",
        SimpleNamespace(tokenizer=tokenizer, generate=generate, output_grammar_compiler=None),
        raising=False,
    )

    request = CompletionRequest(model="default", prompt="hello", logprobs=logprobs_k, stream=stream)
    response = await api_openai.completions_impl(request, SimpleNamespace())

    if stream:
        stream_choices = []
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode()
            for line in chunk.splitlines():
                if line.startswith("data: {"):
                    payload = json.loads(line[6:])
                    stream_choices.extend(payload["choices"])
        assert len(stream_choices) == 2
        if logprobs_k is None:
            assert all(c["logprobs"] is None for c in stream_choices)
            return
        merged = {
            "tokens": [t for c in stream_choices for t in c["logprobs"]["tokens"]],
            "token_logprobs": [lp for c in stream_choices for lp in c["logprobs"]["token_logprobs"]],
            "top_logprobs": [tp for c in stream_choices for tp in c["logprobs"]["top_logprobs"]],
            "text_offset": [off for c in stream_choices for off in c["logprobs"]["text_offset"]],
        }
    else:
        body = response.model_dump()
        assert len(body["choices"]) == 1
        merged = body["choices"][0]["logprobs"]
        if logprobs_k is None:
            assert merged is None
            return

    assert merged["tokens"] == [" world", "!"]
    assert merged["token_logprobs"] == [-0.25, -0.5]
    assert merged["text_offset"] == [0, 6]
    if logprobs_k == 0:
        assert merged["top_logprobs"] == [{}, {}]
    elif logprobs_k == 1:
        assert merged["top_logprobs"] == [{" world": -0.25}, {"!": -0.5}]
    elif logprobs_k == 3:
        assert merged["top_logprobs"] == [
            {" world": -0.25, " there": -1.25, " friend": -2.5},
            {"!": -0.5, "?": -1.5, ".": -2.25},
        ]


def test_build_logprobs_data_includes_sampled_token_when_outside_topk():
    tokenizer = _make_tokenizer()
    req = CompletionRequest(model="default", prompt="hello", logprobs=2)
    result = {
        "prompt_text": "hello",
        "token_infos": [
            {
                "text": " friend",
                "id": 3,
                "logprob": -3.5,
                "output_top_logprobs": [(1, -0.2), (2, -1.1)],
            }
        ],
    }
    data = api_openai._build_logprobs_data(result, req, tokenizer)
    assert data["tokens"] == [" friend"]
    assert data["token_logprobs"] == [-3.5]
    assert data["text_offset"] == [0]
    assert data["top_logprobs"] == [{" world": -0.2, " there": -1.1, " friend": -3.5}]
