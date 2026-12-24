"""Unit tests for forwarding thinking.budget_tokens into thinking_token_budget."""

import asyncio
import json
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from lightllm.models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer
from lightllm.server import api_anthropic, api_http, api_openai, build_prompt
from lightllm.server.api_models import ChatCompletionRequest
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.utils.envs_utils import get_env_start_args


@pytest.fixture
def fake_anthropic_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeAdapter:
        def translate_anthropic_to_openai(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
            return (
                {
                    "model": body.get("model", "served-v41"),
                    "max_tokens": body.get("max_tokens", 1024),
                    "messages": body.get("messages", []),
                },
                {},
            )

    monkeypatch.setattr(target=api_anthropic, name="get_anthropic_messages_adapter", value=lambda: _FakeAdapter())


@pytest.mark.parametrize("budget", [0, 8192, 2 ** 31 - 1])
def test_chat_thinking_budget_tokens_forwarded_when_enabled(budget: int) -> None:
    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "solve"}],
        thinking={"type": "enabled", "budget_tokens": budget},
    )
    assert req.thinking_token_budget == budget
    assert req.chat_template_kwargs == {"thinking": True, "enable_thinking": True}


def test_chat_thinking_budget_tokens_overrides_template_kwargs_and_effort() -> None:
    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "solve"}],
        thinking={"type": "enabled", "budget_tokens": 8192},
        chat_template_kwargs={"enable_thinking": False, "drop_thinking": False},
        reasoning_effort="none",
    )
    assert req.thinking_token_budget == 8192
    assert req.chat_template_kwargs == {"thinking": True, "enable_thinking": True, "drop_thinking": False}


@pytest.mark.parametrize("budget", [0, 1024])
def test_chat_disabled_thinking_ignores_budget_tokens(budget: int) -> None:
    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "disabled", "budget_tokens": budget},
    )
    assert req.thinking_token_budget is None
    assert req.chat_template_kwargs == {"thinking": False, "enable_thinking": False}


def test_chat_disabled_thinking_preserves_explicit_thinking_token_budget() -> None:
    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "disabled", "budget_tokens": 1024},
        thinking_token_budget=2048,
    )
    assert req.thinking_token_budget == 2048
    assert req.chat_template_kwargs == {"thinking": False, "enable_thinking": False}


@pytest.mark.parametrize("explicit_budget", [2048, -1, 0])
def test_explicit_thinking_token_budget_overrides_thinking_budget_tokens(explicit_budget: int) -> None:
    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "solve"}],
        thinking={"type": "enabled", "budget_tokens": 8192},
        thinking_token_budget=explicit_budget,
    )
    assert req.thinking_token_budget == explicit_budget


def test_explicit_none_thinking_token_budget_uses_thinking_budget_tokens() -> None:
    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "solve"}],
        thinking={"type": "enabled", "budget_tokens": 8192},
        thinking_token_budget=None,
    )
    assert req.thinking_token_budget == 8192


@pytest.mark.parametrize("thinking_type", ["enabled", "disabled"])
@pytest.mark.parametrize("bad_budget", [-1, -2, True, False, 1.5, "8192", 2 ** 31])
def test_invalid_thinking_budget_tokens_rejected(thinking_type: str, bad_budget: object) -> None:
    with pytest.raises(ValueError, match="budget_tokens"):
        ChatCompletionRequest(
            model="served-v41",
            messages=[{"role": "user", "content": "solve"}],
            thinking={"type": thinking_type, "budget_tokens": bad_budget},
        )


def test_adaptive_thinking_is_rejected() -> None:
    with pytest.raises(ValueError, match="thinking"):
        ChatCompletionRequest(
            model="served-v41",
            messages=[{"role": "user", "content": "solve"}],
            thinking={"type": "adaptive", "budget_tokens": 1024},
        )


@pytest.mark.parametrize("budget", [0, 8192, 2 ** 31 - 1])
def test_anthropic_thinking_budget_tokens_forwarded(fake_anthropic_adapter: None, budget: int) -> None:
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "solve"}],
            "thinking": {"type": "enabled", "budget_tokens": budget},
        }
    )
    assert chat_dict["thinking_token_budget"] == budget
    assert chat_dict["chat_template_kwargs"] == {"enable_thinking": True}
    assert chat_dict["separate_reasoning"] is True
    req = ChatCompletionRequest(**chat_dict)
    assert req.thinking_token_budget == budget


def test_anthropic_disabled_thinking_ignores_budget_tokens(fake_anthropic_adapter: None) -> None:
    disabled_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled", "budget_tokens": 0},
        }
    )
    assert "thinking_token_budget" not in disabled_dict
    assert disabled_dict["chat_template_kwargs"] == {"enable_thinking": False}

    preserved_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled", "budget_tokens": 1024},
            "extra_body": {"thinking_token_budget": 2048},
        }
    )
    assert preserved_dict["thinking_token_budget"] == 2048


@pytest.mark.parametrize("explicit_budget", [2048, -1, 0])
def test_anthropic_explicit_thinking_token_budget_overrides(fake_anthropic_adapter: None, explicit_budget: int) -> None:
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "solve"}],
            "thinking": {"type": "enabled", "budget_tokens": 8192},
            "extra_body": {"thinking_token_budget": explicit_budget},
        }
    )
    assert chat_dict["thinking_token_budget"] == explicit_budget


def test_anthropic_explicit_none_thinking_token_budget_uses_budget_tokens(fake_anthropic_adapter: None) -> None:
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "solve"}],
            "thinking": {"type": "enabled", "budget_tokens": 8192},
            "extra_body": {"thinking_token_budget": None},
        }
    )
    assert chat_dict["thinking_token_budget"] == 8192


@pytest.mark.parametrize(
    "top_level_budget,extra_budget,thinking_budget,expected_budget",
    [
        (1024, 2048, 8192, 1024),
        (0, 2048, 8192, 0),
        (-1, 2048, 8192, -1),
        (False, 2048, 8192, False),
        (None, 2048, 8192, 2048),
        (None, 0, 8192, 0),
        (None, -1, 8192, -1),
        (None, None, 8192, 8192),
        (None, None, 0, 0),
        (None, 2048, None, 2048),
        (None, None, None, None),
    ],
)
def test_anthropic_thinking_token_budget_precedence(
    monkeypatch: pytest.MonkeyPatch,
    top_level_budget: object,
    extra_budget: object,
    thinking_budget: Optional[int],
    expected_budget: object,
) -> None:
    class _PassthroughAdapter:
        def translate_anthropic_to_openai(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
            translated = {
                "model": body.get("model", "served-v41"),
                "max_tokens": body.get("max_tokens", 1024),
                "messages": body.get("messages", []),
            }
            if "thinking_token_budget" in body:
                translated["thinking_token_budget"] = body["thinking_token_budget"]
            return translated, {}

    monkeypatch.setattr(
        target=api_anthropic, name="get_anthropic_messages_adapter", value=lambda: _PassthroughAdapter()
    )
    body: dict[str, Any] = {
        "model": "served-v41",
        "max_tokens": 16384,
        "messages": [{"role": "user", "content": "solve"}],
        "thinking_token_budget": top_level_budget,
        "extra_body": {"thinking_token_budget": extra_budget},
    }
    if thinking_budget is not None:
        body["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(body)
    assert chat_dict["thinking_token_budget"] == expected_budget
    assert type(chat_dict["thinking_token_budget"]) is type(expected_budget)


def test_anthropic_real_adapter_top_level_none_falls_back() -> None:
    pytest.importorskip("litellm")
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "solve"}],
            "thinking": {"type": "enabled", "budget_tokens": 8192},
            "thinking_token_budget": None,
        }
    )
    assert chat_dict["thinking_token_budget"] == 8192


@pytest.mark.parametrize("thinking_type", ["enabled", "disabled"])
@pytest.mark.parametrize("bad_budget", [-1, -2, True, False, 1.5, "8192", 2 ** 31])
def test_anthropic_invalid_thinking_budget_tokens_rejected(
    fake_anthropic_adapter: None, thinking_type: str, bad_budget: object
) -> None:
    with pytest.raises(ValueError, match="budget_tokens"):
        api_anthropic._anthropic_to_chat_request(
            {
                "model": "served-v41",
                "max_tokens": 16384,
                "messages": [{"role": "user", "content": "solve"}],
                "thinking": {"type": thinking_type, "budget_tokens": bad_budget},
            }
        )


def test_anthropic_adaptive_thinking_is_not_translated(fake_anthropic_adapter: None) -> None:
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "served-v41",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": "solve"}],
            "thinking": {"type": "adaptive", "budget_tokens": 1024},
        }
    )
    assert "thinking_token_budget" not in chat_dict
    assert "chat_template_kwargs" not in chat_dict


@pytest.mark.parametrize(
    "thinking_budget,explicit_budget,expected_budget",
    [
        (8192, None, 8192),
        (0, None, 0),
        (8192, 2048, 2048),
    ],
)
def test_chat_completions_wires_thinking_budget_tokens_into_sampling_params(
    monkeypatch: pytest.MonkeyPatch, thinking_budget: int, explicit_budget: Optional[int], expected_budget: int
) -> None:
    captured = {}

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert text == "</think>"
            return [128822]

    async def generate(
        prompt: str, sampling_params: SamplingParams, multimodal_params: object, request=None, compiled_grammar=None
    ):
        assert compiled_grammar is None
        captured["budget"] = sampling_params.constraint_out_params.thinking_token_budget
        captured["end_ids"] = sampling_params.constraint_out_params.guided_reasoning_end.to_list()
        yield 0, "done", {"id": 42, "prompt_tokens": 10}, FinishStatus(FinishStatus.FINISHED_STOP)

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=_FakeTokenizer(), output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(target=api_openai, name="get_env_start_args", value=lambda: args)
    monkeypatch.setattr("lightllm.server.core.objs.sampling_params.get_env_start_args", lambda: args)
    monkeypatch.setattr(target=SamplingParams, name="vocab_size", value=129280, raising=False)
    monkeypatch.setattr(target=api_openai, name="build_prompt", value=AsyncMock(return_value="prompt"))
    monkeypatch.setattr(target=build_prompt, name="tokenizer_supports_force_thinking", value=lambda: True)
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda token: 128822)
    monkeypatch.setattr(target=api_http, name="g_objs", value=SimpleNamespace(args=args, httpserver_manager=manager))

    req = ChatCompletionRequest(
        model="served-v41",
        messages=[{"role": "user", "content": "solve"}],
        thinking={"type": "enabled", "budget_tokens": thinking_budget},
        thinking_token_budget=explicit_budget,
        stream=False,
    )
    resp = asyncio.run(api_openai.chat_completions_impl(req, None))
    assert resp.choices[0].finish_reason == "stop"
    assert captured == {"budget": expected_budget, "end_ids": [128822]}


def test_http_routes_reject_invalid_budget_tokens(
    monkeypatch: pytest.MonkeyPatch, fake_anthropic_adapter: None
) -> None:
    args = StartArgs(model_name="served-v41", reasoning_parser="deepseek-v4")
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(vars(args)))
    get_env_start_args.cache_clear()
    tokenizer = DeepSeekV41Tokenizer(tokenizer=SimpleNamespace(), model_dir="", model_config={"text_config": {}})
    monkeypatch.setattr(
        target=tokenizer,
        name="_get_encoding_module",
        value=lambda: SimpleNamespace(encode_messages=Mock(return_value="prompt")),
    )
    monkeypatch.setattr(target=build_prompt, name="tokenizer", value=tokenizer)
    monkeypatch.setattr(target=build_prompt, name="get_model_type_v1", value=lambda: "deepseek_v41")
    build_prompt.tokenizer_supports_force_thinking.cache_clear()
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda token: 42)
    manager = SimpleNamespace(tokenizer=tokenizer, output_grammar_compiler=None, generate=Mock())
    monkeypatch.setattr(
        target=api_http,
        name="g_objs",
        value=SimpleNamespace(args=args, httpserver_manager=manager, metric_client=Mock()),
    )

    try:
        with closing(TestClient(api_http.app)) as client:
            for bad_budget in (True, False, -1, 2 ** 31):
                chat_resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "Hi"}],
                        "thinking": {"type": "enabled", "budget_tokens": bad_budget},
                    },
                )
                assert chat_resp.status_code == 400, chat_resp.text
                assert "budget_tokens" in chat_resp.json()["error"]["message"]

                msg_resp = client.post(
                    "/v1/messages",
                    json={
                        "model": "served-v41",
                        "max_tokens": 1024,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "thinking": {"type": "enabled", "budget_tokens": bad_budget},
                    },
                )
                assert msg_resp.status_code == 400, msg_resp.text
                assert "budget_tokens" in msg_resp.json()["error"]["message"]
            manager.generate.assert_not_called()
    finally:
        build_prompt.tokenizer_supports_force_thinking.cache_clear()
        get_env_start_args.cache_clear()
