import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lightllm.models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer
from lightllm.server import api_http, build_prompt
from lightllm.server.core.objs import FinishStatus, StartArgs
from lightllm.utils.envs_utils import get_env_start_args


@pytest.fixture
def chat_service(monkeypatch):
    args = StartArgs(model_name="served-v41", reasoning_parser="deepseek-v4")
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(vars(args)))
    get_env_start_args.cache_clear()
    encoder = Mock(return_value="rendered prompt")
    tokenizer = DeepSeekV41Tokenizer(SimpleNamespace(), "", {"text_config": {}})
    monkeypatch.setattr(tokenizer, "_get_encoding_module", lambda: SimpleNamespace(encode_messages=encoder))
    monkeypatch.setattr(build_prompt, "tokenizer", tokenizer)
    monkeypatch.setattr(build_prompt, "get_model_type_v1", lambda: "deepseek_v41")
    build_prompt.tokenizer_supports_force_thinking.cache_clear()
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda token: 42)

    async def generate(prompt, sampling_params, *args, **kwargs):
        for index in range(sampling_params.n):
            yield index, "OK", {"id": 1, "prompt_tokens": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

    manager = SimpleNamespace(tokenizer=tokenizer, output_grammar_compiler=None, generate=Mock(wraps=generate))
    monkeypatch.setattr(
        api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager, metric_client=Mock())
    )
    # Exercise the ASGI route with the test manager, without starting inference workers.
    with closing(TestClient(api_http.app)) as client:
        yield client, encoder, manager.generate
    build_prompt.tokenizer_supports_force_thinking.cache_clear()
    get_env_start_args.cache_clear()


@pytest.mark.parametrize(
    "fields,error",
    [
        ({"messages": []}, "messages"),
        ({"messages": [{"role": "user"}]}, "content"),
        ({"messages": [{"role": "system"}]}, "content"),
        ({"messages": [{"role": "tool", "tool_call_id": "t"}]}, "content"),
        ({"tools": [{"type": "function", "function": {"name": ""}}]}, "name"),
        ({"tools": [{"type": "function", "function": {}}]}, "name"),
        ({"tool_choice": {"type": "function", "function": {"name": ""}}}, "name"),
        ({"thinking": "yes"}, "thinking"),
        ({"thinking": {"type": "bad"}}, "thinking"),
        ({"thinking": {}}, "thinking"),
        ({"chat_template_kwargs": {"enable_thinking": "false"}}, "boolean"),
        ({"chat_template_kwargs": {"thinking": True, "enable_thinking": False}}, "agree"),
        ({"thinking": {"type": "disabled"}, "enable_thinking": True}, "agree"),
        ({"n": 9}, "8"),
    ],
)
def test_invalid_chat_request_returns_400_before_generation(chat_service, fields, error):
    client, _, generate = chat_service
    response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}], **fields})
    assert response.status_code == 400, response.text
    body = response.json()["error"]
    assert body["type"] == "BadRequestError"
    assert error in body["message"]
    generate.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("effort", [{}, {"reasoning_effort": "medium"}])
def test_disabled_thinking_returns_content(chat_service, stream, effort):
    client, encoder, _ = chat_service
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": stream,
            "thinking": {"type": "disabled"},
            **effort,
        },
    )
    assert response.status_code == 200, response.text
    assert encoder.call_args.kwargs["thinking_mode"] == "chat"
    if stream:
        chunks = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: {")]
        messages = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        assert all(chunk["model"] == "served-v41" for chunk in chunks)
    else:
        assert response.json()["model"] == "served-v41"
        messages = [response.json()["choices"][0]["message"]]
    assert "".join(message.get("content") or "" for message in messages) == "OK"
    assert all(not message.get("reasoning") and not message.get("reasoning_content") for message in messages)


def test_top_level_thinking_overrides_chat_template_kwargs_default(chat_service):
    client, encoder, _ = chat_service
    # Matches production TokenHub payload: top-level thinking overrides legacy template default.
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "enabled"},
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert response.status_code == 200, response.text
    assert encoder.call_args.kwargs["thinking_mode"] == "thinking"

    response_off = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "disabled"},
            "chat_template_kwargs": {"thinking": True},
        },
    )
    assert response_off.status_code == 200, response_off.text
    assert encoder.call_args.kwargs["thinking_mode"] == "chat"


def test_explicit_thinking_preserves_other_template_options(chat_service):
    client, encoder, _ = chat_service
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "enabled"},
            "chat_template_kwargs": {"thinking": True, "drop_thinking": False},
            "reasoning_effort": "minimal",
        },
    )
    assert response.status_code == 200, response.text
    assert encoder.call_args.kwargs["thinking_mode"] == "thinking"
    assert encoder.call_args.kwargs["reasoning_effort"] == "low"
    assert encoder.call_args.kwargs["drop_thinking"] is False


def test_max_choices_with_replayed_tool_call(chat_service):
    client, encoder, _ = chat_service
    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t", "content": "ok"},
    ]
    response = client.post("/v1/chat/completions", json={"model": "test", "messages": messages, "n": 8})
    assert response.status_code == 200, response.text
    assert response.json()["model"] == "test"
    assert [choice["index"] for choice in response.json()["choices"]] == list(range(8))
    assert encoder.call_args.args[0][1]["tool_calls"][0]["function"]["name"] == "f"


def test_chat_completions_accepts_anthropic_messages_payload(chat_service):
    client, encoder, _ = chat_service
    payload = {
        "model": "served-v41",
        "max_tokens": 1024,
        "system": [{"type": "text", "text": "You are a coding assistant."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Run ls"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need to call Bash."},
                    {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"cmd": "ls"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.py"}],
            },
        ],
        "tools": [
            {
                "name": "Bash",
                "description": "Execute shell command",
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
        "thinking": {"type": "enabled"},
        "stream": False,
    }
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200, response.text
    msg = response.json()["choices"][0]["message"]
    assert (msg.get("content") or "") + (msg.get("reasoning") or "") == "OK"
    assert encoder.call_args.kwargs["thinking_mode"] == "thinking"


def test_chat_completions_accepts_openai_responses_payload(chat_service):
    client, _, _ = chat_service
    payload = {
        "model": "served-v41",
        "instructions": "Be concise.",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
            {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": "*** Begin Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_1", "output": "ok"},
        ],
        "tools": [
            {
                "type": "function",
                "name": "wait",
                "description": "Wait briefly",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "max_output_tokens": 256,
        "tool_choice": "auto",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200, response.text
    chunks = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: {")]
    assert any(
        c.get("choices") and ((c["choices"][0]["delta"].get("content") or "") + (c["choices"][0]["delta"].get("reasoning") or "")) == "OK"
        for c in chunks
    )


def test_chat_completions_accepts_flat_function_tools(chat_service):
    client, _, _ = chat_service
    payload = {
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Look up item",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    }
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["model"] == "served-v41"
