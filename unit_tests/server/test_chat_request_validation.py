import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lightllm.models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer
from lightllm.server import api_http, build_prompt
from lightllm.server.api_models import ChatCompletionRequest, CompletionRequest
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
        ({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"enable_thinking": "false"}}, "boolean"),
        ({"chat_template_kwargs": {"thinking": True, "enable_thinking": False}}, "agree"),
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


_NULLABLE_SAMPLING_FIELDS = [
    "temperature",
    "top_p",
    "n",
    "best_of",
    "presence_penalty",
    "frequency_penalty",
    "do_sample",
    "top_k",
    "repetition_penalty",
    "ignore_eos",
]


@pytest.mark.parametrize(
    "request_cls,body",
    [
        (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
        (CompletionRequest, {"model": "test", "prompt": "Hi"}),
    ],
)
def test_null_sampling_fields_take_their_defaults(request_cls, body):
    fields = [field for field in _NULLABLE_SAMPLING_FIELDS if field in request_cls.model_fields]
    default = request_cls(**body)
    request = request_cls(**body, **dict.fromkeys(fields))
    assert {field: getattr(request, field) for field in fields} == {field: getattr(default, field) for field in fields}


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}),
        ("/v1/completions", {"model": "test", "prompt": "Hi"}),
    ],
)
def test_null_sampling_fields_are_accepted(chat_service, path, body):
    client, _, generate = chat_service
    response = client.post(path, json={**body, **dict.fromkeys(_NULLABLE_SAMPLING_FIELDS)})
    assert response.status_code == 200, response.text
    assert len(response.json()["choices"]) == 1
    sampling_params = generate.call_args.args[1]
    assert sampling_params.n == 1
    assert sampling_params.do_sample is True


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


@pytest.mark.parametrize(
    "fields,thinking_mode,drop_thinking",
    [
        (
            {
                "thinking": {"type": "enabled"},
                "chat_template_kwargs": {"enable_thinking": False, "drop_thinking": False},
            },
            "thinking",
            False,
        ),
        ({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": True}}, "chat", True),
        ({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": True}}, "thinking", True),
        ({"chat_template_kwargs": {"thinking": False}}, "chat", True),
        ({"chat_template_kwargs": {"enable_thinking": True}}, "thinking", True),
        ({"thinking": {"type": "enabled"}}, "thinking", True),
        ({"thinking": {"type": "disabled"}}, "chat", True),
        ({}, "thinking", True),
        ({"chat_template_kwargs": {"drop_thinking": False}}, "thinking", False),
    ],
)
def test_thinking_switch_precedence(chat_service, fields, thinking_mode, drop_thinking):
    client, encoder, _ = chat_service
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}], **fields},
    )
    assert response.status_code == 200, response.text
    assert encoder.call_args.kwargs["thinking_mode"] == thinking_mode
    assert encoder.call_args.kwargs["drop_thinking"] is drop_thinking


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
