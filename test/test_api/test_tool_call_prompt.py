import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from jinja2 import StrictUndefined, Template
from pydantic import ValidationError

from lightllm.server import api_openai, build_prompt
from lightllm.server.api_models import ChatCompletionRequest, FunctionResponse


@pytest.mark.parametrize(
    ("arguments", "expected", "warns"),
    [
        ('{"command": "cd /tmp && cat >', "", True),
        pytest.param('{"command":"' + "x" * 18000, "", True, id="long-truncated-json"),
        ('{"command": "cd /tmp && cat >"}', "command=cd /tmp && cat >", False),
        ({"command": "pwd"}, "command=pwd", False),
        ('["first"]', "", True),
        ('"private argument"', "", True),
        ("42", "", True),
        ("true", "", True),
        (["private argument"], "", True),
        (False, "", True),
        ("null", "", False),
        ("", "", False),
        (None, "", False),
    ],
)
def test_tool_call_history_renders(monkeypatch, arguments, expected, warns):
    template = Template(
        "{% for call in conversation[1].tool_calls %}"
        "{{ call.function.name }}({% for key, value in call.function.arguments.items() %}"
        "{{ key }}={{ value }}{% endfor %}){% endfor %}|{{ conversation[2].content }}",
        undefined=StrictUndefined,
    )
    request = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "Run the tools"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "first", "function": {"name": "run_shell", "arguments": arguments}},
                    {"id": "second", "function": {"name": "lookup", "arguments": '{"id": 7}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "first", "content": "Tool result"},
        ]
    )
    warning = Mock()
    monkeypatch.setattr(build_prompt.logger, "warning", warning)
    monkeypatch.setattr(build_prompt, "get_model_type_v1", lambda: None)
    monkeypatch.setattr(build_prompt, "tokenizer", SimpleNamespace(apply_chat_template=template.render))
    monkeypatch.setattr(api_openai, "_is_force_thinking_mode", lambda request: False)

    prompt = asyncio.run(build_prompt.build_prompt(request, tools=None))
    assert prompt == f"run_shell({expected})lookup(id=7)|Tool result"
    assert request.messages[1].tool_calls[0].function.arguments == arguments
    assert warning.call_count == int(warns)
    if warns:
        message, *details = warning.call_args.args
        assert str(arguments) not in message % tuple(details)


def test_empty_tool_calls_only_removed_from_assistant_history():
    messages = [{"role": "assistant", "tool_calls": []}, {"role": "tool", "content": "result", "tool_calls": []}]
    build_prompt._normalize_tool_call_arguments(messages)
    assert messages == [{"role": "assistant"}, {"role": "tool", "content": "result", "tool_calls": []}]


def test_response_arguments_are_strings():
    fragment = '{"command":'
    assert FunctionResponse(arguments=fragment).arguments == fragment
    with pytest.raises(ValidationError):
        FunctionResponse(arguments={"command": "pwd"})
