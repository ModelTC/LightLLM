import asyncio
from types import SimpleNamespace

import pytest
from jinja2 import StrictUndefined, Template

from lightllm.server import api_openai, build_prompt
from lightllm.server.api_models import ChatCompletionRequest


@pytest.mark.parametrize("model_type", ["glm5_next", "glm5_next_text"])
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"command": "cd /tmp && cat >', '_raw_arguments={"command": "cd /tmp && cat >'),
        ('{"command": "cd /tmp && cat >"}', "command=cd /tmp && cat >"),
        ('["first"]', '_raw_arguments=["first"]'),
        ("null", "_raw_arguments=null"),
        ("", ""),
        (None, ""),
    ],
)
def test_glm_tool_call_history_renders(monkeypatch, model_type, arguments, expected):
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
    monkeypatch.setattr(build_prompt, "get_model_type_v1", lambda: model_type)
    monkeypatch.setattr(build_prompt, "tokenizer", SimpleNamespace(apply_chat_template=template.render))
    monkeypatch.setattr(api_openai, "_is_force_thinking_mode", lambda request: False)

    prompt = asyncio.run(build_prompt.build_prompt(request, tools=None))
    assert prompt == f"run_shell({expected})lookup(id=7)|Tool result"
    assert request.messages[1].tool_calls[0].function.arguments == arguments


def test_invalid_arguments_preserved_for_templates_accepting_strings():
    arguments = '{"command":"unfinished'
    function = {"name": "run_shell", "arguments": arguments}
    build_prompt._normalize_tool_call_arguments([{"tool_calls": [{"function": function}]}], require_object=False)
    assert function["arguments"] == arguments
