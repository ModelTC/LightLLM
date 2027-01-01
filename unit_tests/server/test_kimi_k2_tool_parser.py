import json
import re

import pytest

from lightllm.server.api_models import Tool
from lightllm.server.function_call_parser import FunctionCallParser


def make_tools(name):
    return [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            }
        )
    ]


def kimi_text(name):
    return (
        "Let me check.<|tool_calls_section_begin|><|tool_call_begin|>"
        f'functions.{name}:0<|tool_call_argument_begin|>{{"q": "x"}}<|tool_call_end|>'
        "<|tool_calls_section_end|>"
    )


def special_token_pieces(text):
    # Special tokens arrive whole when streaming; split the rest into small pieces.
    pieces = []
    for part in re.split(r"(<\|[a-z_]+\|>)", text):
        if part.startswith("<|"):
            pieces.append(part)
        else:
            pieces.extend(part[i : i + 3] for i in range(0, len(part), 3))
    return [piece for piece in pieces if piece]


NAMES = ["get_weather", "get-weather", "brave-search.web_search"]


@pytest.mark.parametrize("name", NAMES)
def test_kimi_k2_parses_tool_names_with_hyphens(name):
    normal, calls = FunctionCallParser(make_tools(name), "kimi_k2").parse_non_stream(kimi_text(name))
    assert normal == "Let me check."
    assert [(call.name, json.loads(call.parameters)) for call in calls] == [(name, {"q": "x"})]


@pytest.mark.parametrize("name", NAMES)
def test_kimi_k2_streams_tool_names_with_hyphens(name):
    parser = FunctionCallParser(make_tools(name), "kimi_k2")
    normal = ""
    names = []
    arguments = ""
    for piece in special_token_pieces(kimi_text(name)):
        text, calls = parser.parse_stream_chunk(piece)
        normal += text
        for call in calls:
            if call.name is not None:
                names.append(call.name)
            arguments += call.parameters
    assert normal == "Let me check."
    assert names == [name]
    assert json.loads(arguments) == {"q": "x"}
