import json

from lightllm.server.api_models import Tool
from lightllm.server.function_call_parser import FunctionCallParser

TOOLS = [
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}},
            },
        }
    ),
]

EXPECTED_CALLS = [("get_weather", {"city": "Paris"}), ("get_time", {"timezone": "UTC"})]

# Incremental detokenization of the same two calls by Mistral-7B-Instruct-v0.3 and by
# Mistral-Nemo-Instruct-2407, whose Tekken tokenizer puts no space before the array.
SENTENCEPIECE_CALL_DELTAS = (
    ["[TOOL_CALLS]", " [", '{"', "name", '":', ' "', "get", "_", "we", "ather", '",', ' "', "arguments", '":', ' {"']
    + ["city", '":', ' "', "Par", "is", '"', "}},", ' {"', "name", '":', ' "', "get", "_", "time", '",', ' "']
    + ["arguments", '":', ' {"', "time", "zone", '":', ' "', "UTC", '"', "}}", "]"]
)
TEKKEN_CALL_DELTAS = (
    ["[TOOL_CALLS]", "[", '{"', "name", '":', ' "', "get", "_", "weather", '",', ' "', "arguments", '":', ' {"']
    + ["city", '":', ' "', "Paris", '"', "}},", ' {"', "name", '":', ' "', "get", "_time", '",', ' "']
    + ["arguments", '":', ' {"', "time", "zone", '":', ' "', "UTC", '"}}', "]"]
)


def _stream(deltas):
    parser = FunctionCallParser(tools=TOOLS, tool_call_parser="mistral")
    content = ""
    names = []
    arguments = {}
    for delta in deltas:
        normal_text, calls = parser.parse_stream_chunk(delta)
        content += normal_text
        for call in calls:
            if call.name:
                names.append(call.name)
            arguments[call.tool_index] = arguments.get(call.tool_index, "") + (call.parameters or "")
    return content, names, [json.loads(arguments[i]) for i in sorted(arguments)]


def test_streamed_text_keeps_closing_brackets():
    deltas = ["The", " answer", " is", " [", "1", ",", " ", "2", "]", " or", " `", "a", "[", "i", "]", "`."]
    content, names, arguments = _stream(deltas)
    assert content == "The answer is [1, 2] or `a[i]`."
    assert names == []
    assert arguments == []


def test_streamed_calls_drop_only_the_bracket_closing_the_array():
    content, names, arguments = _stream(SENTENCEPIECE_CALL_DELTAS + ["\n", "See", " [", "1", "]."])
    assert names == [name for name, _ in EXPECTED_CALLS]
    assert arguments == [args for _, args in EXPECTED_CALLS]
    assert content == "\nSee [1]."


def test_streamed_calls_with_the_separator_split_across_deltas():
    split_at = SENTENCEPIECE_CALL_DELTAS.index("}},")
    deltas = SENTENCEPIECE_CALL_DELTAS[:split_at] + ["}}", ","] + SENTENCEPIECE_CALL_DELTAS[split_at + 1 :]
    content, names, arguments = _stream(deltas)
    assert content == ""
    assert names == [name for name, _ in EXPECTED_CALLS]
    assert arguments == [args for _, args in EXPECTED_CALLS]


def test_tekken_calls_without_space_after_marker():
    parser = FunctionCallParser(tools=TOOLS, tool_call_parser="mistral")
    text = "".join(TEKKEN_CALL_DELTAS)
    assert parser.has_tool_call(text)
    normal_text, calls = parser.parse_non_stream(text)
    assert normal_text == ""
    assert [(call.name, json.loads(call.parameters)) for call in calls] == EXPECTED_CALLS

    content, names, arguments = _stream(TEKKEN_CALL_DELTAS)
    assert content == ""
    assert names == [name for name, _ in EXPECTED_CALLS]
    assert arguments == [args for _, args in EXPECTED_CALLS]
