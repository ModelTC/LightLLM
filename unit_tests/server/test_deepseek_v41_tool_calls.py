import json

import pytest

from lightllm.server.api_models import Tool
from lightllm.server.function_call_parser import FunctionCallParser


BOT = "<｜DSML｜ calls>"
EOT = "</｜DSML｜ calls>"


def _tools():
    return [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ),
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ),
    ]


def _parse(parts, flush=True):
    parser = FunctionCallParser(_tools(), "deepseekv41")
    normal = []
    calls = []
    for part in parts:
        text, emitted = parser.parse_stream_chunk(part)
        normal.append(text)
        calls.extend(emitted)
    if flush:
        text, emitted = parser.flush()
        normal.append(text)
        calls.extend(emitted)
    return "".join(normal), calls


def _calls_by_name(calls):
    grouped = {}
    names = {}
    for call in calls:
        grouped.setdefault(call.tool_index, [])
        grouped[call.tool_index].append(call.parameters or "")
        if call.name is not None:
            names[call.tool_index] = call.name
    return [(names[index], "".join(grouped[index])) for index in sorted(names)]


def test_empty_invoke_arguments_are_an_empty_json_object():
    normal, calls = _parse([f'{BOT}<｜DSML｜ invoke name="weather"></｜DSML｜ invoke>{EOT}'])

    assert normal == ""
    assert _calls_by_name(calls) == [("weather", "{}")]
    assert json.loads(calls[0].parameters) == {}


def test_multiple_calls_survive_one_streaming_block():
    text = (
        f'{BOT}<｜DSML｜ invoke name="weather"><｜DSML｜ parameter name="city" string="true">Paris'
        f'</｜DSML｜ parameter></｜DSML｜ invoke><｜DSML｜ invoke name="search">'
        f'<｜DSML｜ parameter name="q" string="true">news</｜DSML｜ parameter></｜DSML｜ invoke>{EOT}'
    )
    normal, calls = _parse([text])

    assert normal == ""
    assert _calls_by_name(calls) == [("weather", '{"city": "Paris"}'), ("search", '{"q": "news"}')]


def test_character_sized_chunks_match_whole_input():
    text = f'{BOT}<｜DSML｜ invoke name="weather"><｜DSML｜ parameter name="n" string="false">42</｜DSML｜ parameter>'
    text += f"</｜DSML｜ invoke>{EOT}"
    normal, calls = _parse(list(text))

    assert normal == ""
    assert _calls_by_name(calls) == [("weather", '{"n": 42}')]


def test_unclosed_invoke_is_recovered_by_normal_eos_flush():
    normal, calls = _parse(
        [f'{BOT}<｜DSML｜ invoke name="weather">', '<｜DSML｜ parameter name="city" string="true">Paris']
    )

    assert normal == ""
    assert _calls_by_name(calls) == [("weather", '{"city": "Paris"}')]


def test_calls_close_recovers_parameter_before_missing_invoke_close():
    normal, calls = _parse(
        [f'{BOT}<｜DSML｜ invoke name="weather"><｜DSML｜ parameter name="city" string="true">Paris{EOT}']
    )

    assert normal == ""
    assert _calls_by_name(calls) == [("weather", '{"city": "Paris"}')]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_non_standard_json_numbers_are_rejected(value):
    text = (
        f'{BOT}<｜DSML｜ invoke name="weather"><｜DSML｜ parameter name="n" string="false">{value}'
        f"</｜DSML｜ parameter></｜DSML｜ invoke>{EOT}"
    )
    _, calls = _parse([text])

    assert _calls_by_name(calls) == [("weather", "{}")]


def test_literal_dsml_in_string_parameter_is_not_a_second_call():
    literal = '<｜DSML｜ invoke name="weather">'
    text = (
        f'{BOT}<｜DSML｜ invoke name="weather"><｜DSML｜ parameter name="message" string="true">'
        f"keep {literal} literal</｜DSML｜ parameter></｜DSML｜ invoke>{EOT}"
    )
    _, calls = _parse([text])

    expected = json.dumps({"message": f"keep {literal} literal"}, ensure_ascii=False)
    assert _calls_by_name(calls) == [("weather", expected)]


def test_flush_is_idempotent_and_preserves_normal_text():
    parser = FunctionCallParser(_tools(), "deepseekv41")
    assert parser.parse_stream_chunk("answer")[0] == "answer"
    assert parser.flush() == ("", [])
    assert parser.flush() == ("", [])
