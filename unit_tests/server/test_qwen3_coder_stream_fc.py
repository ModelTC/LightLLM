"""Coverage for buffered Qwen3-Coder streaming keepalive deltas."""

import json

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.api_models import Function, Tool
from lightllm.server.function_call_parser import FunctionCallParser, Qwen3CoderDetector


def _tool() -> Tool:
    return Tool(
        type="function",
        function=Function(
            name="write_file",
            description="",
            parameters={
                "type": "object",
                "properties": {"content": {"type": "string"}},
            },
        ),
    )


def test_qwen3_coder_selects_buffered_parser():
    assert FunctionCallParser.ToolCallParserEnum["qwen3_coder"] is Qwen3CoderDetector
    assert "qwen3_coder_legacy" not in FunctionCallParser.ToolCallParserEnum

    args = make_argument_parser().parse_args(["--tool_call_parser", "qwen3_coder"])
    assert args.tool_call_parser == "qwen3_coder"


def test_qwen3_coder_emits_one_tool_delta_for_every_decode_after_the_name():
    parser = FunctionCallParser([_tool()], "qwen3_coder")

    normal_text, calls = parser.parse_stream_chunk("<tool_call>\n<func")
    assert normal_text == ""
    assert calls == []

    normal_text, calls = parser.parse_stream_chunk("tion=write_file>\n<parameter=content>\n")
    assert normal_text == ""
    assert len(calls) == 1
    assert calls[0].tool_index == 0
    assert calls[0].name == "write_file"
    assert calls[0].parameters == ""

    streamed_calls = list(calls)
    for chunk in ("a", "b", "c" * 100_000):
        normal_text, calls = parser.parse_stream_chunk(chunk)
        assert normal_text == ""
        assert len(calls) == 1
        assert calls[0].tool_index == 0
        assert calls[0].name is None
        assert calls[0].parameters == ""
        streamed_calls.extend(calls)

    normal_text, calls = parser.parse_stream_chunk("\n</parameter>\n</function>\n</tool_call>")
    assert normal_text == ""
    assert len(calls) == 1
    assert calls[0].tool_index == 0
    assert calls[0].name is None
    assert json.loads(calls[0].parameters) == {"content": "ab" + "c" * 100_000}
    streamed_calls.extend(calls)

    assert [call.name for call in streamed_calls].count("write_file") == 1
    assert json.loads("".join(call.parameters for call in streamed_calls)) == {"content": "ab" + "c" * 100_000}


def test_qwen3_coder_accepts_an_undefined_tool_when_name_check_is_disabled(monkeypatch):
    import lightllm.server.function_call_parser as parser_module

    monkeypatch.setattr(parser_module, "ENABLE_TOOL_NAME_CHECK", False)
    parser = FunctionCallParser([_tool()], "qwen3_coder")

    _, calls = parser.parse_stream_chunk("<tool_call>\n<function=unknown>\n")
    assert len(calls) == 1
    assert calls[0].name == "unknown"
    assert calls[0].parameters == ""

    _, calls = parser.parse_stream_chunk("<parameter=value>x</parameter>\n</function>\n</tool_call>")
    assert len(calls) == 1
    assert calls[0].name is None
    assert json.loads(calls[0].parameters) == {"value": "x"}


def test_qwen3_coder_rejects_an_undefined_tool_when_name_check_is_enabled(monkeypatch):
    import lightllm.server.function_call_parser as parser_module

    monkeypatch.setattr(parser_module, "ENABLE_TOOL_NAME_CHECK", True)
    parser = FunctionCallParser([_tool()], "qwen3_coder")

    _, calls = parser.parse_stream_chunk("<tool_call>\n<function=unknown>\n")
    assert calls == []

    _, calls = parser.parse_stream_chunk("<parameter=value>x</parameter>\n</function>\n</tool_call>")
    assert calls == []


def test_tool_call_stream_stage_emits_head_and_keepalive_events():
    from lightllm.server.chat_completion_handler import ToolCallDeltaEvent, ToolCallStreamStage

    stage = ToolCallStreamStage(choice_index=0, tools=[_tool()], tool_call_parser="qwen3_coder")

    head_events = stage.process(
        text="<tool_call>\n<function=write_file>\n<parameter=content>\n",
        finish_reason=None,
        aborted=False,
        logprob_buffer=None,
    )
    assert len(head_events) == 1
    assert isinstance(head_events[0], ToolCallDeltaEvent)
    assert head_events[0].is_head is True
    assert head_events[0].name == "write_file"
    assert head_events[0].arguments == ""

    keepalive_events = stage.process(
        text="partial content",
        finish_reason=None,
        aborted=False,
        logprob_buffer=None,
    )
    assert len(keepalive_events) == 1
    assert isinstance(keepalive_events[0], ToolCallDeltaEvent)
    assert keepalive_events[0].is_head is False
    assert keepalive_events[0].name is None
    assert keepalive_events[0].arguments == ""


def test_empty_arguments_are_preserved_in_the_sse_payload():
    from lightllm.server.api_models import (
        ChatCompletionStreamResponse,
        ChatCompletionStreamResponseChoice,
        DeltaMessage,
        FunctionResponse,
        ToolCall,
    )
    from lightllm.server.api_openai import _serialize_sse_chunk

    chunk = ChatCompletionStreamResponse(
        id="chatcmpl-test",
        created=0,
        model="test",
        choices=[
            ChatCompletionStreamResponseChoice(
                index=0,
                delta=DeltaMessage(
                    tool_calls=[
                        ToolCall(
                            index=0,
                            function=FunctionResponse(arguments=""),
                        )
                    ]
                ),
                finish_reason=None,
            )
        ],
    )

    payload = json.loads(_serialize_sse_chunk(chunk, ("logprobs", "token_ids", "finish_reason")))
    function_delta = payload["choices"][0]["delta"]["tool_calls"][0]["function"]
    assert function_delta["arguments"] == ""
