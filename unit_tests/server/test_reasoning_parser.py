from unittest.mock import patch

import pytest

from lightllm.server.reasoning_parser import ReasoningParser


@pytest.fixture
def reasoning_parser():
    with patch("lightllm.server.reasoning_parser.get_token_id", return_value=99):
        return ReasoningParser("deepseek-r1")


@pytest.mark.parametrize("split_at", range(1, len("</think>")))
def test_stream_handles_a_closing_tag_split_after_reasoning_text(reasoning_parser, split_at):
    end_tag = "</think>"

    assert reasoning_parser.parse_stream_chunk("Check the sum." + end_tag[:split_at]) == ("Check the sum.", "")
    assert reasoning_parser.parse_stream_chunk(end_tag[split_at:] + "42") == ("", "42")
    assert reasoning_parser.parse_stream_chunk(".") == ("", ".")


def test_stream_preserves_text_when_the_partial_tag_does_not_match(reasoning_parser):
    assert reasoning_parser.parse_stream_chunk("Compare </th") == ("Compare ", "")
    assert reasoning_parser.parse_stream_chunk("reshold>") == ("</threshold>", "")
    assert reasoning_parser.parse_stream_chunk("</think>Done") == ("", "Done")


def test_flush_preserves_an_incomplete_closing_tag_in_reasoning(reasoning_parser):
    assert reasoning_parser.parse_stream_chunk("Compare </th") == ("Compare ", "")
    assert reasoning_parser.flush() == ("</th", "")
    assert reasoning_parser.flush() == ("", "")


def test_stream_handles_a_complete_closing_tag_and_continues_in_content(reasoning_parser):
    assert reasoning_parser.parse_stream_chunk("Check.</think>42") == ("Check.", "42")
    assert reasoning_parser.parse_stream_chunk(" < 100") == ("", " < 100")
