# Adaptive from SGlang [https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/function_call_parser.py]
# Copyright 2025 ModelTC Team
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import json
import os
import orjson
import logging
import re
from abc import ABC, abstractmethod
from json import JSONDecodeError, JSONDecoder
from json.decoder import WHITESPACE
from typing import Any, Dict, List, Optional, Tuple, Type

import partial_json_parser
from partial_json_parser.core.exceptions import MalformedJSON
from partial_json_parser.core.options import Allow
from pydantic import BaseModel, Field

from .api_models import Tool

logger = logging.getLogger(__name__)
ENABLE_TOOL_NAME_CHECK = os.getenv("LIGHTLLM_ENABLE_TOOL_NAME_CHECK", "False").upper() in ["ON", "TRUE", "1"]

TOOLS_TAG_LIST = [
    "<|plugin|>",
    "<function=",
    "<tool_call>",
    "<|python_tag|>",
    "[TOOL_CALLS]",
    "<｜tool▁calls▁begin｜>",
    "<｜DSML｜function_calls>",
    "<｜DSML｜tool_calls>",
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜",
    "<|DSML|",
    "<｜DSML|",
    "<|DSML｜",
]


class ToolCallItem(BaseModel):
    """Simple encapsulation of the parsed ToolCall result for easier usage in streaming contexts."""

    tool_index: int
    name: Optional[str] = None
    parameters: str  # JSON string


class StreamingParseResult:
    """Result of streaming incremental parsing."""

    def __init__(self, normal_text: str = "", calls: Optional[List[ToolCallItem]] = None):
        self.normal_text = normal_text
        self.calls = calls or []


def _find_common_prefix(s1: str, s2: str) -> str:
    # Binary search on slice comparisons, which run in C, instead of building
    # the prefix one character at a time. Invariant: s1[:low] == s2[:low].
    low, high = 0, min(len(s1), len(s2))
    while low < high:
        mid = (low + high + 1) // 2
        if s1[low:mid] == s2[low:mid]:
            low = mid
        else:
            high = mid - 1
    return s1[:low]


def _partial_json_loads(input_str: str, flags: Allow) -> Tuple[Any, int]:
    """
    Parse incomplete or partial JSON strings commonly encountered during streaming.

    Args:
        input_str (str): The potentially incomplete JSON string to parse.
        flags (Allow): Bitwise flags controlling what types of partial data are allowed.
            Common flags include:
            - Allow.STR: Allow partial strings (e.g., '"hello wo' -> 'hello wo')
            - Allow.OBJ: Allow partial objects (e.g., '{"key":' -> {'key': None})
            - Allow.ARR: Allow partial arrays (e.g., '[1, 2,' -> [1, 2])
            - Allow.ALL: Allow all types of partial data

    Returns:
        Tuple[Any, int]: A tuple containing:
            - parsed_object: The Python object parsed from the JSON
            - consumed_length: Number of characters consumed from input_str
    """
    try:
        return (partial_json_parser.loads(input_str, flags), len(input_str))
    except (JSONDecodeError, IndexError) as e:
        msg = getattr(e, "msg", str(e))
        if "Extra data" in msg or "pop from empty list" in msg:
            start = WHITESPACE.match(input_str, 0).end()
            obj, end = JSONDecoder().raw_decode(input_str, start)
            return obj, end
        raise


def _is_complete_json(input_str: str) -> bool:
    try:
        orjson.loads(input_str)
        return True
    except JSONDecodeError:
        return False


class BaseFormatDetector(ABC):
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(self):
        # Streaming state management
        # Buffer for accumulating incomplete patterns that arrive across multiple streaming chunks
        self._buffer = ""
        # Stores complete tool call info (name and arguments) for each tool being parsed.
        # Used by serving layer for completion handling when streaming ends.
        # Format: [{"name": str, "arguments": dict}, ...]
        self.prev_tool_call_arr: List[Dict] = []
        # Index of currently streaming tool call. Starts at -1 (no active tool),
        # increments as each tool completes. Tracks which tool's arguments are streaming.
        self.current_tool_id: int = -1
        # Flag for whether current tool's name has been sent to client.
        # Tool names sent first with empty parameters, then arguments stream incrementally.
        self.current_tool_name_sent: bool = False
        # Tracks raw JSON string content streamed to client for each tool's arguments.
        # Critical for serving layer to calculate remaining content when streaming ends.
        # Each index corresponds to a tool_id. Example: ['{"location": "San Francisco"', '{"temp": 72']
        self.streamed_args_for_tool: List[str] = []

        # Token configuration (override in subclasses)
        self.bot_token = ""
        self.eot_token = ""
        self.tool_call_separator = ", "

    def _get_tool_indices(self, tools: List[Tool]) -> Dict[str, int]:
        """
        Get a mapping of tool names to their indices in the tools list.

        This utility method creates a dictionary mapping function names to their
        indices in the tools list, which is commonly needed for tool validation
        and ToolCallItem creation.

        Args:
            tools: List of available tools

        Returns:
            Dictionary mapping tool names to their indices
        """
        return {tool.function.name: i for i, tool in enumerate(tools) if tool.function.name}

    def parse_base_json(self, action: Any, tools: List[Tool]) -> List[ToolCallItem]:
        tool_indices = self._get_tool_indices(tools)
        if not isinstance(action, list):
            action = [action]

        results = []
        for act in action:
            name = act.get("name")
            if name and (not ENABLE_TOOL_NAME_CHECK or name in tool_indices):
                results.append(
                    ToolCallItem(
                        tool_index=-1,  # Caller should update this based on the actual tools array called
                        name=name,
                        parameters=json.dumps(
                            act.get("parameters") or act.get("arguments", {}),
                            ensure_ascii=False,
                        ),
                    )
                )
            else:
                logger.warning(f"Model attempted to call undefined function: {name}")

        return results

    @abstractmethod
    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Parses the text in one go. Returns success=True if the format matches, otherwise False.
        Note that leftover_text here represents "content that this parser will not consume further".
        """
        action = orjson.loads(text)
        return StreamingParseResult(calls=self.parse_base_json(action, tools))

    def flush(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush any buffered text or open tool calls when generation finishes normally."""
        return StreamingParseResult()

    def _ends_with_partial_token(self, buffer: str, bot_token: str) -> int:
        """
        Check if buffer ends with a partial bot_token.
        Return the length of the partial bot_token.

        For some format, the bot_token is not a token in model's vocabulary, such as
        `[TOOL_CALLS] [` in Mistral.
        """
        for i in range(1, min(len(buffer) + 1, len(bot_token))):
            if bot_token.startswith(buffer[-i:]):
                return i
        return 0

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing with tool validation.

        This base implementation works best with formats where:
        1. bot_token is followed immediately by JSON (e.g., bot_token + JSON_array)
        2. JSON can be parsed incrementally using partial_json_loads
        3. Multiple tool calls are separated by "; " or ", "

        Examples of incompatible formats (need custom implementation, may reuse some logic from this class):
        - Each tool call is wrapped in a separate block: See Qwen25Detector
        - Multiple separate blocks: [TOOL_CALLS] [...] \n [TOOL_CALLS] [...]
        - Tool call is Pythonic style

        For incompatible formats, detectors should override this method with custom logic.
        """
        # Append new text to buffer
        self._buffer += new_text
        current_text = self._buffer

        # The current_text has tool_call if it is the start of a new tool call sequence
        # or it is the start of a new tool call after a tool call separator, when there is a previous tool call
        if not (
            self.has_tool_call(current_text)
            or (self.current_tool_id > 0 and current_text.startswith(self.tool_call_separator))
        ):
            # Only clear buffer if we're sure no tool call is starting
            if not self._ends_with_partial_token(self._buffer, self.bot_token):
                normal_text = self._buffer
                self._buffer = ""
                if self.eot_token in normal_text:
                    normal_text = normal_text.replace(self.eot_token, "")
                return StreamingParseResult(normal_text=normal_text)
            else:
                # Might be partial bot_token, keep buffering
                return StreamingParseResult()

        # Build tool indices if not already built
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        flags = Allow.ALL if self.current_tool_name_sent else Allow.ALL & ~Allow.STR

        try:
            try:
                tool_call_pos = current_text.find(self.bot_token)
                if tool_call_pos != -1:
                    start_idx = tool_call_pos + len(self.bot_token)
                elif self.current_tool_id > 0 and current_text.startswith(self.tool_call_separator):
                    start_idx = len(self.tool_call_separator)
                else:
                    start_idx = 0

                if start_idx >= len(current_text):
                    return StreamingParseResult()

                obj, end_idx = _partial_json_loads(current_text[start_idx:], flags)

                is_current_complete = _is_complete_json(current_text[start_idx : start_idx + end_idx])

                # Validate tool name if present
                if "name" in obj and obj["name"] not in self._tool_indices:
                    # Invalid tool name - reset state
                    self._buffer = ""
                    self.current_tool_id = -1
                    self.current_tool_name_sent = False
                    if self.streamed_args_for_tool:
                        self.streamed_args_for_tool.pop()
                    return StreamingParseResult()

                # Handle parameters/arguments consistency
                # NOTE: we assume here that the obj is always partial of a single tool call
                if "parameters" in obj:
                    assert "arguments" not in obj, "model generated both parameters and arguments"
                    obj["arguments"] = obj["parameters"]

                current_tool_call = obj

            except MalformedJSON:
                return StreamingParseResult()

            if not current_tool_call:
                return StreamingParseResult()

            # Case 1: Handle tool name streaming
            # This happens when we encounter a tool but haven't sent its name yet
            if not self.current_tool_name_sent:
                function_name = current_tool_call.get("name")

                if function_name and function_name in self._tool_indices:
                    # If this is a new tool (current_tool_id was -1), initialize it
                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                        self.streamed_args_for_tool.append("")
                    # If this is a subsequent tool, ensure streamed_args_for_tool is large enough
                    elif self.current_tool_id >= len(self.streamed_args_for_tool):
                        while len(self.streamed_args_for_tool) <= self.current_tool_id:
                            self.streamed_args_for_tool.append("")

                    # Send the tool name with empty parameters
                    res = StreamingParseResult(
                        calls=[
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=function_name,
                                parameters="",
                            )
                        ],
                    )
                    self.current_tool_name_sent = True
                else:
                    res = StreamingParseResult()

            # Case 2: Handle streaming arguments
            # This happens when we've already sent the tool name and now need to stream arguments incrementally
            else:
                cur_arguments = current_tool_call.get("arguments")
                res = StreamingParseResult()

                if cur_arguments:
                    # Calculate how much of the arguments we've already streamed
                    sent = len(self.streamed_args_for_tool[self.current_tool_id])
                    cur_args_json = json.dumps(cur_arguments, ensure_ascii=False)
                    prev_arguments = None
                    if self.current_tool_id < len(self.prev_tool_call_arr):
                        prev_arguments = self.prev_tool_call_arr[self.current_tool_id].get("arguments")

                    argument_diff = None

                    # If the current tool's JSON is complete, send all remaining arguments
                    if is_current_complete:
                        argument_diff = cur_args_json[sent:]
                        completing_tool_id = self.current_tool_id  # Save the ID of the tool that's completing

                        # Only remove the processed portion, keep unprocessed content
                        self._buffer = current_text[start_idx + end_idx :]

                        if self.current_tool_id < len(self.prev_tool_call_arr):
                            self.prev_tool_call_arr[self.current_tool_id].clear()
                        self.current_tool_name_sent = False
                        self.streamed_args_for_tool[self.current_tool_id] = ""
                        self.current_tool_id += 1

                    # If the tool is still being parsed, send incremental changes
                    elif prev_arguments:
                        prev_args_json = json.dumps(prev_arguments, ensure_ascii=False)
                        if cur_args_json != prev_args_json:
                            prefix = _find_common_prefix(prev_args_json, cur_args_json)
                            argument_diff = prefix[sent:]

                    # Send the argument diff if there's something new
                    if argument_diff is not None:
                        # Use the correct tool_index: completing_tool_id for completed tools,
                        # current_tool_id for ongoing
                        tool_index_to_use = completing_tool_id if is_current_complete else self.current_tool_id
                        res = StreamingParseResult(
                            calls=[
                                ToolCallItem(
                                    tool_index=tool_index_to_use,
                                    parameters=argument_diff,
                                )
                            ],
                        )
                        if not is_current_complete:
                            self.streamed_args_for_tool[self.current_tool_id] += argument_diff

            # Update prev_tool_call_arr with current state
            if self.current_tool_id >= 0:
                # Ensure prev_tool_call_arr is large enough
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                self.prev_tool_call_arr[self.current_tool_id] = current_tool_call

            return res

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult()


class Qwen25Detector(BaseFormatDetector):
    """
    Detector for Qwen 2.5 and Qwen 3 model function call format.

    Format Structure:
    ```
    <tool_call>\n{"name":"func1", "arguments":{...}}\n
    </tool_call>\n<tool_call>\n{"name":"func2", "arguments":{...}}\n</tool_call>
    ```

    Key Components:
    - Tool Call Tags: `<tool_call>` and `</tool_call>` wrap each individual call
    - Function Call Object: JSON object with "name" and "arguments" fields

    Reference: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct?chat_template=default
    """

    def __init__(self):
        """
        Initializes the detector with necessary state variables.
        """
        super().__init__()
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self.tool_call_separator = "\n"
        self._normal_text_buffer = ""  # Buffer for handling partial end tokens

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Qwen 2.5 format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        # Find all <tool_call>\n...\n</tool_call> blocks
        pattern = rf"{re.escape(self.bot_token)}(.*?){re.escape(self.eot_token)}"
        match_result_list = re.findall(pattern, text, re.DOTALL)
        calls = []
        for match_result in match_result_list:
            try:
                parsed_call = json.loads(match_result.strip())
                calls.extend(self.parse_base_json(parsed_call, tools))
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON part: {match_result}, JSON parse error: {str(e)}")
                continue
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing for Qwen 2.5 tool calls.
        Uses base class implementation with buffering to handle partial end tokens.
        """
        result = super().parse_streaming_increment(new_text, tools)

        # Handle partial end tokens that are streamed character by character
        if result.normal_text:
            self._normal_text_buffer += result.normal_text

            # Check if buffer contains complete end token (without leading newline)
            end_token_without_newline = self.eot_token  # "</tool_call>"
            if end_token_without_newline in self._normal_text_buffer:
                cleaned_text = self._normal_text_buffer.replace(end_token_without_newline, "")
                self._normal_text_buffer = ""
                result.normal_text = cleaned_text
            else:
                # Check if buffer might contain partial end token at the end
                partial_match_len = self._ends_with_partial_token(self._normal_text_buffer, end_token_without_newline)

                if partial_match_len:
                    # Keep potential partial match in buffer, return the rest
                    result.normal_text = self._normal_text_buffer[:-partial_match_len]
                    self._normal_text_buffer = self._normal_text_buffer[-partial_match_len:]
                else:
                    # No partial match, return all buffered text
                    result.normal_text = self._normal_text_buffer
                    self._normal_text_buffer = ""

        return result


class MistralDetector(BaseFormatDetector):
    """
    Detector for Mistral model function call format.

    The Mistral format uses a simple bracket-delimited structure with JSON arrays
    containing function call objects.

    Format Structure:
    ```
    [TOOL_CALLS] [{"name": "function_name", "arguments": {json_args}}, ...]
    ```

    Reference: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3?chat_template=default
    """

    def __init__(self):
        """
        Initializes the detector with necessary state variables.
        """
        super().__init__()
        self.bot_token = "[TOOL_CALLS] ["
        self.eot_token = "]"
        self.tool_call_regex = re.compile(r"\[{.*}\]", re.DOTALL)
        self.tool_call_separator = ", "

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Mistral format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text

        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        # Extract the JSON array part from [TOOL_CALLS] [...]
        # Use bracket counting to properly handle nested brackets in JSON content
        json_array_str = self._extract_json_array(text)
        if not json_array_str:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        calls = []
        try:
            function_call_arr = json.loads(json_array_str)
            # Handle both single object and array of objects
            if not isinstance(function_call_arr, list):
                function_call_arr = [function_call_arr]
            calls = self.parse_base_json(function_call_arr, tools)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON part: {json_array_str}, JSON parse error: {str(e)}")

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def _extract_json_array(self, text: str) -> str:
        """
        Extract the JSON array part using bracket counting to handle nested brackets.

        :param text: The complete text containing [TOOL_CALLS] [...]
        :return: The JSON array string or None if not found
        """
        start_idx = text.find(self.bot_token)
        if start_idx == -1:
            return None

        # Start from the opening bracket after [TOOL_CALLS]
        json_start = start_idx + len(self.bot_token) - 1  # -1 to include the opening bracket
        bracket_count = 0
        in_string = False
        escape_next = False

        for i in range(json_start, len(text)):
            char = text[i]

            if escape_next:
                escape_next = False
                continue

            if char == "\\":
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if not in_string:
                if char == "[":
                    bracket_count += 1
                elif char == "]":
                    bracket_count -= 1
                    if bracket_count == 0:
                        return text[json_start : i + 1]

        return None


class Llama32Detector(BaseFormatDetector):
    """
    Detector for Llama 3.2 models with json tool call format.

    Format Structure:
    ```
    <python_tag>{"name":"xxx", "arguments":{...}}
    ```
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<|python_tag|>"
        # NOTE: technically Llama3.2 doesn't support well with parallel tool calls
        # They need specific prompt engineering to support parallel tool calls
        # Here we use ';' as the separator, which might have compatibility issues
        # if users define to use a different separator in their prompt
        self.tool_call_separator = ";"

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Llama 3.2 format tool call."""
        # depending on the prompt format the Llama model may or may not
        # prefix the output with the <|python_tag|> token
        return "<|python_tag|>" in text or text.startswith("{")

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Parse function calls from text, handling multiple JSON objects."""
        if "<|python_tag|>" not in text and not text.startswith("{"):
            return StreamingParseResult(normal_text=text, calls=[])

        if "<|python_tag|>" in text:
            normal_text, action_text = text.split("<|python_tag|>", maxsplit=1)
        else:
            normal_text, action_text = "", text

        decoder = json.JSONDecoder()
        idx = 0
        safe_idx = idx  # the index of the last valid JSON object
        all_actions = []
        action_text_len = len(action_text)
        while idx < action_text_len:
            try:
                obj, end = decoder.raw_decode(action_text[idx:])
                all_actions.append(obj)
                idx += end + len(self.tool_call_separator)
                safe_idx = idx
            except json.JSONDecodeError as e:
                # Find where next `{"name"` appears and try again
                logger.warning(f"Failed to parse JSON part: {action_text[idx:]}, JSON parse error: {str(e)}")
                next_obj_start = action_text.find('{"name":', idx + 1)
                if next_obj_start == -1:
                    break
                idx = next_obj_start
                continue

        # Only process if we found valid JSON objects
        calls = self.parse_base_json(all_actions, tools) if all_actions else []
        # Use safe_idx to avoid idx containing the last part of an invalid JSON object
        trailing_text = action_text[safe_idx:].strip() if safe_idx < action_text_len else ""
        return StreamingParseResult(normal_text=normal_text + trailing_text, calls=calls)


class KimiK2Detector(BaseFormatDetector):
    """
    Detector for Kimi K2 model function call format.

    Format Structure:
    ```
    <|tool_calls_section_begin|>
    <|tool_call_begin|>functions.{func_name}:{index}<|tool_call_argument_begin|>{json_args}<|tool_call_end|>
    <|tool_calls_section_end|>
    ```

    Reference: https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/docs/tool_call_guidance.md
    """

    def __init__(self):
        super().__init__()

        self.bot_token: str = "<|tool_calls_section_begin|>"
        self.eot_token: str = "<|tool_calls_section_end|>"

        self.tool_call_start_token: str = "<|tool_call_begin|>"
        self.tool_call_end_token: str = "<|tool_call_end|>"

        self.tool_call_regex = re.compile(
            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[\w\.]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>\{.*?\})\s*<\|tool_call_end\|>"  # noqa
        )

        self.stream_tool_call_portion_regex = re.compile(
            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[\w\.]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>\{.*)"  # noqa
        )

        self._last_arguments = ""

        # Robust parser for ids like "functions.search:0" or fallback "search:0"
        self.tool_call_id_regex = re.compile(r"^(?:functions\.)?(?P<name>[\w\.]+):(?P<index>\d+)$")

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a KimiK2 format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=text, calls=[])
        try:
            # there are two possible captures - between tags, or between a
            # tag and end-of-string so the result of
            # findall is an array of tuples where one is a function call and
            # the other is None
            function_call_tuples = self.tool_call_regex.findall(text)

            logger.debug("function_call_tuples: %s", function_call_tuples)

            tool_calls = []
            for match in function_call_tuples:
                function_id, function_args = match
                m = self.tool_call_id_regex.match(function_id)
                if not m:
                    logger.warning("Unexpected tool_call_id format: %s", function_id)
                    continue
                function_name = m.group("name")
                function_idx = int(m.group("index"))

                logger.info(f"function_name {function_name}")

                tool_calls.append(
                    ToolCallItem(
                        tool_index=function_idx,
                        name=function_name,
                        parameters=function_args,
                    )
                )

            content = text[: text.find(self.bot_token)]
            return StreamingParseResult(normal_text=content, calls=tool_calls)

        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # return the normal text if parsing fails
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing tool calls for KimiK2 format.
        """
        self._buffer += new_text
        current_text = self._buffer

        # Check if we have a tool call (either the start token or individual tool call)
        has_tool_call = self.bot_token in current_text or self.tool_call_start_token in current_text

        if not has_tool_call:
            self._buffer = ""
            for e_token in [self.eot_token, self.tool_call_end_token]:
                if e_token in new_text:
                    new_text = new_text.replace(e_token, "")
            return StreamingParseResult(normal_text=new_text)

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: list[ToolCallItem] = []
        try:
            match = self.stream_tool_call_portion_regex.search(current_text)
            if match:
                function_id = match.group("tool_call_id")
                function_args = match.group("function_arguments")

                m = self.tool_call_id_regex.match(function_id)
                if not m:
                    logger.warning("Unexpected tool_call_id format: %s", function_id)
                    return StreamingParseResult(normal_text="", calls=calls)
                function_name = m.group("name")

                # Initialize state if this is the first tool call
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]

                # Ensure we have enough entries in our tracking arrays
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                if not self.current_tool_name_sent:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=function_name,
                            parameters="",
                        )
                    )
                    self.current_tool_name_sent = True
                    # Store the tool call info for serving layer completions endpoint
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": function_name,
                        "arguments": {},
                    }
                else:
                    argument_diff = (
                        function_args[len(self._last_arguments) :]
                        if function_args.startswith(self._last_arguments)
                        else function_args
                    )

                    parsed_args_diff = argument_diff.split("<|tool_call_end|>", 1)[0]

                    if parsed_args_diff:

                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=None,
                                parameters=parsed_args_diff,
                            )
                        )
                        self._last_arguments += argument_diff
                        self.streamed_args_for_tool[self.current_tool_id] += parsed_args_diff

                    parsed_args = function_args.split("<|tool_call_end|>", 1)[0]
                    if _is_complete_json(parsed_args):
                        try:
                            parsed_args = json.loads(parsed_args)
                            self.prev_tool_call_arr[self.current_tool_id]["arguments"] = parsed_args
                        except json.JSONDecodeError:
                            pass

                        # Find the end of the current tool call and remove only that part from buffer
                        tool_call_end_pattern = r"<\|tool_call_begin\|>.*?<\|tool_call_end\|>"
                        match = re.search(tool_call_end_pattern, current_text, re.DOTALL)
                        if match:
                            # Remove the completed tool call from buffer, keep any remaining content
                            self._buffer = current_text[match.end() :]
                        else:
                            self._buffer = ""

                        result = StreamingParseResult(normal_text="", calls=calls)
                        self.current_tool_id += 1
                        self._last_arguments = ""
                        self.current_tool_name_sent = False
                        return result

            return StreamingParseResult(normal_text="", calls=calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text=current_text)


class DeepSeekV31Detector(BaseFormatDetector):
    """
    Detector for DeepSeek V3 model function call format.

    The DeepSeek V3 format uses special Unicode tokens to delimit function calls
    with JSON code blocks for arguments.

    Format Structure:
    ```
    <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>{function_name}<｜tool▁sep｜>{json_arguments}
    <｜tool▁calls▁end｜><｜end▁of▁sentence｜>
    ```
    Examples:
    ```
    <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>
    {"location": "Tokyo"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_current_weather
    <｜tool▁sep｜>{"location": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>
    ```

    Key Components:
    - Tool Calls Section: Wrapped between `<｜tool▁calls▁begin｜>` and `<｜tool▁calls▁end｜>`
    - Individual Tool Call: Wrapped between `<｜tool▁call▁begin｜>` and `<｜tool▁call▁end｜>`
    - Function Declaration: `<｜tool▁call▁begin｜>{function_name}<｜tool▁sep｜>`
    - Arguments: JSON code block between `<｜tool▁sep｜>` and `<｜tool▁call▁end｜>`
    - Supports multiple tool calls

    Reference: https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V3.1
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<｜tool▁calls▁begin｜>"
        self.eot_token = "<｜tool▁calls▁end｜>"
        self.func_call_regex = r"<｜tool▁call▁begin｜>.*?<｜tool▁call▁end｜>"
        self.func_detail_regex = r"<｜tool▁call▁begin｜>(.*)<｜tool▁sep｜>(.*)<｜tool▁call▁end｜>"
        self._last_arguments = ""
        self.current_tool_id = -1

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a deepseek format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])
        match_result_list = re.findall(self.func_call_regex, text, re.DOTALL)
        calls = []
        try:
            for match_result in match_result_list:
                # Get function name
                func_detail = re.search(self.func_detail_regex, match_result, re.DOTALL)
                func_name = func_detail.group(1)
                func_args = func_detail.group(2)
                func_args = json.loads(func_args)
                # construct match_result for parse_base_json
                match_result = {"name": func_name, "parameters": func_args}
                calls.extend(self.parse_base_json(match_result, tools))
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # return the normal text if parsing fails
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing tool calls for DeepSeekV3 format.
        """
        self._buffer += new_text
        current_text = self._buffer

        # Check if we have a tool call (either the start token or individual tool call)
        has_tool_call = self.bot_token in current_text or "<｜tool▁call▁begin｜>" in current_text

        if not has_tool_call:
            self._buffer = ""
            for e_token in [self.eot_token, "<｜tool▁call▁end｜>"]:
                if e_token in new_text:
                    new_text = new_text.replace(e_token, "")
            return StreamingParseResult(normal_text=new_text)

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: list[ToolCallItem] = []
        try:
            # The pattern needs the tool call end token, so skip the regex scan until it arrives.
            partial_match = None
            if "<｜tool▁call▁end｜>" in current_text:
                partial_match = re.search(
                    pattern=r"<｜tool▁call▁begin｜>(.*)<｜tool▁sep｜>(.*)<｜tool▁call▁end｜>",
                    string=current_text,
                    flags=re.DOTALL,
                )
            if partial_match:
                func_name = partial_match.group(1).strip()
                func_args_raw = partial_match.group(2).strip()

                # Initialize state if this is the first tool call
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]

                # Ensure we have enough entries in our tracking arrays
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                if not self.current_tool_name_sent:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )
                    self.current_tool_name_sent = True
                    # Store the tool call info for serving layer completions endpoint
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": func_name,
                        "arguments": {},
                    }
                else:
                    argument_diff = (
                        func_args_raw[len(self._last_arguments) :]
                        if func_args_raw.startswith(self._last_arguments)
                        else func_args_raw
                    )

                    if argument_diff:
                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=None,
                                parameters=argument_diff,
                            )
                        )
                        self._last_arguments += argument_diff
                        self.streamed_args_for_tool[self.current_tool_id] += argument_diff

                    if _is_complete_json(func_args_raw):
                        # Update the stored arguments
                        try:
                            parsed_args = json.loads(func_args_raw)
                            self.prev_tool_call_arr[self.current_tool_id]["arguments"] = parsed_args
                        except json.JSONDecodeError:
                            pass

                        # Find the end of the current tool call and remove only that part from buffer
                        tool_call_end_pattern = r"<｜tool▁call▁begin｜>.*?<｜tool▁call▁end｜>"
                        match = re.search(tool_call_end_pattern, current_text, re.DOTALL)
                        if match:
                            # Remove the completed tool call from buffer, keep any remaining content
                            self._buffer = current_text[match.end() :]
                        else:
                            self._buffer = ""

                        result = StreamingParseResult(normal_text="", calls=calls)
                        self.current_tool_id += 1
                        self._last_arguments = ""
                        self.current_tool_name_sent = False
                        return result

            return StreamingParseResult(normal_text="", calls=calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text=current_text)


class DeepSeekV3Detector(BaseFormatDetector):
    """
    Detector for DeepSeek V3 model function call format.

    The DeepSeek V3 format uses special Unicode tokens to delimit function calls
    with JSON code blocks for arguments.

    Format Structure:
    ```
    <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>{function_name}
    \n```json\n{json_arguments}\n```<｜tool▁calls▁end｜><｜end▁of▁sentence｜>
    ```
    Examples:
    ```
    <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n
    ```json\n{"location": "Tokyo"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>
    function<｜tool▁sep｜>get_current_weather\n```json\n{"location": "Paris"}\n```
    <｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>
    ```

    Key Components:
    - Tool Calls Section: Wrapped between `<｜tool▁calls▁begin｜>` and `<｜tool▁calls▁end｜>`
    - Individual Tool Call: Wrapped between `<｜tool▁call▁begin｜>` and `<｜tool▁call▁end｜>`
    - Function Declaration: `function<｜tool▁sep｜>{function_name}`
    - Arguments: JSON code block between ````json` and ````
    - Supports multiple tool calls

    Reference: https://huggingface.co/deepseek-ai/DeepSeek-V3-0324?chat_template=default
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<｜tool▁calls▁begin｜>"
        self.eot_token = "<｜tool▁calls▁end｜>"
        self.func_call_regex = r"<｜tool▁call▁begin｜>.*?<｜tool▁call▁end｜>"
        self.func_detail_regex = r"<｜tool▁call▁begin｜>(.*)<｜tool▁sep｜>(.*)\n```json\n(.*)\n```<｜tool▁call▁end｜>"
        self._last_arguments = ""
        self.current_tool_id = -1

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a deepseek format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])
        match_result_list = re.findall(self.func_call_regex, text, re.DOTALL)
        calls = []
        try:
            for match_result in match_result_list:
                # Get function name
                func_detail = re.search(self.func_detail_regex, match_result, re.DOTALL)
                func_name = func_detail.group(2)
                func_args = func_detail.group(3)
                func_args = json.loads(func_args)
                # construct match_result for parse_base_json
                match_result = {"name": func_name, "parameters": func_args}
                calls.extend(self.parse_base_json(match_result, tools))
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # return the normal text if parsing fails
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing tool calls for DeepSeekV3 format.
        """
        self._buffer += new_text
        current_text = self._buffer

        # Check if we have a tool call (either the start token or individual tool call)
        has_tool_call = self.bot_token in current_text or "<｜tool▁call▁begin｜>" in current_text

        if not has_tool_call:
            self._buffer = ""
            for e_token in [self.eot_token, "```", "<｜tool▁call▁end｜>"]:
                if e_token in new_text:
                    new_text = new_text.replace(e_token, "")
            return StreamingParseResult(normal_text=new_text)

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: list[ToolCallItem] = []
        try:
            # The pattern needs a closing ``` fence after ```json, so skip the scan until then.
            partial_match = None
            json_header = "\n```json\n"
            header_at = current_text.find(json_header)
            if header_at != -1 and current_text.find("\n```", header_at + len(json_header)) != -1:
                partial_match = re.search(
                    pattern=r"<｜tool▁call▁begin｜>(.*)<｜tool▁sep｜>(.*)\n```json\n(.*)\n```.*",
                    string=current_text,
                    flags=re.DOTALL,
                )
            if partial_match:
                func_name = partial_match.group(2).strip()
                func_args_raw = partial_match.group(3).strip()

                # Initialize state if this is the first tool call
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]

                # Ensure we have enough entries in our tracking arrays
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                if not self.current_tool_name_sent:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )
                    self.current_tool_name_sent = True
                    # Store the tool call info for serving layer completions endpoint
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": func_name,
                        "arguments": {},
                    }
                else:
                    argument_diff = (
                        func_args_raw[len(self._last_arguments) :]
                        if func_args_raw.startswith(self._last_arguments)
                        else func_args_raw
                    )

                    if argument_diff:
                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=None,
                                parameters=argument_diff,
                            )
                        )
                        self._last_arguments += argument_diff
                        self.streamed_args_for_tool[self.current_tool_id] += argument_diff

                    if _is_complete_json(func_args_raw):
                        # Update the stored arguments
                        try:
                            parsed_args = json.loads(func_args_raw)
                            self.prev_tool_call_arr[self.current_tool_id]["arguments"] = parsed_args
                        except json.JSONDecodeError:
                            pass

                        # Find the end of the current tool call and remove only that part from buffer
                        tool_call_end_pattern = r"<｜tool▁call▁begin｜>.*?<｜tool▁call▁end｜>"
                        match = re.search(tool_call_end_pattern, current_text, re.DOTALL)
                        if match:
                            # Remove the completed tool call from buffer, keep any remaining content
                            self._buffer = current_text[match.end() :]
                        else:
                            self._buffer = ""

                        result = StreamingParseResult(normal_text="", calls=calls)
                        self.current_tool_id += 1
                        self._last_arguments = ""
                        self.current_tool_name_sent = False
                        return result

            return StreamingParseResult(normal_text="", calls=calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text=current_text)


class Glm47Detector(BaseFormatDetector):
    """
    Detector for GLM-4.7/GLM-4.7-Flash model function call format.

    The GLM-4.7 format uses an XML-style envelope with arg_key/arg_value pairs
    instead of JSON arguments.

    Format Structure:
    ```
    <tool_call>function_name
    <arg_key>param1</arg_key>
    <arg_value>value1</arg_value>
    <arg_key>param2</arg_key>
    <arg_value>value2</arg_value>
    </tool_call>
    ```

    Example:
    ```
    <tool_call>tool_brave_web_search_post
    <arg_key>query</arg_key>
    <arg_value>test search</arg_value>
    <arg_key>count</arg_key>
    <arg_value>5</arg_value>
    </tool_call>
    ```

    Key Components:
    - Tool Call Tags: `<tool_call>` and `</tool_call>` wrap each individual call
    - Function Name: Appears on the first line after `<tool_call>`
    - Arguments: Pairs of `<arg_key>name</arg_key>` and `<arg_value>value</arg_value>`

    Reference: https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/glm4_moe_tool_parser.py
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self.tool_call_separator = "\n"

        # Regex patterns for parsing GLM-4.7 tool calls
        # Match complete tool call blocks
        self.func_call_regex = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
        # Extract function name and arguments from a tool call block
        # Function name can be followed by newline OR directly by <arg_key>
        # Pattern: <tool_call>function_name(\n|<arg_key>)...
        self.func_detail_regex = re.compile(
            r"<tool_call>([^<\n]+?)(?:\n|(?=<arg_key>)|(?=</tool_call>))(.*?)</tool_call>", re.DOTALL
        )
        self.func_name_regex = re.compile(r"<tool_call>([^<\n]+?)(?:\n|(?=<arg_key>)|(?=</tool_call>))")
        self._streaming_tool_name: Optional[str] = None
        self._streaming_tool_chunks: Optional[List[str]] = None
        self._streaming_tool_tail = ""
        self._streaming_tool_name_checked = False
        # Extract arg_key/arg_value pairs
        self.func_arg_regex = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a GLM-4.7 format tool call."""
        return self.bot_token in text

    def _parse_xml_arguments(self, arg_text: str, tool: Tool) -> dict:
        """
        Parse XML-style arguments into a dictionary.

        Args:
            arg_text: The text containing <arg_key>/<arg_value> pairs

        Returns:
            Dictionary of argument name to value
        """
        if not arg_text:
            return {}

        args = {}
        properties = (tool.function.parameters or {}).get("properties", {})
        matches = self.func_arg_regex.findall(arg_text)
        for key, value in matches:
            key = key.strip()
            # XML string values are literal: file content and edit targets may
            # contain meaningful whitespace or text that happens to be JSON.
            if properties.get(key, {}).get("type") == "string":
                args[key] = value
                continue
            # Try to parse value as JSON for complex types (arrays, objects, numbers, booleans)
            try:
                parsed_value = json.loads(value)
                args[key] = parsed_value
            except (json.JSONDecodeError, ValueError):
                # Keep as string if not valid JSON
                args[key] = value
        return args

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: StreamingParseResult with normal_text and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text

        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        tool_indices = self._get_tool_indices(tools)
        calls = []

        # Find all <tool_call>...</tool_call> blocks
        match_result_list = self.func_call_regex.findall(text)

        for match_result in match_result_list:
            try:
                # Extract function name and arguments
                func_detail = self.func_detail_regex.search(match_result)
                if not func_detail:
                    logger.warning(f"Failed to parse GLM-4.7 tool call: {match_result}")
                    continue

                func_name = func_detail.group(1).strip()
                arg_text = func_detail.group(2) if func_detail.group(2) else ""

                # Validate function name
                if func_name not in tool_indices:
                    logger.warning(f"Model attempted to call undefined function: {func_name}")
                    continue

                # Parse XML arguments to JSON
                func_args = self._parse_xml_arguments(arg_text, tools[tool_indices[func_name]])

                calls.append(
                    ToolCallItem(
                        tool_index=len(calls),
                        name=func_name,
                        parameters=json.dumps(func_args, ensure_ascii=False),
                    )
                )
            except Exception as e:
                logger.warning(f"Failed to parse GLM-4.7 tool call: {match_result}, error: {str(e)}")
                continue

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """Buffer XML arguments while emitting tool deltas to keep the stream alive."""
        new_text = self._buffer + new_text
        self._buffer = ""
        normal_parts: List[str] = []
        calls: List[ToolCallItem] = []
        while new_text or self._streaming_tool_chunks is not None:
            if self._streaming_tool_chunks is None:
                start = new_text.find(self.bot_token)
                if start == -1:
                    keep = self._ends_with_partial_token(new_text, self.bot_token)
                    end = len(new_text) - keep
                    normal_parts.append(new_text[:end])
                    self._buffer = new_text[end:]
                    break

                normal_parts.append(new_text[:start])
                new_text = new_text[start:]
                self._streaming_tool_chunks = []

            # Previously scanned arguments stay in chunks. Only the new text and
            # a delimiter-sized overlap need searching, even for long tool calls.
            search_text = self._streaming_tool_tail + new_text
            end = search_text.find(self.eot_token)
            if end == -1:
                if new_text:
                    self._streaming_tool_chunks.append(new_text)
                # Match the buffered Qwen3-Coder flow: announce the name once,
                # then send empty argument deltas until the XML call is complete.
                # Long Write/Bash arguments must not leave the HTTP stream idle.
                name = None
                if not self._streaming_tool_name_checked and ("\n" in search_text or "<arg_key>" in search_text):
                    self._streaming_tool_name_checked = True
                    match = self.func_name_regex.match("".join(self._streaming_tool_chunks))
                    if match and match.group(1).strip() in self._get_tool_indices(tools):
                        name = match.group(1).strip()
                        self._streaming_tool_name = name
                        self.current_tool_id += 1
                self._streaming_tool_tail = search_text[-(len(self.eot_token) - 1) :]
                if self._streaming_tool_name is not None:
                    calls.append(ToolCallItem(tool_index=self.current_tool_id, name=name, parameters=""))
                break

            end += len(self.eot_token) - len(self._streaming_tool_tail)
            self._streaming_tool_chunks.append(new_text[:end])
            # Waiting for the closing tag avoids re-emitting partial JSON or
            # rewriting already sent arguments when another XML key arrives.
            result = self.detect_and_parse("".join(self._streaming_tool_chunks), tools)
            for call in result.calls:
                if self._streaming_tool_name is None:
                    self.current_tool_id += 1
                else:
                    call.name = None
                call.tool_index = self.current_tool_id
                calls.append(call)
            self._streaming_tool_name = None
            self._streaming_tool_chunks = None
            self._streaming_tool_tail = ""
            self._streaming_tool_name_checked = False
            new_text = new_text[end:]

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)


class DeepSeekV32Detector(BaseFormatDetector):
    """
    Detector for DeepSeek V3.2 model function call format using DSML
    (DeepSeek Markup Language).

    Format Structure:
    ```
    <｜DSML｜function_calls>
    <｜DSML｜invoke name="get_weather">
    <｜DSML｜parameter name="location" string="true">Hangzhou</｜DSML｜parameter>
    <｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Key Components:
    - Function Calls Block: `<｜DSML｜function_calls>` ... `</｜DSML｜function_calls>`
    - Individual Invocation: `<｜DSML｜invoke name="func">` ... `</｜DSML｜invoke>`
    - Parameters: `<｜DSML｜parameter name="key" string="true|false">value</｜DSML｜parameter>`
      - string="true": value is plain text (will be JSON-escaped)
      - string="false": value is JSON (numbers, booleans, arrays, objects)
    - Supports multiple parallel tool calls

    Reference: https://huggingface.co/deepseek-ai/DeepSeek-V3.2
    """

    dsml_token = "｜DSML｜"
    validate_tool_names = True

    def __init__(self):
        super().__init__()
        self.bot_token = f"<{self.dsml_token}function_calls>"
        self.eot_token = f"</{self.dsml_token}function_calls>"
        self.invoke_start_prefix = f"<{self.dsml_token}invoke"
        self.invoke_end_token = f"</{self.dsml_token}invoke>"
        self.param_end_token = f"</{self.dsml_token}parameter>"

        # Regex for complete invoke extraction
        _de = re.escape(self.dsml_token)
        self.invoke_regex = re.compile(
            rf'<{_de}invoke\s+name="([^"]+)"\s*>(.*?)</{_de}invoke>',
            re.DOTALL,
        )
        # Regex for parameter extraction
        self.param_regex = re.compile(
            rf'<{_de}parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>(.*?)</{_de}parameter>',
            re.DOTALL,
        )
        # Regex for partial invoke (name known, body still streaming)
        self.partial_invoke_regex = re.compile(
            rf'<{_de}invoke\s+name="([^"]+)"\s*>(.*)',
            re.DOTALL,
        )

        self._last_arguments = ""
        self._accumulated_params: List[tuple] = []
        self._in_function_calls = False  # Track if we're inside a function_calls block

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def _dsml_params_to_json(self, params: List[tuple]) -> str:
        """Convert DSML parameter tuples (name, is_str, value) to a JSON arguments string."""
        args = {}
        for name, is_str, value in params:
            if is_str == "true":
                args[name] = value
            else:
                try:
                    args[name] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    args[name] = value
        return json.dumps(args, ensure_ascii=False)

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """One-time parsing for DSML format tool calls."""
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        tool_indices = self._get_tool_indices(tools)
        calls = []

        invoke_matches = self.invoke_regex.findall(text)
        for func_name, invoke_body in invoke_matches:
            if func_name not in tool_indices:
                logger.warning(f"Model attempted to call undefined function: {func_name}")
                if self.validate_tool_names:
                    continue

            param_matches = self.param_regex.findall(invoke_body)
            args_json = self._dsml_params_to_json(param_matches)

            calls.append(
                ToolCallItem(
                    tool_index=tool_indices[func_name] if self.validate_tool_names else len(calls),
                    name=func_name,
                    parameters=args_json,
                )
            )

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """Streaming incremental parsing for DSML format tool calls."""
        self._buffer += new_text
        current_text = self._buffer

        # Check if we're inside a function_calls block or starting one
        has_tool = self.has_tool_call(current_text) or self._in_function_calls

        if not has_tool:
            partial_len = self._ends_with_partial_token(current_text, self.bot_token)
            if partial_len:
                return StreamingParseResult()

            self._buffer = ""
            for e_token in [self.eot_token, self.invoke_end_token]:
                if e_token in new_text:
                    new_text = new_text.replace(e_token, "")
            return StreamingParseResult(normal_text=new_text)

        # Mark that we're inside a function_calls block
        if self.has_tool_call(current_text):
            self._in_function_calls = True

        # Check if function_calls block has ended
        if self.eot_token in current_text:
            self._in_function_calls = False

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: List[ToolCallItem] = []

        try:
            # Try to find complete invoke blocks first. An invoke is only complete once
            # its end tag is in the buffer, so skip the regex scan until then.
            complete_invoke_match = None
            if self.invoke_end_token in current_text:
                complete_invoke_match = self.invoke_regex.search(current_text)
            if complete_invoke_match:
                func_name = complete_invoke_match.group(1)
                invoke_body = complete_invoke_match.group(2)

                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]
                    self._accumulated_params = []

                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                param_matches = self.param_regex.findall(invoke_body)
                args_json = self._dsml_params_to_json(param_matches)

                if not self.current_tool_name_sent:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )
                    self.current_tool_name_sent = True

                # Send complete arguments (or remaining diff)
                sent = len(self.streamed_args_for_tool[self.current_tool_id])
                argument_diff = args_json[sent:]
                if argument_diff:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=None,
                            parameters=argument_diff,
                        )
                    )
                    self.streamed_args_for_tool[self.current_tool_id] += argument_diff

                try:
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": func_name,
                        "arguments": json.loads(args_json),
                    }
                except json.JSONDecodeError:
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": func_name,
                        "arguments": {},
                    }

                # Remove processed invoke from buffer
                invoke_end_pos = current_text.find(self.invoke_end_token, complete_invoke_match.start())
                if invoke_end_pos != -1:
                    self._buffer = current_text[invoke_end_pos + len(self.invoke_end_token) :]
                else:
                    self._buffer = current_text[complete_invoke_match.end() :]

                self.current_tool_id += 1
                self._last_arguments = ""
                self.current_tool_name_sent = False
                self._accumulated_params = []
                self.streamed_args_for_tool.append("")

                return StreamingParseResult(normal_text="", calls=calls)

            # Partial invoke: name is known but parameters are still streaming
            partial_match = self.partial_invoke_regex.search(current_text)
            if partial_match:
                func_name = partial_match.group(1)
                partial_body = partial_match.group(2)

                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]
                    self._accumulated_params = []

                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                if not self.current_tool_name_sent:
                    if func_name in self._tool_indices:
                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=func_name,
                                parameters="",
                            )
                        )
                        self.current_tool_name_sent = True
                        self.prev_tool_call_arr[self.current_tool_id] = {
                            "name": func_name,
                            "arguments": {},
                        }
                elif partial_body.count(self.param_end_token) > len(self._accumulated_params):
                    # Stream arguments as complete parameters are parsed. Each parameter
                    # ends with its end tag, so only re-parse once a new one has arrived.
                    param_matches = self.param_regex.findall(partial_body)
                    if param_matches and len(param_matches) > len(self._accumulated_params):
                        self._accumulated_params = param_matches
                        current_args_json = self._dsml_params_to_json(param_matches)

                        # Hold back the closing brace while the invoke is open: the next
                        # parameter is appended after it, and the complete-invoke branch
                        # sends the brace once the invoke ends.
                        sent = len(self.streamed_args_for_tool[self.current_tool_id])
                        argument_diff = current_args_json[:-1][sent:]

                        if argument_diff:
                            calls.append(
                                ToolCallItem(
                                    tool_index=self.current_tool_id,
                                    name=None,
                                    parameters=argument_diff,
                                )
                            )
                            self.streamed_args_for_tool[self.current_tool_id] += argument_diff

                        try:
                            self.prev_tool_call_arr[self.current_tool_id]["arguments"] = json.loads(current_args_json)
                        except json.JSONDecodeError:
                            pass

            return StreamingParseResult(normal_text="", calls=calls)

        except Exception as e:
            logger.error(f"Error in DeepSeekV32 parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text="", calls=calls)


class Qwen3CoderDetector(BaseFormatDetector):
    """
    Detector for Qwen3-Coder XML-style function call format.

    Format Structure:
    ```
    <tool_call>
    <function=function_name>
    <parameter=param1>
    value1
    </parameter>
    <parameter=param2>
    value2
    </parameter>
    </function>
    </tool_call>
    ```

    Key differences from Qwen25Detector (JSON-based):
    - Parameters are XML key-value pairs, not JSON objects
    - Function name is embedded in the <function=> tag attribute
    - Values need schema-aware type conversion (string by default)

    Reference: https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-Coder-480B-A35B.html
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self.tool_call_separator = "\n"

        # Regex patterns
        self.tool_call_block_regex = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
        self.function_regex = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)
        self.parameter_regex = re.compile(
            r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", re.DOTALL
        )
        self._normal_text_buffer = ""
        self._current_tool_name: Optional[str] = None

    def has_tool_call(self, text: str) -> bool:
        return "<function=" in text or self.bot_token in text

    def _get_param_config(self, func_name: str, tools: List[Tool]) -> Dict:
        """Extract parameter type configuration from tool definitions."""
        for tool in tools:
            if tool.function.name == func_name and tool.function.parameters:
                params = tool.function.parameters
                if isinstance(params, dict) and "properties" in params:
                    return params["properties"]
                elif isinstance(params, dict):
                    return params
        return {}

    def _get_parameter_schema_root(self, func_name: str, tools: List[Tool]) -> Any:
        for tool in tools:
            if tool.function.name == func_name and isinstance(tool.function.parameters, dict):
                return tool.function.parameters
        return None

    def _convert_param_value(
        self, value: str, param_name: str, param_config: Dict, func_name: str, schema_root: Any
    ) -> Any:
        """Convert parameter value based on schema type. Safe alternative to eval()."""
        prop = param_config.get(param_name, {})
        if _qwen3_is_null_literal(value=value) and not _qwen3_schema_is_verbatim_string(
            schema=prop, schema_root=schema_root
        ):
            return None

        if param_name not in param_config:
            return value

        param_type = str(prop.get("type", "string")).strip().lower() if isinstance(prop, dict) else "string"

        if param_type in ("string", "str", "enum"):
            return value
        elif param_type.startswith("int") or param_type == "integer":
            try:
                return int(value)
            except (ValueError, TypeError):
                return value
        elif param_type in ("number", "float", "double"):
            try:
                fv = float(value)
                return int(fv) if fv == int(fv) else fv
            except (ValueError, TypeError):
                return value
        elif param_type in ("boolean", "bool"):
            return value.lower() == "true"
        elif param_type in ("object", "array"):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError, ValueError):
                try:
                    return ast.literal_eval(value)
                except (ValueError, SyntaxError, TypeError):
                    return value
        return value

    def _parse_function_call(self, function_str: str, tools: List[Tool]) -> Optional[ToolCallItem]:
        """Parse a single <function=name>...</function> block into a ToolCallItem."""
        try:
            end_index = function_str.index(">")
        except ValueError:
            return None

        func_name = function_str[:end_index].strip()
        tool_indices = self._get_tool_indices(tools)
        if not func_name or (ENABLE_TOOL_NAME_CHECK and func_name not in tool_indices):
            logger.warning(f"Model attempted to call undefined function: {func_name}")
            return None

        parameters_text = function_str[end_index + 1 :]
        param_config = self._get_param_config(func_name, tools)
        schema_root = self._get_parameter_schema_root(func_name=func_name, tools=tools)
        param_dict = {}

        for match in self.parameter_regex.findall(parameters_text):
            try:
                idx = match.index(">")
            except ValueError:
                continue
            param_name = match[:idx].strip()
            param_value = match[idx + 1 :]
            # Strip leading/trailing newlines from value
            if param_value.startswith("\n"):
                param_value = param_value[1:]
            if param_value.endswith("\n"):
                param_value = param_value[:-1]

            param_dict[param_name] = self._convert_param_value(
                param_value, param_name, param_config, func_name, schema_root=schema_root
            )

        return ToolCallItem(
            tool_index=tool_indices.get(func_name, -1),
            name=func_name,
            parameters=json.dumps(param_dict, ensure_ascii=False),
        )

    def _get_incomplete_function_name(self, text: str) -> Optional[str]:
        """Return a complete, valid function name from an unfinished tool-call block."""
        function_start = text.find("<function=")
        if function_start == -1:
            return None

        name_start = function_start + len("<function=")
        name_end = text.find(">", name_start)
        if name_end == -1:
            return None

        function_name = text[name_start:name_end].strip()
        if not function_name or (ENABLE_TOOL_NAME_CHECK and function_name not in self._tool_indices):
            return None
        return function_name

    def _build_partial_arguments_json(self, func_name: str, partial_body: str, tools: List[Tool]) -> Optional[str]:
        """Build the current argument JSON from a partial XML tool-call body."""
        param_matches = self.parameter_regex.findall(partial_body)
        if not param_matches:
            return None

        param_config = self._get_param_config(func_name, tools)
        schema_root = self._get_parameter_schema_root(func_name=func_name, tools=tools)
        param_dict = {}
        has_visible_value = False

        for match in param_matches:
            try:
                idx = match.index(">")
            except ValueError:
                continue

            param_name = match[:idx].strip()
            param_value = match[idx + 1 :]
            if param_value.startswith("\n"):
                param_value = param_value[1:]
            if param_value.endswith("\n"):
                param_value = param_value[:-1]

            if param_value.strip():
                has_visible_value = True
            elif (
                f"<parameter={param_name}>" in partial_body
                and f"<parameter={param_name}>{param_value}</parameter>" in partial_body
            ):
                # Closed empty-string parameter. We can safely emit it.
                has_visible_value = True
            else:
                # Parameter tag is present but its value has not started streaming yet.
                continue

            param_dict[param_name] = self._convert_param_value(
                param_value, param_name, param_config, func_name, schema_root=schema_root
            )

        if not param_dict and not has_visible_value:
            return None

        return json.dumps(param_dict, ensure_ascii=False)

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text

        if "<function=" not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        # Extract function blocks from tool_call blocks (or raw text as fallback)
        tool_call_blocks = self.tool_call_block_regex.findall(text)
        if not tool_call_blocks:
            tool_call_blocks = [text]

        calls = []
        for block in tool_call_blocks:
            func_matches = self.function_regex.findall(block)
            for match in func_matches:
                func_str = match[0] if match[0] else match[1]
                item = self._parse_function_call(func_str, tools)
                if item:
                    item.tool_index = len(calls)
                    calls.append(item)

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """Streaming incremental parsing for Qwen3-Coder XML tool calls."""
        self._buffer += new_text
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        normal_text = ""
        calls: List[ToolCallItem] = []

        while True:
            current_text = self._buffer
            tool_call_start = current_text.find(self.bot_token)

            if tool_call_start == -1:
                partial_len = self._ends_with_partial_token(current_text, self.bot_token)
                if partial_len:
                    return StreamingParseResult(normal_text=normal_text, calls=calls)
                if current_text:
                    normal_text += current_text.replace(self.eot_token, "")
                    self._buffer = ""
                return StreamingParseResult(normal_text=normal_text, calls=calls)

            if tool_call_start > 0:
                normal_text += current_text[:tool_call_start]
                self._buffer = current_text[tool_call_start:]
                current_text = self._buffer

            eot_pos = current_text.find(self.eot_token)
            if eot_pos == -1:
                if not self.current_tool_name_sent:
                    function_name = self._get_incomplete_function_name(current_text)
                    if function_name is None:
                        return StreamingParseResult(normal_text=normal_text, calls=calls)

                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                    self.current_tool_name_sent = True
                    self._current_tool_name = function_name
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=function_name,
                            parameters="",
                        )
                    )
                else:
                    # Keep the connection active for every decoded chunk without
                    # exposing a partial XML value as malformed JSON arguments.
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            parameters="",
                        )
                    )
                return StreamingParseResult(normal_text=normal_text, calls=calls)

            complete_block = current_text[: eot_pos + len(self.eot_token)]
            func_matches = self.function_regex.findall(complete_block)

            if self.current_tool_id == -1:
                self.current_tool_id = 0

            for match in func_matches:
                func_str = match[0] if match[0] else match[1]
                item = self._parse_function_call(func_str, tools)
                if item:
                    item.tool_index = self.current_tool_id
                    if self.current_tool_name_sent and item.name == self._current_tool_name:
                        # The head was already emitted. Send the complete arguments as
                        # one continuation delta and do not repeat the function name.
                        item.name = None
                        self.current_tool_name_sent = False
                        self._current_tool_name = None
                    calls.append(item)
                    self.current_tool_id += 1

            self.current_tool_name_sent = False
            self._current_tool_name = None
            self._buffer = current_text[eot_pos + len(self.eot_token) :].lstrip()


class DeepSeekV4Detector(DeepSeekV32Detector):
    """DeepSeek-V4 uses the V3.2 DSML payload with a tool_calls wrapper."""

    def __init__(self):
        super().__init__()
        self.bot_token = f"<{self.dsml_token}tool_calls>"
        self.eot_token = f"</{self.dsml_token}tool_calls>"


class DeepSeekV41Detector(DeepSeekV32Detector):
    """V4.1 uses space-prefixed DSML tags inside a calls wrapper.

    Supports token-ID-aware ``｜DSML｜`` detection (matching deepseek-recipe): when
    ``token_id`` is provided and the tokenizer exposes distinct special token IDs for
    ``｜DSML｜`` and ``</think>``, plain tokens that merely spell DSML tags inside
    prose or string tool arguments are preserved as literal content.
    """

    dsml_token = "｜DSML｜ "
    _RAW_DSML_TOKEN = "｜DSML｜"
    validate_tool_names = ENABLE_TOOL_NAME_CHECK

    def __init__(self, *, starts_in_tool_calls: bool = False):
        super().__init__()
        self.bot_token = f"<{self.dsml_token}calls>"
        self.eot_token = f"</{self.dsml_token}calls>"
        self.current_tool_id = 0
        self._in_function_calls = bool(starts_in_tool_calls)
        self._plain_bpe_block: bool = False
        self._dsml_token_id: Optional[int] = None
        self._token_id_capable: Optional[bool] = None
        self._special_dsml_offsets: set[int] = set()
        self._track_dsml_offsets: bool = False
        self._non_tid_scan_pos: int = 0
        self._non_tid_next_invoke_pos: int = 0
        self._normal_at_line_start: bool = True
        self._in_code_fence: bool = False
        self._fence_char: str = ""
        self._fence_len: int = 0
        self._line_prefix: str = ""

        _dsml_pat = r"[｜|]DSML[｜|]"
        self._raw_open_prefix = f"<{self._RAW_DSML_TOKEN}"
        self._raw_close_prefix = f"</{self._RAW_DSML_TOKEN}"
        self._bot_open_regex = re.compile(rf"<{_dsml_pat}\s*(?:calls|tool_calls)\s*>")
        self._eot_close_regex = re.compile(rf"</{_dsml_pat}\s*(?:calls|tool_calls)\s*>")
        self._invoke_open_regex = re.compile(rf'<{_dsml_pat}\s*invoke\s+name="([^"]+)"\s*>')
        self._invoke_close_regex = re.compile(rf"</{_dsml_pat}\s*invoke\s*>")
        self._param_open_regex = re.compile(
            rf'<{_dsml_pat}\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>'
        )
        self._param_close_regex = re.compile(rf"</{_dsml_pat}\s*parameter\s*>")
        # Fallback close patterns used only when finalizing an already-opened invoke
        # (at </｜DSML｜ calls>, next <｜DSML｜ invoke>, or normal EOS flush) if no
        # special-token closing tag exists.
        self._fallback_invoke_end_regex = re.compile(rf"</(?:{_dsml_pat}\s*)?invoke\s*>")
        self._fallback_param_end_regex = re.compile(rf"</(?:{_dsml_pat}\s*)?parameter\s*>")
        self._fallback_calls_end_regex = re.compile(rf"</(?:{_dsml_pat}\s*)?(?:calls|tool_calls)\s*>")

    def has_tool_call(self, text: str) -> bool:
        return self._bot_open_regex.search(text) is not None or self._invoke_open_regex.search(text) is not None

    def _use_strict_dsml_offsets(self) -> bool:
        return self._track_dsml_offsets and not self._plain_bpe_block

    @staticmethod
    def _step_prose_state(
        text: str,
        at_line_start: bool,
        in_code_fence: bool,
        fence_char: str,
        fence_len: int,
        line_prefix: str,
    ) -> tuple[bool, bool, str, int, str]:
        if not text:
            return at_line_start, in_code_fence, fence_char, fence_len, line_prefix
        pos = 0
        n = len(text)
        while pos < n:
            nl = text.find("\n", pos)
            if nl == -1:
                seg = text[pos:]
                if len(line_prefix) < 32:
                    line_prefix = (line_prefix + seg)[:32]
                at_line_start = False
                break
            seg = text[pos:nl]
            full_line = line_prefix + seg if len(line_prefix) < 32 else line_prefix
            stripped = full_line.lstrip(" \t")
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                run = 0
                while run < len(stripped) and stripped[run] == ch:
                    run += 1
                if not in_code_fence:
                    in_code_fence = True
                    fence_char = ch
                    fence_len = run
                elif ch == fence_char and run >= fence_len and not stripped[run:].strip():
                    in_code_fence = False
                    fence_char = ""
                    fence_len = 0
            line_prefix = ""
            at_line_start = True
            pos = nl + 1
        return at_line_start, in_code_fence, fence_char, fence_len, line_prefix

    def _record_emitted_normal(self, text: str) -> None:
        (
            self._normal_at_line_start,
            self._in_code_fence,
            self._fence_char,
            self._fence_len,
            self._line_prefix,
        ) = self._step_prose_state(
            text,
            self._normal_at_line_start,
            self._in_code_fence,
            self._fence_char,
            self._fence_len,
            self._line_prefix,
        )

    def _prose_state_after(self, prefix: str) -> tuple[bool, bool]:
        at_line_start, in_code_fence, _, _, _ = self._step_prose_state(
            prefix,
            self._normal_at_line_start,
            self._in_code_fence,
            self._fence_char,
            self._fence_len,
            self._line_prefix,
        )
        return at_line_start, in_code_fence

    @staticmethod
    def _matches_dsml_open_prefix(suffix: str) -> int:
        """If ``suffix`` starts with ``<｜DSML｜`` or ``<|DSML|`` return prefix len (7);
        if ``suffix`` is a proper prefix of one return -1; else 0."""
        for raw_open in ("<｜DSML｜", "<|DSML|", "<｜DSML|", "<|DSML｜"):
            if len(suffix) <= len(raw_open):
                if raw_open.startswith(suffix):
                    return -1
            elif suffix.startswith(raw_open):
                return len(raw_open)
        return 0

    def _ends_with_partial_bot_open(self, text: str) -> int:
        if not text:
            return 0
        scan_from = max(0, len(text) - 256)
        pos = text.find("<", scan_from)
        while pos != -1:
            suffix = text[pos:]
            pref = self._matches_dsml_open_prefix(suffix)
            if pref == -1:
                return len(suffix)
            if pref > 0:
                tail = suffix[pref:].lstrip(" \t")
                if not tail:
                    return len(suffix)
                for kw in ("calls", "tool_calls"):
                    if kw.startswith(tail):
                        return len(suffix)
                    if tail.startswith(kw) and not tail[len(kw) :].strip(" \t"):
                        return len(suffix)
                if "invoke".startswith(tail):
                    return len(suffix)
                if tail.startswith("invoke"):
                    after_kw = tail[len("invoke") :]
                    if not after_kw or (after_kw[0].isspace() and ">" not in after_kw):
                        return len(suffix)
            pos = text.find("<", pos + 1)
        return 0

    def _could_be_partial_invoke_open(self, rest: str) -> bool:
        if not rest:
            return True
        if len(rest) >= 256:
            return False
        pref = self._matches_dsml_open_prefix(rest)
        if pref == -1:
            return True
        if pref == 0:
            return False
        tail = rest[pref:].lstrip(" \t")
        if not tail:
            return True
        if "invoke".startswith(tail):
            return True
        if not tail.startswith("invoke"):
            return False
        after_kw = tail[len("invoke") :]
        if not after_kw:
            return True
        if not after_kw[0].isspace():
            return False
        return ">" not in after_kw

    def _ensure_token_ids(self) -> bool:
        if self._token_id_capable is None:
            try:
                from lightllm.utils.config_utils import get_token_id

                dsml_id = get_token_id(self._RAW_DSML_TOKEN)
                think_end_id = get_token_id("</think>")
            except Exception:
                dsml_id = None
                think_end_id = None
            self._dsml_token_id = dsml_id
            self._token_id_capable = dsml_id is not None and think_end_id is not None and dsml_id != think_end_id
        return self._token_id_capable

    def _advance_buffer(self, advance: int) -> None:
        if advance <= 0:
            return
        self._buffer = self._buffer[advance:]
        self._non_tid_scan_pos = 0
        self._non_tid_next_invoke_pos = 0
        if self._special_dsml_offsets:
            self._special_dsml_offsets = {
                off - advance for off in self._special_dsml_offsets if off >= advance
            }

    def _find_valid_regex_match(
        self,
        pattern: re.Pattern,
        prefix: str,
        dsml_rel_offset: int,
        text: str,
        start_pos: int = 0,
        end_pos: Optional[int] = None,
        *,
        strict_offsets: Optional[bool] = None,
    ):
        limit = len(text) if end_pos is None else end_pos
        use_strict = self._use_strict_dsml_offsets() if strict_offsets is None else strict_offsets
        if not use_strict:
            return pattern.search(text, start_pos, limit)
        for off in sorted(self._special_dsml_offsets):
            pos = off - dsml_rel_offset
            if pos < start_pos:
                continue
            if pos >= limit:
                break
            if text.startswith(prefix, pos):
                match = pattern.match(text, pos, limit)
                if match is not None:
                    return match
        return None

    def _find_last_valid_regex_match(
        self,
        pattern: re.Pattern,
        prefix: str,
        dsml_rel_offset: int,
        text: str,
        start_pos: int = 0,
        end_pos: Optional[int] = None,
    ):
        limit = len(text) if end_pos is None else end_pos
        if not self._use_strict_dsml_offsets():
            last = None
            for match in pattern.finditer(text, start_pos, limit):
                last = match
            return last
        for off in sorted(self._special_dsml_offsets, reverse=True):
            pos = off - dsml_rel_offset
            if pos >= limit:
                continue
            if pos < start_pos:
                break
            if text.startswith(prefix, pos):
                match = pattern.match(text, pos, limit)
                if match is not None:
                    return match
        return None

    def _find_valid_bot_open(
        self, text: str, start_pos: int = 0, end_pos: Optional[int] = None, *, strict_offsets: Optional[bool] = None
    ):
        return self._find_valid_regex_match(
            self._bot_open_regex,
            self._raw_open_prefix,
            1,
            text,
            start_pos,
            end_pos,
            strict_offsets=strict_offsets,
        )

    def _find_valid_eot_close(self, text: str, start_pos: int = 0, end_pos: Optional[int] = None):
        return self._find_valid_regex_match(
            self._eot_close_regex,
            self._raw_close_prefix,
            2,
            text,
            start_pos,
            end_pos,
        )

    def _find_valid_invoke_open(
        self, text: str, start_pos: int = 0, end_pos: Optional[int] = None, *, strict_offsets: Optional[bool] = None
    ):
        return self._find_valid_regex_match(
            self._invoke_open_regex,
            self._raw_open_prefix,
            1,
            text,
            start_pos,
            end_pos,
            strict_offsets=strict_offsets,
        )

    def _find_valid_invoke_close(self, text: str, start_pos: int = 0, end_pos: Optional[int] = None):
        return self._find_valid_regex_match(
            self._invoke_close_regex,
            self._raw_close_prefix,
            2,
            text,
            start_pos,
            end_pos,
        )

    def _param_tail_search_start(self, text: str, start_pos: int, end_pos: int) -> int:
        """Return the earliest offset after completed parameters to search fallback close tags."""
        last_valid = self._find_last_valid_regex_match(
            self._param_close_regex, self._raw_close_prefix, 2, text, start_pos, end_pos
        )
        if last_valid is not None:
            return last_valid.end()
        last_fb = None
        for m in self._fallback_param_end_regex.finditer(text, start_pos, end_pos):
            last_fb = m
        return last_fb.end() if last_fb is not None else start_pos

    def _find_last_fallback_invoke_end(self, text: str, start_pos: int, end_pos: int):
        search_start = self._param_tail_search_start(text, start_pos, end_pos)
        last = None
        for m in self._fallback_invoke_end_regex.finditer(text, search_start, end_pos):
            last = m
        return last

    def _find_last_fallback_calls_end(self, text: str, start_pos: int = 0, end_pos: Optional[int] = None):
        limit = len(text) if end_pos is None else end_pos
        search_start = self._param_tail_search_start(text, start_pos, limit)
        last = None
        for m in self._fallback_calls_end_regex.finditer(text, search_start, limit):
            last = m
        return last

    @staticmethod
    def _parse_strict_json_value(value: str) -> Any:
        def _reject_constant(token: str):
            raise ValueError(f"Non-standard JSON constant: {token}")

        parsed = json.loads(value, parse_constant=_reject_constant)
        # Reject finite-syntax numbers that overflow IEEE-754 float (e.g., 1e400 -> inf).
        json.dumps(parsed, allow_nan=False)
        return parsed

    def _find_next_valid_param_open(self, buf: str, start_pos: int, end_pos: int):
        return self._find_valid_regex_match(
            self._param_open_regex,
            self._raw_open_prefix,
            1,
            buf,
            start_pos,
            end_pos,
        )

    def _extract_valid_params(
        self, buf: str, body_start: int, body_end: int, *, allow_fallback_tags: bool = False
    ) -> List[tuple]:
        """Extract DSML parameters from ``buf[body_start:body_end]`` respecting token-ID offsets."""
        params: List[tuple] = []
        pos = body_start
        while pos < body_end:
            m = self._find_next_valid_param_open(buf, pos, body_end)
            if m is None:
                break
            val_start = m.end()
            next_param = self._find_next_valid_param_open(buf, val_start, body_end)
            param_limit = next_param.start() if next_param is not None else body_end
            close_m = self._find_valid_regex_match(
                self._param_close_regex, self._raw_close_prefix, 2, buf, val_start, param_limit
            )
            is_str = m.group(2) if m.group(2) is not None else "false"
            if close_m is not None:
                params.append((m.group(1), is_str, buf[val_start : close_m.start()]))
                pos = close_m.end()
                continue
            if not allow_fallback_tags:
                pos = param_limit
                continue
            # Fallback recovery when finalizing an invoke whose closing parameter tag used
            # plain BPE tokens, minor typos, or was omitted before the next parameter / end.
            last_close = None
            for close_fb in self._fallback_param_end_regex.finditer(buf, val_start, param_limit):
                last_close = close_fb
            if last_close is not None:
                params.append((m.group(1), is_str, buf[val_start : last_close.start()]))
                pos = last_close.end()
            else:
                raw_val = buf[val_start:param_limit]
                if is_str == "false":
                    stripped = raw_val.strip()
                    if stripped:
                        try:
                            self._parse_strict_json_value(stripped)
                            params.append((m.group(1), is_str, stripped))
                        except (json.JSONDecodeError, ValueError):
                            pass
                elif raw_val:
                    params.append((m.group(1), is_str, raw_val))
                pos = param_limit
        return params

    def _emit_invoke(
        self,
        func_name: str,
        body_start: int,
        body_end: int,
        tool_indices: Dict[str, int],
        calls: List[ToolCallItem],
        *,
        allow_fallback_tags: bool = False,
    ) -> None:
        if func_name not in tool_indices:
            logger.warning(f"Model attempted to call undefined function: {func_name}")
        if not self.validate_tool_names or func_name in tool_indices:
            params = self._extract_valid_params(
                self._buffer, body_start, body_end, allow_fallback_tags=allow_fallback_tags
            )
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=None if self.current_tool_name_sent else func_name,
                    parameters=self._dsml_params_to_json(params),
                )
            )
            self.current_tool_id += 1
        self.current_tool_name_sent = False

    def _dsml_params_to_json(self, params: List[tuple]) -> str:
        """Convert V4.1 DSML parameter tuples to strict JSON using last-key-wins on duplicate keys."""
        args = {}
        for name, is_str, value in params:
            if name in args:
                logger.warning(f"Duplicate DSML tool parameter: {name}; keeping last value")
            if is_str == "true":
                args[name] = value
            else:
                try:
                    args[name] = self._parse_strict_json_value(value)
                except (json.JSONDecodeError, ValueError):
                    args[name] = value
        return json.dumps(args, ensure_ascii=False, allow_nan=False)

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """One-time parsing for V4.1 DSML tool calls, sharing streaming and EOS recovery."""
        if not self.has_tool_call(text):
            return StreamingParseResult(normal_text=text, calls=[])

        detector = DeepSeekV41Detector(starts_in_tool_calls=False)
        detector.validate_tool_names = self.validate_tool_names
        res = detector.parse_streaming_increment(text, tools)
        flushed = detector.flush(tools)

        combined_calls: Dict[int, ToolCallItem] = {}
        order: List[int] = []
        for item in (*res.calls, *flushed.calls):
            idx = item.tool_index
            if idx not in combined_calls:
                combined_calls[idx] = ToolCallItem(
                    tool_index=idx,
                    name=item.name,
                    parameters=item.parameters or "",
                )
                order.append(idx)
            else:
                existing = combined_calls[idx]
                if existing.name is None and item.name is not None:
                    existing.name = item.name
                if item.parameters:
                    existing.parameters += item.parameters

        calls = [combined_calls[idx] for idx in order]
        normal_text = res.normal_text + flushed.normal_text
        if calls:
            normal_text = normal_text.strip()
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def _find_eligible_plain_bot_open(self, text: str, limit: int):
        search_pos = 0
        while search_pos < limit:
            m = self._find_valid_bot_open(text, search_pos, limit, strict_offsets=False)
            if m is None:
                return None
            at_line_start, in_code_fence = self._prose_state_after(text[: m.start()])
            if at_line_start and not in_code_fence:
                return m
            search_pos = m.end()
        return None

    def _find_eligible_plain_invoke_open(self, text: str, limit: int, tool_indices: Dict[str, int]):
        search_pos = 0
        while search_pos < limit:
            m = self._find_valid_invoke_open(text, search_pos, limit, strict_offsets=False)
            if m is None:
                return None
            if m.group(1) in tool_indices:
                at_line_start, in_code_fence = self._prose_state_after(text[: m.start()])
                if at_line_start and not in_code_fence:
                    return m
            search_pos = m.end()
        return None

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool], token_id: Optional[int] = None
    ) -> StreamingParseResult:
        # Buffer each invoke until its arguments can be emitted as complete JSON.
        buf_offset = len(self._buffer)
        if token_id is not None and self._ensure_token_ids():
            if not self._track_dsml_offsets:
                pos = self._buffer.find(self._RAW_DSML_TOKEN)
                while pos != -1:
                    self._special_dsml_offsets.add(pos)
                    pos = self._buffer.find(self._RAW_DSML_TOKEN, pos + 1)
                self._track_dsml_offsets = True
            if token_id == self._dsml_token_id and new_text == self._RAW_DSML_TOKEN:
                self._special_dsml_offsets.add(buf_offset)
        elif self._track_dsml_offsets and new_text:
            pos = new_text.find(self._RAW_DSML_TOKEN)
            while pos != -1:
                self._special_dsml_offsets.add(buf_offset + pos)
                pos = new_text.find(self._RAW_DSML_TOKEN, pos + 1)

        self._buffer += new_text
        normal_parts, calls = [], []
        tool_indices = self._get_tool_indices(tools)
        while self._buffer:
            if not self._in_function_calls:
                if "<" not in self._buffer:
                    normal_parts.append(self._buffer)
                    self._record_emitted_normal(self._buffer)
                    self._buffer = ""
                    self._special_dsml_offsets.clear()
                    break
                if self._track_dsml_offsets:
                    special_bot_m = self._find_valid_bot_open(self._buffer, strict_offsets=True)
                    special_inv_m = self._find_valid_invoke_open(self._buffer, strict_offsets=True)
                    if special_bot_m is not None and (
                        special_inv_m is None or special_bot_m.start() <= special_inv_m.start()
                    ):
                        special_kind, special_m = "bot", special_bot_m
                    elif special_inv_m is not None:
                        special_kind, special_m = "invoke", special_inv_m
                    else:
                        special_kind, special_m = "", None
                    plain_limit = special_m.start() if special_m is not None else len(self._buffer)
                    plain_bot_m = self._find_eligible_plain_bot_open(self._buffer, plain_limit)
                    plain_inv_m = self._find_eligible_plain_invoke_open(self._buffer, plain_limit, tool_indices)
                    if plain_inv_m is not None and (
                        plain_bot_m is None or plain_inv_m.start() < plain_bot_m.start()
                    ):
                        if plain_inv_m.start() > 0:
                            prefix = self._buffer[: plain_inv_m.start()]
                            normal_parts.append(prefix)
                            self._record_emitted_normal(prefix)
                            self._advance_buffer(plain_inv_m.start())
                        self._in_function_calls = True
                        self._plain_bpe_block = True
                    elif plain_bot_m is not None:
                        if plain_bot_m.start() > 0:
                            prefix = self._buffer[: plain_bot_m.start()]
                            normal_parts.append(prefix)
                            self._record_emitted_normal(prefix)
                            self._advance_buffer(plain_bot_m.start())
                        bot_len = plain_bot_m.end() - plain_bot_m.start()
                        after = self._buffer[bot_len:]
                        rest = after.lstrip()
                        inv_m = self._invoke_open_regex.match(rest)
                        if inv_m is not None:
                            if inv_m.group(1) in tool_indices:
                                self._advance_buffer(bot_len)
                                self._in_function_calls = True
                                self._plain_bpe_block = True
                            else:
                                emitted = self._buffer[:bot_len]
                                normal_parts.append(emitted)
                                self._record_emitted_normal(emitted)
                                self._advance_buffer(bot_len)
                                continue
                        elif len(after) < 320 and self._could_be_partial_invoke_open(rest):
                            break
                        else:
                            emitted = self._buffer[:bot_len]
                            normal_parts.append(emitted)
                            self._record_emitted_normal(emitted)
                            self._advance_buffer(bot_len)
                            continue
                    elif special_m is not None:
                        if special_m.start() > 0:
                            prefix = self._buffer[: special_m.start()]
                            normal_parts.append(prefix)
                            self._record_emitted_normal(prefix)
                        if special_kind == "bot":
                            self._advance_buffer(special_m.end())
                        else:
                            self._advance_buffer(special_m.start())
                        self._in_function_calls = True
                        self._plain_bpe_block = False
                    else:
                        partial = self._ends_with_partial_bot_open(self._buffer)
                        emit_len = len(self._buffer) - partial
                        if emit_len:
                            emitted = self._buffer[:emit_len]
                            normal_parts.append(emitted)
                            self._record_emitted_normal(emitted)
                        self._advance_buffer(emit_len)
                        break
                else:
                    open_m = self._find_valid_bot_open(self._buffer, strict_offsets=False)
                    bare_inv_m = self._find_valid_invoke_open(self._buffer, strict_offsets=False)
                    if open_m is None and bare_inv_m is None:
                        partial = self._ends_with_partial_bot_open(self._buffer)
                        emit_len = len(self._buffer) - partial
                        if emit_len:
                            emitted = self._buffer[:emit_len]
                            normal_parts.append(emitted)
                            self._record_emitted_normal(emitted)
                        self._advance_buffer(emit_len)
                        break
                    if open_m is not None and (bare_inv_m is None or open_m.start() <= bare_inv_m.start()):
                        if open_m.start() > 0:
                            prefix = self._buffer[: open_m.start()]
                            normal_parts.append(prefix)
                            self._record_emitted_normal(prefix)
                        self._advance_buffer(open_m.end())
                    else:
                        if bare_inv_m.start() > 0:
                            prefix = self._buffer[: bare_inv_m.start()]
                            normal_parts.append(prefix)
                            self._record_emitted_normal(prefix)
                        self._advance_buffer(bare_inv_m.start())
                    self._in_function_calls = True
                    self._plain_bpe_block = False

            strict_offsets = self._use_strict_dsml_offsets()
            if strict_offsets:
                eot_m = self._find_valid_eot_close(self._buffer)
                block_end = eot_m.start() if eot_m is not None else -1
                body_end = len(self._buffer) if block_end == -1 else block_end
                open_match = self._find_valid_invoke_open(self._buffer, 0, body_end)
            else:
                eot_start = max(0, self._non_tid_scan_pos - 32)
                eot_m = self._find_valid_eot_close(self._buffer, eot_start)
                block_end = eot_m.start() if eot_m is not None else -1
                body_end = len(self._buffer) if block_end == -1 else block_end
                open_match = self._find_valid_invoke_open(self._buffer, 0, body_end)
            if open_match is not None:
                func_name = open_match.group(1)
                body_start = open_match.end()
                if strict_offsets:
                    close_m = self._find_valid_invoke_close(self._buffer, body_start, body_end)
                    close_pos = close_m.start() if close_m is not None else -1
                    search_limit = close_pos if close_pos != -1 else body_end
                    next_open = self._find_valid_invoke_open(self._buffer, body_start, search_limit)
                else:
                    close_start = max(body_start, self._non_tid_scan_pos - 32)
                    close_m = self._find_valid_invoke_close(self._buffer, close_start, body_end)
                    close_pos = close_m.start() if close_m is not None else -1
                    search_limit = close_pos if close_pos != -1 else body_end
                    next_start = max(body_start, self._non_tid_next_invoke_pos)
                    next_open = self._find_valid_invoke_open(self._buffer, next_start, search_limit)
                    if next_open is not None:
                        self._non_tid_next_invoke_pos = next_open.start()
                    else:
                        self._non_tid_next_invoke_pos = max(body_start, search_limit - 256)

                if next_open is not None:
                    inv_end = next_open.start()
                    fb_close = self._find_last_fallback_invoke_end(self._buffer, body_start, inv_end)
                    if fb_close is not None:
                        inv_end = fb_close.start()
                    self._emit_invoke(
                        func_name, body_start, inv_end, tool_indices, calls, allow_fallback_tags=True
                    )
                    self._advance_buffer(next_open.start())
                    continue

                if close_m is not None:
                    self._emit_invoke(
                        func_name, body_start, close_m.start(), tool_indices, calls, allow_fallback_tags=True
                    )
                    self._advance_buffer(close_m.end())
                    continue

                if eot_m is not None:
                    # </｜DSML｜ calls> arrived without a valid </｜DSML｜ invoke>: finalize
                    # the open invoke with any recovered parameters (or "{}") so an already-
                    # emitted tool head never ends with empty arguments.
                    inv_end = eot_m.start()
                    fb_close = self._find_last_fallback_invoke_end(self._buffer, body_start, eot_m.start())
                    if fb_close is not None:
                        inv_end = fb_close.start()
                    self._emit_invoke(
                        func_name, body_start, inv_end, tool_indices, calls, allow_fallback_tags=True
                    )
                    self._in_function_calls = False
                    self._plain_bpe_block = False
                    self._advance_buffer(eot_m.end())
                    continue

                if not self.current_tool_name_sent and (not self.validate_tool_names or func_name in tool_indices):
                    calls.append(ToolCallItem(tool_index=self.current_tool_id, name=func_name, parameters=""))
                    self.current_tool_name_sent = True
                if not strict_offsets:
                    self._non_tid_scan_pos = len(self._buffer)
                break

            if eot_m is not None:
                if self.current_tool_name_sent:
                    calls.append(ToolCallItem(tool_index=self.current_tool_id, name=None, parameters="{}"))
                    self.current_tool_id += 1
                self.current_tool_name_sent = False
                self._in_function_calls = False
                self._plain_bpe_block = False
                self._advance_buffer(eot_m.end())
                continue
            if not strict_offsets:
                self._non_tid_scan_pos = len(self._buffer)
            break

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)

    def flush(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush buffered text or unclosed DSML invokes at normal stream completion (EOS)."""
        if not self._buffer and not self.current_tool_name_sent:
            return StreamingParseResult()

        if not self._in_function_calls:
            normal_text = self._buffer
            self._record_emitted_normal(normal_text)
            self._buffer = ""
            self._non_tid_scan_pos = 0
            self._non_tid_next_invoke_pos = 0
            self._special_dsml_offsets.clear()
            return StreamingParseResult(normal_text=normal_text)

        tool_indices = self._get_tool_indices(tools)
        normal_parts: List[str] = []
        calls: List[ToolCallItem] = []

        while self._buffer and self._in_function_calls:
            calls_end_m = self._find_last_fallback_calls_end(self._buffer)
            block_end = calls_end_m.start() if calls_end_m is not None else len(self._buffer)

            # Respect special-token DSML offsets: never promote plain-BPE `<｜DSML｜ invoke>`
            # into a real tool call when strict token-ID tracking is active.
            open_match = self._find_valid_invoke_open(self._buffer, 0, block_end)

            if open_match is None:
                if self.current_tool_name_sent:
                    calls.append(ToolCallItem(tool_index=self.current_tool_id, name=None, parameters="{}"))
                    self.current_tool_id += 1
                    self.current_tool_name_sent = False
                if calls_end_m is not None:
                    self._in_function_calls = False
                    self._plain_bpe_block = False
                    self._advance_buffer(calls_end_m.end())
                    if self._buffer:
                        normal_parts.append(self._buffer)
                        self._record_emitted_normal(self._buffer)
                        self._buffer = ""
                        self._special_dsml_offsets.clear()
                else:
                    self._buffer = ""
                    self._non_tid_scan_pos = 0
                    self._non_tid_next_invoke_pos = 0
                    self._special_dsml_offsets.clear()
                    self._in_function_calls = False
                    self._plain_bpe_block = False
                break

            func_name = open_match.group(1)
            body_start = open_match.end()
            # Only treat a genuine special-token opener as an implicit boundary inside an
            # unclosed invoke body so literal `<｜DSML｜ invoke>` inside string args stays intact.
            next_open = self._find_valid_invoke_open(self._buffer, body_start, block_end)
            search_limit = next_open.start() if next_open is not None else block_end
            fb_close = self._find_last_fallback_invoke_end(self._buffer, body_start, search_limit)

            if fb_close is not None:
                inv_end = fb_close.start()
                advance_to = fb_close.end()
            elif next_open is not None:
                inv_end = next_open.start()
                advance_to = next_open.start()
            else:
                inv_end = block_end
                advance_to = calls_end_m.end() if calls_end_m is not None else len(self._buffer)

            self._emit_invoke(
                func_name, body_start, inv_end, tool_indices, calls, allow_fallback_tags=True
            )
            self._advance_buffer(advance_to)

            if fb_close is None and next_open is None:
                self._in_function_calls = False
                self._plain_bpe_block = False
                if calls_end_m is not None and self._buffer:
                    normal_parts.append(self._buffer)
                    self._record_emitted_normal(self._buffer)
                    self._buffer = ""
                    self._special_dsml_offsets.clear()
                break

        if self.current_tool_name_sent:
            calls.append(ToolCallItem(tool_index=self.current_tool_id, name=None, parameters="{}"))
            self.current_tool_id += 1
            self.current_tool_name_sent = False

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)


DSML_TOOL_CALL_PARSERS = frozenset({"deepseekv32", "deepseekv4", "deepseekv41"})
DEFAULT_NO_TOOLS_DSML_FALLBACK_TEXT = "抱歉，当前对话未启用所需工具，无法直接执行该操作。"


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "on", "yes")


def is_ban_dsml_without_tools_enabled() -> bool:
    # Default off: `<｜DSML｜ calls>` tokenizes as `<` followed by `｜DSML｜`, so masking
    # `｜DSML｜` mid-tag deflects the model into garbled pseudo-XML instead of letting
    # NoToolsDsmlLeakGuard cleanly intercept the entire DSML block.
    return _env_flag_enabled("LIGHTLLM_BAN_DSML_WITHOUT_TOOLS", default=False)


def is_guard_dsml_without_tools_enabled() -> bool:
    return _env_flag_enabled("LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS", default=True)


def get_no_tools_dsml_fallback_text() -> str:
    raw = os.getenv("LIGHTLLM_NO_TOOLS_DSML_FALLBACK_TEXT")
    if raw is None:
        return DEFAULT_NO_TOOLS_DSML_FALLBACK_TEXT
    return raw


class NoToolsDsmlLeakGuard:
    """Streaming and non-streaming output guard that prevents raw DSML tool markup
    from leaking to end users when a request has no active tools.
    """

    _RAW_DSML = "｜DSML｜"
    _OPEN_RE = re.compile(
        r"<\s*[｜|]DSML[｜|]\s*(?:calls|tool_calls|function_calls|invoke(?:\s+[^>]*)?)\s*>"
    )
    _ORPHAN_PARAM_OPEN_RE = re.compile(r"<\s*[｜|]DSML[｜|]\s*parameter(?:\s+[^>]*)?\s*>")
    _ORPHAN_CLOSE_RE = re.compile(
        r"</\s*[｜|]DSML[｜|]\s*(?:calls|tool_calls|function_calls|invoke|parameter)\s*>"
    )
    _CALLS_CLOSE_RE = re.compile(r"</(?:[｜|]DSML[｜|]\s*)?(?:calls|tool_calls|function_calls)\s*>")
    _INVOKE_CLOSE_RE = re.compile(r"</(?:[｜|]DSML[｜|]\s*)?(?:invoke|calls|tool_calls|function_calls)\s*>")
    _PARAM_CLOSE_RE = re.compile(r"</(?:[｜|]DSML[｜|]\s*)?parameter\s*>")
    _TRUNCATED_OPEN_RE = re.compile(r"</?\s*[｜|]DSML(?:[｜|][^>]*)?$")

    def __init__(self, *, fallback_text: Optional[str] = None, hold_leading_whitespace: bool = True):
        self._fallback_text = get_no_tools_dsml_fallback_text() if fallback_text is None else fallback_text
        self._hold_leading_whitespace = hold_leading_whitespace
        self._buffer = ""
        self._in_dsml = False
        self._block_kind = ""
        self.suppressed = False
        self.emitted_visible_content = False

    @classmethod
    def _ends_with_partial_open(cls, text: str) -> int:
        if not text:
            return 0
        best = 0
        scan_from = max(0, len(text) - 160)
        pos = text.find("<", scan_from)
        while pos != -1:
            suffix = text[pos:]
            after_lt = suffix[1:]
            if after_lt.startswith("/"):
                after_lt = after_lt[1:]
            after_ws = after_lt.lstrip(" \t\r\n")
            if not after_ws:
                if len(suffix) <= 8:
                    best = max(best, len(suffix))
            else:
                matched_partial = False
                for tok in ("｜DSML｜", "|DSML|", "｜DSML|", "|DSML｜"):
                    if len(after_ws) <= len(tok):
                        if tok.startswith(after_ws):
                            best = max(best, len(suffix))
                            matched_partial = True
                            break
                    elif after_ws.startswith(tok):
                        tail = after_ws[len(tok) :].lstrip(" \t\r\n")
                        if not tail:
                            best = max(best, len(suffix))
                            matched_partial = True
                            break
                        for kw in ("calls", "tool_calls", "function_calls"):
                            if kw.startswith(tail) or (tail.startswith(kw) and not tail[len(kw) :].strip()):
                                best = max(best, len(suffix))
                                matched_partial = True
                                break
                        if matched_partial:
                            break
                        for kw in ("invoke", "parameter"):
                            if kw.startswith(tail):
                                best = max(best, len(suffix))
                                matched_partial = True
                                break
                            if tail.startswith(kw):
                                after_kw = tail[len(kw) :]
                                if not after_kw or (after_kw[0].isspace() and ">" not in after_kw):
                                    best = max(best, len(suffix))
                                    matched_partial = True
                                    break
                        break
                if matched_partial:
                    break
            pos = text.find("<", pos + 1)

        # Also hold a partial bare full-width `｜DSML｜` token prefix (at most 5 chars).
        raw = cls._RAW_DSML
        for n in range(min(len(raw) - 1, len(text)), 0, -1):
            if raw.startswith(text[-n:]):
                best = max(best, n)
                break
        return best

    def _emit_prefix_before_match(self, prefix: str, out_parts: List[str]) -> None:
        if not prefix:
            return
        cleaned = prefix.rstrip("\n")
        if cleaned and (self.emitted_visible_content or cleaned.strip()):
            if cleaned.strip():
                self.emitted_visible_content = True
            out_parts.append(cleaned)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if (
            not self._in_dsml
            and not self._buffer
            and "<" not in chunk
            and "｜" not in chunk
            and (self.emitted_visible_content or not self._hold_leading_whitespace or bool(chunk.strip()))
        ):
            if chunk.strip():
                self.emitted_visible_content = True
            return chunk

        self._buffer += chunk
        out_parts: List[str] = []
        while self._buffer:
            if not self._in_dsml:
                if (
                    self._hold_leading_whitespace
                    and not self.emitted_visible_content
                    and not self._buffer.strip()
                    and len(self._buffer) <= 16
                ):
                    break
                if "<" not in self._buffer and "｜" not in self._buffer:
                    if self._buffer.strip():
                        self.emitted_visible_content = True
                    out_parts.append(self._buffer)
                    self._buffer = ""
                    break

                candidates = []
                open_m = self._OPEN_RE.search(self._buffer)
                if open_m is not None:
                    candidates.append((open_m.start(), 0, "open", open_m))
                param_m = self._ORPHAN_PARAM_OPEN_RE.search(self._buffer)
                if param_m is not None:
                    candidates.append((param_m.start(), 1, "param", param_m))
                close_m = self._ORPHAN_CLOSE_RE.search(self._buffer)
                if close_m is not None:
                    candidates.append((close_m.start(), 2, "orphan_close", close_m))
                raw_idx = self._buffer.find(self._RAW_DSML)
                if raw_idx != -1:
                    candidates.append((raw_idx, 3, "bare_dsml", None))

                if candidates:
                    candidates.sort(key=lambda item: (item[0], item[1]))
                    start, _, kind, match = candidates[0]
                    if kind == "open":
                        self._emit_prefix_before_match(self._buffer[:start], out_parts)
                        self._in_dsml = True
                        self.suppressed = True
                        self._block_kind = "invoke" if "invoke" in match.group(0) else "calls"
                        self._buffer = self._buffer[match.end() :]
                        continue
                    if kind == "param":
                        self._emit_prefix_before_match(self._buffer[:start], out_parts)
                        self._in_dsml = True
                        self.suppressed = True
                        self._block_kind = "parameter"
                        self._buffer = self._buffer[match.end() :]
                        continue
                    if kind == "orphan_close":
                        self._emit_prefix_before_match(self._buffer[:start], out_parts)
                        self.suppressed = True
                        self._buffer = self._buffer[match.end() :]
                        continue
                    # bare_dsml: hold if it is inside a partial `<｜DSML｜...` opener still arriving.
                    partial = self._ends_with_partial_open(self._buffer)
                    if partial > 0 and start >= len(self._buffer) - partial:
                        emit_len = len(self._buffer) - partial
                        if self._hold_leading_whitespace:
                            while emit_len > 0 and self._buffer[emit_len - 1] == "\n":
                                emit_len -= 1
                        if emit_len > 0:
                            emitted = self._buffer[:emit_len]
                            if not (
                                self._hold_leading_whitespace
                                and not self.emitted_visible_content
                                and not emitted.strip()
                                and len(self._buffer) <= 48
                            ):
                                if emitted.strip():
                                    self.emitted_visible_content = True
                                out_parts.append(emitted)
                                self._buffer = self._buffer[emit_len:]
                        break
                    self._emit_prefix_before_match(self._buffer[:start], out_parts)
                    self.suppressed = True
                    self._buffer = self._buffer[start + len(self._RAW_DSML) :]
                    continue

                partial = self._ends_with_partial_open(self._buffer)
                emit_len = len(self._buffer) - partial
                if partial > 0 and self._hold_leading_whitespace:
                    while emit_len > 0 and self._buffer[emit_len - 1] == "\n":
                        emit_len -= 1
                if emit_len > 0:
                    emitted = self._buffer[:emit_len]
                    if (
                        self._hold_leading_whitespace
                        and not self.emitted_visible_content
                        and not emitted.strip()
                        and len(self._buffer) <= 48
                    ):
                        break
                    if emitted.strip():
                        self.emitted_visible_content = True
                    out_parts.append(emitted)
                    self._buffer = self._buffer[emit_len:]
                break

            if self._block_kind == "parameter":
                close_re = self._PARAM_CLOSE_RE
            elif self._block_kind == "invoke":
                close_re = self._INVOKE_CLOSE_RE
            else:
                close_re = self._CALLS_CLOSE_RE
            close_m = close_re.search(self._buffer)
            if close_m is not None:
                self._in_dsml = False
                self._block_kind = ""
                self._buffer = self._buffer[close_m.end() :]
                continue
            if len(self._buffer) > 32:
                self._buffer = self._buffer[-32:]
            break

        return "".join(out_parts)

    def flush(self) -> str:
        out_parts: List[str] = []
        if self._in_dsml:
            self._buffer = ""
            self._in_dsml = False
            self._block_kind = ""
        elif self._buffer:
            trunc_m = self._TRUNCATED_OPEN_RE.search(self._buffer)
            if trunc_m is not None:
                self._emit_prefix_before_match(self._buffer[: trunc_m.start()], out_parts)
                self.suppressed = True
                self._buffer = ""
            elif self._RAW_DSML in self._buffer:
                cleaned = self._buffer.replace(self._RAW_DSML, "")
                self.suppressed = True
                self._emit_prefix_before_match(cleaned, out_parts)
                self._buffer = ""
            else:
                if self._buffer.strip():
                    self.emitted_visible_content = True
                    out_parts.append(self._buffer)
                elif not self.suppressed or self.emitted_visible_content:
                    out_parts.append(self._buffer)
                self._buffer = ""

        if self.suppressed:
            logger.warning("Suppressed raw DSML tool-call markup on request without active tools")
            if not self.emitted_visible_content and self._fallback_text:
                out_parts.append(self._fallback_text)
                self.emitted_visible_content = True

        return "".join(out_parts)

    def strip_text(self, text: str) -> str:
        return self.feed(text) + self.flush()


class FunctionCallParser:
    """
    Parser for function/tool calls in model outputs.

    This class handles both streaming and non-streaming parsing of function calls using a detector.
    In streaming scenarios, each time new_text is received, it calls detector.parse_streaming_increment
    and returns the resulting normal_text and calls to the upper layer (or SSE).
    """

    ToolCallParserEnum: Dict[str, Type[BaseFormatDetector]] = {
        "deepseekv3": DeepSeekV3Detector,
        "deepseekv31": DeepSeekV31Detector,
        "deepseekv32": DeepSeekV32Detector,
        "deepseekv4": DeepSeekV4Detector,
        "deepseekv41": DeepSeekV41Detector,
        "glm47": Glm47Detector,
        "kimi_k2": KimiK2Detector,
        "llama3": Llama32Detector,
        "mistral": MistralDetector,
        "qwen": Qwen25Detector,
        "qwen25": Qwen25Detector,
        "qwen3_coder": Qwen3CoderDetector,
    }

    def __init__(self, tools: List[Tool], tool_call_parser: str, *, starts_in_tool_calls: bool = False):
        detector_class = self.ToolCallParserEnum.get(tool_call_parser)
        if detector_class is None:
            raise ValueError(f"Unsupported tool_call_parser: {tool_call_parser}")

        if detector_class is DeepSeekV41Detector:
            self.detector = detector_class(starts_in_tool_calls=starts_in_tool_calls)
        else:
            self.detector = detector_class()
        self.tools = tools

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains a tool call in the format supported by this parser.
        This delegates to the detector's implementation.

        Args:
            text: The text to check for tool calls

        Returns:
            True if the text contains a tool call, False otherwise
        """
        if not self.tools:
            return False
        return self.detector.has_tool_call(text)

    def parse_non_stream(self, full_text: str) -> Tuple[str, list[ToolCallItem]]:
        """
        One-time parsing of the full text to extract tool calls.

        Args:
            full_text: The complete text to parse

        Returns:
            A tuple containing:
            - The remaining text after parsing that was not consumed by the detector (can be treated as normal text)
            - A list of tool calls parsed from the text
        """
        if not self.tools:
            return full_text, []
        parsed_result = self.detector.detect_and_parse(full_text, self.tools)
        tool_call_list = parsed_result.calls
        if tool_call_list:
            return parsed_result.normal_text, tool_call_list
        else:
            return full_text, []

    def parse_stream_result(
        self, chunk_text: str, token_id: Optional[int] = None
    ) -> StreamingParseResult:
        if not self.tools:
            return StreamingParseResult(normal_text=chunk_text)
        if isinstance(self.detector, DeepSeekV41Detector):
            return self.detector.parse_streaming_increment(chunk_text, self.tools, token_id=token_id)
        return self.detector.parse_streaming_increment(chunk_text, self.tools)

    def parse_stream_chunk(
        self, chunk_text: str, token_id: Optional[int] = None
    ) -> Tuple[str, list[ToolCallItem]]:
        """
        Streaming incremental parsing of chunks of text as they arrive.

        Args:
            chunk_text: The new chunk of text to parse
            token_id: Optional generated token ID for special-token-aware parsers

        Returns:
            A tuple containing:
            - The normal text that should be displayed to the user
            - A list of tool calls parsed from the chunk
        """
        if not self.tools:
            return chunk_text, []
        final_normal_text = ""
        final_calls = []

        sp_result = self.parse_stream_result(chunk_text, token_id=token_id)
        if sp_result.normal_text:
            final_normal_text = sp_result.normal_text
        if sp_result.calls:
            final_calls.extend(sp_result.calls)
            final_normal_text = sp_result.normal_text

        return final_normal_text, final_calls

    def flush(self) -> Tuple[str, list[ToolCallItem]]:
        """Flush any buffered text or unclosed tool calls at normal stream completion."""
        if not self.tools:
            return "", []
        sp_result = self.detector.flush(self.tools)
        return sp_result.normal_text, list(sp_result.calls)


# --- Qwen3-Coder 参数里 null 文本是否保留 ---
_QWEN3_SCHEMA_TYPE_NAMES = {
    "string": "string",
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "integer": "integer",
    "int": "integer",
    "number": "number",
    "float": "number",
    "double": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "binary": "boolean",
    "object": "object",
    "dict": "object",
    "map": "object",
    "array": "array",
    "arr": "array",
    "list": "array",
    "sequence": "array",
    "null": "null",
}
_QWEN3_SCHEMA_DEPTH_LIMIT = 32


def _qwen3_is_null_literal(value: str) -> bool:
    text = value.strip().lower()
    return text == "null" or text == "none"


def _qwen3_schema_is_verbatim_string(schema: Any, schema_root: Any) -> bool:
    schema_types = _qwen3_parameter_schema_types(schema=schema, schema_root=schema_root)
    return schema_types == {"string"}


def _qwen3_parameter_schema_types(schema: Any, schema_root: Any) -> Optional[set[str]]:
    schema_types = _qwen3_schema_option_types(schema=schema, depth=0, schema_root=schema_root, expanded_ids=set())
    if schema_types is None:
        return None
    return schema_types


def _qwen3_schema_option_types(schema: Any, depth: int, schema_root: Any, expanded_ids: set[int]) -> Optional[set[str]]:
    """Collect the JSON types accepted by a schema, including nested nullable flags."""
    schema_types = _qwen3_schema_option_types_impl(
        schema=schema, depth=depth, schema_root=schema_root, expanded_ids=expanded_ids
    )
    if schema_types is not None and isinstance(schema, dict) and schema.get("nullable") is True:
        return set(schema_types) | {"null"}
    return schema_types


def _qwen3_schema_option_types_impl(
    schema: Any, depth: int, schema_root: Any, expanded_ids: set[int]
) -> Optional[set[str]]:
    if depth > _QWEN3_SCHEMA_DEPTH_LIMIT:
        return None
    if schema is False:
        return set()
    if not isinstance(schema, dict):
        return None
    reference = schema.get("$ref")
    if isinstance(reference, str):
        target = _qwen3_resolve_schema_ref(schema_root=schema_root, reference=reference)
        if target is None:
            return None
        target_id = id(target)
        if target_id in expanded_ids:
            return set()
        expanded_ids.add(target_id)
        return _qwen3_schema_option_types(
            schema=target, depth=depth + 1, schema_root=schema_root, expanded_ids=expanded_ids
        )
    if "const" in schema:
        return {_qwen3_json_type_of_value(value=schema["const"])}
    enum_values = schema.get("enum")
    if isinstance(enum_values, list):
        return {_qwen3_json_type_of_value(value=item) for item in enum_values}
    union_schemas = schema.get("anyOf")
    if not isinstance(union_schemas, list):
        union_schemas = schema.get("oneOf")
    if isinstance(union_schemas, list):
        return _qwen3_union_schema_types(
            schemas=union_schemas, depth=depth, schema_root=schema_root, expanded_ids=expanded_ids
        )
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        if len(all_of) == 1:
            return _qwen3_schema_option_types(
                schema=all_of[0], depth=depth + 1, schema_root=schema_root, expanded_ids=expanded_ids
            )
        return None
    if "type" in schema:
        return _qwen3_declared_schema_types(type_value=schema["type"])
    if "properties" in schema or "additionalProperties" in schema:
        return {"object"}
    if "items" in schema:
        return {"array"}
    return None


def _qwen3_union_schema_types(
    schemas: List[Any], depth: int, schema_root: Any, expanded_ids: set[int]
) -> Optional[set[str]]:
    union_types: set[str] = set()
    for item in schemas:
        item_types = _qwen3_schema_option_types(
            schema=item, depth=depth + 1, schema_root=schema_root, expanded_ids=expanded_ids
        )
        if item_types is None:
            return None
        union_types.update(item_types)
    return union_types


def _qwen3_resolve_schema_ref(schema_root: Any, reference: str) -> Any:
    if schema_root is None or not reference.startswith("#"):
        return None
    pointer = reference[1:]
    if pointer == "":
        return schema_root
    if not pointer.startswith("/"):
        return None
    node = schema_root
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            if token not in node:
                return None
            node = node[token]
            continue
        if isinstance(node, list) and token.isdecimal():
            index = int(token)
            if index >= len(node):
                return None
            node = node[index]
            continue
        return None
    return node


def _qwen3_declared_schema_types(type_value: Any) -> Optional[set[str]]:
    if isinstance(type_value, str):
        parsed = _qwen3_json_type_name(type_name=type_value)
        return set() if parsed is None else {parsed}
    if isinstance(type_value, list):
        parsed_types = set()
        for item in type_value:
            if not isinstance(item, str):
                continue
            parsed = _qwen3_json_type_name(type_name=item)
            if parsed is not None:
                parsed_types.add(parsed)
        return parsed_types
    return None


def _qwen3_json_type_name(type_name: str) -> Optional[str]:
    name = type_name.strip().lower()
    if name in _QWEN3_SCHEMA_TYPE_NAMES:
        return _QWEN3_SCHEMA_TYPE_NAMES[name]
    if name.startswith(("int", "uint", "long", "short", "unsigned")):
        return "integer"
    if name.startswith(("num", "float")):
        return "number"
    if name.startswith("dict"):
        return "object"
    if name.startswith("list"):
        return "array"
    return None


def _qwen3_json_type_of_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"
