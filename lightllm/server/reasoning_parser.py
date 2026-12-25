# Adaptive from SGlang [https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/parser/reasoning_parser.py]
# Copyright 2025 ModelTC Team
# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from collections import deque
from dataclasses import dataclass
from typing import Iterator, List, Tuple, Dict, Optional, Set, Type

from lightllm.utils.config_utils import get_token_id


@dataclass
class Event:
    """Represents a parsed event from the Harmony stream."""

    event_type: str
    content: str
    raw_text: str = None  # Original text including structural markers


@dataclass
class Token:
    """A structural token in the Harmony format."""

    type: str
    start: int
    end: int


def prefix_hold(text: str, tokens: List[str]) -> Tuple[str, str]:
    """
    Holds back the longest suffix of `text` that could be a prefix of any token.
    Returns (emit_now, keep_for_later).
    """
    if not text:
        return "", ""
    max_hold = 0
    for tok in tokens:
        if not tok:
            continue
        # Check for prefixes of tok in the suffix of text
        L = min(len(tok) - 1, len(text))
        for k in range(L, 0, -1):
            if tok.startswith(text[-k:]):
                max_hold = max(max_hold, k)
                break
    if max_hold == 0:
        return text, ""
    return text[:-max_hold], text[-max_hold:]


def iter_tokens(text: str, start_pos: int = 0) -> Iterator[Token]:
    """Iterate over structural tokens in left-to-right order."""
    TOKENS = {
        "<|start|>": "START",
        "<|channel|>": "CHANNEL",
        "<|message|>": "MESSAGE",
        "<|constrain|>": "CONSTRAIN",
        "<|end|>": "END",
        "<|call|>": "CALL",
        "<|return|>": "RETURN",
    }

    pos = start_pos
    has_unknown_tokens = False
    while pos < len(text):
        # Find next "<|"
        marker_pos = text.find("<|", pos)
        if marker_pos == -1:
            break

        # Emit any text before the marker
        if marker_pos > pos:
            yield Token("TEXT", pos, marker_pos)

        # Check which token it is
        found_token = False

        for literal, token_type in TOKENS.items():
            if text.startswith(literal, marker_pos):
                yield Token(token_type, marker_pos, marker_pos + len(literal))
                pos = marker_pos + len(literal)
                found_token = True
                break
        if not found_token:
            tail = text[marker_pos:]
            is_partial = any(lit.startswith(tail) for lit in TOKENS)
            if is_partial:
                # Hold whole tail (partial token)
                yield Token("TEXT", marker_pos, len(text))
                pos = len(text)
                break
            else:
                # Unknown token like <|weird|> ...
                has_unknown_tokens = True
                # Emit the "<|" as a TEXT token first
                yield Token("TEXT", marker_pos, marker_pos + 2)

                # Try to find a closing "|>" for this unknown token
                close_pos = text.find("|>", marker_pos + 2)
                if close_pos != -1:
                    # Look ahead to the next structural token after the unknown close
                    next_marker = text.find("<|", close_pos + 2)
                    if next_marker != -1:
                        # Emit the unknown body + any following plain text up to next marker
                        yield Token("TEXT", marker_pos + 2, next_marker)
                        pos = next_marker
                    else:
                        # Emit until the end
                        yield Token("TEXT", marker_pos + 2, len(text))
                        pos = len(text)
                        break
                else:
                    # No closing; advance past "<|" and continue scanning
                    pos = marker_pos + 2

    # Emit any remaining text
    if pos < len(text):
        yield Token("TEXT", pos, len(text))
    elif pos == len(text) and has_unknown_tokens:
        # Add an empty trailing TEXT token only when we encountered unknown tokens
        # and the text ends with a known structural token. This matches expected tests.
        for literal in TOKENS.keys():
            if text.endswith(literal):
                yield Token("TEXT", pos, pos)
                break


class CanonicalStrategy:
    """Parses the canonical Harmony format with channel markers."""

    def __init__(self):
        self.guard_tokens = [
            "<|start|>",
            "<|channel|>",
            "<|message|>",
            "<|constrain|>",
            "<|end|>",
            "<|call|>",
            "<|return|>",
        ]

    def parse(self, text: str) -> Tuple[List[Event], str]:
        events = []
        tokens = list(iter_tokens(text))

        if not tokens:
            return events, ""

        pos = 0
        while pos < len(tokens):
            token = tokens[pos]

            if token.type == "TEXT":
                # Check if this might be incomplete
                if pos == len(tokens) - 1:  # Last token
                    emit, hold = prefix_hold(text[token.start : token.end], self.guard_tokens)
                    if emit:
                        events.append(Event("normal", emit))
                    return events, hold
                else:
                    # Check if this might be commentary filler between blocks
                    if self._is_commentary_filler_between_blocks(text, tokens, pos):
                        # Skip this filler text - don't emit as normal content
                        pos += 1
                    else:
                        content = text[token.start : token.end]
                        # Skip standalone structural tokens that shouldn't be emitted as normal text
                        if not self._is_standalone_structural_token(content):
                            events.append(Event("normal", content))
                        pos += 1

            elif token.type in ("START", "CHANNEL"):
                # Parse a channel block starting here
                block_result = self._parse_block(text, tokens, pos)
                if block_result is None:
                    # Incomplete block - check if we can emit partial reasoning content
                    partial_result = self._parse_partial_analysis(text, tokens, pos)
                    if partial_result:
                        event, remaining_text = partial_result
                        events.append(event)
                        return events, remaining_text
                    # No partial content, hold entire remaining text
                    remaining_start = tokens[pos].start
                    return events, text[remaining_start:]
                event, new_pos = block_result
                if event:
                    events.append(event)
                pos = new_pos

            else:
                # Check if this might be commentary filler between blocks
                if self._is_commentary_filler_between_blocks(text, tokens, pos):
                    # Skip this filler text - don't emit as normal content
                    pos += 1
                else:
                    # Unexpected token - only emit as text if it's not a standalone structural token
                    content = text[token.start : token.end]
                    if not self._is_standalone_structural_token(content):
                        events.append(Event("normal", content))
                    pos += 1

        return events, ""

    def _parse_partial_analysis(self, text: str, tokens: List[Token], start_pos: int) -> Optional[Tuple[Event, str]]:
        """Try to parse partial analysis content for incremental streaming."""
        pos = start_pos

        # Skip <|start|> if present
        if pos < len(tokens) and tokens[pos].type == "START":
            pos += 1

        # Look for <|channel|> followed by analysis
        channel_pos = None
        message_pos = None

        for i in range(pos, len(tokens)):
            if tokens[i].type == "CHANNEL" and channel_pos is None:
                channel_pos = i
            elif tokens[i].type == "MESSAGE":
                message_pos = i
                break

        if channel_pos is None or message_pos is None:
            return None

        # Extract channel type
        channel_start = tokens[channel_pos + 1].start if channel_pos + 1 < len(tokens) else tokens[channel_pos].end
        channel_end = tokens[message_pos].start
        channel_header = text[channel_start:channel_end]

        channel_type = self._extract_channel_type(channel_header)
        if channel_type != "analysis":
            return None  # Only stream analysis content - tool calls wait for completion

        # Extract partial content after <|message|>
        content_start = tokens[message_pos].end
        content = text[content_start:]

        # Return partial reasoning content and preserve the channel structure for next parse
        remaining_text = text[tokens[start_pos].start : content_start]
        return Event("reasoning", content), remaining_text

    def _extract_channel_type(self, header_text: str) -> Optional[str]:
        """Extract channel type from header, ignoring other attributes like to=... or <|constrain|>..."""
        # Look for channel type at the start of the header (case insensitive)
        header_clean = header_text.strip()

        if header_clean.lower().startswith("analysis"):
            return "analysis"
        elif header_clean.lower().startswith("commentary"):
            return "commentary"
        elif header_clean.lower().startswith("final"):
            return "final"
        else:
            return None  # Unknown channel type

    def _parse_block(self, text: str, tokens: List[Token], start_pos: int) -> Optional[Tuple[Optional[Event], int]]:
        """Parse a channel block. Returns (event, next_pos) or None if incomplete."""
        pos = start_pos

        # Skip <|start|> if present
        if pos < len(tokens) and tokens[pos].type == "START":
            pos += 1

        # Look for <|channel|> or <|message|> (tool responses go direct to message)
        channel_pos = None
        message_pos = None

        for i in range(pos, len(tokens)):
            if tokens[i].type == "CHANNEL" and channel_pos is None:
                channel_pos = i
            elif tokens[i].type == "MESSAGE":
                message_pos = i
                break

        if message_pos is None:
            return None  # No message token found

        # If no channel found, this is a tool response - treat as normal text
        if channel_pos is None:
            content_start = tokens[message_pos].end
            # Find end token after message
            end_token_pos = None
            for i in range(message_pos + 1, len(tokens)):
                if tokens[i].type in ("END", "CALL", "RETURN"):
                    end_token_pos = i
                    break
            if end_token_pos is None:
                return None  # Incomplete
            content = text[content_start : tokens[end_token_pos].start]
            return Event("normal", content), end_token_pos + 1

        # Standard channel block processing - message_pos is already found above
        pos = channel_pos + 1  # Skip CHANNEL token

        # Extract channel type from header (ignoring other attributes like to=... or <|constrain|>...)
        channel_start = tokens[pos].start if pos < len(tokens) else tokens[pos - 1].end
        channel_end = tokens[message_pos].start
        channel_header = text[channel_start:channel_end]

        channel_type = self._extract_channel_type(channel_header)
        if not channel_type:
            return None  # Unknown or malformed channel

        pos = message_pos + 1  # Skip MESSAGE token

        # Find content and end token
        content_start = tokens[message_pos].end
        end_pos = pos

        # Each channel type has specific valid end tokens
        if channel_type == "final":
            while end_pos < len(tokens) and tokens[end_pos].type != "RETURN":
                end_pos += 1
        elif channel_type == "analysis":
            while end_pos < len(tokens) and tokens[end_pos].type not in ("END", "CALL"):
                end_pos += 1
        else:  # commentary
            while end_pos < len(tokens) and tokens[end_pos].type not in ("END", "CALL"):
                end_pos += 1

        if end_pos >= len(tokens):
            # No end token found
            if channel_type == "final":
                # Final blocks can end at end of input without requiring <|return|>
                content = text[content_start:]
                return Event("normal", content), end_pos
            return None  # Analysis and commentary need proper end tokens

        end_token = tokens[end_pos]
        content = text[content_start : end_token.start]

        # Create event based on channel and end token
        if channel_type == "analysis":
            if end_token.type == "CALL":
                # Built-in tools (browser, python) use analysis channel with <|call|>
                raw_text = text[tokens[start_pos].start : end_token.end]
                return Event("tool_call", content.strip(), raw_text), end_pos + 1
            else:
                return Event("reasoning", content), end_pos + 1
        elif channel_type == "commentary":
            if end_token.type == "CALL":
                raw_text = text[tokens[start_pos].start : end_token.end]
                return Event("tool_call", content.strip(), raw_text), end_pos + 1
            else:
                return Event("normal", content), end_pos + 1
        elif channel_type == "final":
            # For final blocks, include any trailing TEXT immediately after <|return|>
            final_content = content
            if end_token.type == "RETURN" and end_pos + 1 < len(tokens):
                next_token = tokens[end_pos + 1]
                if next_token.type == "TEXT":
                    final_content += text[next_token.start : next_token.end]
                    return Event("normal", final_content), end_pos + 2
            return Event("normal", final_content), end_pos + 1

        return None, end_pos + 1

    def _is_commentary_filler_between_blocks(self, text: str, tokens: List[Token], pos: int) -> bool:
        """Check if this is commentary filler text or problematic structural tokens in malformed sequences."""
        current_token = tokens[pos]
        current_text = text[current_token.start : current_token.end].strip()

        # Check for commentary filler between CALL and CHANNEL
        if pos > 0 and pos + 1 < len(tokens):
            prev_token = tokens[pos - 1]
            next_token = tokens[pos + 1]

            # Check if we have CALL -> TEXT("commentary") -> CHANNEL pattern
            if prev_token.type == "CALL" and next_token.type == "CHANNEL" and current_text.lower() == "commentary":
                return True

        # Check for problematic patterns after CALL tokens (malformed sequences)
        if pos > 0:
            prev_token = tokens[pos - 1]

            # Only filter structural tokens that appear immediately after CALL in malformed sequences
            # These patterns indicate the content is malformed and the structural tokens are noise
            if prev_token.type == "CALL":
                # Filter MESSAGE tokens after CALL (should not happen in well-formed content)
                if current_token.type == "MESSAGE":
                    return True

                # Filter standalone "commentary" text after CALL
                if current_token.type == "TEXT" and current_text.lower() == "commentary":
                    return True

        return False

    def _is_standalone_structural_token(self, content: str) -> bool:
        """Check if content is just a standalone structural token that should be filtered."""
        content_stripped = content.strip()
        structural_tokens = [
            "<|start|>",
            "<|channel|>",
            "<|message|>",
            "<|constrain|>",
            "<|end|>",
            "<|call|>",
            "<|return|>",
        ]
        return content_stripped in structural_tokens


class TextStrategy:
    """Parses the text-based Harmony fallback format."""

    def __init__(self):
        self.buffer_context = ""
        self.patterns = {
            "analysis_then_final": re.compile(
                r"^\s*(?:assistant)?\s*(analysis|commentary)(.*?)\s*assistantfinal\s*(.*)\s*$",
                re.IGNORECASE | re.DOTALL,
            ),
            "final_only": re.compile(r"^\s*assistantfinal\s*(.*)\s*$", re.IGNORECASE | re.DOTALL),
            "analysis_only": re.compile(
                r"^\s*(?:assistant)?\s*(analysis|commentary)(.*)\s*$",
                re.IGNORECASE | re.DOTALL,
            ),
        }

    def set_buffer_context(self, buffer: str):
        self.buffer_context = buffer

    def parse(self, text: str) -> Tuple[List[Event], str]:
        events = []

        m = self.patterns["analysis_then_final"].match(text)
        if m:
            channel, reasoning, final = m.groups()
            if channel.lower() == "analysis" and reasoning.strip():
                events.append(Event("reasoning", reasoning.strip()))
            elif channel.lower() == "commentary" and reasoning.strip():
                events.append(Event("normal", reasoning.strip()))
            if final.strip():
                events.append(Event("normal", final.strip()))
            return events, ""

        # If assistantfinal appears to be incomplete (e.g., 'assistantfin'), hold entire buffer
        if re.search(r"(?:^|\s)(?:assistant)?\s*(analysis|commentary)", text, re.IGNORECASE):
            low = text.lower()
            if "assistantfin" in low and "assistantfinal" not in low:
                return events, text

        m = self.patterns["final_only"].match(text)
        if m:
            final = m.group(1)
            if final.strip():
                events.append(Event("normal", final.strip()))
            return events, ""

        m = self.patterns["analysis_only"].match(text)
        if m:
            channel, content = m.groups()
            emit, hold = prefix_hold(content, ["assistantfinal"])
            if channel.lower() == "analysis" and emit:
                # Stream reasoning content as-is based on structural markers only.
                events.append(Event("reasoning", emit))
                # Keep the channel header in the remaining buffer to continue parsing
                # subsequent chunks in the text fallback format. Preserve any held
                # prefix that may complete into "assistantfinal".
                if hold:
                    return events, text[: m.start(2)] + hold
                else:
                    return events, channel
            elif channel.lower() == "commentary" and emit:
                # For commentary, stream as normal text. Preserve spaces unless holding.
                content_out = emit if hold else emit.strip()
                events.append(Event("normal", content_out))
                if hold:
                    return events, text[: m.start(2)] + hold
                else:
                    return events, ""
            # If no emit, just return the held content
            return events, text[: m.start(2)] + hold

        emit, hold = prefix_hold(text, ["analysis", "commentary", "assistantfinal"])
        if emit:
            events.append(Event("normal", emit))
        return events, hold


class HarmonyParser:
    """Facade for parsing Harmony format, switching between strategies."""

    def __init__(self):
        self.strategy = None
        self._buffer = ""
        self._should_filter_commentary = False  # Track if we should filter commentary in next chunks
        self._partial_commentary = ""  # Track partial commentary being built across chunks

    def parse(self, chunk: str) -> List[Event]:
        self._buffer += chunk

        if self.strategy is None:
            if "<|channel|>" in self._buffer or "<|start|>" in self._buffer:
                self.strategy = CanonicalStrategy()
            elif re.search(
                r"(?:^|\s)(?:assistant)?\s*(analysis|commentary|assistantfinal)",
                self._buffer,
                re.IGNORECASE,
            ):
                self.strategy = TextStrategy()
            else:
                # Not yet determined, hold
                return []

        if hasattr(self.strategy, "set_buffer_context"):
            # Provide full buffer context to strategy for smarter whitespace handling
            self.strategy.set_buffer_context(self._buffer)

        events, remaining = self.strategy.parse(self._buffer)

        # Check if we should start filtering commentary (after <|call|> token or tool_call event)
        buffer_has_call_token = self._buffer.rstrip().endswith("<|call|>")

        self._buffer = remaining

        # Filter events for streaming case
        filtered_events = []
        for event in events:
            should_filter = False

            if event.event_type == "normal":
                # Check if we're in a commentary filtering state
                if self._should_filter_commentary or self._partial_commentary:
                    # Try to build partial commentary
                    potential_commentary = self._partial_commentary + event.content.strip().lower()

                    if potential_commentary == "commentary":
                        # Complete commentary found - filter it
                        should_filter = True
                        self._partial_commentary = ""  # Reset
                        self._should_filter_commentary = False  # Done filtering
                    elif "commentary".startswith(potential_commentary):
                        # Partial match - accumulate and filter this chunk
                        should_filter = True
                        self._partial_commentary = potential_commentary
                    else:
                        # Not commentary - reset and keep the event
                        self._partial_commentary = ""
                        self._should_filter_commentary = False
                else:
                    # Not in commentary filtering state - reset partial state
                    self._partial_commentary = ""

            if should_filter:
                # Skip this commentary filler
                continue

            # Update filtering state based on events and buffer state
            if event.event_type == "tool_call":
                self._should_filter_commentary = True  # Filter commentary after tool calls
                self._partial_commentary = ""  # Reset on tool call
            elif buffer_has_call_token:
                self._should_filter_commentary = True  # Filter commentary after <|call|> token

            filtered_events.append(event)

        return filtered_events


class StreamingParseResult:
    """Result of streaming incremental parsing."""

    def __init__(
        self,
        normal_text: Optional[str] = None,
        reasoning_text: Optional[str] = None,
    ):
        self.normal_text = normal_text or ""
        self.reasoning_text = reasoning_text or ""


class BaseReasoningFormatDetector:
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(
        self,
        think_start_token: str,
        think_end_token: str,
        force_reasoning: bool = False,
        stream_reasoning: bool = True,
    ):
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self._in_reasoning = force_reasoning
        self.stream_reasoning = stream_reasoning

        self._buffer = ""
        self.stripped_think_start = False
        self.reasoning_tokens = 0
        self._counting_reasoning = False
        self._think_end_token_id: Optional[int] = None

    @property
    def grammar_start_token(self) -> str:
        """Generated delimiter after which the final answer's grammar applies."""
        return self.think_end_token

    def init_reasoning_token_count(self, requested_force_reasoning: Optional[bool]) -> None:
        """Initialize reasoning token counting state for this detector."""
        self.reasoning_tokens = 0
        self._counting_reasoning = self._in_reasoning or requested_force_reasoning is True
        self._think_end_token_id = get_token_id(self.think_end_token)

    def update_reasoning_token_count(self, token_id: int, token_text: str = "") -> None:
        """Count one generated token until the reasoning closing delimiter."""
        if not self._counting_reasoning:
            return
        if token_id == self._think_end_token_id:
            self._counting_reasoning = False
        else:
            self.reasoning_tokens += 1

    def record_non_stream_token(self, text: str, token_id: Optional[int] = None) -> None:
        """Record one token during non-streaming generation if the detector uses token IDs."""
        return

    def finalize_non_stream(self, fallback_text: str) -> StreamingParseResult:
        """Return the final non-streaming parse result from recorded tokens or fallback text."""
        return self.detect_and_parse(fallback_text)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses reasoning sections in the provided text.
        Returns both reasoning content and normal text separately.
        """
        in_reasoning = self._in_reasoning or self.think_start_token in text

        if not in_reasoning:
            return StreamingParseResult(normal_text=text)

        # The text is considered to be in a reasoning block.
        processed_text = text.replace(self.think_start_token, "").strip()

        if self.think_end_token not in processed_text:
            # Assume reasoning was truncated before `</think>` token
            return StreamingParseResult(reasoning_text=processed_text)

        # Extract reasoning content
        splits = processed_text.split(self.think_end_token, maxsplit=1)
        reasoning_text = splits[0]
        normal_text = splits[1].strip()

        return StreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text)

    def flush(self) -> StreamingParseResult:
        """
        Flush any remaining buffered content when generation ends prematurely
        (e.g., max_completion_tokens reached before </think> is seen).
        Returns buffered content as reasoning_text (if still in reasoning block)
        or normal_text (if in normal content block).
        """
        if not self._buffer:
            return StreamingParseResult()
        remaining = self._buffer
        self._buffer = ""
        if self._in_reasoning:
            return StreamingParseResult(reasoning_text=remaining)
        else:
            return StreamingParseResult(normal_text=remaining)

    def parse_streaming_increment(self, new_text: str, token_id: Optional[int] = None) -> StreamingParseResult:
        """
        Streaming incremental parsing for reasoning content.
        Handles partial reasoning tags and content.

        Reasoning tokens are always streamed immediately as they arrive,
        regardless of stream_reasoning setting (aligns with vLLM behavior).
        The only exception is when the buffer holds a partial tag prefix
        (e.g. "</" while waiting to confirm "</think>"), in which case we
        keep buffering until the tag is confirmed or refuted.
        """
        self._buffer += new_text
        current_text = self._buffer

        # If the current text is a prefix of the think token, keep buffering
        # until we can confirm or refute the tag.
        if any(
            token.startswith(current_text) and token != current_text
            for token in [self.think_start_token, self.think_end_token]
        ):
            return StreamingParseResult()

        # Strip `<think>` token if present
        if not self.stripped_think_start and self.think_start_token in current_text:
            current_text = current_text.replace(self.think_start_token, "")
            self.stripped_think_start = True
            self._in_reasoning = True

        # Handle end of reasoning block
        if self._in_reasoning and self.think_end_token in current_text:
            end_idx = current_text.find(self.think_end_token)

            reasoning_text = current_text[:end_idx]

            self._buffer = ""
            self._in_reasoning = False
            normal_text = current_text[end_idx + len(self.think_end_token) :]

            return StreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text.rstrip())

        # Always stream reasoning content immediately.
        # stream_reasoning flag is ignored for streaming responses.
        if self._in_reasoning:
            reasoning_text, self._buffer = prefix_hold(current_text, [self.think_end_token])
            return StreamingParseResult(reasoning_text=reasoning_text)

        # If we're not in a reasoning block return as normal text
        if not self._in_reasoning:
            self._buffer = ""
            return StreamingParseResult(normal_text=current_text)

        return StreamingParseResult()


class DeepSeekR1Detector(BaseReasoningFormatDetector):
    """
    Detector for DeepSeek-R1 model.
    Assumes reasoning format:
      (<think>)*(.*)</think>
    Returns all the text before the </think> tag as `reasoning_text`
    and the rest of the text as `normal_text`.

    Supported models:
      - DeepSeek-R1: Always generates thinking content without <think> start tag
      - DeepSeek-R1-0528: Generates thinking content with <think> start tag

    Format patterns:
      - DeepSeek-R1: "I need to think about this...</think>The answer is 42."
      - DeepSeek-R1-0528: "<think>I need to think about this...</think>The answer is 42."

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = True):
        # DeepSeek-R1 is assumed to be reasoning until `</think>` token
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=True,
            stream_reasoning=stream_reasoning,
        )
        # https://github.com/sgl-project/sglang/pull/3202#discussion_r1950153599


class Qwen3Detector(BaseReasoningFormatDetector):
    """
    Detector for Qwen3 models (e.g., Qwen/Qwen3-235B-A22B).
    Assumes reasoning format:
      (<think>)*(.*)</think>

    Qwen3 models released before 07/2025 supports switching between thinking mode and normal
    mode using `enable_thinking` parameter in the request parameter.
      - enable_thinking=True: "<think>reasoning content</think>The answer is 42."
      - enable_thinking=False: "The answer is 42." (no thinking tokens)

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )


class DeepSeekV4ReasoningDetector(BaseReasoningFormatDetector):
    """Detector for DeepSeek V4/V4.1 where a line-start DSML block can end reasoning without </think>."""

    _DSML_TOKEN = "\uff5cDSML\uff5c"
    _TOOL_START_TOKENS = (f"<{_DSML_TOKEN}tool_calls>", f"<{_DSML_TOKEN} calls>")

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(
            think_start_token="<think>",
            think_end_token="</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )
        self._reasoning_line_start = True
        self._think_end_token_id = self._resolve_token_id(self.think_end_token)
        self._dsml_token_id = self._resolve_token_id(self._DSML_TOKEN)
        self._token_id_capable = (
            self._think_end_token_id is not None
            and self._dsml_token_id is not None
            and self._think_end_token_id != self._dsml_token_id
        )
        # Buffer offsets corresponding to genuine special token IDs.
        self._special_think_end_offsets: Set[int] = set()
        self._special_dsml_offsets: Set[int] = set()
        self._using_token_ids = False
        # Track recent token spans so multi-token implicit DSML openers stop counting at the opener start.
        self._tool_token_window: deque = deque()
        self._tool_window_line_start = True
        self._has_non_stream_tokens = False
        self._non_stream_reasoning: List[str] = []
        self._non_stream_normal: List[str] = []

    def init_reasoning_token_count(self, requested_force_reasoning: Optional[bool]) -> None:
        self.reasoning_tokens = 0
        self._counting_reasoning = self._in_reasoning or requested_force_reasoning is True
        self._tool_token_window.clear()
        self._tool_window_line_start = True

    def update_reasoning_token_count(self, token_id: int, token_text: str = "") -> None:
        if not self._counting_reasoning:
            return

        if token_id == self._think_end_token_id:
            self._counting_reasoning = False
            return

        if token_text:
            dsml_offset: Optional[int] = None
            if self._token_id_capable and token_id == self._dsml_token_id and token_text.endswith(self._DSML_TOKEN):
                dsml_offset = len(token_text) - len(self._DSML_TOKEN)
            self._tool_token_window.append((token_text, self.reasoning_tokens, dsml_offset))
            window = "".join(part for part, _, _ in self._tool_token_window)
            special_offsets: Optional[Set[int]] = None
            if self._token_id_capable:
                special_offsets = set()
                cursor = 0
                for part, _, marker_offset in self._tool_token_window:
                    if marker_offset is not None:
                        special_offsets.add(cursor + marker_offset)
                    cursor += len(part)
            boundary = self._find_tool_start(
                text=window,
                at_line_start=self._tool_window_line_start,
                special_dsml_offsets=special_offsets,
            )
            if boundary != -1:
                offset = 0
                for part, count_before, _ in self._tool_token_window:
                    if offset + len(part) > boundary:
                        self.reasoning_tokens = count_before
                        self._counting_reasoning = False
                        self._tool_token_window.clear()
                        return
                    offset += len(part)
            remaining = len(window)
            max_tool_token_len = max(len(t) for t in self._TOOL_START_TOKENS)
            while len(self._tool_token_window) > 1:
                part, _, _ = self._tool_token_window[0]
                if remaining - len(part) < max_tool_token_len + 1:
                    break
                self._tool_token_window.popleft()
                remaining -= len(part)
                if part:
                    self._tool_window_line_start = part.endswith("\n")

        self.reasoning_tokens += 1

    def record_non_stream_token(self, text: str, token_id: Optional[int] = None) -> None:
        self._has_non_stream_tokens = True
        result = self.parse_streaming_increment(new_text=text, token_id=token_id)
        if result.reasoning_text:
            self._non_stream_reasoning.append(result.reasoning_text)
        if result.normal_text:
            self._non_stream_normal.append(result.normal_text)

    def finalize_non_stream(self, fallback_text: str) -> StreamingParseResult:
        if not self._has_non_stream_tokens:
            return self.detect_and_parse(fallback_text)
        flushed = self.flush()
        if flushed.reasoning_text:
            self._non_stream_reasoning.append(flushed.reasoning_text)
        if flushed.normal_text:
            self._non_stream_normal.append(flushed.normal_text)
        self._has_non_stream_tokens = False
        reasoning_text = "".join(self._non_stream_reasoning).strip()
        normal_text = "".join(self._non_stream_normal).strip()
        self._non_stream_reasoning.clear()
        self._non_stream_normal.clear()
        return StreamingParseResult(reasoning_text=reasoning_text, normal_text=normal_text)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        if not self._in_reasoning and not text.lstrip().startswith(self.think_start_token):
            return StreamingParseResult(normal_text=text)

        # Only strip a leading <think> so think tags inside DSML tool arguments remain literal.
        processed_text = text.lstrip().removeprefix(self.think_start_token)
        end_index = processed_text.find(self.think_end_token)
        tool_index = self._find_tool_start(text=processed_text)
        if tool_index != -1 and (end_index == -1 or tool_index < end_index):
            return StreamingParseResult(
                reasoning_text=processed_text[:tool_index].strip(),
                normal_text=processed_text[tool_index:].strip(),
            )
        if end_index == -1:
            return StreamingParseResult(reasoning_text=processed_text.strip())

        reasoning_text, normal_text = processed_text.split(self.think_end_token, maxsplit=1)
        return StreamingParseResult(
            reasoning_text=reasoning_text.rstrip("\n"),
            normal_text=normal_text.strip(),
        )

    def parse_streaming_increment(self, new_text: str, token_id: Optional[int] = None) -> StreamingParseResult:
        if token_id is not None and self._token_id_capable:
            self._using_token_ids = True
            buf_offset = len(self._buffer)
            if token_id == self._think_end_token_id and new_text.endswith(self.think_end_token):
                self._special_think_end_offsets.add(buf_offset + len(new_text) - len(self.think_end_token))
            elif token_id == self._dsml_token_id and new_text.endswith(self._DSML_TOKEN):
                self._special_dsml_offsets.add(buf_offset + len(new_text) - len(self._DSML_TOKEN))

        self._buffer += new_text
        current_text = self._buffer

        if not self.stripped_think_start and current_text.lstrip().startswith(self.think_start_token):
            stripped = current_text.lstrip()
            leading_ws = len(current_text) - len(stripped)
            current_text = stripped.removeprefix(self.think_start_token)
            self._shift_special_offsets(leading_ws + len(self.think_start_token))
            self.stripped_think_start = True
            self._in_reasoning = True
            self._reasoning_line_start = True

        if self._in_reasoning:
            end_idx = current_text.find(self.think_end_token)
            if self._using_token_ids:
                while end_idx != -1 and end_idx not in self._special_think_end_offsets:
                    end_idx = current_text.find(self.think_end_token, end_idx + 1)
            special_offsets = self._special_dsml_offsets if self._using_token_ids else None
            tool_idx = self._find_tool_start(
                text=current_text,
                at_line_start=self._reasoning_line_start,
                special_dsml_offsets=special_offsets,
            )
            if tool_idx != -1 and (end_idx == -1 or tool_idx < end_idx):
                self._buffer = ""
                self._special_think_end_offsets.clear()
                self._special_dsml_offsets.clear()
                self._in_reasoning = False
                self.stripped_think_start = True
                return StreamingParseResult(
                    reasoning_text=current_text[:tool_idx].rstrip(),
                    normal_text=current_text[tool_idx:],
                )
            if end_idx != -1:
                self._buffer = ""
                self._special_think_end_offsets.clear()
                self._special_dsml_offsets.clear()
                self._in_reasoning = False
                self.stripped_think_start = True
                return StreamingParseResult(
                    reasoning_text=current_text[:end_idx].rstrip(),
                    normal_text=current_text[end_idx + len(self.think_end_token) :],
                )

        tokens: List[str] = []
        if not self.stripped_think_start:
            tokens.append(self.think_start_token)
        if self._in_reasoning:
            tokens.append(self.think_end_token)
            tokens.extend(self._TOOL_START_TOKENS)

        emitted, keep = prefix_hold(current_text, tokens)
        # Hold trailing newlines before the held suffix so a newline right before </think>
        # or an implicit DSML opener is stripped instead of leaking into reasoning_text.
        if self._in_reasoning:
            trimmed = emitted.rstrip("\n")
            if len(trimmed) < len(emitted):
                keep = emitted[len(trimmed) :] + keep
                emitted = trimmed

        self._buffer = keep
        self._shift_special_offsets(len(emitted))
        if emitted.strip():
            self.stripped_think_start = True
        if self._in_reasoning:
            if emitted:
                self._reasoning_line_start = emitted.endswith("\n")
            return StreamingParseResult(reasoning_text=emitted)
        return StreamingParseResult(normal_text=emitted)

    def flush(self) -> StreamingParseResult:
        self._special_think_end_offsets.clear()
        self._special_dsml_offsets.clear()
        return super().flush()

    @staticmethod
    def _resolve_token_id(token: str) -> Optional[int]:
        try:
            token_id = get_token_id(token)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if type(token_id) is not int or token_id < 0:
            return None
        from lightllm.server import build_prompt

        if token_id == getattr(build_prompt.tokenizer, "unk_token_id", None):
            return None
        return token_id

    def _find_tool_start(
        self,
        text: str,
        at_line_start: bool = True,
        special_dsml_offsets: Optional[Set[int]] = None,
    ) -> int:
        earliest = -1
        for token in self._TOOL_START_TOKENS:
            index = text.find(token)
            while index != -1:
                at_start = (index == 0 and at_line_start) or (index > 0 and text[index - 1] == "\n")
                # Every V4/V4.1 tool opener begins with "<" + _DSML_TOKEN, so the marker sits at index + 1.
                valid_special = special_dsml_offsets is None or (index + 1) in special_dsml_offsets
                if at_start and valid_special:
                    if earliest == -1 or index < earliest:
                        earliest = index
                    break
                index = text.find(token, index + 1)
        return earliest

    def _shift_special_offsets(self, advance: int) -> None:
        if advance <= 0:
            return
        if self._special_think_end_offsets:
            self._special_think_end_offsets = {
                offset - advance for offset in self._special_think_end_offsets if offset >= advance
            }
        if self._special_dsml_offsets:
            self._special_dsml_offsets = {
                offset - advance for offset in self._special_dsml_offsets if offset >= advance
            }


class KimiDetector(BaseReasoningFormatDetector):
    """
    Detector for Kimi Thinking model.
    Assumes reasoning format:
      ◁think▷*(.*)◁/think▷
    Returns all the text before the ◁/think▷ tag as `reasoning_text`
    and the rest of the text as `normal_text`.
    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(
            "◁think▷",
            "◁/think▷",
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
        )


class GptOssDetector(BaseReasoningFormatDetector):
    """
    Detector for T4-style reasoning format (GPT-OSS), using the HarmonyParser.
    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = True):
        super().__init__(
            "<|channel|>analysis<|message|>",
            "<|end|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )
        self.parser = HarmonyParser()

    @property
    def grammar_start_token(self) -> str:
        # Closing analysis is followed by a new message header, not answer text.
        return "<|channel|>final<|message|>"

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        events = self.parser.parse(text)
        # Flush the buffer for one-shot parsing
        events += self.parser.parse("")

        reasoning_text = "".join([e.content for e in events if e.event_type == "reasoning"])
        normal_parts = []
        for e in events:
            if e.event_type == "normal":
                normal_parts.append(e.content)
            elif e.event_type == "tool_call":
                # Use raw_text to preserve structural markers for function call detector
                normal_parts.append(e.raw_text if e.raw_text else e.content)
        normal_text = "".join(normal_parts)
        # Tool call events preserve raw text with structural markers

        return StreamingParseResult(
            normal_text=normal_text,
            reasoning_text=reasoning_text,
        )

    def parse_streaming_increment(self, new_text: str, token_id: Optional[int] = None) -> StreamingParseResult:
        events = self.parser.parse(new_text)

        reasoning_text = "".join([e.content for e in events if e.event_type == "reasoning"])
        normal_parts = []
        for e in events:
            if e.event_type == "normal":
                normal_parts.append(e.content)
            elif e.event_type == "tool_call":
                # Use raw_text to preserve structural markers for function call detector
                normal_parts.append(e.raw_text if e.raw_text else e.content)
        normal_text = "".join(normal_parts)

        return StreamingParseResult(
            normal_text=normal_text,
            reasoning_text=reasoning_text,
        )


class MiniMaxAppendThinkDetector(BaseReasoningFormatDetector):
    """
    Append `<think>` token to the beginning of the text.
    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        # scheduler.py need `reasoning_parser.detector.think_end_token`
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )
        self.is_first_chunk = False

    def init_reasoning_token_count(self, requested_force_reasoning: Optional[bool]) -> None:
        self.reasoning_tokens = 0
        self._counting_reasoning = False
        self._think_end_token_id = get_token_id(self.think_end_token)

    def parse_streaming_increment(self, new_text: str, token_id: Optional[int] = None) -> StreamingParseResult:
        if not self.is_first_chunk:
            self.is_first_chunk = True
            new_text = self.think_start_token + new_text
        return StreamingParseResult(normal_text=new_text)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        return StreamingParseResult(normal_text=self.think_start_token + text)


class NanoV3Detector(BaseReasoningFormatDetector):
    """
    Detector for NanoV3 model.
    Uses the same reasoning format as DeepSeek-R1: (<think>)*(.*)</think>

    """

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )


class Gemma4Detector(BaseReasoningFormatDetector):
    """
    Detector for Google Gemma-4 thinking models.

    Format: ``<|channel>thought\\n...reasoning...\\n<channel|>answer``.
    Role label ``thought\\n`` is baked into the start token (cf.
    GptOssDetector) so the base class strips it for free.

    Note: ``<|channel>`` and ``<channel|>`` are special tokens (ids 100/101).
    The API layer forces ``skip_special_tokens=False`` when this parser is
    active so the delimiters survive decoding (see ``api_openai.py``).
    """

    THINK_START_TOKEN = "<|channel>thought\n"
    THINK_END_TOKEN = "<channel|>"

    @property
    def grammar_start_token(self) -> str:
        return self.THINK_END_TOKEN + "answer"

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        # force_reasoning ignored: Gemma-4's template never starts generation
        # inside an open channel (ReasoningParser pins it to False too).
        super().__init__(
            self.THINK_START_TOKEN,
            self.THINK_END_TOKEN,
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
        )


class ReasoningParser:
    """
    Parser that handles both streaming and non-streaming scenarios for extracting
    reasoning content from model outputs.

    Args:
        model_type (str): Type of model to parse reasoning from
        stream_reasoning (bool): If False, accumulates reasoning content until complete.
            If True, streams reasoning content as it arrives.
    """

    DetectorMap: Dict[str, Type[BaseReasoningFormatDetector]] = {
        "deepseek-r1": DeepSeekR1Detector,
        "deepseek-v3": Qwen3Detector,
        "deepseek-v4": DeepSeekV4ReasoningDetector,
        "glm45": Qwen3Detector,
        "gpt-oss": GptOssDetector,
        "kimi": KimiDetector,
        "kimi_k2": DeepSeekR1Detector,
        "qwen3": Qwen3Detector,
        "qwen3-thinking": Qwen3Detector,
        "minimax": Qwen3Detector,
        "minimax-append-think": MiniMaxAppendThinkDetector,
        "step3": DeepSeekR1Detector,
        "nano_v3": NanoV3Detector,
        "interns1": Qwen3Detector,
        "gemma4": Gemma4Detector,
    }

    def __init__(
        self,
        model_type: Optional[str] = None,
        stream_reasoning: bool = True,
        force_reasoning: Optional[bool] = None,
    ):
        if not model_type:
            raise ValueError("Model type must be specified")

        requested_force_reasoning = force_reasoning
        detector_class = self.DetectorMap.get(model_type.lower())
        if not detector_class:
            raise ValueError(f"Unsupported model type: {model_type}")

        elif model_type.lower() == "gemma4":
            # Gemma-4's chat template never positions generation inside an open
            # channel — see Gemma4Detector docstring. Pin to False so a
            # request_enable_reasoning=True from the caller can't accidentally
            # mark the parser as already inside reasoning.
            force_reasoning = False

        # Only pass force_reasoning if explicitly set, let detectors use their defaults
        kwargs = {"stream_reasoning": stream_reasoning}
        if force_reasoning is not None:
            kwargs["force_reasoning"] = force_reasoning

        self.detector = detector_class(**kwargs)
        self.detector.init_reasoning_token_count(requested_force_reasoning)

    @property
    def reasoning_tokens(self) -> int:
        return self.detector.reasoning_tokens

    def update_reasoning_token_count(self, token_id: int, token_text: str = "") -> None:
        """Count one generated token until the reasoning closing delimiter."""
        self.detector.update_reasoning_token_count(token_id, token_text)

    def record_non_stream_token(self, chunk_text: str, token_id: Optional[int] = None) -> None:
        """Record one generated token for token-ID-aware non-streaming parsing."""
        self.detector.record_non_stream_token(chunk_text, token_id=token_id)

    def parse_non_stream(self, full_text: str) -> Tuple[Optional[str], Optional[str]]:
        """Non-streaming call: finalize recorded tokens when available, else parse full_text."""
        ret = self.detector.finalize_non_stream(full_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_chunk(
        self, chunk_text: str, token_id: Optional[int] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: incremental parsing"""
        ret = self.detector.parse_streaming_increment(chunk_text, token_id=token_id)
        return ret.reasoning_text, ret.normal_text

    def flush(self) -> Tuple[Optional[str], Optional[str]]:
        """Flush remaining buffered content when generation ends prematurely."""
        ret = self.detector.flush()
        return ret.reasoning_text, ret.normal_text
