import asyncio
import copy
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer
from lightllm.server import build_prompt as bp


class _DummyMsg:
    def __init__(self, data):
        self._data = data

    def model_dump(self, by_alias=True, exclude_none=True):
        return copy.deepcopy(self._data)


class _DummyReq:
    def __init__(self, messages):
        self.messages = [_DummyMsg(m) for m in messages]
        self.character_settings = None
        self.role_settings = None
        self.chat_template_kwargs = None
        self.reasoning_effort = None


class TestBuildPromptOffloadAndTokenizer(unittest.TestCase):
    def test_build_prompt_offloads_off_event_loop_and_skips_json_roundtrip(self):
        seen_args_types = []

        class _SlowTok:
            expects_json_tool_arguments = True

            def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True, tools=None, **kw):
                for m in conversation:
                    for tc in m.get("tool_calls") or []:
                        seen_args_types.append(type(tc["function"]["arguments"]))
                time.sleep(0.06)
                return "rendered"

        req = _DummyReq(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}],
                }
            ]
        )

        async def _run():
            ticks = 0

            async def _ticker():
                nonlocal ticks
                for _ in range(5):
                    await asyncio.sleep(0.01)
                    ticks += 1

            with patch.object(bp, "tokenizer", _SlowTok()), patch.object(
                bp, "get_model_type_v1", return_value="deepseek_v41"
            ), patch("lightllm.server.api_openai._is_force_thinking_mode", return_value=False):
                t = asyncio.create_task(_ticker())
                out = await bp.build_prompt(req, tools=None)
                await t
                return out, ticks

        out, ticks = asyncio.run(_run())
        self.assertEqual(out, "rendered")
        # Ticker ran concurrently while build_prompt slept 60ms in worker thread.
        self.assertGreaterEqual(ticks, 3)
        # Raw JSON string was preserved without json.loads round-trip.
        self.assertEqual(seen_args_types, [str])

    def test_deepseek_v4_tokenizer_shallow_copy_preserves_caller_inputs(self):
        class _FakeBaseTok:
            def convert_tokens_to_ids(self, tok):
                return 0

        class _FakeEnc:
            def encode_messages(self, msgs, **kw):
                # Simulate encoding_dsv4 mutating top-level keys & content_blocks list
                msgs[0].pop("reasoning_content", None)
                if "content_blocks" in msgs[0]:
                    msgs[0]["content_blocks"].append({"type": "extra"})
                return msgs[0]["tool_calls"][0]["function"]["arguments"]

        tok = DeepSeekV4Tokenizer(_FakeBaseTok(), "/nonexistent", {})
        tok._encoding_module = _FakeEnc()

        orig = [
            {
                "role": "developer",
                "reasoning_content": "thought",
                "content_blocks": [{"type": "text", "text": "hi"}],
                "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"x": 42}}}],
            }
        ]
        snap = copy.deepcopy(orig)
        res = tok.apply_chat_template(conversation=orig, tools=[{"name": "t"}])
        self.assertEqual(res, '{"x": 42}')
        # Caller dict, nested list, and nested tool_calls dict must remain 100% untouched.
        self.assertEqual(orig, snap)


if __name__ == "__main__":
    unittest.main()
