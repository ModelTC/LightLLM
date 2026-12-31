import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightllm.server.api_lightllm import lightllm_generate_stream
from lightllm.server.core.objs import FinishStatus
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.pd_io_struct import NodeRole


def _make_manager(enable_return_routed_experts: bool, raw_results):
    manager = HttpServerManager.__new__(HttpServerManager)
    manager.output_grammar_compiler = None
    manager.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text])
    manager.args = SimpleNamespace(
        reasoning_parser=None,
        enable_rl=False,
        enable_return_routed_experts=enable_return_routed_experts,
    )
    manager.pd_mode = NodeRole.NORMAL
    manager.is_multinode_tp_slave = False
    manager._generate = raw_results
    manager.stop_request = AsyncMock()
    return manager


async def _collect_stream_events(parameters: dict, *, enable_return_routed_experts: bool, routed_experts):
    async def raw_results(*args, **kwargs):
        base_metadata = {"prompt_tokens": 4, "prompt_cache_len": 0, "logprobs": {}, "logprob": -0.1}
        yield 1, "hel", {**base_metadata, "id": 10, "count_output_tokens": 1}, FinishStatus()
        final_metadata = {**base_metadata, "id": 11, "count_output_tokens": 2}
        if routed_experts is not None:
            final_metadata["routed_experts"] = routed_experts
        yield 1, "lo", final_metadata, FinishStatus(FinishStatus.FINISHED_LENGTH)

    manager = _make_manager(enable_return_routed_experts, raw_results)
    request = SimpleNamespace(
        json=AsyncMock(
            return_value={
                "inputs": "hi",
                "parameters": dict(parameters),
            }
        )
    )
    response = await lightllm_generate_stream(request, manager)
    return [json.loads(chunk.decode().split(":", 1)[1]) async for chunk in response.body_iterator]


@pytest.mark.parametrize(
    "enable_server_flag,req_param,expect_routed",
    [
        (False, True, True),
        (True, True, True),
        (True, None, True),
        (False, None, False),
        (True, False, False),
        (False, False, False),
    ],
)
def test_generate_stream_return_routed_experts(enable_server_flag, req_param, expect_routed):
    routed_payload = {"shape": [1, 2], "experts": [[0, 1]]}
    params = {"max_new_tokens": 2}
    if req_param is not None:
        params["return_routed_experts"] = req_param

    events = asyncio.run(
        _collect_stream_events(
            params,
            enable_return_routed_experts=enable_server_flag,
            routed_experts=routed_payload,
        )
    )

    assert len(events) == 2
    assert not events[0]["finished"]
    assert "routed_experts" not in events[0]
    assert events[1]["finished"]
    if expect_routed:
        assert events[1]["routed_experts"] == routed_payload
    else:
        assert "routed_experts" not in events[1]


def test_generate_stream_return_routed_experts_omitted_when_metadata_absent():
    events = asyncio.run(
        _collect_stream_events(
            {"max_new_tokens": 2, "return_routed_experts": True},
            enable_return_routed_experts=True,
            routed_experts=None,
        )
    )

    assert len(events) == 2
    assert "routed_experts" not in events[0]
    assert "routed_experts" not in events[1]


@pytest.mark.parametrize("return_details", [False, True])
def test_generate_stream_return_details(return_details):
    events = asyncio.run(
        _collect_stream_events(
            {"max_new_tokens": 2, "return_details": return_details},
            enable_return_routed_experts=False,
            routed_experts=None,
        )
    )

    assert len(events) == 2
    assert events[0]["details"] is None
    if return_details:
        assert events[1]["details"] == {
            "generated_tokens": 2,
            "finish_reason": "length",
            "prompt_tokens": 4,
        }
    else:
        assert events[1]["details"] is None


def test_generate_stream_return_details_and_routed_experts_together():
    routed_payload = {"shape": [1, 2], "experts": [[2, 3]]}
    events = asyncio.run(
        _collect_stream_events(
            {"max_new_tokens": 2, "return_details": True, "return_routed_experts": True},
            enable_return_routed_experts=False,
            routed_experts=routed_payload,
        )
    )

    assert len(events) == 2
    assert events[0]["details"] is None
    assert "routed_experts" not in events[0]
    assert events[1]["details"] == {
        "generated_tokens": 2,
        "finish_reason": "length",
        "prompt_tokens": 4,
    }
    assert events[1]["routed_experts"] == routed_payload
