import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import numpy as np
import pytest
from starlette.requests import Request

from lightllm.server import api_openai
from lightllm.server.api_models import CompletionRequest
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.httpserver_for_pd_master.pd_selector import (
    AdaptiveLoadSelector,
    LoadBalancedCacheAwareSelector,
)
from lightllm.server.httpserver_for_pd_master.pd_selector import pd_node_stats_client, prompt_cache_tree_client
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import CacheAwareConfig, CacheAwarePolicy
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.error_utils import InvalidRequestError


@pytest.fixture(autouse=True)
def local_pd_master_clients(monkeypatch):
    start_args = SimpleNamespace(httpserver_workers=1)
    monkeypatch.setattr(pd_node_stats_client, "get_env_start_args", lambda: start_args)
    monkeypatch.setattr(prompt_cache_tree_client, "get_env_start_args", lambda: start_args)


class _DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(int(tid)) for tid in token_ids)


class _ArrayTokenizer(_DummyTokenizer):
    def encode(self, text, add_special_tokens=False):
        return np.array([ord(ch) for ch in text], dtype=np.int64)


class _StubReqIDGenerator:
    def __init__(self, start_id=800):
        self.next_id = start_id

    def generate_id(self):
        gid = self.next_id
        self.next_id += 8
        return gid


def _make_pd_client(node_id: int, ip_port: str, mode: str) -> PD_Client_Obj:
    return PD_Client_Obj(
        node_id=node_id,
        client_ip_port=ip_port,
        mode=mode,
        start_args=StartArgs(host="127.0.0.1", port=8000),
    )


def _make_pd_master_manager(tokenizer=None, selector=None) -> HttpServerManagerForPDMaster:
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(run_mode="pd_master", httpserver_workers=1)
    manager.tokenizer = tokenizer or _DummyTokenizer()
    manager.id_gen = _StubReqIDGenerator()
    manager.metric_client = SimpleNamespace(counter_inc=Mock(), histogram_observe=Mock())
    manager._log_req_header = AsyncMock()
    manager.req_id_to_out_inf = {}
    manager.running_request_count = 0
    manager.active_req_ids = set()
    manager._busy_since = 0.0
    manager._worker_index = 0
    manager._worker_success_times = np.zeros(1, dtype=np.float64)
    manager.health_timeout = 200
    manager.total_token_num = 4096
    manager.max_req_total_len = 4096
    manager.enable_pd_node_self_request_limit = False
    manager.pd_node_busy_retry_timeout_seconds = 0.0
    manager.pd_node_resource_wait_timeout_seconds = 1.0
    manager.pd_node_continuation_resource_wait_timeout_seconds = 1.0
    manager.pd_cache_high_priority_max_age_seconds = 0.0
    manager.pd_cache_high_priority_min_prompt_tokens = 0
    manager.disable_pd_cache_high_priority = True
    manager.output_grammar_compiler = None

    async def _async_count_tokens(prompt, multimodal_params, sampling_params):
        return manager.tokens(prompt, multimodal_params, sampling_params)

    manager._async_count_tokens = _async_count_tokens
    manager._check_and_repair_length = AsyncMock()
    manager.remove_req = AsyncMock()
    manager.abort = AsyncMock()

    p_node = _make_pd_client(1, "127.0.0.1:8100", "prefill")
    d_node = _make_pd_client(2, "127.0.0.1:8200", "decode")
    if selector is None:
        selector = AdaptiveLoadSelector(SimpleNamespace())
    selector.prefill_nodes = [p_node]
    selector.decode_nodes = [d_node]
    manager.pd_manager = SimpleNamespace(selector=selector, select_p_d_node=selector.select_p_d_node)
    manager.pd_node_stats = selector.pd_node_stats
    return manager


def _make_http_request(disconnected: bool = False) -> Request:
    req = MagicMock(spec=Request)
    req.is_disconnected = AsyncMock(return_value=disconnected)
    return req


def test_pd_master_generate_choices_preserves_token_id_list_and_ndarray():
    async def run():
        manager = _make_pd_master_manager()
        captured = []

        async def fake_generate_one(
            prompt,
            choice_sampling_params,
            child_multimodal_params,
            child_request,
            start_time,
            origin_request_id,
            input_token_num,
        ):
            captured.append((type(prompt), prompt, input_token_num))
            yield origin_request_id, "ok", {"prompt_tokens": input_token_num}, FinishStatus(FinishStatus.FINISHED_STOP)

        manager._generate_one = fake_generate_one
        sampling_params = SamplingParams()
        sampling_params.init(tokenizer=manager.tokenizer, max_new_tokens=4)

        results_list = [
            item
            async for item in manager._generate_choices(
                [65, 66, 67], sampling_params, MultimodalParams(), _make_http_request()
            )
        ]
        assert len(results_list) == 1
        assert captured[0] == (list, [65, 66, 67], 3)

        np_prompt = np.array([68, 69], dtype=np.int64)
        results_arr = [
            item
            async for item in manager._generate_choices(
                np_prompt, sampling_params, MultimodalParams(), _make_http_request()
            )
        ]
        assert len(results_arr) == 1
        assert captured[1] == (list, [68, 69], 2)
        assert all(isinstance(x, int) for x in captured[1][1])

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(
    "bad_prompt,exc_type",
    [
        ([], InvalidRequestError),
        ([1, "bad"], InvalidRequestError),
        ([1, 2.5], InvalidRequestError),
        ([True, 2], InvalidRequestError),
        (123, AssertionError),
    ],
)
def test_pd_master_generate_choices_rejects_invalid_prompts(bad_prompt, exc_type):
    async def run():
        manager = _make_pd_master_manager()
        sampling_params = SamplingParams()
        sampling_params.init(tokenizer=manager.tokenizer, max_new_tokens=4)

        with pytest.raises(exc_type):
            async for _ in manager._generate_choices(
                bad_prompt, sampling_params, MultimodalParams(), _make_http_request()
            ):
                pass

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("tokenizer_cls", [_DummyTokenizer, _ArrayTokenizer])
def test_pd_master_multi_segment_continuation_with_token_id_prompt_and_cache_aware(tokenizer_cls):
    async def run():
        selector = LoadBalancedCacheAwareSelector(SimpleNamespace())
        manager = _make_pd_master_manager(tokenizer=tokenizer_cls(), selector=selector)
        wait_prompts = []

        async def fake_wait_to_token_package(
            p_node,
            d_node,
            start_time,
            block_prompt,
            sampling_params,
            multimodal_params,
            request,
            origin_request_id,
        ):
            wait_prompts.append(block_prompt)
            req_id = sampling_params.group_request_id
            if len(wait_prompts) == 1:
                yield req_id, "A", {"prompt_tokens": 3, "prompt_cache_len": 0}, FinishStatus()
                yield (
                    req_id,
                    "",
                    {"prompt_tokens": 3, "prompt_cache_len": 0},
                    FinishStatus(FinishStatus.FINISHED_PD_DECODE_CAPACITY),
                )
            else:
                yield (
                    req_id,
                    "B",
                    {"prompt_tokens": 4, "prompt_cache_len": 3},
                    FinishStatus(FinishStatus.FINISHED_STOP),
                )

        manager._wait_to_token_package = fake_wait_to_token_package
        sampling_params = SamplingParams()
        sampling_params.init(tokenizer=manager.tokenizer, max_new_tokens=4)

        outputs = [
            item
            async for item in manager._generate_choices(
                [72, 105, 33], sampling_params, MultimodalParams(), _make_http_request()
            )
        ]

        assert [(out[1], out[3].is_finished()) for out in outputs] == [("A", False), ("B", True)]
        assert wait_prompts[0] == [72, 105, 33]
        assert wait_prompts[1] == [72, 105, 33, ord("A")]
        assert manager.pd_manager.selector.prefill_nodes[0].dispatched_req_num == 0

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_cache_aware_selector_supports_token_ids_single_token_and_namespace_isolation():
    async def run():
        config = CacheAwareConfig(sample_stride=1, cache_threshold=0.0)
        selector = LoadBalancedCacheAwareSelector(SimpleNamespace())
        selector.policy = CacheAwarePolicy(
            prompt_cache_tree=prompt_cache_tree_client.create_prompt_cache_tree_client(config=config),
            config=config,
        )
        p0 = _make_pd_client(1, "127.0.0.1:8100", "prefill")
        p1 = _make_pd_client(2, "127.0.0.1:8101", "prefill")
        d0 = _make_pd_client(3, "127.0.0.1:8200", "decode")
        selector.prefill_nodes = [p0, p1]
        selector.decode_nodes = [d0]

        sampling_params = SamplingParams()
        multimodal_params = MultimodalParams()

        await selector.insert_prompt_cache([100, 200, 300], p1)
        selected_p, _, extra = await selector.select_p_d_node([100, 200, 400], sampling_params, multimodal_params)
        assert selected_p is p1
        assert extra.estimated_cache_hit_rate > 0.0

        # String prompt matching serialized ints must stay isolated from token ID keys
        selected_str_p, _, extra_str = await selector.select_p_d_node("100,200,400", sampling_params, multimodal_params)
        assert extra_str.estimated_cache_hit_rate == 0.0
        assert selected_str_p in (p0, p1)

        # Single-token list and single-character string both succeed
        single_tok_p, _, _ = await selector.select_p_d_node([42], sampling_params, multimodal_params)
        single_char_p, _, _ = await selector.select_p_d_node("a", sampling_params, multimodal_params)
        assert single_tok_p in (p0, p1)
        assert single_char_p in (p0, p1)

        # Empty prompt still raises ValueError
        with pytest.raises(ValueError, match="non-empty"):
            await selector.policy.select_worker(selector.prefill_nodes, request_text="")

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_completions_impl_with_pd_master_non_streaming_and_streaming(monkeypatch):
    async def run():
        from lightllm.server.api_http import g_objs
        from lightllm.server.httpserver import manager as http_manager_mod

        selector = LoadBalancedCacheAwareSelector(SimpleNamespace())
        manager = _make_pd_master_manager(selector=selector)

        # Drive HttpServerManagerForPDMaster through its real _generate / generate wrapper
        async def fake_wait_to_token_package(
            p_node,
            d_node,
            start_time,
            block_prompt,
            sampling_params,
            multimodal_params,
            request,
            origin_request_id,
        ):
            assert block_prompt in ([65, 66, 67], [42])
            yield (
                sampling_params.group_request_id,
                "hi",
                {"prompt_tokens": len(block_prompt), "prompt_cache_len": 0},
                FinishStatus(FinishStatus.FINISHED_STOP),
            )

        manager._wait_to_token_package = fake_wait_to_token_package

        monkeypatch.setattr(g_objs, "httpserver_manager", manager)
        monkeypatch.setattr(SamplingParams, "verify_cpu_async", AsyncMock(return_value=None))
        monkeypatch.setattr(http_manager_mod, "AsyncQueue", MagicMock())

        non_stream_req = CompletionRequest(
            model="test-model", prompt=[65, 66, 67], max_completion_tokens=4, stream=False
        )
        non_stream_resp = await api_openai.completions_impl(non_stream_req, _make_http_request())
        assert non_stream_resp.choices[0].text == "hi"
        assert non_stream_resp.usage.prompt_tokens == 3

        stream_req = CompletionRequest(
            model="test-model",
            prompt=[42],
            max_completion_tokens=4,
            stream=True,
            stream_options={"include_usage": True},
        )
        stream_resp = await api_openai.completions_impl(stream_req, _make_http_request())
        raw_chunks = [
            chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk async for chunk in stream_resp.body_iterator
        ]
        chunks = [
            json.loads(chunk[len("data: ") :])
            for chunk in raw_chunks
            if chunk.startswith("data: ") and not chunk.startswith("data: [DONE]")
        ]
        assert any(c.get("choices") and c["choices"][0]["text"] == "hi" for c in chunks)
        assert any((c.get("usage") or {}).get("prompt_tokens") == 1 for c in chunks)

    asyncio.run(asyncio.wait_for(run(), timeout=5))
