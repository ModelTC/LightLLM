"""Unit tests for opt-in multi-worker DualPath 2D Decode node balancing."""

import asyncio
import json
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_selector.decode_balancer import (
    DualPathDecodeBalancer,
    DualPathDecodeConfig,
    build_decode_balancer_from_env,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_server import PDNodeStatsState
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import (
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
)
from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.envs_utils import get_env_start_args


def _pd_node(
    address: str,
    mode: str = "decode",
    reqs: int = 0,
    kv_tokens: int = 0,
    usage_rate: float = 0.0,
    max_total_token_num: int = 2_000_000,
    dp: int = 8,
    nnodes: int = 1,
    node_id: int = 1,
) -> PD_Client_Obj:
    node = PD_Client_Obj(
        node_id=node_id,
        client_ip_port=address,
        mode=mode,
        start_args={"max_total_token_num": max_total_token_num, "dp": dp, "nnodes": nnodes},
        dispatched_prompt_chars=kv_tokens,
        dispatched_req_num=reqs,
    )
    node.run_status.total_token_usage_rate = usage_rate
    node.run_status.transfer_available = True
    return node


class _SharedStatsAdapter:
    """In-process adapter backed by a real PDNodeStatsState (mirrors multi-worker RPyC)."""

    def __init__(self, state: PDNodeStatsState):
        self.state = state
        self.update_calls = []
        self.add_calls = []
        self.sub_calls = []

    async def update_dispatched_info(self, p_nodes):
        keys = tuple(node.connection_key for node in p_nodes)
        self.update_calls.append(keys)
        result = self.state.get_dispatched_info(keys)
        for node, (chars, reqs) in zip(p_nodes, result):
            node.dispatched_prompt_chars = chars
            node.dispatched_req_num = reqs

    async def add_dispatched_info(self, p_node, chars: int, req_num: int):
        self.add_calls.append((p_node.connection_key, chars, req_num))
        self.state.add_dispatched_info(p_node.connection_key, chars, req_num)

    async def sub_dispatched_info(self, p_node, chars: int, req_num: int):
        self.sub_calls.append((p_node.connection_key, chars, req_num))
        self.state.sub_dispatched_info(p_node.connection_key, chars, req_num)


def _make_stub_manager(track_decode: bool, segments):
    """Build a minimal HttpServerManagerForPDMaster stub to test _generate_one_attempt lifecycle."""
    stats = _SharedStatsAdapter(PDNodeStatsState())
    p_node = _pd_node("10.0.0.10:8000", mode="prefill")
    d_node = _pd_node("10.0.0.20:8121", mode="decode")

    mgr = object.__new__(HttpServerManagerForPDMaster)
    mgr.active_req_ids = set()
    mgr.pd_node_stats = stats
    mgr.disable_pd_cache_high_priority = True
    mgr.pd_cache_high_priority_max_age_seconds = 60.0
    mgr.pd_cache_high_priority_min_prompt_tokens = 1000
    mgr.enable_pd_node_self_request_limit = False

    selector = SimpleNamespace(
        selection_lock=nullcontext(),
        tracks_decode_load=lambda: track_decode,
        record_prompt_cache_hit_rate=lambda _r: None,
        insert_prompt_cache=AsyncMock(),
    )
    mgr.pd_manager = SimpleNamespace(selector=selector)
    mgr.select_p_d_node = AsyncMock(return_value=(p_node, d_node, PDSelectionExtraInfo()))
    next_id = iter(range(100, 200))
    mgr.id_gen = SimpleNamespace(generate_id=lambda: next(next_id))
    mgr.remove_req = AsyncMock()
    mgr.abort = AsyncMock()

    seg_iter = iter(segments)

    def _wait_to_token_package(_p, _d, _st, _prompt, sp, _mm, _req, *_extra):
        items = next(seg_iter)

        async def _gen():
            for item in items:
                if isinstance(item, BaseException):
                    raise item
                text, meta, status = item
                yield sp.group_request_id, text, dict(meta), status

        return _gen()

    mgr._wait_to_token_package = _wait_to_token_package
    return mgr, stats, p_node, d_node


class _FakeSamplingParams:
    def __init__(self, max_new_tokens=4):
        self.max_new_tokens = max_new_tokens
        self.return_output_logprobs = False
        self.group_request_id = 0
        self.high_priority_request = False
        self.infer_high_priority = 0
        self.pd_decode_allocation_policy = 0
        self.constraint_out_params = SimpleNamespace(pd_previous_output_len=0, has_constraint=lambda: False)

    @classmethod
    def from_buffer_copy(cls, other):
        return cls(max_new_tokens=other.max_new_tokens)


class _FakeFinishStatus:
    def __init__(self, capacity=False, error=False):
        self._capacity = capacity
        self._error = error

    def is_finished_pd_decode_capacity(self):
        return self._capacity

    def is_error_finished(self):
        return self._error


class TestPDDecodeBalancer(unittest.TestCase):
    def setUp(self):
        self._orig_start_args = os.environ.get("LIGHTLLM_START_ARGS")
        os.environ["LIGHTLLM_START_ARGS"] = json.dumps(vars(StartArgs(httpserver_workers=1)))
        get_env_start_args.cache_clear()

    def tearDown(self):
        if self._orig_start_args is None:
            os.environ.pop("LIGHTLLM_START_ARGS", None)
        else:
            os.environ["LIGHTLLM_START_ARGS"] = self._orig_start_args
        get_env_start_args.cache_clear()

    def test_env_builder_defaults_and_validation(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_PD_DECODE_BALANCER", None)
            self.assertIsNone(build_decode_balancer_from_env())
        with patch.dict(os.environ, {"LIGHTLLM_PD_DECODE_BALANCER": "importance"}):
            self.assertIsNone(build_decode_balancer_from_env())
        with patch.dict(os.environ, {"LIGHTLLM_PD_DECODE_BALANCER": "dualpath"}):
            bal = build_decode_balancer_from_env()
            self.assertIsInstance(bal, DualPathDecodeBalancer)
            self.assertEqual(bal.config.mode, "dualpath")
        with patch.dict(os.environ, {"LIGHTLLM_PD_DECODE_BALANCER": "least_reqs"}):
            bal = build_decode_balancer_from_env()
            self.assertIsInstance(bal, DualPathDecodeBalancer)
            self.assertEqual(bal.config.mode, "least_reqs")
        with patch.dict(os.environ, {"LIGHTLLM_PD_DECODE_BALANCER": "bogus"}):
            with self.assertRaisesRegex(ValueError, "LIGHTLLM_PD_DECODE_BALANCER"):
                build_decode_balancer_from_env()

    def test_dualpath_long_vs_short_anti_correlation_and_watermark(self):
        bal = DualPathDecodeBalancer(DualPathDecodeConfig(mode="dualpath", initial_kv_mean=32_768.0))
        d0 = _pd_node("10.0.0.1:8121", reqs=10, kv_tokens=500_000, usage_rate=0.05)
        d1 = _pd_node("10.0.0.2:8121", reqs=10, kv_tokens=4_000_000, usage_rate=0.25)
        d2 = _pd_node("10.0.0.3:8121", reqs=0, kv_tokens=100_000, usage_rate=0.95)  # over high watermark

        # Long request (>=32K) skips saturated d2 and chooses lowest-KV healthy node d0.
        self.assertIs(bal.select_decode_node([d0, d1, d2], req_kv_tokens=200_000), d0)
        # Short request (<32K) skips saturated d2 and anti-correlates to high-KV healthy node d1.
        self.assertIs(bal.select_decode_node([d0, d1, d2], req_kv_tokens=2_048), d1)

        # If d1 would exceed short_kv_safe_watermark, short request falls back to d0.
        d1.dispatched_prompt_chars = int(16_000_000 * 0.89)
        self.assertIs(bal.select_decode_node([d0, d1, d2], req_kv_tokens=2_048), d0)

    def test_least_reqs_mode_prefers_lowest_reqs_then_lowest_kv(self):
        bal = DualPathDecodeBalancer(DualPathDecodeConfig(mode="least_reqs"))
        d0 = _pd_node("10.0.0.1:8121", reqs=5, kv_tokens=3_000_000)
        d1 = _pd_node("10.0.0.2:8121", reqs=5, kv_tokens=1_000_000)
        d2 = _pd_node("10.0.0.3:8121", reqs=4, kv_tokens=5_000_000)
        self.assertIs(bal.select_decode_node([d0, d1, d2], req_kv_tokens=10_000), d2)
        d2.dispatched_req_num = 5
        self.assertIs(bal.select_decode_node([d0, d1, d2], req_kv_tokens=10_000), d1)

    def test_multi_worker_shared_rpyc_state_balances_3d_across_workers(self):
        shared_state = PDNodeStatsState()
        with patch.dict(os.environ, {"LIGHTLLM_PD_DECODE_BALANCER": "dualpath"}):
            sel_w1 = LoadBalancedCacheAwareSelector(pd_manager=None)
            sel_w2 = LoadBalancedCacheAwareSelector(pd_manager=None)
        self.assertTrue(sel_w1.tracks_decode_load())
        self.assertTrue(sel_w2.tracks_decode_load())

        stats_w1 = _SharedStatsAdapter(shared_state)
        stats_w2 = _SharedStatsAdapter(shared_state)
        sel_w1.pd_node_stats = stats_w1
        sel_w2.pd_node_stats = stats_w2

        p_w1 = [_pd_node("10.0.0.10:8000", mode="prefill")]
        d_w1 = [_pd_node(f"10.0.0.2{i}:8121", mode="decode", node_id=i) for i in range(3)]
        p_w2 = [_pd_node("10.0.0.10:8000", mode="prefill")]
        d_w2 = [_pd_node(f"10.0.0.2{i}:8121", mode="decode", node_id=i) for i in range(3)]
        sel_w1.update_nodes(p_w1, d_w1)
        sel_w2.update_nodes(p_w2, d_w2)

        async def run():
            chosen = []
            for sel, stats in ((sel_w1, stats_w1), (sel_w2, stats_w2), (sel_w1, stats_w1)):
                _, d_node, _ = await sel.select_p_d_node(
                    "long prompt " * 1000, None, None, input_token_num=200_000
                )
                chosen.append(d_node.connection_key)
                await stats.add_dispatched_info(d_node, chars=200_000, req_num=1)
            self.assertEqual(len(set(chosen)), 3)
            # Single update_dispatched_info call per select_p_d_node covers both P and D keys.
            self.assertEqual(len(stats_w1.update_calls), 2)
            self.assertEqual(len(stats_w1.update_calls[0]), 4)  # 1 P + 3 D

            # Token-ID prompt path also uses decode_balancer when enabled.
            _, d_tok, _ = await sel_w2.select_p_d_node([1, 2, 3, 4], None, None, input_token_num=4)
            self.assertIn(d_tok.connection_key, chosen)

        asyncio.run(run())

    def test_default_selector_does_not_touch_decode_stats(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_PD_DECODE_BALANCER", None)
            sel = LoadBalancedCacheAwareSelector(pd_manager=None)
        self.assertFalse(sel.tracks_decode_load())
        stats = _SharedStatsAdapter(PDNodeStatsState())
        sel.pd_node_stats = stats
        p_nodes = [_pd_node("10.0.0.10:8000", mode="prefill")]
        d_nodes = [_pd_node("10.0.0.20:8121", mode="decode"), _pd_node("10.0.0.21:8121", mode="decode")]
        sel.update_nodes(p_nodes, d_nodes)

        asyncio.run(sel.select_p_d_node("hello world", None, None))
        self.assertEqual(stats.update_calls, [(p_nodes[0].connection_key,)])

    def test_pd_manager_forwards_input_token_num_only_when_tracking_decode(self):
        p_node = _pd_node("10.0.0.10:8000", mode="prefill")
        d_node = _pd_node("10.0.0.20:8121", mode="decode")

        # Legacy 3-arg custom selector must not receive unexpected kwargs.
        class _LegacySelector:
            def tracks_decode_load(self):
                return False

            async def select_p_d_node(self, prompt, sp, mm):
                return p_node, d_node, PDSelectionExtraInfo()

        pm = object.__new__(PDManager)
        pm.prefill_nodes = [p_node]
        pm.decode_nodes = [d_node]
        pm.selector = _LegacySelector()
        res = asyncio.run(pm.select_p_d_node("hi", None, None, input_token_num=123))
        self.assertEqual(res[:2], (p_node, d_node))

        # Decode-tracking selector receives input_token_num.
        seen = []

        class _TrackingSelector:
            def tracks_decode_load(self):
                return True

            async def select_p_d_node(self, prompt, sp, mm, input_token_num=None):
                seen.append(input_token_num)
                return p_node, d_node, PDSelectionExtraInfo()

        pm.selector = _TrackingSelector()
        asyncio.run(pm.select_p_d_node("hi", None, None, input_token_num=456))
        self.assertEqual(seen, [456])

    def test_manager_holds_decode_load_until_finally_and_no_double_add_on_continuation(self):
        seg0 = [
            ("tok1", {"prompt_tokens": 1000, "prompt_cache_len": 0}, _FakeFinishStatus(capacity=False)),
            ("", {"prompt_tokens": 1000, "prompt_cache_len": 0}, _FakeFinishStatus(capacity=True)),
        ]
        seg1 = [
            ("tok2", {"prompt_tokens": 1001, "prompt_cache_len": 0}, _FakeFinishStatus(capacity=False)),
        ]
        mgr, stats, p_node, d_node = _make_stub_manager(track_decode=True, segments=[seg0, seg1])

        async def run():
            with patch(
                "lightllm.server.httpserver_for_pd_master.manager.SamplingParams",
                _FakeSamplingParams,
            ):
                seen_d_during_decode = []
                async for _ in mgr._generate_one_attempt(
                    prompt="hello world",
                    origin_sampling_params=_FakeSamplingParams(max_new_tokens=4),
                    multimodal_params=None,
                    request=None,
                    start_time=0.0,
                    origin_request_id=1,
                    input_token_num=1000,
                ):
                    seen_d_during_decode.append(
                        stats.state.get_dispatched_info((p_node.connection_key, d_node.connection_key))
                    )
                self.assertEqual(seen_d_during_decode, [((0, 0), (1000, 1)), ((0, 0), (1000, 1))])
            self.assertEqual(
                stats.state.get_dispatched_info((p_node.connection_key, d_node.connection_key)),
                ((0, 0), (0, 0)),
            )
            d_adds = [c for c in stats.add_calls if c[0] == d_node.connection_key]
            d_subs = [c for c in stats.sub_calls if c[0] == d_node.connection_key]
            self.assertEqual(d_adds, [(d_node.connection_key, 1000, 1)])
            self.assertEqual(d_subs, [(d_node.connection_key, 1000, 1)])

        asyncio.run(run())

    def test_manager_releases_decode_load_on_exception_and_skips_when_disabled(self):
        mgr, stats, p_node, d_node = _make_stub_manager(track_decode=True, segments=[[RuntimeError("boom")]])

        async def run_err():
            with patch(
                "lightllm.server.httpserver_for_pd_master.manager.SamplingParams",
                _FakeSamplingParams,
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    async for _ in mgr._generate_one_attempt(
                        prompt="hello",
                        origin_sampling_params=_FakeSamplingParams(max_new_tokens=2),
                        multimodal_params=None,
                        request=None,
                        start_time=0.0,
                        origin_request_id=2,
                        input_token_num=500,
                    ):
                        pass
            self.assertEqual(
                stats.state.get_dispatched_info((p_node.connection_key, d_node.connection_key)),
                ((0, 0), (0, 0)),
            )

        asyncio.run(run_err())

        seg_ok = [("tok", {"prompt_tokens": 50, "prompt_cache_len": 0}, _FakeFinishStatus())]
        mgr_off, stats_off, _, d_node_off = _make_stub_manager(track_decode=False, segments=[seg_ok])

        async def run_off():
            with patch(
                "lightllm.server.httpserver_for_pd_master.manager.SamplingParams",
                _FakeSamplingParams,
            ):
                async for _ in mgr_off._generate_one_attempt(
                    prompt="hello",
                    origin_sampling_params=_FakeSamplingParams(max_new_tokens=2),
                    multimodal_params=None,
                    request=None,
                    start_time=0.0,
                    origin_request_id=3,
                    input_token_num=50,
                ):
                    pass
            self.assertTrue(all(c[0] != d_node_off.connection_key for c in stats_off.add_calls))
            self.assertTrue(all(c[0] != d_node_off.connection_key for c in stats_off.sub_calls))

        asyncio.run(run_off())


if __name__ == "__main__":
    unittest.main()
