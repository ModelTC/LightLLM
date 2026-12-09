"""CPU-runnable unittest suite for opt-in length-tiered PD Master routing (tiered_dualpath)."""

from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.httpserver_for_pd_master.pd_selector import (
    DualPathDecodeBalancer,
    LengthTieredCacheAwareConfig,
    LengthTieredCacheAwarePolicy,
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
    TieredDualPathSelector,
    create_selector,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import sample_prompt_key
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client import (
    LocalPromptCacheTreeClient,
)
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import PD_Client_Obj


def _pd_node(
    node_id: int,
    address: str,
    *,
    mode: str = "prefill",
    dispatched_prompt_chars: int = 0,
    dispatched_req_num: int = 0,
    dispatched_long_req_num: int = 0,
    usage_rate: float = 0.0,
    max_total_token_num: int = 2_000_000,
    dp: int = 8,
) -> PD_Client_Obj:
    node = PD_Client_Obj(
        node_id=node_id,
        client_ip_port=address,
        mode=mode,
        start_args={"max_total_token_num": max_total_token_num, "dp": dp, "nnodes": 1},
        dispatched_prompt_chars=dispatched_prompt_chars,
        dispatched_req_num=dispatched_req_num,
        dispatched_long_req_num=dispatched_long_req_num,
    )
    node.run_status.total_token_usage_rate = usage_rate
    return node


def _local_tiered_policy(config: LengthTieredCacheAwareConfig | None = None) -> LengthTieredCacheAwarePolicy:
    cfg = config or LengthTieredCacheAwareConfig()
    return LengthTieredCacheAwarePolicy(
        prompt_cache_tree=LocalPromptCacheTreeClient(cfg),
        config=cfg,
    )


class TestTieredDualPathRouting(unittest.TestCase):
    def setUp(self):
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                "LIGHTLLM_PD_CACHE_TREE_MAX_NODES",
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST",
                "LIGHTLLM_PD_DECODE_BALANCER",
            )
        }
        for k in self._orig_env:
            os.environ.pop(k, None)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_cli_default_unchanged_and_opt_in_factory(self):
        default_args = make_argument_parser().parse_args([])
        self.assertEqual(default_args.select_p_d_node_strategy, "cache_aware")

        tiered_args = make_argument_parser().parse_args(["--select_p_d_node_strategy", "tiered_dualpath"])
        self.assertEqual(tiered_args.select_p_d_node_strategy, "tiered_dualpath")

        fake_env_args = SimpleNamespace(httpserver_workers=1)
        with patch(
            "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client.get_env_start_args",
            return_value=fake_env_args,
        ), patch(
            "lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_client.get_env_start_args",
            return_value=fake_env_args,
        ):
            default_sel = create_selector("cache_aware", None)
            self.assertIs(type(default_sel), LoadBalancedCacheAwareSelector)
            self.assertFalse(default_sel.tracks_decode_load())

            os.environ["LIGHTLLM_PD_CACHE_TREE_MAX_NODES"] = "24000000"
            tiered_sel = create_selector("tiered_dualpath", None)
            self.assertIsInstance(tiered_sel, TieredDualPathSelector)
            self.assertTrue(tiered_sel.tracks_decode_load())
            self.assertIsInstance(tiered_sel.decode_balancer, DualPathDecodeBalancer)
            self.assertEqual(tiered_sel.policy.tiered_config.max_node_count, 24_000_000)

    def test_length_tier_boundaries_and_pool_allocation(self):
        policy = _local_tiered_policy()
        self.assertEqual(policy.get_length_tier(1), 0)
        self.assertEqual(policy.get_length_tier(16_383), 0)
        self.assertEqual(policy.get_length_tier(16_384), 1)
        self.assertEqual(policy.get_length_tier(65_535), 1)
        self.assertEqual(policy.get_length_tier(65_536), 2)
        self.assertEqual(policy.get_length_tier(262_143), 2)
        self.assertEqual(policy.get_length_tier(262_144), 3)
        self.assertEqual(policy.get_length_tier(962_000), 3)

        for n_nodes in (1, 2, 4, 6, 8):
            workers = [_pd_node(i, f"p{i}:8000") for i in range(n_nodes)]
            pools = policy.allocate_tier_pools(workers)
            self.assertEqual(len(pools), 4)
            self.assertTrue(all(len(pool) >= 1 for pool in pools))
            if n_nodes >= 2:
                self.assertTrue(set(pools[0]).isdisjoint(set(pools[3])))

    def test_short_lane_protected_from_cold_long_prompt(self):
        policy = _local_tiered_policy()
        workers = [_pd_node(i, f"p{i}:8000") for i in range(6)]
        short_keys = set(policy.allocate_tier_pools(workers)[0])

        for w in workers:
            if w.connection_key not in short_keys:
                w.dispatched_req_num = 1
                w.dispatched_prompt_chars = 50_000

        long_prompt = "L" * 1_000_000
        selected, extra = asyncio.run(policy.select_worker(workers, long_prompt, input_token_num=500_000))
        self.assertNotIn(selected.connection_key, short_keys)
        self.assertTrue(extra.is_long_prefill)
        self.assertEqual(extra.effective_prefill_load_chars, len(long_prompt))

    def test_short_request_avoids_node_with_active_long_prefill(self):
        policy = _local_tiered_policy()
        workers = [_pd_node(i, f"p{i}:8000") for i in range(4)]
        workers[0].dispatched_req_num = 1
        workers[0].dispatched_prompt_chars = 100_000
        workers[0].dispatched_long_req_num = 1
        for w in workers[1:]:
            w.dispatched_req_num = 1
            w.dispatched_prompt_chars = 120_000
            w.dispatched_long_req_num = 0

        selected, extra = asyncio.run(policy.select_worker(workers, "S" * 4000, input_token_num=1600))
        self.assertNotEqual(selected.connection_key, workers[0].connection_key)
        self.assertFalse(extra.is_long_prefill)

    def test_high_cache_hit_charges_effective_uncached_load(self):
        policy = _local_tiered_policy()
        workers = [_pd_node(i, f"p{i}:8000") for i in range(4)]
        prompt = "A" * 200_000
        asyncio.run(policy.prompt_cache_tree.insert_sampled(sample_prompt_key(prompt, 512), workers[2].connection_key, 512))

        selected, extra = asyncio.run(policy.select_worker(workers, prompt, input_token_num=80_000))
        self.assertEqual(selected.connection_key, workers[2].connection_key)
        self.assertGreater(extra.estimated_cache_hit_rate, 0.9)
        self.assertIsNotNone(extra.effective_prefill_load_chars)
        self.assertLess(extra.effective_prefill_load_chars, len(prompt) * 0.2)
        # High cache hit reduces effective tokens well below long_req_token_threshold.
        self.assertFalse(extra.is_long_prefill)

    def test_selector_uses_shared_pd_node_stats_for_2d_decode(self):
        fake_env_args = SimpleNamespace(httpserver_workers=1)
        with patch(
            "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client.get_env_start_args",
            return_value=fake_env_args,
        ), patch(
            "lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_client.get_env_start_args",
            return_value=fake_env_args,
        ):
            selector = create_selector("tiered_dualpath", None)

        p_nodes = [_pd_node(i, f"p{i}:8000", mode="prefill") for i in range(3)]
        d0 = _pd_node(10, "d0:8231", mode="decode", dispatched_req_num=10, dispatched_prompt_chars=1_200_000)
        d1 = _pd_node(11, "d1:8231", mode="decode", dispatched_req_num=10, dispatched_prompt_chars=100_000)
        selector.update_nodes(p_nodes, [d0, d1])
        selector.pd_node_stats.update_dispatched_info = AsyncMock()

        # Long prompt (128K) routes to low-KV decode node d1.
        _, d_long, _ = asyncio.run(
            selector.select_p_d_node("X" * 320_000, SamplingParams(), MultimodalParams(), input_token_num=128_000)
        )
        self.assertIs(d_long, d1)
        # Verified update_dispatched_info queried BOTH prefill and decode nodes.
        called_nodes = selector.pd_node_stats.update_dispatched_info.call_args.kwargs["p_nodes"]
        self.assertIn(d0, called_nodes)
        self.assertIn(d1, called_nodes)

        # Short prompt (1K) routes to high-KV decode node d0 (DualPath anti-correlation).
        _, d_short, _ = asyncio.run(
            selector.select_p_d_node("Y" * 2500, SamplingParams(), MultimodalParams(), input_token_num=1_000)
        )
        self.assertIs(d_short, d0)

    def test_manager_tracks_and_cleans_dispatched_long_req_num_on_finish_and_error(self):
        p_node = _pd_node(1, "p0:8000", mode="prefill")
        d_node = _pd_node(2, "d0:8231", mode="decode")

        def _make_manager(fail_stream: bool):
            mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
            mgr.id_gen = SimpleNamespace(generate_id=lambda: 101)
            mgr.active_req_ids = set()
            mgr.disable_pd_cache_high_priority = True
            mgr.pd_cache_high_priority_max_age_seconds = 60.0
            mgr.pd_cache_high_priority_min_prompt_tokens = 1024
            mgr.enable_pd_node_self_request_limit = False
            mgr.pd_node_resource_wait_timeout_seconds = 5.0
            mgr.pd_node_continuation_resource_wait_timeout_seconds = 5.0
            mgr.pd_node_stats = SimpleNamespace(
                add_dispatched_info=AsyncMock(),
                sub_dispatched_info=AsyncMock(),
            )
            mgr.pd_manager = SimpleNamespace(
                selector=SimpleNamespace(
                    selection_lock=asyncio.Lock(),
                    tracks_decode_load=lambda: True,
                    record_prompt_cache_hit_rate=lambda _r: None,
                    insert_prompt_cache=AsyncMock(),
                )
            )
            mgr.select_p_d_node = AsyncMock(
                return_value=(
                    p_node,
                    d_node,
                    PDSelectionExtraInfo(effective_prefill_load_chars=12345, is_long_prefill=True),
                )
            )
            mgr.remove_req = AsyncMock()
            mgr.abort = AsyncMock()

            async def _fake_stream(*_args, **_kwargs):
                # Inside stream before first token, dispatched_long_req_num must be 1.
                self.assertEqual(p_node.dispatched_long_req_num, 1)
                if fail_stream:
                    raise RuntimeError("boom")
                yield (101, "ok", {"prompt_tokens": 80_000, "prompt_cache_len": 0}, FinishStatus(FinishStatus.FINISHED_STOP))

            mgr._wait_to_token_package = _fake_stream
            return mgr

        async def _run(fail_stream: bool):
            mgr = _make_manager(fail_stream)
            gen = mgr._generate_one_attempt(
                prompt="P" * 200_000,
                origin_sampling_params=SamplingParams(max_new_tokens=4),
                multimodal_params=MultimodalParams(),
                request=SimpleNamespace(),
                start_time=0.0,
                origin_request_id=101,
                input_token_num=80_000,
            )
            items = []
            async for item in gen:
                items.append(item)
            return mgr, items

        mgr_ok, items = asyncio.run(_run(fail_stream=False))
        self.assertEqual(len(items), 1)
        self.assertEqual(p_node.dispatched_long_req_num, 0)
        # Verify effective_prefill_load_chars (12345) was charged and released on p_node.
        add_calls = mgr_ok.pd_node_stats.add_dispatched_info.call_args_list
        self.assertEqual(add_calls[0].kwargs["chars"], 12345)
        sub_calls = mgr_ok.pd_node_stats.sub_dispatched_info.call_args_list
        self.assertEqual(sub_calls[0].kwargs["chars"], 12345)

        with self.assertRaises(RuntimeError):
            asyncio.run(_run(fail_stream=True))
        self.assertEqual(p_node.dispatched_long_req_num, 0)

    def test_first_long_request_preserves_balanced_tier_pools_and_share_floor(self):
        policy = _local_tiered_policy()
        workers = [_pd_node(i, f"p{i}:8000") for i in range(6)]
        pools_before = policy.allocate_tier_pools(workers)

        # Dispatching a single 200K tier-2 request must NOT collapse the warm prior into tier 2.
        asyncio.run(policy.select_worker(workers, "L" * 500_000, input_token_num=200_000))
        pools_after = policy.allocate_tier_pools(workers)
        self.assertEqual(pools_after, pools_before)

        # Even if EMA is heavily skewed toward tier 2 (raw token scale), the 4% share floor stays active.
        policy.tier_ema_work = [0.0, 0.0, 1_000_000.0, 0.0]
        pools_skewed = policy.allocate_tier_pools(workers)
        self.assertEqual(len(pools_skewed), 4)
        self.assertGreaterEqual(len(pools_skewed[0]), 1)
        self.assertTrue(set(pools_skewed[0]).isdisjoint(set(pools_skewed[2])))


if __name__ == "__main__":
    unittest.main()
