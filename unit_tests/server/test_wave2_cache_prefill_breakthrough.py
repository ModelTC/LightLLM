"""Unit tests for Wave 2 Cache Hit Rate & Prefill Split Shared-Expert breakthroughs."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import replace
import os
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    fused_experts_impl,
    prefill_decode_sync as sync,
)
from lightllm.common.kv_cache.host_prefix_l2 import (
    HostPrefixL2Config,
    NodeSharedL2StatusReader,
    _STATUS_BEACON_BYTES,
    _STATUS_BEACON_HEADER_BYTES,
    _STATUS_BEACON_MAGIC,
    _STATUS_BLOOM_WORDS,
    _STAT_ACTIVE,
    _STAT_BIG_PAGE_TOKENS,
    _STAT_CAPACITY,
    _STAT_GENERATION,
    _STAT_INCARNATION,
    _STAT_LEADER_PID,
    _STAT_MAGIC,
    _STAT_READY_PAGES,
    _key_to_u64_triple,
    _node_shared_status_path,
    _status_bloom_bit_positions,
)
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer as v4_layer_module
from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
    CacheAwarePolicy,
    build_cache_aware_config_from_env,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import PromptCacheMatchResult
from lightllm.server.router.model_infer import infer_batch as infer_batch_module
from lightllm.server.router.model_infer.infer_batch import InferenceContext
from lightllm.server.router.model_infer.mode_backend.dp_backend.dp_shared_kv_trans import (
    DPKVSharedMoudle,
    TransTask,
)
from lightllm.server.router.req_queue.dp_balancer.cache_aware import (
    DP_CACHE_AWARE_REL_THRESHOLD_ENV,
    DP_CACHE_AWARE_SHARED_L2_MIN_READY_PAGES_ENV,
    DP_CACHE_AWARE_UNCACHED_COST_ENV,
    HOST_PREFIX_L2_ENABLE_ENV,
    HOST_PREFIX_L2_MIN_TOKENS_ENV,
    HOST_PREFIX_L2_NODE_SHARED_ENV,
    DpCacheAwareBalancer,
    DpCacheAwareConfig,
)


# ---------------------------------------------------------------------------
# 1. Cross-DP NVLink kv_trans & Paused-Req prompt_cache_len reporting
# ---------------------------------------------------------------------------


def test_kv_trans_sets_prompt_cache_len_and_never_regresses(monkeypatch):
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)

    class _FakeOp:
        def copy_from_dp(self, **kwargs):
            pass

    def _make_trans(is_master_in_dp: bool):
        trans = DPKVSharedMoudle.__new__(DPKVSharedMoudle)
        trans.big_page_tokens = 8192
        trans.backend = SimpleNamespace(
            is_master_in_dp=is_master_in_dp,
            node_nccl_group="nccl",
            dp_att_state_managers={1: object()},
            model=SimpleNamespace(att_state_manager=SimpleNamespace(get_dp_shared_operator=lambda: _FakeOp())),
        )
        return trans

    # Master rank: advances prompt_cache_len from 0 -> 16384 and never regresses from 24576.
    req_fresh = SimpleNamespace(
        req_idx=0,
        cur_kv_len=0,
        hold_kv_len=16384,
        hybrid_len_to_big_page_id={},
        shm_req=SimpleNamespace(shm_cur_kv_len=0, prompt_cache_len=0),
    )
    req_existing = SimpleNamespace(
        req_idx=1,
        cur_kv_len=0,
        hold_kv_len=16384,
        hybrid_len_to_big_page_id={},
        shm_req=SimpleNamespace(shm_cur_kv_len=0, prompt_cache_len=24576),
    )
    t1 = TransTask(
        dst_req=req_fresh,
        src_dp_rank=1,
        src_req_idx=10,
        src_token_indices=torch.arange(16384, dtype=torch.int32),
        dst_token_indices=torch.arange(16384, dtype=torch.int32),
        src_big_page_ids=[],
        dst_big_page_ids=[],
    )
    t2 = TransTask(
        dst_req=req_existing,
        src_dp_rank=1,
        src_req_idx=11,
        src_token_indices=torch.arange(16384, dtype=torch.int32),
        dst_token_indices=torch.arange(16384, dtype=torch.int32),
        src_big_page_ids=[],
        dst_big_page_ids=[],
    )
    prepared = [(1, [t1, t2], torch.empty(32768, dtype=torch.int32), torch.arange(32768, dtype=torch.int32))]
    _make_trans(is_master_in_dp=True).kv_trans([t1, t2], prepared_batches=prepared)
    assert req_fresh.cur_kv_len == 16384
    assert req_fresh.shm_req.shm_cur_kv_len == 16384
    assert req_fresh.shm_req.prompt_cache_len == 16384
    assert req_existing.cur_kv_len == 16384
    assert req_existing.shm_req.shm_cur_kv_len == 16384
    assert req_existing.shm_req.prompt_cache_len == 24576

    # Non-master rank in TP group must not touch shm_req.
    req_worker = SimpleNamespace(
        req_idx=2,
        cur_kv_len=0,
        hold_kv_len=8192,
        hybrid_len_to_big_page_id={},
        shm_req=SimpleNamespace(shm_cur_kv_len=0, prompt_cache_len=0),
    )
    t3 = TransTask(
        dst_req=req_worker,
        src_dp_rank=1,
        src_req_idx=12,
        src_token_indices=torch.arange(8192, dtype=torch.int32),
        dst_token_indices=torch.arange(8192, dtype=torch.int32),
        src_big_page_ids=[],
        dst_big_page_ids=[],
    )
    _make_trans(is_master_in_dp=False).kv_trans(
        [t3], prepared_batches=[(1, [t3], t3.src_token_indices, t3.dst_token_indices)]
    )
    assert req_worker.cur_kv_len == 8192
    assert req_worker.shm_req.shm_cur_kv_len == 0
    assert req_worker.shm_req.prompt_cache_len == 0


def test_recover_paused_reqs_updates_unstarted_and_preserves_started(monkeypatch):
    monkeypatch.setattr(infer_batch_module, "g_infer_context", SimpleNamespace(is_hybrid_att_model=True))

    batch = InferenceContext.__new__(InferenceContext)
    batch.get_can_alloc_token_num = lambda: 1_000_000

    def _make_paused_req(
        *,
        input_len: int,
        total_len: int,
        initial_cache_len: int,
        rematch_kv_len: int,
        prefill_started: bool,
        skip_radix_cache: bool = False,
    ):
        req = SimpleNamespace(
            paused=True,
            cur_kv_len=0,
            _prefill_started=prefill_started,
            skip_radix_cache=skip_radix_cache,
            shm_req=SimpleNamespace(input_len=input_len, prompt_cache_len=initial_cache_len, is_paused=True),
            get_cur_total_len=lambda: total_len,
            kv_cache_alloc_need=lambda n: n,
        )

        def _hybrid_match(record_prompt_cache_len=True):
            req.cur_kv_len = rematch_kv_len

        def _no_cache(record_prompt_cache_len=True):
            req.cur_kv_len = 0

        req._hybrid_match_radix_cache = _hybrid_match
        req._init_without_prefix_cache = _no_cache
        return req

    # 1. Unstarted request paused before prefill now matches 8192 -> recovers prompt_cache_len=8192!
    r_unstarted_gain = _make_paused_req(
        input_len=16384, total_len=16384, initial_cache_len=0, rematch_kv_len=8192, prefill_started=False
    )
    # 2. Unstarted request previously matched 12288, now only matches 4096 -> preserves 12288!
    r_unstarted_keep = _make_paused_req(
        input_len=16384, total_len=16384, initial_cache_len=12288, rematch_kv_len=4096, prefill_started=False
    )
    # 3. Already-started request paused mid-prefill/decode -> does NOT falsely count its own prefill!
    r_started = _make_paused_req(
        input_len=16384, total_len=16500, initial_cache_len=0, rematch_kv_len=16384, prefill_started=True
    )
    # 4. skip_radix_cache request -> leaves prompt_cache_len intact.
    r_skip = _make_paused_req(
        input_len=16384, total_len=16384, initial_cache_len=4096, rematch_kv_len=0, prefill_started=False, skip_radix_cache=True
    )

    batch.recover_paused_reqs([r_unstarted_gain, r_unstarted_keep, r_started, r_skip], is_master_in_dp=True)
    assert r_unstarted_gain.shm_req.prompt_cache_len == 8192
    assert r_unstarted_keep.shm_req.prompt_cache_len == 12288
    assert r_started.shm_req.prompt_cache_len == 0
    assert r_skip.shm_req.prompt_cache_len == 4096
    assert all(not r.paused and not r.shm_req.is_paused for r in (r_unstarted_gain, r_unstarted_keep, r_started, r_skip))


# ---------------------------------------------------------------------------
# 2. HostPrefixL2 Hot/MRU + Eviction-Frontier Spill & DP Balancer Gating
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_host_l2_hot_mru_spills_recent_chain_parent_first_over_stale_backlog(monkeypatch, runtime_start_args):
    import uuid
    from lightllm.utils.envs_utils import get_unique_server_name
    from unit_tests.server.test_sprint2_cache_stage2_l2 import _insert_filled_pages, _make_harness

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_wave2_l2_{uuid.uuid4().hex[:8]}")
    get_unique_server_name.cache_clear()

    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512,
        min_restore_tokens=512,
        max_pages_override=64,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        spill_start_free_frac=1.0,
        max_spills_per_step=1,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=65536, big_page_capacity=128, config=cfg)
    try:
        # Enqueue 20 stale single-page prefixes (simulating stale FIFO backlog).
        stale_recs = [_insert_filled_pages(h, num_big_pages=1, seed=100 + i, l2_eligible=True) for i in range(20)]
        # Enqueue 1 fresh 3-page multi-turn prefix (P1 -> P2 -> P3).
        hot_rec = _insert_filled_pages(h, num_big_pages=3, seed=999, l2_eligible=True)
        bpt = h.big_page_tokens
        hot_keys = [
            (hot_rec.hashes[(p + 1) * h.big_page_num - 1], (p + 1) * bpt)
            for p in range(3)
        ]
        stale0_key = (stale_recs[0].hashes[h.big_page_num - 1], bpt)

        # Step 1: hot_mru pops P3 from MRU tail, resolves pending chain [P1, P2, P3], and spills P1 FIRST!
        h.l2._maybe_launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 1
        assert h.l2._inflight_spills[0].key == hot_keys[0], "Must spill shallowest ancestor P1 of fresh MRU chain first!"
        _poll_until_idle(h.l2, h.ctx) if False else None
        # Drain just steps 1, 2, 3 via poll_transfers (1 spill/step): P1 -> P2 -> P3 all land BEFORE stale[0]!
        for expected_key in hot_keys[1:]:
            # Complete previous inflight spill, then launch next step.
            for _ in range(5):
                if not h.l2._inflight_spills:
                    break
                h.l2.poll_transfers(h.ctx)
            # One poll may already have launched next spill; wait until expected_key is in store or inflight.
            assert h.l2.store.contains_key(expected_key) or any(
                sp.key == expected_key for sp in h.l2._inflight_spills
            )
        assert not h.l2.store.contains_key(stale0_key), "Stale backlog head must not jump ahead of hot MRU prefix!"
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_host_l2_eviction_frontier_rescues_hot_prefix_under_pressure(monkeypatch, runtime_start_args):
    import uuid
    from lightllm.utils.envs_utils import get_unique_server_name
    from unit_tests.server.test_sprint2_cache_stage2_l2 import _insert_filled_pages, _make_harness, _poll_until_idle

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_wave2_l2_{uuid.uuid4().hex[:8]}")
    get_unique_server_name.cache_clear()

    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 8,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        spill_start_free_frac=1.0,
        max_spills_per_step=2,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=2, seed=777, l2_eligible=True)
        # Clear pending queue (simulating pages dropped from full FIFO queue earlier) while keeping _l2_eligible=True.
        while h.radix._l2_spill_candidates:
            n = h.radix._l2_spill_candidates.popleft()
            n._l2_pending = False
        # Mark leaf as proven-hot (hit_count=3) sitting on the HBM eviction frontier!
        rec.leaf.hit_count = 3
        rec.leaf.parent.hit_count = 3
        assert len(h.radix._l2_spill_candidates) == 0

        # Under HBM pressure (free_frac <= spill_start_free_frac=1.0), eviction-frontier rescue spills P1 + P2!
        h.l2._maybe_launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 2
        bpt = h.big_page_tokens
        assert [sp.key for sp in h.l2._inflight_spills] == [
            (rec.hashes[h.big_page_num - 1], bpt),
            (rec.hashes[2 * h.big_page_num - 1], 2 * bpt),
        ]
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.store.contains_key((rec.hashes[h.big_page_num - 1], bpt))
        assert h.l2.store.contains_key((rec.hashes[2 * h.big_page_num - 1], 2 * bpt))
    finally:
        h.l2.close()


def test_host_l2_spill_policy_env_validation(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "1")
    monkeypatch.delenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY", raising=False)
    monkeypatch.delenv("LIGHTLLM_HOST_PREFIX_L2_VICTIM_FRONTIER_FRAC", raising=False)
    cfg_default = HostPrefixL2Config.from_env()
    assert cfg_default.spill_policy == "victim_lru"
    assert cfg_default.victim_frontier_frac == pytest.approx(0.15)

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY", "hot_mru")
    assert HostPrefixL2Config.from_env().spill_policy == "hot_mru"

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY", "fifo")
    assert HostPrefixL2Config.from_env().spill_policy == "fifo"

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY", "victim_lru")
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_VICTIM_FRONTIER_FRAC", "0.20")
    assert HostPrefixL2Config.from_env().victim_frontier_frac == pytest.approx(0.20)

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_VICTIM_FRONTIER_FRAC", "0.0")
    with pytest.raises(ValueError, match="victim_frontier_frac"):
        HostPrefixL2Config.from_env()
    monkeypatch.delenv("LIGHTLLM_HOST_PREFIX_L2_VICTIM_FRONTIER_FRAC", raising=False)

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY", "invalid")
    with pytest.raises(ValueError, match="LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY"):
        HostPrefixL2Config.from_env()


def test_dp_balancer_gates_shared_l2_on_min_ready_pages_and_verified_bloom(tmp_path, monkeypatch):
    # Create a real status beacon file with Bloom section (simulating Node-Shared L2 writer).
    beacon_path = _node_shared_status_path(service_name="svc", shm_dir=str(tmp_path))
    with open(beacon_path, "wb") as f:
        f.truncate(_STATUS_BEACON_BYTES)

    import mmap

    fd = os.open(str(beacon_path), os.O_RDWR)
    mm = mmap.mmap(fd, _STATUS_BEACON_BYTES, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)

    def _set_header(idx: int, val: int) -> None:
        arr = np.frombuffer(mm, dtype=np.int64, count=8, offset=0)
        arr[idx] = val
        del arr

    def _init_beacon() -> None:
        arr = np.frombuffer(mm, dtype=np.int64, count=8, offset=0)
        bloom = np.frombuffer(mm, dtype=np.uint64, count=_STATUS_BLOOM_WORDS, offset=_STATUS_BEACON_HEADER_BYTES)
        arr.fill(0)
        bloom.fill(0)
        arr[_STAT_MAGIC] = _STATUS_BEACON_MAGIC
        arr[_STAT_ACTIVE] = 1
        arr[_STAT_READY_PAGES] = 1  # Only 1 page ready!
        arr[_STAT_GENERATION] = 1
        arr[_STAT_CAPACITY] = 1024
        arr[_STAT_LEADER_PID] = os.getpid()
        arr[_STAT_BIG_PAGE_TOKENS] = 8192
        arr[_STAT_INCARNATION] = 42
        del arr, bloom

    def _bloom_add(page_hash: int, prefix_end: int) -> None:
        bloom = np.frombuffer(mm, dtype=np.uint64, count=_STATUS_BLOOM_WORDS, offset=_STATUS_BEACON_HEADER_BYTES)
        h_lo, h_hi, pe = _key_to_u64_triple((page_hash, prefix_end))
        for bit in _status_bloom_bit_positions(h_lo, h_hi, pe):
            bloom[bit >> 6] = np.uint64(int(bloom[bit >> 6]) | (1 << (bit & 63)))
        del bloom

    def _bloom_clear() -> None:
        bloom = np.frombuffer(mm, dtype=np.uint64, count=_STATUS_BLOOM_WORDS, offset=_STATUS_BEACON_HEADER_BYTES)
        bloom.fill(0)
        del bloom

    _init_beacon()

    reader = NodeSharedL2StatusReader(service_name="svc", shm_dir=str(tmp_path), retry_interval_s=0.0, pid_check_interval_s=0.0)
    try:
        # 1. Verify env-configured production mode defaults shared_l2_min_ready_pages=64!
        monkeypatch.setenv(HOST_PREFIX_L2_ENABLE_ENV, "1")
        monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "1")
        monkeypatch.setenv(DP_CACHE_AWARE_UNCACHED_COST_ENV, "1")
        monkeypatch.setenv(DP_CACHE_AWARE_REL_THRESHOLD_ENV, "8.0")
        monkeypatch.setenv(HOST_PREFIX_L2_MIN_TOKENS_ENV, "16384")
        monkeypatch.delenv(DP_CACHE_AWARE_SHARED_L2_MIN_READY_PAGES_ENV, raising=False)

        class _Q:
            def __init__(self):
                self.running_max_req_size = 64
                self.waiting_req_list = []

            def extend(self, req_group):
                self.waiting_req_list.extend(req_group)

        class _HashList:
            def __init__(self, hashes):
                self._hashes = list(hashes)
                self.size = len(self._hashes)

            def get_all(self):
                return list(self._hashes)

        class _Req:
            def __init__(self, prompt_ids, block_hashes, req_id):
                self._prompt_ids = np.asarray(prompt_ids, dtype=np.int64)
                self.input_len = len(self._prompt_ids)
                self.shm_cur_kv_len = 0
                self.shm_prompt_ids = True
                self.is_aborted = False
                self.request_id = req_id
                self.hybrid_token_hash_list = _HashList(block_hashes)
                self.sample_params = SimpleNamespace(suggested_dp_index=-1, disable_prompt_cache=False)

            def get_prompt_ids_numpy(self):
                return self._prompt_ids

        hybrid_args = StartArgs(
            dp_balancer="cache_aware",
            run_mode="prefill",
            tp=4,
            dp=4,
            max_req_total_len=1_048_576,
            max_total_token_num=1_048_576,
            linear_att_hash_page_size=512,
            linear_att_page_block_num=16,
        )
        queues = [_Q() for _ in range(4)]
        bal = DpCacheAwareBalancer(4, queues, run_mode="prefill", args=hybrid_args, shared_l2_status_reader=reader)
        assert bal.config.shared_l2_min_ready_pages == 64
        assert bal.config.shared_l2_hash_page_size == 512

        # Commit a 32K prefix on rank 0, load rank 0 with 60K (ratio vs idle cold is < 8.0, > 1.35).
        prefix = np.arange(1, 33_025, dtype=np.int64)  # 32,768+
        hashes = bal.prefix_cache.hash_prefixes(prefix)
        bal.prefix_cache.insert(hashes, dp_index=0)
        bal.prefix_cache.mark_committed([ph for ph in hashes if ph[1] % 8192 == 0], dp_index=0)
        queues[0].extend([_Req(np.arange(800_000, 860_000, dtype=np.int64), [], 1)])

        # 64 blocks of 512 tokens -> 4 big pages (each 16 blocks = 8192 tokens).
        block_hashes = [1000 + i for i in range(64)]
        prompt = np.concatenate([prefix[:32_768], np.arange(900_000, 902_000, dtype=np.int64)])

        # Case A: ready_pages == 1 (< min_ready_pages=64) -> stays on HBM owner rank 0!
        r1 = _Req(prompt, block_hashes, 10)
        bal.assign_reqs_to_dp(None, [[r1]])
        assert r1.sample_params.suggested_dp_index == 0

        # Case B: ready_pages == 100 (>= 64), BUT prefix is NOT in Bloom filter yet -> verified=0 -> STAYS on rank 0!
        _set_header(_STAT_READY_PAGES, 100)
        queues[0].waiting_req_list = [queues[0].waiting_req_list[0]]
        r2 = _Req(prompt, block_hashes, 11)
        bal.assign_reqs_to_dp(None, [[r2]])
        assert r2.sample_params.suggested_dp_index == 0

        # Case C: Spill all 4 big pages into Bloom filter -> verified=32,768 -> sheds overload to idle sibling!
        for p in range(4):
            _bloom_add(block_hashes[(p + 1) * 16 - 1], (p + 1) * 8192)
        assert reader.match_verified_ready_tokens(block_hashes, 512, 16, 32_768) == 32_768

        queues[0].waiting_req_list = [queues[0].waiting_req_list[0]]
        r3 = _Req(prompt, block_hashes, 12)
        bal.assign_reqs_to_dp(None, [[r3]])
        assert r3.sample_params.suggested_dp_index != 0

        # Case D: Flush / clear Bloom -> verified drops back to 0!
        _bloom_clear()
        assert reader.match_verified_ready_tokens(block_hashes, 512, 16, 32_768) == 0
    finally:
        reader.close()
        mm.close()
        os.close(fd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_node_shared_l2_bloom_end_to_end_spill_and_invalidate(tmp_path, monkeypatch, runtime_start_args):
    import uuid
    from lightllm.common.kv_cache.host_prefix_l2 import HostPrefixL2Manager
    from lightllm.utils.envs_utils import get_unique_server_name
    from unit_tests.server.test_node_shared_host_l2 import (
        _ThreadNodeCollective,
        _build_hybrid_rank_bundle,
        _drain_l2_until,
        _insert_prefix_pages,
        _make_hashes,
        _run_threaded,
    )

    svc = f"test_wave2_bloom_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)
    get_unique_server_name.cache_clear()
    shm_dir = str(tmp_path)
    world_size = 2
    bundles = [_build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size) for r in range(world_size)]
    coll = _ThreadNodeCollective(world_size)
    cfg = HostPrefixL2Config(
        enabled=True,
        node_shared=True,
        node_shared_eager_spill=True,
        max_pages_override=8,
        min_tokens=512,
        min_restore_tokens=512,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
        ring_slots=4,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
    )
    mgrs = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, node_collective=coll.make_rank(r), shm_dir=shm_dir
        ),
    )
    assert all(m is not None for m in mgrs)
    reader = NodeSharedL2StatusReader(service_name=svc, shm_dir=shm_dir, retry_interval_s=0.0, pid_check_interval_s=0.0)
    try:
        bpt = bundles[0].big_page_tokens
        hps = bundles[0].hash_page_size
        bpn = bundles[0].big_page_num
        tokens = [200 + i for i in range(bpt * 3)]
        hashes = _make_hashes(tokens, hps)
        _insert_prefix_pages(bundles[0], tokens, num_pages=3, seed_base=501)
        other_hashes = [999_000 + i for i in range(len(hashes))]

        # Before spill finishes: Bloom probe returns 0!
        assert reader.match_verified_ready_tokens(hashes, hps, bpn, bpt * 3) == 0

        # Spill all 3 pages through real _NodeSharedL2Index.finish_write_slot -> Bloom reflects exact 3*bpt!
        _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: mgrs[0].spills_completed == 3)
        assert reader.match_verified_ready_tokens(hashes, hps, bpn, bpt * 3) == bpt * 3
        assert reader.match_verified_ready_tokens(other_hashes, hps, bpn, bpt * 3) == 0

        # Flush / invalidate_all resets Bloom filter cleanly back to 0!
        mgrs[0].store.invalidate_all()
        assert reader.match_verified_ready_tokens(hashes, hps, bpn, bpt * 3) == 0
    finally:
        reader.close()
        for m in mgrs:
            m.close()


# ---------------------------------------------------------------------------
# 3. PD Master Recency-Aware Multi-Owner Routing
# ---------------------------------------------------------------------------


def _pd_worker(address: str, chars: int = 0, reqs: int = 0):
    return SimpleNamespace(
        run_status=SimpleNamespace(transfer_available=True),
        client_ip_port=address,
        connection_key=address,
        node_id=None,
        dispatched_prompt_chars=chars,
        dispatched_req_num=reqs,
    )


def test_pd_master_stale_owner_demoted_behind_fresher_owner():
    cfg = CacheAwareConfig(
        cache_threshold=0.05,
        balance_rel_threshold=2.5,
        uncached_cost_routing=True,
        owner_stale_ttl_s=600.0,
    )
    policy = CacheAwarePolicy(prompt_cache_tree=None, config=cfg)

    now = 10_000.0
    w_stale = _pd_worker("10.0.0.1:8000", chars=0, reqs=0)  # Idle, but 20 minutes stale!
    w_fresh = _pd_worker("10.0.0.2:8000", chars=80_000, reqs=2)  # Busy, but fresh (10s ago)!

    match = PromptCacheMatchResult(
        prefill_node=w_fresh.connection_key,
        matched_char_count=180_000,
        input_char_count=200_000,
        last_insert_time=now - 10.0,
        candidate_matches=(
            (w_stale.connection_key, 180_000, now - 1200.0),
            (w_fresh.connection_key, 180_000, now - 10.0),
        ),
    )
    with patch("lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware.time.monotonic", return_value=now):
        chosen, matched_chars, matched_ts = policy._resolve_best_cache_candidate([w_stale, w_fresh], match)
    assert chosen is w_fresh
    assert matched_chars == 180_000
    assert matched_ts == now - 10.0


def test_pd_master_recency_decay_tiebreak_and_env_config(monkeypatch):
    cfg = CacheAwareConfig(
        cache_threshold=0.05,
        balance_rel_threshold=2.5,
        uncached_cost_routing=True,
        owner_stale_ttl_s=600.0,
    )
    policy = CacheAwarePolicy(prompt_cache_tree=None, config=cfg)
    now = 10_000.0

    # 1. Equal load & equal match -> fresher owner_ts breaks tie!
    w_old = _pd_worker("10.0.0.1:8000", chars=50_000, reqs=1)
    w_new = _pd_worker("10.0.0.2:8000", chars=50_000, reqs=1)
    match_tie = PromptCacheMatchResult(
        prefill_node=w_old.connection_key,
        matched_char_count=180_000,
        input_char_count=200_000,
        last_insert_time=now - 100.0,
        candidate_matches=(
            (w_old.connection_key, 180_000, now - 100.0),
            (w_new.connection_key, 180_000, now - 5.0),
        ),
    )
    with patch("lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware.time.monotonic", return_value=now):
        chosen, _, _ = policy._resolve_best_cache_candidate([w_old, w_new], match_tie)
    assert chosen is w_new

    # 2. Aging owner (500s old, slight load edge 50K vs 80K) loses to very fresh owner (5s old) due to hit decay,
    #    but wins if the fresh owner is heavily overloaded (400K)!
    w_aging = _pd_worker("10.0.0.1:8000", chars=50_000, reqs=1)
    w_very_fresh = _pd_worker("10.0.0.2:8000", chars=80_000, reqs=1)
    match_age = PromptCacheMatchResult(
        prefill_node=w_very_fresh.connection_key,
        matched_char_count=180_000,
        input_char_count=200_000,
        last_insert_time=now - 5.0,
        candidate_matches=(
            (w_aging.connection_key, 180_000, now - 500.0),
            (w_very_fresh.connection_key, 180_000, now - 5.0),
        ),
    )
    with patch("lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware.time.monotonic", return_value=now):
        chosen_fresh, _, _ = policy._resolve_best_cache_candidate([w_aging, w_very_fresh], match_age)
        assert chosen_fresh is w_very_fresh

        w_very_fresh.dispatched_prompt_chars = 400_000
        chosen_overflow, _, _ = policy._resolve_best_cache_candidate([w_aging, w_very_fresh], match_age)
        assert chosen_overflow is w_aging

    # 3. Env parsing & validation.
    monkeypatch.setenv("LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S", "300")
    assert build_cache_aware_config_from_env().owner_stale_ttl_s == 300.0
    monkeypatch.setenv("LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S", "-5")
    with pytest.raises(ValueError, match="LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S"):
        build_cache_aware_config_from_env()


# ---------------------------------------------------------------------------
# 4. Prefill Split Shared-Expert Overlap with DeepEP Dispatch/Combine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_cls", [DeepseekV4TransformerLayerInfer, DeepseekV41TransformerLayerInfer])
def test_deepseek_ffn_ep_passes_split_shared_callbacks_on_prefill(monkeypatch, layer_cls):
    monkeypatch.setattr(v4_layer_module, "use_sm100_mega_moe", lambda method: False)
    layer = layer_cls.__new__(layer_cls)
    layer.embed_dim_ = 4
    layer.layer_num_ = 0
    layer.enable_ep_moe = True
    layer.swiglu_limit = 7

    captured = {}

    def _experts_with_topk(**kwargs):
        captured.update(kwargs)
        state = kwargs["shared_expert_dispatch_func"]()
        return kwargs["shared_expert_combine_func"](state)

    layer._ffn_shared_expert_prepare = lambda x, st, lw: (x * 2.0, x.dtype, False)
    layer._ffn_shared_expert_down = lambda state, lw: state[0] + 1.0

    layer_weight = SimpleNamespace(
        experts=SimpleNamespace(quant_method=None, experts_with_topk=_experts_with_topk),
        gate_up_proj=object(),
        down_proj=object(),
    )
    x = torch.ones(3, 4)
    out = layer._ffn_ep(
        x=x,
        infer_state=SimpleNamespace(is_prefill=True),
        layer_weight=layer_weight,
        topk_weights=torch.ones(3, 2),
        topk_indices=torch.zeros(3, 2, dtype=torch.int64),
    )
    assert captured["is_prefill"] is True
    assert captured["shared_expert_dispatch_func"] is not None
    assert captured["shared_expert_combine_func"] is not None
    assert torch.equal(out, torch.full((3, 4), 3.0))


@pytest.mark.parametrize("use_async_dispatch", [False, True])
def test_prefill_split_shared_expert_overlap_order_and_equivalence(monkeypatch, use_async_dispatch):
    import sys

    hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)
    topk_weights = torch.ones(2, 2)
    topk_idx = torch.zeros(2, 2, dtype=torch.int64)
    w1 = torch.ones(2, 8, 4)
    w2 = torch.ones(2, 4, 4)
    routed_base = torch.full((2, 4), 10.0)

    fake_args = SimpleNamespace(
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    monkeypatch.setattr(sync, "get_env_start_args", lambda: fake_args)
    monkeypatch.setattr(sync, "per_token_group_quant_fp8", lambda x, *a, **kw: (x, x))
    monkeypatch.setattr(sync, "get_mk_alignment_for_contiguous_layout", lambda: 128)
    monkeypatch.setattr(sync, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", lambda: 16)
    monkeypatch.setattr(sync, "get_ep_num_sms", lambda overlap_with_compute: 8)
    monkeypatch.setattr(sync, "_get_dispatch_overlap_ep_num_sms", lambda: 4)
    monkeypatch.setattr(sync, "_get_combine_ep_num_sms", lambda overlap_with_compute: 4)
    monkeypatch.setattr(sync, "use_full_deepgemm_sms", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(sync, "use_overlap_deepgemm_sms", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(sync.Autotuner, "is_kernel_autotune_warmup", staticmethod(lambda *a, **kw: False))

    if use_async_dispatch:
        monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "1")
        monkeypatch.setattr(sync, "_can_use_prefill_async_dispatch", lambda **kw: (True, None))
    else:
        monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "0")

    def _run(split_enabled: bool):
        monkeypatch.setenv("LIGHTLLM_PREFILL_SPLIT_SHARED_EXPERT", "1" if split_enabled else "0")
        events = []

        class _FakeElasticBuffer:
            @staticmethod
            def capture():
                events.append("capture")
                return f"ev_{len(events)}"

        monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(ElasticBuffer=_FakeElasticBuffer))

        class _DispatchEvent:
            def current_stream_wait(self):
                events.append("dispatch_wait")

        class _CombineEvent:
            def current_stream_wait(self):
                events.append("combine_wait")

        def _dispatch(*args, **kwargs):
            events.append(("dispatch", kwargs["async_with_compute_stream"], kwargs["allocate_on_comm_stream"], kwargs["do_cpu_sync"]))
            handle = SimpleNamespace(
                num_recv_tokens_per_expert_list=[2],
                num_unaligned_recv_tokens_per_expert=torch.tensor([2]),
                psum_num_recv_tokens_per_expert=torch.tensor([2]),
                psum_num_recv_tokens_per_scaleup_rank=torch.tensor([2]),
                recv_src_metadata=torch.zeros(2, 4, dtype=torch.int32),
            )
            ev = _DispatchEvent() if kwargs["async_with_compute_stream"] else None
            return (hidden, hidden), topk_idx, topk_weights, handle, ev

        def _combine(expert_output, handle, **kwargs):
            events.append(("combine", kwargs["async_with_compute_stream"], kwargs["allocate_on_comm_stream"]))
            return routed_base.clone(), None, _CombineEvent()

        monkeypatch.setattr(
            sync,
            "_prefill_async_expanded_moe_forward",
            lambda **kw: (events.append("routed_async") or routed_base.clone(), kw["recv_src_metadata"]),
        )
        monkeypatch.setattr(
            sync,
            "chunked_expanded_moe_forward",
            lambda **kw: events.append("routed_sync") or routed_base.clone(),
        )

        def _prepare():
            events.append("shared_prepare")
            return hidden * 3.0 + 1.0

        def _down(mid):
            events.append("shared_down")
            return mid * 0.5

        out = fused_experts_impl(
            hidden,
            w1,
            w2,
            topk_weights,
            topk_idx,
            num_experts=16,
            buffer=SimpleNamespace(num_ranks=8, dispatch=_dispatch, combine=_combine),
            is_prefill=True,
            use_fp8_w8a8=True,
            use_fp8_all2all=True,
            shared_expert_func=lambda: _down(_prepare()),
            shared_expert_dispatch_func=_prepare,
            shared_expert_combine_func=_down,
        )
        return out, events

    out_unsplit, ev_unsplit = _run(split_enabled=False)
    out_split, ev_split = _run(split_enabled=True)

    # Exact bit-for-bit numerical equivalence!
    assert torch.equal(out_split, out_unsplit)

    # Unsplit keeps legacy non-overlapped dispatch + combined shared expert during combine.
    assert ev_unsplit == [
        ("dispatch", False, False, not use_async_dispatch),
        "routed_async" if use_async_dispatch else "routed_sync",
        "capture",
        ("combine", True, True),
        "shared_prepare",
        "shared_down",
        "combine_wait",
    ]
    # Split overlaps shared_prepare with async dispatch and shared_down with async combine!
    assert ev_split == [
        "capture",
        ("dispatch", True, True, not use_async_dispatch),
        "shared_prepare",
        "dispatch_wait",
        "routed_async" if use_async_dispatch else "routed_sync",
        "capture",
        ("combine", True, True),
        "shared_down",
        "combine_wait",
    ]


def test_prefill_split_shared_expert_joins_dispatch_on_exception_and_validates_env(monkeypatch):
    import sys

    monkeypatch.setenv("LIGHTLLM_PREFILL_SPLIT_SHARED_EXPERT", "maybe")
    with pytest.raises(ValueError, match="LIGHTLLM_PREFILL_SPLIT_SHARED_EXPERT"):
        sync._prefill_split_shared_expert_enabled()

    monkeypatch.setenv("LIGHTLLM_PREFILL_SPLIT_SHARED_EXPERT", "1")
    monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "0")
    monkeypatch.setattr(
        sync,
        "get_env_start_args",
        lambda: SimpleNamespace(enable_prefill_microbatch_overlap=False, enable_decode_microbatch_overlap=False),
    )
    monkeypatch.setattr(sync, "per_token_group_quant_fp8", lambda x, *a, **kw: (x, x))
    monkeypatch.setattr(sync, "get_mk_alignment_for_contiguous_layout", lambda: 128)
    monkeypatch.setattr(sync, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", lambda: 16)
    monkeypatch.setattr(sync, "_get_dispatch_overlap_ep_num_sms", lambda: 4)
    monkeypatch.setattr(sync, "use_overlap_deepgemm_sms", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(sync.Autotuner, "is_kernel_autotune_warmup", staticmethod(lambda *a, **kw: False))
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(ElasticBuffer=SimpleNamespace(capture=lambda: "ev")))

    waited = []

    class _Ev:
        def current_stream_wait(self):
            waited.append(True)

    hidden = torch.ones(2, 4)
    with pytest.raises(RuntimeError, match="boom"):
        fused_experts_impl(
            hidden,
            torch.ones(2, 8, 4),
            torch.ones(2, 4, 4),
            torch.ones(2, 2),
            torch.zeros(2, 2, dtype=torch.int64),
            num_experts=16,
            buffer=SimpleNamespace(
                num_ranks=8,
                dispatch=lambda *a, **kw: ((hidden, hidden), None, torch.ones(2, 2), SimpleNamespace(), _Ev()),
                combine=None,
            ),
            is_prefill=True,
            use_fp8_w8a8=True,
            use_fp8_all2all=True,
            shared_expert_dispatch_func=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            shared_expert_combine_func=lambda mid: mid,
        )
    assert waited == [True], "dispatch_event.current_stream_wait() must run even when shared_expert_dispatch_func fails!"
