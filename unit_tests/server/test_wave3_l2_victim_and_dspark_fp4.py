"""Wave 3 unit tests: Exclusive Victim-Cache HostPrefixL2 + Native-FP4 DSpark Draft."""

from __future__ import annotations

import json
import mmap
import os
from dataclasses import dataclass, replace
from types import SimpleNamespace
import uuid

import pytest
import torch

from lightllm.common.kv_cache.host_prefix_l2 import (
    HostPrefixL2Config,
    HostPrefixL2Manager,
    _NODE_SHARED_EVICT_WINDOW,
    _NodeSharedL2Index,
    _compute_node_shared_meta_layout,
)
from lightllm.common.quantization.humming import (
    HUMMING_FP4_QUANT_METHOD,
    _humming_grouped_decode_gemm,
)
from lightllm.common.quantization.w8a8 import STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name


@pytest.fixture
def runtime_start_args(monkeypatch):
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(
            {
                "enable_dp_prompt_cache_fetch": False,
                "linear_att_hash_page_size": 128,
                "linear_att_page_block_num": 4,
                "max_req_total_len": 16384,
                "page_size": 128,
                "cpu_cache_token_page_size": 256,
            }
        ),
    )
    get_env_start_args.cache_clear()
    yield
    get_env_start_args.cache_clear()


def _create_index_pair(tmp_path, *, num_pages: int, hot_evict_max_fraction: float = 0.0):
    _ht_cap, _offsets, meta_bytes = _compute_node_shared_meta_layout(num_pages=num_pages, num_ranks=2)
    path = os.path.join(str(tmp_path), f"meta_{uuid.uuid4().hex[:8]}")
    fd0 = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    fd1 = os.open(path, os.O_RDWR)
    os.unlink(path)
    os.ftruncate(fd0, meta_bytes)
    mm0 = mmap.mmap(fd0, meta_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    mm1 = mmap.mmap(fd1, meta_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    hot_max = int(num_pages * hot_evict_max_fraction)
    _NodeSharedL2Index.initialize_shm_buffer(
        mm0, num_pages=num_pages, page_bytes=128, num_ranks=2, hot_max_pages=hot_max, layout_fp=4242
    )
    idx0 = _NodeSharedL2Index(
        meta_fd=fd0, meta_mm=mm0, rank=0, num_ranks=2, num_pages=num_pages, page_bytes=128, hot_max_pages=hot_max, layout_fp=4242
    )
    idx1 = _NodeSharedL2Index(
        meta_fd=fd1, meta_mm=mm1, rank=1, num_ranks=2, num_pages=num_pages, page_bytes=128, hot_max_pages=hot_max, layout_fp=4242
    )
    return idx0, idx1


def _insert_prefix_with_small_tail(h, *, num_big_pages: int, num_small_tail: int, seed: int, l2_eligible: bool = True):
    """Insert ``num_big_pages`` big pages followed by ``num_small_tail`` small pages into radix_cache."""
    from sortedcontainers import SortedDict
    from unit_tests.server.test_sprint2_cache_stage2_l2 import _make_hashes

    total_small = num_big_pages * h.big_page_num + num_small_tail
    total_tokens = total_small * h.hash_page_size
    mems = h.att_mgr.full_att_allocator.alloc(total_tokens)
    assert mems is not None
    big_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(num_big_pages)
    assert big_slots is not None
    small_slot = h.att_mgr.bounded_att_small_page_allocator.alloc(1)[0] if num_small_tail > 0 else None

    token_ids = [seed * 10000 + i for i in range(total_tokens)]
    hashes = _make_hashes(seed, total_small)
    key = torch.tensor(token_ids, dtype=torch.int64, device="cpu")
    len_to_big = SortedDict()
    for p in range(num_big_pages):
        len_to_big[(p + 1) * h.big_page_tokens] = int(big_slots[p])
    state_idxs = [None for _ in range(total_small)]
    if num_small_tail > 0:
        state_idxs[-1] = int(small_slot)

    _, leaf = h.radix.insert(
        key,
        mems,
        block_hashs=hashes,
        block_state_idxs=state_idxs,
        len_to_big_page_id=len_to_big,
        l2_eligible=l2_eligible,
    )
    return SimpleNamespace(token_ids=token_ids, hashes=hashes, leaf=leaf)


def _step_l2_until_no_inflight(l2: HostPrefixL2Manager, ctx, *, launch_spills: bool = True, max_iters: int = 200) -> int:
    import time

    total = 0
    for _ in range(max_iters):
        total += l2.poll_transfers(ctx, launch_spills=launch_spills)
        if not l2._inflight_spills and not l2._inflight_restores:
            return total
        time.sleep(0.001)
    raise AssertionError("L2 inflight transfers did not drain")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_victim_lru_exclusive_cache_rescues_evicted_prefixes_when_l2_smaller_than_hbm(monkeypatch, runtime_start_args):
    """Reproduce Wave 2 geometry (L2 < HBM) and prove victim_lru rescues evicted pages for 100% L2 restore."""
    from unit_tests.server.test_sprint2_cache_stage2_l2 import _FakeReq, _insert_filled_pages, _make_harness

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_w3_victim_{uuid.uuid4().hex[:8]}")
    get_unique_server_name.cache_clear()

    # HBM = 12 big pages, L2 = 10 big pages (L2 < HBM, mirroring 16,694 < 17,042 in Wave 2 3P!).
    hbm_pages = 12
    l2_pages = 10
    bpt = 512

    def _run_sim(spill_policy: str) -> int:
        cfg = HostPrefixL2Config(
            enabled=True,
            min_tokens=bpt,
            min_restore_tokens=bpt,
            max_pages_override=l2_pages,
            ring_slots=4,
            max_pages_per_restore=4,
            max_restore_wait_s=2.0,
            max_spill_pin_tokens=bpt * 8,
            spill_headroom_tokens=0,
            restore_headroom_tokens=0,
            spill_start_free_frac=0.35,  # Start victim spill once HBM is >= 65% full (like 0.25 in prod).
            max_spills_per_step=2,
            spill_policy=spill_policy,
            victim_frontier_frac=0.25,  # Oldest 3 pages of 12-page HBM danger zone.
        )
        h = _make_harness(device="cuda", token_capacity=hbm_pages * bpt, big_page_capacity=hbm_pages, config=cfg)
        try:
            records = []
            # Insert 18 distinct single-page prefixes sequentially: pages 0..5 get evicted from 12-page HBM!
            for i in range(18):
                # Evict 1 page from HBM when full before allocating the next page (mimics alloc_kv_mem).
                h.radix.free_radix_cache_to_get_enough_token(bpt)
                if h.att_mgr.bounded_att_big_page_allocator.free_count < 1:
                    h.radix.free_radix_cache_for_big_pages(1)
                rec = _insert_filled_pages(h, num_big_pages=1, seed=500 + i, l2_eligible=True, fragmented=False)
                records.append(rec)
                # Poll L2 each step (mirrors real per-step scheduler loop).
                h.l2.launch_spills(h.ctx)
                _step_l2_until_no_inflight(h.l2, h.ctx)

            # Verify pages 0..5 were evicted from HBM.
            evicted_recs = records[:6]
            for rec in evicted_recs:
                assert rec.hashes[h.big_page_num - 1] not in h.radix.root_node.children

            # Check how many HBM-evicted pages are resident in L2 right after eviction!
            resident_evicted = sum(
                1 for rec in evicted_recs if h.l2.store.is_key_ready((rec.hashes[h.big_page_num - 1], bpt))
            )

            # Probe L2 restores for all 6 HBM-evicted prefixes (with launch_spills=False during probe
            # so probing earlier pages doesn't overflow the 10-page test slab before probing page 5).
            restored_count = 0
            for idx, rec in enumerate(evicted_recs, 1):
                req = _FakeReq(
                    idx,
                    rec.token_ids + [0],
                    rec.hashes,
                    hash_page_size=h.hash_page_size,
                    big_page_num=h.big_page_num,
                    radix_cache=h.radix,
                )
                h.ctx.requests_mapping = {req.req_id: req}
                started = h.l2.maybe_start_restores([req], h.ctx)
                if started > 0:
                    committed = _step_l2_until_no_inflight(h.l2, h.ctx, launch_spills=False)
                    if committed >= bpt:
                        restored_count += 1
            return resident_evicted, restored_count
        finally:
            h.l2.close()

    victim_resident, victim_restored = _run_sim("victim_lru")
    hot_mru_resident, hot_mru_restored = _run_sim("hot_mru")
    assert victim_resident == 6, f"victim_lru must hold ALL 6 HBM-evicted pages in L2, got {victim_resident}"
    assert victim_restored == 6, f"victim_lru must rescue ALL 6 HBM-evicted pages, got {victim_restored}"
    assert victim_restored > hot_mru_restored, (
        f"victim_lru ({victim_restored}) must beat inclusive hot_mru ({hot_mru_restored}, resident={hot_mru_resident}) when L2 < HBM"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_victim_lru_rescues_small_page_leaf_tails_with_zero_hit_count(monkeypatch, runtime_start_args):
    """Prefixes ending on small-page leaves (15/16 of real traffic) with hit_count=0 must be rescued parent-first."""
    from unit_tests.server.test_sprint2_cache_stage2_l2 import _make_harness

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_w3_smallleaf_{uuid.uuid4().hex[:8]}")
    get_unique_server_name.cache_clear()

    bpt = 512
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=bpt,
        min_restore_tokens=bpt,
        max_pages_override=16,
        ring_slots=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=bpt * 8,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        spill_start_free_frac=1.0,
        max_spills_per_step=2,
        spill_policy="victim_lru",
        victim_frontier_frac=0.50,
    )
    h = _make_harness(device="cuda", token_capacity=12 * bpt, big_page_capacity=12, config=cfg)
    try:
        # Insert 2 big pages + 2 trailing small pages (leaf is a small-page node, hit_count == 0!).
        rec = _insert_prefix_with_small_tail(h, num_big_pages=2, num_small_tail=2, seed=77, l2_eligible=True)
        assert not rec.leaf.is_big_page_node()
        assert rec.leaf.hit_count == 0

        # Launch spills: victim_lru walks past the 2 small-page tail nodes to P2, then spills [P1, P2] parent-first!
        h.l2.launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 2
        k1 = (rec.hashes[h.big_page_num - 1], bpt)
        k2 = (rec.hashes[2 * h.big_page_num - 1], 2 * bpt)
        assert [sp.key for sp in h.l2._inflight_spills] == [k1, k2]
        _step_l2_until_no_inflight(h.l2, h.ctx)
        assert h.l2.store.is_key_ready(k1)
        assert h.l2.store.is_key_ready(k2)
    finally:
        h.l2.close()


def test_node_shared_l2_lockfree_slot_version_and_zero_lru_poisoning(tmp_path):
    """Verify lock-free slot_version survives unrelated evictions, detects exact eviction, and touch=False preserves LRU."""
    idx0, idx1 = _create_index_pair(tmp_path, num_pages=4, hot_evict_max_fraction=0.0)
    try:
        keys = [(1000 + i, 8192) for i in range(5)]
        stamps = {}
        # Fill all 4 slots with keys[0..3].
        for i in range(4):
            s, gen, is_dedup = idx0.reserve_write_slot_ex(keys[i])
            assert s is not None and not is_dedup
            ok, fin_gen, _ = idx0.finish_write_slot(s, gen, True)
            assert ok
            ver = idx0.get_slot_version_lockfree(s)
            stamps[keys[i]] = (fin_gen, s, ver)
            assert idx0.is_key_slot_ready_lockfree(keys[i], s, fin_gen, ver)

        # Dedup check on keys[0] with touch=False MUST NOT move keys[0] to MRU tail!
        present, is_foreign, is_ready, g, ev, found_s, found_v = idx0.lookup_for_spill_dedup(keys[0], touch=False)
        assert present and not is_foreign and is_ready
        assert (g, found_s, found_v) == stamps[keys[0]]

        # Insert keys[4]: since keys[0] was NOT refreshed by touch=False, keys[0] is evicted (not keys[1])!
        s4, gen4, is_dedup4 = idx0.reserve_write_slot_ex(keys[4])
        assert s4 is not None and not is_dedup4
        ok4, _, _ = idx0.finish_write_slot(s4, gen4, True)
        assert ok4

        # keys[0]'s lock-free stamp immediately invalidates, while keys[1..3] remain lock-free VALID despite eviction!
        g0, s0, v0 = stamps[keys[0]]
        assert not idx0.is_key_slot_ready_lockfree(keys[0], s0, g0, v0)
        for i in (1, 2, 3):
            gi, si, vi = stamps[keys[i]]
            assert idx0.is_key_slot_ready_lockfree(keys[i], si, gi, vi)
    finally:
        idx0.close()
        idx1.close()


def test_node_shared_l2_evict_window_128_prevents_deep_prefix_orphaning(tmp_path):
    """A 24-page (>16) parent-first prefix must evict page 24 before page 16 so shallow ancestors are never orphaned."""
    assert _NODE_SHARED_EVICT_WINDOW >= 128
    idx0, idx1 = _create_index_pair(tmp_path, num_pages=24, hot_evict_max_fraction=0.0)
    try:
        # Fill 24 slots with one 24-page contiguous prefix spilled parent-first (8K, 16K, ..., 192K).
        prefix_keys = [(5000 + p, (p + 1) * 8192) for p in range(24)]
        for k in prefix_keys:
            s, gen, is_dedup = idx0.reserve_write_slot_ex(k)
            assert s is not None and not is_dedup
            ok, _, _ = idx0.finish_write_slot(s, gen, True)
            assert ok

        # Inserting a 25th page forces 1 eviction: must evict page 24 (deepest prefix_end=192K), NOT page 16!
        s_new, gen_new, _ = idx0.reserve_write_slot_ex((99999, 8192))
        assert s_new is not None
        ok_new, _, _ = idx0.finish_write_slot(s_new, gen_new, True)
        assert ok_new

        assert not idx0.is_key_ready(prefix_keys[-1]), "Deepest tail page 24 must be evicted first!"
        assert idx0.ready_prefix_end(prefix_keys) == 23 * 8192, (
            "All 23 shallower ancestor pages must stay contiguous and restorable (zero orphaning)!"
        )
    finally:
        idx0.close()
        idx1.close()


def test_restored_big_page_keeps_l2_eligible_flag(runtime_start_args):
    """Big pages committed from L2 restore must keep _l2_eligible=True for future victim re-spills."""
    from unit_tests.server.test_sprint2_cache_stage2_l2 import _make_real_dsv4_att_state_manager

    att_mgr, _c1, _c2, _swa, _bounded = _make_real_dsv4_att_state_manager(
        device="cpu", token_capacity=4096, big_page_capacity=8, small_page_capacity=4
    )
    radix = HybridAttPagedRadixCache(
        total_token_num=4096,
        rank_in_node=0,
        hash_page_size=128,
        big_page_num=4,
        att_state_manager=att_mgr,
    )
    mems = att_mgr.full_att_allocator.alloc(512)
    big_slot = att_mgr.bounded_att_big_page_allocator.alloc(1)[0]
    key = torch.arange(512, dtype=torch.int64)
    is_dup, child = radix.insert_single_big_page_child(
        parent_node=radix.root_node,
        token_id_key=key,
        token_mem_index_value=mems,
        page_hash=123456,
        big_page_buffer_idx=int(big_slot),
    )
    assert not is_dup
    assert child._l2_eligible is True


def test_dspark_native_fp4_and_humming_fast_decode_opt_in_flags(monkeypatch):
    """Verify LIGHTLLM_DSPARK_MOE_NATIVE_FP4=1 preserves native FP4 even when LIGHTLLM_DSPARK_MOE_B128=1."""
    from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel

    class _DummyQuantCfg:
        def __init__(self, qtype):
            self.quant_type = "fp8w8a8-b32"
            self.quant_cfg = {i: {"fused_moe": qtype} for i in range(43)}

        def get_quant_type(self, layer_idx, name):
            return self.quant_cfg[layer_idx][name]

    def _run_init_quant(native_fp4: str, moe_b128: str):
        monkeypatch.setenv("LIGHTLLM_DSPARK_MOE_NATIVE_FP4", native_fp4)
        monkeypatch.setenv("LIGHTLLM_DSPARK_MOE_B128", moe_b128)
        monkeypatch.setenv("LIGHTLLM_DSPARK_DENSE_B128", "0")

        class _StubModel(DeepseekV4DSparkModel):
            def __init__(self):
                self.config = {
                    "draft_layer_start_id": 40,
                    "n_layer": 3,
                    "compress_ratios": [0] * 43,
                }
                self.args = SimpleNamespace(run_mode="decode", enable_ep_moe=True)
                self.quant_cfg = _DummyQuantCfg(HUMMING_FP4_QUANT_METHOD)

        # Bypass super()._init_quant() by monkeypatching DeepseekV4TpPartModel._init_quant to a no-op.
        from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel

        monkeypatch.setattr(DeepseekV4TpPartModel, "_init_quant", lambda self: None)
        monkeypatch.setattr("lightllm.utils.device_utils.is_sm90_gpu", lambda: True)
        monkeypatch.setattr("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True)
        m = _StubModel()
        m._init_quant()
        return [m.quant_cfg.quant_cfg[i]["fused_moe"] for i in (40, 41, 42)]

    # Opt-in native FP4 overrides LIGHTLLM_DSPARK_MOE_B128=1 and keeps native MXFP4 W4A8!
    assert _run_init_quant("1", "1") == [HUMMING_FP4_QUANT_METHOD] * 3
    # Default (native FP4 OFF) preserves existing LIGHTLLM_DSPARK_MOE_B128=1 upgrade!
    assert _run_init_quant("0", "1") == [STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD] * 3

    # Verify _humming_grouped_decode_gemm uses cached non-Stream-K TuningConfig ONLY when fast_fp4_decode_schedule=True.
    @dataclass(frozen=True)
    class _FakeTuningCfg:
        block_shape: tuple
        use_stream_k: bool = True

    seen = []

    class _FakeGemm:
        def __init__(self, fast: bool):
            self.fast_fp4_decode_schedule = fast
            self.config = SimpleNamespace(num_experts=8, b_dtype="float4e2m1", shape_n=4608, shape_k=5120)
            self.version = "0.1.18"
            self._fast_fp4_decode_tuning_cache = {}

        def _get_fast_fp4_decode_tuning_config(self, device):
            return replace(_FakeTuningCfg(block_shape=(32, 256, 128), use_stream_k=True), use_stream_k=False)

        def _forward(self, inputs, scales, output, offsets, valid_rows, locks, tuning_config=None):
            seen.append(tuning_config)

    dummy = torch.zeros((4, 4))
    _humming_grouped_decode_gemm.fn(_FakeGemm(False), dummy, dummy, dummy, dummy, 8, 64, dummy, run_config=None)
    _humming_grouped_decode_gemm.fn(_FakeGemm(True), dummy, dummy, dummy, dummy, 8, 64, dummy, run_config=None)
    assert seen[0] is None
    assert seen[1] == _FakeTuningCfg(block_shape=(32, 256, 128), use_stream_k=False)
