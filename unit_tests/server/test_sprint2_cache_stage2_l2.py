"""Sprint 2 Stage 2 tests: Zero-IPC length-gated (>=32K) Host-DRAM L2 prefix cache."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import asdict, replace
import json
import threading
from types import SimpleNamespace
import time
from typing import List, Optional, Tuple
import uuid

import pytest
from sortedcontainers import SortedDict
import torch

from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name

from lightllm.common.attention_state.bounded_att import (
    FP8E8M0SlidingWindowConfig,
    FP8E8M0SlidingWindowState,
    WindowCompressorState,
    WindowCompressorStateConfig,
)
from lightllm.common.attention_state.full_att.compressed_att.compressed_att_state import (
    CompressedAttentionConfig,
    CompressedAttentionState,
)
from lightllm.common.kv_cache.host_prefix_l2 import (
    HostPrefixL2Config,
    HostPrefixL2Layout,
    HostPrefixL2Manager,
    HostPrefixL2Store,
    _copy_cpu_tensor,
)
from lightllm.server.multi_level_kv_cache import CacheTier
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.server.router.model_infer.infer_batch import InferenceContext
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend


@pytest.fixture(autouse=True)
def _init_start_args(monkeypatch):
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(asdict(StartArgs(cpu_cache_token_page_size=256, enable_dp_prompt_cache_fetch=False))),
    )
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_l2_{uuid.uuid4().hex[:8]}")
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()
    yield
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()


# ---------------------------------------------------------------------------
# Lightweight allocators & harness helpers (zero global state pollution)
# ---------------------------------------------------------------------------


class _TokenAllocator:
    """Simple free-list token allocator supporting fragmented physical token indices."""

    def __init__(self, size: int, *, reverse_free_order: bool = False) -> None:
        self.size = int(size)
        order = list(range(size - 1, -1, -1)) if reverse_free_order else list(range(size))
        self._free: List[int] = order
        self._allocated: set[int] = set()

    @property
    def can_use_mem_size(self) -> int:
        return len(self._free)

    def alloc(self, n: int) -> Optional[torch.Tensor]:
        if n <= 0:
            return torch.empty((0,), dtype=torch.int64, device="cpu")
        if len(self._free) < n:
            return None
        taken = self._free[:n]
        del self._free[:n]
        for idx in taken:
            assert idx not in self._allocated, f"double alloc of token index {idx}"
            self._allocated.add(idx)
        return torch.tensor(taken, dtype=torch.int64, device="cpu")

    def free(self, idxs: torch.Tensor) -> None:
        if idxs is None or idxs.numel() == 0:
            return
        vals = [int(x) for x in idxs.detach().cpu().tolist()]
        for idx in vals:
            assert idx in self._allocated, f"double/invalid free of token index {idx}"
            self._allocated.remove(idx)
        self._free.extend(vals)


class _SlotAllocator:
    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._free: List[int] = list(range(size))
        self._allocated: set[int] = set()

    @property
    def free_count(self) -> int:
        return len(self._free)

    def alloc(self, n: int) -> Optional[List[int]]:
        if len(self._free) < n:
            return None
        taken = self._free[:n]
        del self._free[:n]
        for s in taken:
            assert s not in self._allocated, f"double alloc of slot {s}"
            self._allocated.add(s)
        return taken

    def free(self, slots: List[int]) -> None:
        for s in slots:
            s_int = int(s)
            assert s_int in self._allocated, f"double/invalid free of slot {s_int}"
            self._allocated.remove(s_int)
        self._free.extend(int(s) for s in slots)


class _DummyTaskStatus:
    def is_not_started(self) -> bool:
        return True

    def is_running(self) -> bool:
        return False


class _DummyFinishStatus:
    def __init__(self, finished: bool = False) -> None:
        self._finished = finished

    def is_finished(self) -> bool:
        return self._finished


class _DummyHashList:
    def __init__(self, hashes: List[int]) -> None:
        self._hashes = list(hashes)

    def get_all(self) -> List[int]:
        return list(self._hashes)


class _DummyPromptIds:
    def __init__(self, arr: List[int]) -> None:
        self.arr = arr


class _DummyTokenIndex:
    def __init__(self) -> None:
        self._mems = torch.empty((0,), dtype=torch.int64, device="cpu")

    def set_mems(self, mems: torch.Tensor) -> None:
        self._mems = mems.clone()

    def get_cpu_token_indexes(self, start: int, end: int) -> torch.Tensor:
        return self._mems[start:end].clone()

    def get_free_token_indexes(self, start: int, end: int) -> torch.Tensor:
        return self._mems[start:end].clone()

    def reset(self) -> None:
        self._mems = torch.empty((0,), dtype=torch.int64, device="cpu")


class _FakeReq:
    def __init__(
        self,
        req_id: int,
        token_ids: List[int],
        block_hashs: List[int],
        *,
        hash_page_size: int,
        big_page_num: int,
        radix_cache: HybridAttPagedRadixCache,
        cur_kv_len: int = 0,
        shared_kv_node=None,
        tail_small_page_buffer_id: Optional[int] = None,
        mm_input_spans: Tuple[Tuple[int, int], ...] = (),
        multimodal_params=None,
        disable_prompt_cache: bool = False,
    ) -> None:
        self.req_id = req_id
        self.req_idx = req_id
        self.dp_rank_in_node = 0
        self.shm_req = SimpleNamespace(
            input_len=len(token_ids),
            shm_prompt_ids=_DummyPromptIds(list(token_ids)),
            hybrid_token_hash_list=_DummyHashList(block_hashs),
            sample_params=SimpleNamespace(disable_prompt_cache=disable_prompt_cache),
            shm_cur_kv_len=cur_kv_len,
            prompt_cache_len=cur_kv_len,
        )
        self.sampling_param = SimpleNamespace(disable_prompt_cache=disable_prompt_cache, shm_param=None)
        self.cache_tiers = (CacheTier.GPU,)
        self.skip_radix_cache = False
        self.filter_mark = False
        self.infer_aborted = False
        self.finish_status = _DummyFinishStatus(False)
        self.wait_pause = False
        self.paused = False
        self._prefill_started = False
        self.cpu_cache_load_task_status = _DummyTaskStatus()
        self.cpu_cache_offload_task_status = _DummyTaskStatus()
        self.mm_input_spans = mm_input_spans
        self.multimodal_params = multimodal_params
        self.cur_kv_len = cur_kv_len
        self.hold_kv_len = cur_kv_len
        self.cur_output_len = 0
        self.shared_kv_node = shared_kv_node
        self.tail_small_page_buffer_id = tail_small_page_buffer_id
        self.hybrid_len_to_big_page_id: SortedDict = SortedDict()
        self.hybrid_cache_len = ((len(token_ids) - 1) // hash_page_size) * hash_page_size
        self.token_index = _DummyTokenIndex()
        self.token_lookback_taken = False
        self._radix_match_epoch = 0
        self._radix_cache = radix_cache
        self._hash_page_size = hash_page_size

    def is_slave_req(self) -> bool:
        return False

    def is_output_constraint_ready(self) -> bool:
        return True

    def get_cur_total_len(self) -> int:
        return self.shm_req.input_len + self.cur_output_len

    def get_input_token_ids(self) -> List[int]:
        return self.shm_req.shm_prompt_ids.arr

    def _hybrid_match_radix_cache(self) -> None:
        block_hashs = self.shm_req.hybrid_token_hash_list.get_all()
        match_tokens = min(len(block_hashs) * self._hash_page_size, self.shm_req.input_len - 1)
        match_tokens = max(0, match_tokens) // self._hash_page_size * self._hash_page_size
        if match_tokens <= 0:
            return
        key = torch.tensor(self.shm_req.shm_prompt_ids.arr[:match_tokens], dtype=torch.int64, device="cpu")
        node, matched_len, mems = self._radix_cache.match_prefix(
            key,
            block_hashs=block_hashs[: match_tokens // self._hash_page_size],
            update_refs=True,
            return_mem_indexes=True,
            mm_input_spans=self.mm_input_spans,
        )
        if node is not None and matched_len > 0:
            self.shared_kv_node = node
            self.cur_kv_len = int(matched_len)
            self.hold_kv_len = int(matched_len)
            self.token_index.set_mems(mems)
            self.shm_req.shm_cur_kv_len = self.cur_kv_len
            self.shm_req.prompt_cache_len = self.cur_kv_len

    def prefill_need_token_num(self, is_chuncked_prefill: bool = True) -> Tuple[int, int]:
        rem = self.shm_req.input_len - self.cur_kv_len
        return rem, rem

    def alloc_kv_mem(self, alloc_token_num: int) -> None:
        self.hold_kv_len += alloc_token_num


def _make_hashes(seed: int, num_small_pages: int) -> List[int]:
    # Deterministic cumulative-style distinct hashes per sequence seed.
    return [(seed * 1_000_003 + i * 7_919 + 17) for i in range(num_small_pages)]


def _make_real_dsv4_att_state_manager(
    *,
    token_capacity: int,
    big_page_capacity: int,
    small_page_capacity: int = 8,
    device: str = "cuda",
    page_size: int = 256,
    include_nonzero_compressor: bool = False,
):
    """Build real DeepSeek V4.1 states (C1 + C2 + SWA + zero-byte WindowCompressor)."""
    c1_cfg = CompressedAttentionConfig(
        logical_layer_groups=((1,),),
        compress_ratio=4,
        kv_dim=512,
        rope_dim=64,
        block_token_size=16,
        indexer_dim=128,
    )
    c2_cfg = CompressedAttentionConfig(
        logical_layer_groups=((2,),),
        compress_ratio=128,
        kv_dim=512,
        rope_dim=64,
        block_token_size=128,
        indexer_dim=0,
    )
    c1 = CompressedAttentionState(layout_config=c1_cfg, page_size=page_size, device=device)
    c1.state_name = "compressed_c1"
    c1.allocate_storage(token_capacity=token_capacity)
    c2 = CompressedAttentionState(layout_config=c2_cfg, page_size=page_size, device=device)
    c2.state_name = "compressed_c2"
    c2.allocate_storage(token_capacity=token_capacity)

    swa = FP8E8M0SlidingWindowState(
        config=FP8E8M0SlidingWindowConfig(logical_layer_ids=(0, 1), window_size=128, kv_dim=512, rope_dim=64),
        request_capacity=4,
        mtp_step=0,
        device=device,
    )
    swa.state_name = "fp8_e8m0_swa"
    swa.initialize_page_pools(
        big_page_capacity=big_page_capacity,
        small_page_capacity=small_page_capacity,
        device="cpu",
        pin_memory=(device == "cuda"),
    )

    zero_comp = WindowCompressorState(
        config=WindowCompressorStateConfig(
            logical_layer_ids=(0,),
            window_size=2,
            compress_stride=2,
            candidate_dim=64,
            target="kv",
        ),
        request_capacity=4,
        mtp_step=0,
        device=device,
    )
    zero_comp.state_name = "window_comp_zero"
    zero_comp.initialize_page_pools(big_page_capacity=big_page_capacity, device="cpu", pin_memory=False)

    bounded = [swa, zero_comp]
    if include_nonzero_compressor:
        nz_comp = WindowCompressorState(
            config=WindowCompressorStateConfig(
                logical_layer_ids=(1,),
                window_size=8,
                compress_stride=4,
                candidate_dim=64,
                target="kv",
            ),
            request_capacity=4,
            mtp_step=0,
            device=device,
        )
        nz_comp.state_name = "window_comp_w8_s4"
        nz_comp.initialize_page_pools(
            big_page_capacity=big_page_capacity,
            small_page_capacity=small_page_capacity,
            device="cpu",
            pin_memory=(device == "cuda"),
        )
        bounded.append(nz_comp)

    full_alloc = _TokenAllocator(token_capacity)
    big_alloc = _SlotAllocator(big_page_capacity)
    small_alloc = _SlotAllocator(small_page_capacity)

    att_mgr = SimpleNamespace(
        full_att_allocator=full_alloc,
        bounded_att_big_page_allocator=big_alloc,
        bounded_att_small_page_allocator=small_alloc,
        get_full_attention_states=lambda: (c1, c2),
        get_bounded_attention_states=lambda: tuple(bounded),
    )
    return att_mgr, c1, c2, swa, bounded


def _make_harness(
    *,
    hash_page_size: int = 128,
    big_page_num: int = 4,  # big_page_tokens = 512 (fast & exercises real C1/C2 block alignment 128!)
    token_capacity: int = 8192,
    big_page_capacity: int = 16,
    device: str = "cuda",
    config: Optional[HostPrefixL2Config] = None,
    include_nonzero_compressor: bool = False,
):
    big_page_tokens = hash_page_size * big_page_num
    att_mgr, c1, c2, swa, bounded = _make_real_dsv4_att_state_manager(
        token_capacity=token_capacity,
        big_page_capacity=big_page_capacity,
        device=device,
        page_size=hash_page_size,
        include_nonzero_compressor=include_nonzero_compressor,
    )
    radix = HybridAttPagedRadixCache(
        total_token_num=token_capacity,
        rank_in_node=0,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        att_state_manager=att_mgr,
        hot_pin_min_hits=0,
        hot_pin_max_fraction=0.0,
    )
    args = SimpleNamespace(
        run_mode="prefill",
        linear_att_hash_page_size=hash_page_size,
        linear_att_page_block_num=big_page_num,
        page_size=hash_page_size,
        enable_cpu_cache=False,
        enable_prompt_logprobs=False,
        enable_return_routed_experts=False,
        cpu_cache_token_page_size=256,  # Intentionally != big_page_tokens!
    )
    backend = SimpleNamespace(
        args=args,
        dp_world_size=1,
        is_hybrid_att_model=True,
        radix_cache=radix,
        model=SimpleNamespace(att_state_manager=att_mgr),
        host_prefix_l2=None,
    )
    cfg = config or HostPrefixL2Config(
        enabled=True,
        min_tokens=big_page_tokens * 4,  # 4 big pages gate
        min_restore_tokens=big_page_tokens,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=16,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=big_page_tokens * 16,
        spill_headroom_tokens=big_page_tokens,
        restore_headroom_tokens=big_page_tokens,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    l2 = HostPrefixL2Manager.maybe_create(backend, config=cfg)
    assert l2 is not None
    backend.host_prefix_l2 = l2

    overlap_stream = torch.cuda.Stream() if device == "cuda" else None

    ctx = SimpleNamespace(
        radix_cache=radix,
        att_state_manager=att_mgr,
        args=args,
        backend=backend,
        is_hybrid_att_model=True,
        radix_cache_insert_epoch=0,
        requests_mapping={},
        infer_req_ids=[],
        get_overlap_stream=lambda: overlap_stream,
        get_can_alloc_token_num=lambda: (
            att_mgr.full_att_allocator.can_use_mem_size
            + int(radix.get_tree_total_tokens_num() - radix.get_refed_tokens_num())
        ),
    )
    return SimpleNamespace(
        backend=backend,
        ctx=ctx,
        l2=l2,
        radix=radix,
        att_mgr=att_mgr,
        c1=c1,
        c2=c2,
        swa=swa,
        bounded=bounded,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        big_page_tokens=big_page_tokens,
    )


def _poll_until_idle(l2: HostPrefixL2Manager, ctx, timeout_s: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_s
    total_committed = 0
    while time.monotonic() < deadline:
        total_committed += l2.poll_transfers(ctx)
        if not l2._inflight_spills and not l2._inflight_restores and not l2.radix_cache._l2_spill_candidates:
            return total_committed
        time.sleep(0.001)
    raise AssertionError(
        f"L2 did not drain within {timeout_s}s: spills={len(l2._inflight_spills)} "
        f"restores={len(l2._inflight_restores)} queue={len(l2.radix_cache._l2_spill_candidates)}"
    )


def _insert_filled_pages(
    h,
    *,
    num_big_pages: int,
    seed: int,
    l2_eligible: bool = True,
    fragmented: bool = True,
):
    """Allocate KV + big-page slots, write deterministic patterns, and insert into radix_cache."""
    total_tokens = num_big_pages * h.big_page_tokens
    mems = h.att_mgr.full_att_allocator.alloc(total_tokens)
    assert mems is not None
    if fragmented and total_tokens >= 256:
        # Shuffle 128-token blocks (preserves C1/C2 compressed block_token_size=128 alignment!)
        blocks = mems.view(-1, 128)
        perm = torch.arange(blocks.shape[0] - 1, -1, -1, dtype=torch.int64)
        mems = blocks[perm].reshape(-1).contiguous()

    big_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(num_big_pages)
    assert big_slots is not None

    gen = torch.Generator(device="cpu").manual_seed(seed)
    c1_ref = torch.randint(0, 256, (1, total_tokens, 1, h.c1.config.token_slot_bytes), dtype=torch.uint8, generator=gen)
    c2_ref = torch.randint(0, 256, (1, total_tokens, 1, h.c2.config.token_slot_bytes), dtype=torch.uint8, generator=gen)

    idx_dev = mems.to(device=h.c1.storage.device)
    h.c1.storage[:, idx_dev] = c1_ref.to(device=h.c1.storage.device)
    h.c2.storage[:, idx_dev] = c2_ref.to(device=h.c2.storage.device)
    if h.c1.storage.is_cuda:
        torch.cuda.synchronize()

    swa_refs = []
    len_to_big = SortedDict()
    for p_idx, slot in enumerate(big_slots):
        pat = torch.randint(0, 256, h.swa.big_pages_pool.buffer.shape[1:], dtype=torch.uint8, generator=gen)
        h.swa.big_pages_pool.buffer[slot].copy_(pat)
        swa_refs.append(pat)
        len_to_big[(p_idx + 1) * h.big_page_tokens] = slot

    token_ids = [seed * 1000 + i for i in range(total_tokens)]
    hashes = _make_hashes(seed, num_big_pages * h.big_page_num)
    key = torch.tensor(token_ids, dtype=torch.int64, device="cpu")
    prefix_len, leaf = h.radix.insert(
        key,
        mems,
        block_hashs=hashes,
        block_state_idxs=[None] * len(hashes),
        len_to_big_page_id=len_to_big,
        l2_eligible=l2_eligible,
    )
    return SimpleNamespace(
        token_ids=token_ids,
        hashes=hashes,
        mems=mems,
        big_slots=big_slots,
        c1_ref=c1_ref,
        c2_ref=c2_ref,
        swa_refs=swa_refs,
        prefix_len=prefix_len,
        leaf=leaf,
    )


# ---------------------------------------------------------------------------
# 1. Layout & Fail-Closed Guards
# ---------------------------------------------------------------------------


def test_l2_pressure_configuration(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "1")
    for suffix in (
        "HUGEPAGE",
        "SPILL_START_FREE_FRAC",
        "MAX_SPILLS_PER_STEP",
        "MAX_RESTORES_PER_STEP",
        "MAX_SPILL_SCAN_PER_STEP",
    ):
        monkeypatch.delenv(f"LIGHTLLM_HOST_PREFIX_L2_{suffix}", raising=False)
    cfg = HostPrefixL2Config.from_env()
    assert (cfg.advise_hugepage, cfg.spill_start_free_frac) == (False, 0.25)
    assert (cfg.max_spills_per_step, cfg.max_restores_per_step, cfg.max_spill_scan_per_step) == (1, 1, 32)
    # Empty strings fall back cleanly to defaults.
    for suffix in ("SPILL_START_FREE_FRAC", "MAX_SPILLS_PER_STEP", "MAX_RESTORES_PER_STEP", "MAX_SPILL_SCAN_PER_STEP"):
        monkeypatch.setenv(f"LIGHTLLM_HOST_PREFIX_L2_{suffix}", "")
    cfg_empty = HostPrefixL2Config.from_env()
    assert (cfg_empty.spill_start_free_frac, cfg_empty.max_spills_per_step, cfg_empty.max_restores_per_step) == (
        0.25,
        1,
        1,
    )
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_HUGEPAGE", "1")
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_MAX_SPILLS_PER_STEP", "3")
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_MAX_RESTORES_PER_STEP", "2")
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_MAX_SPILL_SCAN_PER_STEP", "16")
    cfg = HostPrefixL2Config.from_env()
    assert (cfg.advise_hugepage, cfg.max_spills_per_step, cfg.max_restores_per_step, cfg.max_spill_scan_per_step) == (
        True,
        3,
        2,
        16,
    )
    for invalid in ("nan", "-0.01", "1.01"):
        monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_START_FREE_FRAC", invalid)
        with pytest.raises(ValueError, match="spill_start_free_frac"):
            HostPrefixL2Config.from_env()


def test_l2_copy_handles_overlap_strides_and_size_mismatch():
    values = torch.arange(8)
    _copy_cpu_tensor(values[1:], values[:-1])
    assert values.tolist() == [0, 0, 1, 2, 3, 4, 5, 6]
    _copy_cpu_tensor(values[::2], torch.tensor([4, 3, 2, 1]))
    assert values.tolist() == [4, 0, 3, 2, 2, 4, 1, 6]
    with pytest.raises(ValueError):
        _copy_cpu_tensor(values[1:], values)


def test_l2_ready_hint_tracks_pin_evict_flush_and_failed_write():
    cfg = HostPrefixL2Config(max_pages_override=1)
    store = HostPrefixL2Store(HostPrefixL2Layout(2, 16, (), ()), cfg, use_cuda_pin=False)
    slot, gen = store.reserve_write_slot((1, 2))
    assert not store.has_ready_entries()
    store.finish_write_slot(slot, gen, True)
    assert store.has_ready_entries()
    assert store.lookup_and_pin_prefix([(1, 2)])
    assert store.reserve_write_slot((2, 4)) is None
    store.unpin_read_slot(slot)
    slot, gen = store.reserve_write_slot((2, 4))
    assert not store.has_ready_entries()
    store.invalidate_all()
    store.finish_write_slot(slot, gen, True)
    assert not store.has_ready_entries()
    slot, gen = store.reserve_write_slot((3, 6))
    store.finish_write_slot(slot, gen, False)
    assert not store.has_ready_entries()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA spill scheduling")
@pytest.mark.parametrize("pressure", ["kv", "big"])
def test_pressure_gate_stale_scan_and_slot_staging(pressure, monkeypatch):
    h = _make_harness(device="cuda")
    try:
        h.l2.config = replace(h.l2.config, spill_start_free_frac=0.25)
        _insert_filled_pages(h, num_big_pages=2, seed=718)
        queue = h.radix._l2_spill_candidates
        with monkeypatch.context() as patch:
            patch.setattr(h.ctx, "get_overlap_stream", lambda: pytest.fail("idle poll touched CUDA"))
            patch.setattr(h.l2.store, "_lock", None)
            assert h.l2.poll_transfers(h.ctx) == 0
            patch.setattr(h.l2, "_op_lock", None)
            assert h.l2.maybe_start_restores([object()], h.ctx) == 0
        assert len(queue) == 2 and all(node._l2_pending for node in queue)
        if pressure == "kv":
            h.att_mgr.full_att_allocator.alloc(10 * h.big_page_tokens)
        else:
            h.att_mgr.bounded_att_big_page_allocator.alloc(10)
        queue.extend([None] * 32)
        h.l2.poll_transfers(h.ctx)
        assert len(queue) == 2 and not h.l2._inflight_spills
        h.l2.poll_transfers(h.ctx)
        assert len(queue) == len(h.l2._inflight_spills) == 1
        assert h.l2._ring_idx_cpu.is_pinned()
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 2
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA detached restores")
def test_step_limits_for_independent_spills_and_restores():
    h = _make_harness(device="cuda")
    try:
        h.l2.config = replace(h.l2.config, min_tokens=512, max_spills_per_step=2)
        records = [_insert_filled_pages(h, num_big_pages=1, seed=seed) for seed in (101, 202, 303)]
        h.l2.poll_transfers(h.ctx)
        assert len(h.l2._inflight_spills) == 2 and len(h.radix._l2_spill_candidates) == 1
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        requests = [
            _FakeReq(index, rec.token_ids + [0], rec.hashes, hash_page_size=h.hash_page_size,
                     big_page_num=h.big_page_num, radix_cache=h.radix)
            for index, rec in enumerate(records, 1)
        ]
        h.ctx.requests_mapping = {req.req_id: req for req in requests}
        assert h.l2.maybe_start_restores(requests, h.ctx) == 1
        assert len(h.l2._inflight_restores) == 1
        assert h.l2.maybe_start_restores(requests, h.ctx) == 1
        assert _poll_until_idle(h.l2, h.ctx) == 2 * h.big_page_tokens
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA async index staging")
def test_64k_index_upload_returns_while_overlap_stream_is_busy():
    h = _make_harness(device="cuda", hash_page_size=128, big_page_num=64, token_capacity=8192, big_page_capacity=1)
    try:
        source = torch.arange(8192, dtype=torch.int64, device="cpu")
        overlap = h.ctx.get_overlap_stream()
        for slot, stream in enumerate((h.l2._h2d_stream, h.l2._d2h_stream)):
            with torch.cuda.stream(stream):
                h.l2._stage_indices(slot, source)
            stream.synchronize()
            with torch.cuda.stream(overlap):
                torch.cuda._sleep(400_000_000)
                pending = overlap.record_event()
            with torch.cuda.stream(stream):
                stream.wait_event(pending)
                indices = h.l2._stage_indices(slot, source)
            assert not pending.query()
            assert indices.data_ptr() == h.l2._ring_idx_gpu[slot].data_ptr()
            stream.synchronize()
            assert torch.equal(indices.cpu(), source)
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scheduler_latency_sub_half_ms_during_active_16mib_background_slab_memcpy():
    """Prove scheduler-thread poll/probe stays <0.5ms while worker runs active 16 MiB slab memcpy."""
    h = _make_harness(device="cuda")
    stop_ev = threading.Event()
    try:
        # Allocate real 16 MiB (763B big-page scale) slab & staging tensors on CPU.
        page_bytes = 16 * 1024 * 1024
        big_src = torch.randint(0, 256, (page_bytes,), dtype=torch.uint8)
        big_dst = torch.empty((page_bytes,), dtype=torch.uint8)

        started_ev = threading.Event()
        copies_done = [0]

        def _active_slab_memcpy_worker() -> None:
            started_ev.set()
            while not stop_ev.is_set():
                _copy_cpu_tensor(big_dst, big_src)
                copies_done[0] += 1

        # Attach a real inflight spill waiting on this background worker future so poll_transfers()
        # exercises the active _poll_spills() path concurrently with 16 MiB memcpy!
        ring_slot = h.l2.store.acquire_ring_slot()
        assert ring_slot is not None
        reserved = h.l2.store.reserve_write_slot((777777, h.big_page_tokens))
        assert reserved is not None
        slab_slot, gen = reserved
        from lightllm.common.kv_cache.host_prefix_l2 import _InflightSpill

        fut = h.l2._executor.submit(_active_slab_memcpy_worker)
        assert started_ev.wait(timeout=2.0)
        # Wait until at least 2 real 16 MiB copies have completed so we know memcpy is hot.
        deadline = time.monotonic() + 2.0
        while copies_done[0] < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert copies_done[0] >= 2

        sp = _InflightSpill(
            node=h.radix.root_node,
            key=(777777, h.big_page_tokens),
            slab_slot=slab_slot,
            ring_slot=ring_slot,
            generation=gen,
            d2h_event=None,
            cpu_future=fut,
            hbm_ref_released=True,
        )
        h.l2._inflight_spills.append(sp)

        # Warm up 1 poll, then measure 20 consecutive scheduler polls while 16 MiB memcpy runs continuously.
        h.l2.poll_transfers(h.ctx)
        h.l2.maybe_start_restores([], h.ctx)
        latencies_ms: List[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            h.l2.poll_transfers(h.ctx)
            h.l2.maybe_start_restores([], h.ctx)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        stop_ev.set()
        _poll_until_idle(h.l2, h.ctx)
        assert torch.equal(big_dst, big_src)
        assert max(latencies_ms) < 0.5, f"Scheduler poll latency exceeded 0.5ms during 16MiB memcpy: {latencies_ms}"
    finally:
        stop_ev.set()
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_short_requests_do_not_hide_long_request_from_l2_restore():
    """A burst of >32 short (<min_tokens) requests must never mask an eligible >=min_tokens L2 hit."""
    h = _make_harness(device="cuda")
    try:
        rec = _insert_filled_pages(h, num_big_pages=4, seed=719, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 4
        h.radix.clear_tree_nodes()

        short_reqs = [
            _FakeReq(
                req_id=2000 + i,
                token_ids=[i] * (h.big_page_tokens + 1),
                block_hashs=_make_hashes(2000 + i, h.big_page_num),
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(50)
        ]
        long_req = _FakeReq(
            req_id=3000,
            token_ids=rec.token_ids + [99],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        all_reqs = short_reqs + [long_req]
        h.ctx.requests_mapping = {r.req_id: r for r in all_reqs}

        assert h.l2.maybe_start_restores(all_reqs, h.ctx) == 1
        assert h.l2.is_req_waiting_restore(3000, time.monotonic())
        assert _poll_until_idle(h.l2, h.ctx) == 4 * h.big_page_tokens
        h.radix.clear_tree_nodes()
    finally:
        h.l2.close()


def test_layout_build_and_fail_closed_guards(monkeypatch):
    h = _make_harness(device="cpu", include_nonzero_compressor=True)
    try:
        # Layout succeeded with C1 + C2 + SWA + zero-byte WindowCompressor + nonzero WindowCompressor
        # even though args.cpu_cache_token_page_size (256) != big_page_tokens (512)!
        assert len(h.l2.layout.full_layouts) == 2
        assert len(h.l2.layout.bounded_specs) == 2  # SWA + nonzero compressor (zero-byte skipped cleanly)
        assert h.l2.layout.page_tokens == h.big_page_tokens

        cfg_on = HostPrefixL2Config(enabled=True, max_pages_override=4, advise_hugepage=False)
        # Disabled by default
        assert HostPrefixL2Manager.maybe_create(h.backend, config=HostPrefixL2Config(enabled=False)) is None
        # Decode mode unsupported
        h.backend.args.run_mode = "decode"
        assert HostPrefixL2Manager.maybe_create(h.backend, config=cfg_on) is None
        h.backend.args.run_mode = "prefill"
        # TP > 1 (dp_world_size > 1) unsupported in v1
        monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")
        h.backend.dp_world_size = 2
        assert HostPrefixL2Manager.maybe_create(h.backend, config=cfg_on) is None
        h.backend.dp_world_size = 1
        # enable_cpu_cache incompatible
        h.backend.args.enable_cpu_cache = True
        assert HostPrefixL2Manager.maybe_create(h.backend, config=cfg_on) is None
        h.backend.args.enable_cpu_cache = False
        # prompt_logprobs / routed_experts capture incompatible
        h.backend.args.enable_prompt_logprobs = True
        assert HostPrefixL2Manager.maybe_create(h.backend, config=cfg_on) is None
        h.backend.args.enable_prompt_logprobs = False
        h.backend.args.enable_return_routed_experts = True
        assert HostPrefixL2Manager.maybe_create(h.backend, config=cfg_on) is None
        h.backend.args.enable_return_routed_experts = False
        # Non-hybrid model unsupported
        h.backend.is_hybrid_att_model = False
        assert HostPrefixL2Manager.maybe_create(h.backend, config=cfg_on) is None
        h.backend.is_hybrid_att_model = True

        # Unknown full state without _get_transfer_regions fails closed cleanly
        bad_mgr = SimpleNamespace(
            get_full_attention_states=lambda: (SimpleNamespace(state_name="unknown_full"),),
            get_bounded_attention_states=lambda: (),
        )
        with pytest.raises(ValueError, match="explicit page_tokens"):
            HostPrefixL2Layout.build(bad_mgr, page_tokens=512)
    finally:
        h.l2.close()


# ---------------------------------------------------------------------------
# 2. Real CUDA Byte-Exact Round-Trip (C1 + C2 + SWA) with Fragmented Indices
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real Triton packed KV round-trip")
def test_cuda_byte_exact_roundtrip_fragmented_pages():
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, include_nonzero_compressor=True)
    try:
        num_pages = 4  # 2048 tokens == min_tokens
        rec = _insert_filled_pages(h, num_big_pages=num_pages, seed=42, l2_eligible=True, fragmented=True)
        # Also populate non-zero WindowCompressorState big_pages_pool and verify bit-exact roundtrip!
        nz_comp = h.bounded[2]
        nz_gen = torch.Generator(device="cpu").manual_seed(4242)
        nz_refs = []
        for slot in rec.big_slots:
            pat = torch.randn(nz_comp.big_pages_pool.buffer.shape[1:], dtype=torch.float32, generator=nz_gen)
            nz_comp.big_pages_pool.buffer[slot].copy_(pat)
            nz_refs.append(pat)

        # Drain all 4 proactive spills into L2 slab.
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == num_pages
        assert h.radix.get_refed_tokens_num() == 0
        assert h.l2.store.free_ring_slot_count == h.l2.config.ring_slots

        # Evict 100% of HBM radix cache & poison GPU KV + SWA + compressor pools to prove data truly came from L2!
        h.radix.clear_tree_nodes()
        assert h.radix.get_tree_total_tokens_num() == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        h.c1.storage.fill_(0xAA)
        h.c2.storage.fill_(0x55)
        h.swa.big_pages_pool.buffer.fill_(0x33)
        nz_comp.big_pages_pool.buffer.fill_(-999.0)
        torch.cuda.synchronize()

        # Allocate a dummy 256-token offset so restored pages land on DIFFERENT physical GPU indices!
        shift_dummy = h.att_mgr.full_att_allocator.alloc(256)
        assert shift_dummy is not None

        # Cold incoming request (>= min_tokens + 1 so last token excluded leaves all 4 big pages matchable).
        req_tokens = rec.token_ids + [999999]
        req = _FakeReq(
            req_id=101,
            token_ids=req_tokens,
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[req.req_id] = req

        started = h.l2.maybe_start_restores([req], h.ctx)
        assert started == 1
        assert h.l2.is_req_waiting_restore(req.req_id, time.monotonic())

        committed = _poll_until_idle(h.l2, h.ctx)
        assert committed == num_pages * h.big_page_tokens
        assert not h.l2.is_req_waiting_restore(req.req_id, time.monotonic())
        assert h.l2.restores_completed == 1
        assert h.ctx.radix_cache_insert_epoch == 1

        # Match restored prefix from radix_cache and verify BIT-FOR-BIT equality on C1, C2, SWA, and compressor!
        node, matched_len, restored_mems = h.radix.match_prefix(
            torch.tensor(rec.token_ids, dtype=torch.int64, device="cpu"),
            block_hashs=rec.hashes,
            update_refs=True,
            return_mem_indexes=True,
        )
        assert node is not None and matched_len == num_pages * h.big_page_tokens
        torch.cuda.synchronize()
        idx_dev = restored_mems.to(device="cuda")
        assert torch.equal(h.c1.storage[:, idx_dev].cpu(), rec.c1_ref)
        assert torch.equal(h.c2.storage[:, idx_dev].cpu(), rec.c2_ref)

        restored_big_slots = h.radix.get_big_page_ids_by_node(node)
        assert len(restored_big_slots) == num_pages
        for p_idx, slot in enumerate(restored_big_slots):
            assert torch.equal(h.swa.big_pages_pool.buffer[slot], rec.swa_refs[p_idx])
            assert torch.equal(nz_comp.big_pages_pool.buffer[slot], nz_refs[p_idx])

        # Clean up refs & verify zero allocator/ring/pin leaks.
        h.radix.dec_node_ref_counter(node)
        h.att_mgr.full_att_allocator.free(shift_dummy)
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.radix.get_refed_tokens_num() == 0
        assert h.l2.store.free_ring_slot_count == h.l2.config.ring_slots
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


# ---------------------------------------------------------------------------
# 3. Partial HBM Extension, Pre-Existing Ancestor Spill, Small-Tail Bypass, Missing Middle Page
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_partial_hbm_extension_ancestor_spill_small_tail_and_gap():
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16)
    try:
        # Step A: Short request (< min_tokens) inserts pages 0..1 with l2_eligible=False.
        short_rec = _insert_filled_pages(h, num_big_pages=2, seed=77, l2_eligible=False, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 0

        # Step B: Long request (>= min_tokens) shares pages 0..1 and extends to pages 0..5 with l2_eligible=True.
        # Verify BOTH pre-existing ancestors (0..1) and new pages (2..5) spill to L2 so cold 6-page reqs hit page 0!
        ext_mems = h.att_mgr.full_att_allocator.alloc(4 * h.big_page_tokens)
        ext_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(4)
        assert ext_mems is not None and ext_slots is not None
        full_tokens = short_rec.token_ids + [770000 + i for i in range(4 * h.big_page_tokens)]
        full_hashes = _make_hashes(77, 6 * h.big_page_num)
        full_mems = torch.cat([short_rec.mems, ext_mems], dim=0)
        len_to_big = SortedDict()
        for idx, slot in enumerate(ext_slots, start=2):
            len_to_big[(idx + 1) * h.big_page_tokens] = slot
        # Provide dummy slots for pages 0..1 (insert will pop & free duplicates immediately)
        dup_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(2)
        len_to_big[1 * h.big_page_tokens] = dup_slots[0]
        len_to_big[2 * h.big_page_tokens] = dup_slots[1]

        prefix_len, _ = h.radix.insert(
            torch.tensor(full_tokens, dtype=torch.int64, device="cpu"),
            full_mems,
            block_hashs=full_hashes,
            block_state_idxs=[None] * len(full_hashes),
            len_to_big_page_id=len_to_big,
            l2_eligible=True,
        )
        assert prefix_len == 2 * h.big_page_tokens
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 6

        # Step C: Evict pages 2..5 from HBM while keeping pages 0..1 pinned by an incoming request.
        node_2p, matched_2p, _ = h.radix.match_prefix(
            torch.tensor(short_rec.token_ids, dtype=torch.int64, device="cpu"),
            block_hashs=short_rec.hashes,
            update_refs=True,
            return_mem_indexes=False,
        )
        assert node_2p is not None and matched_2p == 2 * h.big_page_tokens
        # Evict the unreferenced tail [2..5]
        h.radix.free_radix_cache_to_get_enough_token(8192 - 2 * h.big_page_tokens)
        assert h.radix.get_tree_total_tokens_num() == 2 * h.big_page_tokens

        # Small-tail request MUST be bypassed untouched!
        small_req = _FakeReq(
            req_id=201,
            token_ids=full_tokens + [1],
            block_hashs=full_hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            cur_kv_len=2 * h.big_page_tokens + h.hash_page_size,
            shared_kv_node=node_2p,
            tail_small_page_buffer_id=0,
        )
        h.ctx.requests_mapping[small_req.req_id] = small_req
        assert h.l2.maybe_start_restores([small_req], h.ctx) == 0

        # Clean big-page hit request extends 2 pages -> 6 pages via L2!
        ext_req = _FakeReq(
            req_id=202,
            token_ids=full_tokens + [1],
            block_hashs=full_hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            cur_kv_len=2 * h.big_page_tokens,
            shared_kv_node=node_2p,
        )
        h.ctx.requests_mapping[ext_req.req_id] = ext_req
        assert h.l2.maybe_start_restores([ext_req], h.ctx) == 1
        committed = _poll_until_idle(h.l2, h.ctx)
        assert committed == 4 * h.big_page_tokens
        assert h.radix.get_tree_total_tokens_num() == 6 * h.big_page_tokens

        # Release ref & clear HBM, then delete middle page 2 from L2 index to verify gap stops cleanly!
        h.radix.dec_node_ref_counter(node_2p)
        h.radix.clear_tree_nodes()
        gap_key = (full_hashes[3 * h.big_page_num - 1], 3 * h.big_page_tokens)
        with h.l2.store._lock:
            slot_to_drop = h.l2.store._index.pop(gap_key)
            meta = h.l2.store._slots[slot_to_drop]
            meta.key = None
            meta.ready = False
            h.l2.store._free_slab_slots.append(slot_to_drop)

        cold_gap_req = _FakeReq(
            req_id=203,
            token_ids=full_tokens + [1],
            block_hashs=full_hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[cold_gap_req.req_id] = cold_gap_req
        assert h.l2.maybe_start_restores([cold_gap_req], h.ctx) == 1
        committed_gap = _poll_until_idle(h.l2, h.ctx)
        assert committed_gap == 2 * h.big_page_tokens  # Stopped cleanly before missing page 2!

        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


# ---------------------------------------------------------------------------
# 4. Ring Saturation (2 slots, 6 pages), Pinned Slab Protection, Concurrent Dedup & Coalescing
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ring_saturation_pinned_slab_protection_and_concurrent_dedup():
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=6,  # Exact slab size == 6 pages to stress pin protection!
        ring_slots=2,          # 2-slot ring streaming 6 pages!
        max_pages_per_restore=6,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=6, seed=303, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 6

        h.radix.clear_tree_nodes()

        # Two cold requests arrive simultaneously for the same 6-page L2 prefix:
        # Must coalesce onto ONE detached restore tx!
        req_a = _FakeReq(
            req_id=301,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_b = _FakeReq(
            req_id=302,
            token_ids=rec.token_ids + [2],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[301] = req_a
        h.ctx.requests_mapping[302] = req_b

        started = h.l2.maybe_start_restores([req_a, req_b], h.ctx)
        assert started == 1
        assert len(h.l2._inflight_restores) == 1
        assert h.l2.is_req_waiting_restore(301, time.monotonic())
        assert h.l2.is_req_waiting_restore(302, time.monotonic())

        # While all 6 slab slots are pinned by the active restore, attempting to reserve a new
        # slab slot MUST fail (return None) rather than evicting a pinned slot!
        assert h.l2.store.reserve_write_slot((99999999, 512)) is None

        # Simulate a concurrent leader publishing pages 0..1 into HBM BEFORE the L2 restore commits!
        leader_mems = h.att_mgr.full_att_allocator.alloc(2 * h.big_page_tokens)
        leader_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(2)
        assert leader_mems is not None and leader_slots is not None
        h.radix.insert(
            torch.tensor(rec.token_ids[: 2 * h.big_page_tokens], dtype=torch.int64, device="cpu"),
            leader_mems,
            block_hashs=rec.hashes[: 2 * h.big_page_num],
            block_state_idxs=[None] * (2 * h.big_page_num),
            len_to_big_page_id=SortedDict(
                {h.big_page_tokens: leader_slots[0], 2 * h.big_page_tokens: leader_slots[1]}
            ),
            l2_eligible=False,
        )

        # Drain restore: must deduplicate pages 0..1 (freeing redundant KV & big_page_slots) and add pages 2..5!
        committed = _poll_until_idle(h.l2, h.ctx)
        assert committed == 4 * h.big_page_tokens
        assert not h.l2.is_req_waiting_restore(301, time.monotonic())
        assert not h.l2.is_req_waiting_restore(302, time.monotonic())
        assert h.radix.get_tree_total_tokens_num() == 6 * h.big_page_tokens

        # Now all 6 slab slots are unpinned -> new write can evict oldest LRU cleanly!
        res = h.l2.store.reserve_write_slot((88888888, 512))
        assert res is not None
        h.l2.store.finish_write_slot(res[0], res[1], success=True)

        # Zero leaks after clearing tree.
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


# ---------------------------------------------------------------------------
# 5. Headroom Spill Drop, Abort During Restore, flush_cache Drain, Length Gate, End-to-End Scheduler
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_spill_headroom_drop_abort_drain_and_flush_cache():
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=8,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 4,
        spill_headroom_tokens=4096,  # High headroom to trigger drop when memory is tight!
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=6144, big_page_capacity=12, config=cfg)
    try:
        # Hold 3072 tokens outside radix so can_alloc == 3072 < spill_headroom_tokens (4096).
        pressure_hold = h.att_mgr.full_att_allocator.alloc(3072)
        assert pressure_hold is not None
        rec = _insert_filled_pages(h, num_big_pages=4, seed=505, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 0
        assert h.l2.spills_dropped == 4

        # Release pressure -> re-inserting eligible prefix retries cleanly (epoch reset worked!).
        h.att_mgr.full_att_allocator.free(pressure_hold)
        dup_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(4)
        h.radix.insert(
            torch.tensor(rec.token_ids, dtype=torch.int64, device="cpu"),
            rec.mems,
            block_hashs=rec.hashes,
            block_state_idxs=[None] * len(rec.hashes),
            len_to_big_page_id=SortedDict({(i + 1) * h.big_page_tokens: dup_slots[i] for i in range(4)}),
            l2_eligible=True,
        )
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 4

        # Clear HBM and test request abort mid-restore -> async drain frees 100% of resources!
        h.radix.clear_tree_nodes()
        req = _FakeReq(
            req_id=501,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[501] = req
        assert h.l2.maybe_start_restores([req], h.ctx) == 1
        req.infer_aborted = True
        _poll_until_idle(h.l2, h.ctx)
        assert h.radix.get_tree_total_tokens_num() == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 6144
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 12
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)

        # Test flush_cache() while a restore is in flight -> synchronous drain & full invalidation!
        req2 = _FakeReq(
            req_id=502,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[502] = req2
        assert h.l2.maybe_start_restores([req2], h.ctx) == 1
        prev_gen = h.l2.store.generation
        h.radix.flush_cache()
        assert h.l2.store.generation == prev_gen + 1
        assert not h.l2._inflight_restores
        assert not h.l2._inflight_spills
        assert not h.l2.has_waiting_reqs()
        assert h.radix.get_tree_total_tokens_num() == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 6144
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 12
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
        # After flush_cache, L2 probe misses cleanly!
        assert h.l2.maybe_start_restores([req2], h.ctx) == 0
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_base_backend_scheduler_integration_with_coalesce_disabled(monkeypatch):
    """End-to-end ModeBackend._get_classed_reqs test with LIGHTLLM_PREFILL_INFLIGHT_COALESCE=0."""
    import lightllm.server.router.model_infer.mode_backend.base_backend as bb_mod

    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16)
    try:
        rec = _insert_filled_pages(h, num_big_pages=4, seed=606, l2_eligible=True, fragmented=False)

        # Wire a real ModeBackend instance with coalesce OFF and host_prefix_l2 ON.
        backend = object.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            run_mode="prefill",
            enable_cpu_cache=False,
            enable_prefill_decode_mixed=False,
            page_size=h.hash_page_size,
            chunked_prefill_size=4096,
            linear_att_hash_page_size=h.hash_page_size,
            linear_att_page_block_num=h.big_page_num,
        )
        backend.support_overlap = False
        backend.is_master_in_dp = True
        backend.disable_chunked_prefill = False
        backend.batch_max_tokens = 8192
        backend.enable_prefill_inflight_coalesce = False
        backend.enable_prefill_progressive_radix_publish = False
        backend.prefill_timelog = None
        backend.host_prefix_l2 = h.l2
        backend.radix_cache = h.radix
        backend._enable_radix_tree_timer_merge = False
        backend._radix_tree_merge_counter = 0
        backend._radix_tree_merge_update_delta = 100
        backend.prefill_queue_strategy = SimpleNamespace(
            use_adaptive_chunk_budget=False,
            reorder=lambda reqs, **kw: list(reqs),
        )
        backend._report_prefill_first_last_chunk = lambda req_obj: None
        backend._copy_req_token_indexes_to_gpu = lambda reqs: None

        # Bind InferenceContext methods onto our test ctx so try_rematch_unstarted_req runs real code!
        ctx = h.ctx
        ctx.probe_hybrid_prefix_len = InferenceContext.probe_hybrid_prefix_len.__get__(ctx, InferenceContext)
        ctx.release_unstarted_prefix_cache = InferenceContext.release_unstarted_prefix_cache.__get__(
            ctx, InferenceContext
        )
        ctx._free_req_mem_without_radix_insert = InferenceContext._free_req_mem_without_radix_insert.__get__(
            ctx, InferenceContext
        )
        ctx.try_rematch_unstarted_req = InferenceContext.try_rematch_unstarted_req.__get__(ctx, InferenceContext)
        ctx.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda reqs: None)
        ctx.filter_reqs = lambda finished_reqs: None
        ctx.pause_reqs = lambda pause_reqs, is_master_in_dp: None
        ctx.recover_paused_reqs = lambda paused_reqs, is_master_in_dp: None
        monkeypatch.setattr(bb_mod, "g_infer_context", ctx)

        # 1. Empty queue polls MUST still drain background L2 spills!
        deadline = time.monotonic() + 5.0
        while h.l2.spills_completed < 4 and time.monotonic() < deadline:
            p, d, toks = backend._get_classed_reqs(req_ids=[], no_decode=True)
            assert (p, d, toks) == ([], [], 0)
            time.sleep(0.001)
        assert h.l2.spills_completed == 4

        # 2. Clear HBM and enqueue one short req (< min_tokens) and one long req (>= min_tokens).
        h.radix.clear_tree_nodes()
        short_req = _FakeReq(
            req_id=601,
            token_ids=rec.token_ids[: h.big_page_tokens + 1],
            block_hashs=rec.hashes[: h.big_page_num],
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        long_req = _FakeReq(
            req_id=602,
            token_ids=rec.token_ids + [777],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        ctx.requests_mapping = {601: short_req, 602: long_req}
        ctx.infer_req_ids = [601, 602]

        # Step 1: short_req passes length gate immediately and schedules; long_req starts L2 restore and defers!
        prefill_reqs, _, _ = backend._get_classed_reqs(req_ids=[601, 602], no_decode=True)
        assert [r.req_id for r in prefill_reqs] == [601]
        assert long_req.cur_kv_len == 0
        assert h.l2.is_req_waiting_restore(602, time.monotonic())

        # Subsequent polls wait until L2 finishes, commits, rematches long_req, and schedules long_req with full 4-page hit!
        scheduled_long = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            prefill_reqs, _, toks = backend._get_classed_reqs(req_ids=[602], no_decode=True)
            if prefill_reqs:
                scheduled_long = prefill_reqs[0]
                assert toks == 1  # Only the final uncached token left!
                break
            time.sleep(0.001)

        assert scheduled_long is not None
        assert scheduled_long.req_id == 602
        assert scheduled_long.cur_kv_len == 4 * h.big_page_tokens
        assert scheduled_long.shared_kv_node is not None
        # Cleanup
        h.radix.dec_node_ref_counter(scheduled_long.shared_kv_node)
        h.radix.clear_tree_nodes()
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_eligibility_gate_and_restore_timeout_fallback():
    """Verify _is_req_l2_eligible (length + multimodal + disable_prompt_cache) and max_restore_wait_s fallback."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=8,
        max_restore_wait_s=0.05,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        ctx = h.ctx
        ctx._is_req_l2_eligible = InferenceContext._is_req_l2_eligible.__get__(ctx, InferenceContext)

        rec = _insert_filled_pages(h, num_big_pages=4, seed=707, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 4

        # Check _is_req_l2_eligible gates:
        short_req = _FakeReq(
            req_id=701,
            token_ids=rec.token_ids[: 512 * 3],
            block_hashs=rec.hashes[: 3 * h.big_page_num],
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        long_req = _FakeReq(
            req_id=702,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        mm_req = _FakeReq(
            req_id=703,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            mm_input_spans=((0, 128),),
        )
        mm_param_req = _FakeReq(
            req_id=704,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            multimodal_params=SimpleNamespace(images=[object()], audios=[]),
        )
        disabled_req = _FakeReq(
            req_id=705,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            disable_prompt_cache=True,
        )

        assert not ctx._is_req_l2_eligible(short_req)
        assert ctx._is_req_l2_eligible(long_req)
        assert not ctx._is_req_l2_eligible(mm_req)
        assert not ctx._is_req_l2_eligible(mm_param_req)
        assert not ctx._is_req_l2_eligible(disabled_req)

        # Verify restore timeout expires cleanly and detached tx drains with zero leaks once req starts prefill.
        h.radix.clear_tree_nodes()
        h.ctx.requests_mapping = {702: long_req}
        assert h.l2.maybe_start_restores([long_req], h.ctx) == 1
        t0 = time.monotonic()
        assert h.l2.is_req_waiting_restore(702, t0)
        # Simulate timeout expiration WITHOUT marking _prefill_started=True (contended tick!):
        # Must NOT restart or re-join an L2 restore on subsequent ticks!
        assert not h.l2.is_req_waiting_restore(702, t0 + 1.0)
        assert h.l2.maybe_start_restores([long_req], h.ctx) == 0
        assert not h.l2.is_req_waiting_restore(702, t0 + 1.1)
        _poll_until_idle(h.l2, h.ctx)
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


# ---------------------------------------------------------------------------
# 6. Codex Audit Regressions (Fixes #1–#9)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_codex_warm_full_hbm_eviction_and_l2_refill_after_lru_evict():
    """Fixes #7 & #8: full warm HBM (0 free KV, 0 free big slots) restores from L2; resident radix refills L2."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=4,  # Tiny 4-page slab so second prefix evicts first from L2 LRU!
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 8,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    # Exact 8-page HBM (4096 tokens, 8 big slots) so 2x4-page prefixes fill HBM 100% (0 free KV & 0 free big slots)!
    h = _make_harness(device="cuda", token_capacity=4096, big_page_capacity=8, config=cfg)
    try:
        rec_a = _insert_filled_pages(h, num_big_pages=4, seed=801, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 4

        # Insert 4-page prefix B: fills HBM to 100% (can_use_mem_size==0 AND big_alloc.free_count==0!)
        # AND spills B into the 4-page L2 slab, evicting A from L2 LRU while A stays resident in HBM!
        rec_b = _insert_filled_pages(h, num_big_pages=4, seed=802, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 8
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 0
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 0
        # A was evicted from L2 LRU while still resident in HBM!
        a_page0_key = (rec_a.hashes[h.big_page_num - 1], h.big_page_tokens)
        assert not h.l2.store.contains_key(a_page0_key)

        # Fix #7: re-inserting an eligible long request sharing live HBM prefix A MUST refill A into L2!
        # (Free 1 slot temporarily? Actually insert pops dup big_page_ids; just call enqueue directly via insert
        # after freeing B so we have dup big_page_ids, or test with exact radix.insert!)
        h.radix.free_radix_cache_to_get_enough_token(2048)  # Evicts oldest (A)? Wait: touch A first so B evicts!
        h.radix.clear_tree_nodes()
        # Re-insert B (spilled to L2) + C (fills HBM 100% with unreferenced big pages, B evicted from HBM!)
        rec_b2 = _insert_filled_pages(h, num_big_pages=4, seed=802, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        # Fill 100% of HBM with C (l2_eligible=False so B stays in L2 while HBM has 0 free KV and 0 free big slots!)
        _insert_filled_pages(h, num_big_pages=8, seed=803, l2_eligible=False, fragmented=False)
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 0
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 0

        # Fix #8: Cold request for B MUST evict unreferenced C from HBM and restore B from L2!
        req_b = _FakeReq(
            req_id=810,
            token_ids=rec_b2.token_ids + [1],
            block_hashs=rec_b2.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[810] = req_b
        assert h.l2.maybe_start_restores([req_b], h.ctx) == 1
        committed = _poll_until_idle(h.l2, h.ctx)
        assert committed == 4 * h.big_page_tokens

        # Fix #7 verification: keep B live in HBM, evict B from L2 via D, then touch B with l2_eligible=True -> refills!
        h.radix.clear_tree_nodes()
        rec_live = _insert_filled_pages(h, num_big_pages=4, seed=804, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        live_key0 = (rec_live.hashes[h.big_page_num - 1], h.big_page_tokens)
        assert h.l2.store.contains_key(live_key0)
        # Evict live from L2 by writing 4 other pages directly to store.
        for j in range(4):
            res = h.l2.store.reserve_write_slot((999000 + j, h.big_page_tokens))
            assert res is not None
            h.l2.store.finish_write_slot(res[0], res[1], success=True)
        assert not h.l2.store.contains_key(live_key0)
        # Re-insert eligible prefix over the STILL-LIVE HBM radix node -> MUST re-enqueue and refill L2!
        dup_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(4)
        h.radix.insert(
            torch.tensor(rec_live.token_ids, dtype=torch.int64, device="cpu"),
            rec_live.mems,
            block_hashs=rec_live.hashes,
            block_state_idxs=[None] * len(rec_live.hashes),
            len_to_big_page_id=SortedDict({(i + 1) * h.big_page_tokens: dup_slots[i] for i in range(4)}),
            l2_eligible=True,
        )
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.store.contains_key(live_key0)

        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 4096
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 8
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_codex_error_unwinding_mid_commit_and_global_spill_pin_cap(monkeypatch):
    """Fixes #1, #2, #3, #4, #5, #9: failure unwinding, concurrent flush safety, bounded ordering, global pin cap."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 2,  # Tight cap: allows 2 pages total across concurrent spills, NOT 4!
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        # --- Fix #5: Failed bounded-state spill copy must NEVER publish stale slab bytes ---
        rec_bad = _insert_filled_pages(h, num_big_pages=1, seed=901, l2_eligible=True, fragmented=False)
        orig_buffer = h.swa.big_pages_pool.buffer

        class _BoomIndex:
            def __getitem__(self, idx):
                raise RuntimeError("injected bounded copy failure")

        h.swa.big_pages_pool.buffer = _BoomIndex()
        _poll_until_idle(h.l2, h.ctx)
        h.swa.big_pages_pool.buffer = orig_buffer
        bad_key = (rec_bad.hashes[h.big_page_num - 1], h.big_page_tokens)
        assert not h.l2.store.contains_key(bad_key)
        assert h.l2.spills_completed == 0
        assert h.l2.store.free_ring_slot_count == 2
        assert h.radix.get_refed_tokens_num() == 0
        h.radix.clear_tree_nodes()

        # --- Fix #4 (Spill): 2nd full state write_to_cpu raises after 1st queued CUDA kernel ---
        rec_sp = _insert_filled_pages(h, num_big_pages=1, seed=902, l2_eligible=True, fragmented=False)
        orig_c2_write = h.c2.write_to_cpu
        monkeypatch.setattr(h.c2, "write_to_cpu", lambda **kw: (_ for _ in ()).throw(RuntimeError("c2 d2h boom")))
        _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(h.c2, "write_to_cpu", orig_c2_write)
        assert not h.l2.store.contains_key((rec_sp.hashes[h.big_page_num - 1], h.big_page_tokens))
        assert h.l2.store.free_ring_slot_count == 2
        assert h.radix.get_refed_tokens_num() == 0
        h.radix.clear_tree_nodes()

        # --- Fix #9: Global max_spill_pin_tokens blocks 2nd disjoint 2-page spill while 1st holds 2-page pin ---
        rec_d1 = _insert_filled_pages(h, num_big_pages=2, seed=903, l2_eligible=False, fragmented=False)
        rec_d2 = _insert_filled_pages(h, num_big_pages=2, seed=904, l2_eligible=False, fragmented=False)
        # Queue only the leaf of each 2-page path (each pins 1024 newly-pinned tokens).
        h.radix.enqueue_l2_spill_candidate(rec_d1.leaf)
        h.radix.enqueue_l2_spill_candidate(rec_d2.leaf)
        # Launch first spill and pin its d2h_event as pending (not yet completed).
        h.l2._maybe_launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 1
        assert h.l2._inflight_spills[0].newly_pinned_tokens == 2 * h.big_page_tokens
        # While 1st spill still holds its HBM ref (1024 tokens == cap), launching 2nd MUST drop due to global cap!
        h.l2._maybe_launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 1
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # --- Prepare valid 4-page prefix in L2 for Fixes #1, #2, #3, #4(Restore) ---
        h.l2.config = HostPrefixL2Config(
            enabled=True,
            min_tokens=512 * 4,
            min_restore_tokens=512,
            max_pages_override=16,
            ring_slots=2,
            max_pages_per_restore=4,
            max_restore_wait_s=2.0,
            max_spill_pin_tokens=512 * 8,
            spill_headroom_tokens=512,
            restore_headroom_tokens=512,
            advise_hugepage=False,
            spill_start_free_frac=1.0,
            spill_policy="hot_mru",
        )
        rec_ok = _insert_filled_pages(h, num_big_pages=4, seed=905, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # --- Fix #2: Verify worker thread never writes big_pages_pool before H2D finishes ---
        h.swa.big_pages_pool.buffer.fill_(0x77)
        req_f2 = _FakeReq(
            req_id=911,
            token_ids=rec_ok.token_ids + [1],
            block_hashs=rec_ok.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[911] = req_f2
        assert h.l2.maybe_start_restores([req_f2], h.ctx) == 1
        tx_f2 = h.l2._inflight_restores[0]
        # Wait for page 0 CPU copy (slab -> ring) to finish BEFORE polling H2D:
        tx_f2.pages[0].cpu_future.result()
        # Bounded pool MUST still hold poison 0x77 because worker NEVER touches big_pages_pool!
        assert torch.all(h.swa.big_pages_pool.buffer[tx_f2.pages[0].big_page_slot] == 0x77)
        _poll_until_idle(h.l2, h.ctx)
        # After H2D completes and commits, bounded pool holds exact restored bytes!
        node_f2, _, _ = h.radix.match_prefix(
            torch.tensor(rec_ok.token_ids, dtype=torch.int64, device="cpu"),
            block_hashs=rec_ok.hashes,
            update_refs=False,
            return_mem_indexes=False,
        )
        assert node_f2 is not None
        assert torch.equal(h.swa.big_pages_pool.buffer[h.radix.get_big_page_ids_by_node(node_f2)[0]], rec_ok.swa_refs[0])
        h.radix.clear_tree_nodes()

        # --- Fix #4 (Restore H2D): 2nd full state read_from_cpu raises after 1st queued CUDA kernel ---
        orig_c2_read = h.c2.read_from_cpu
        monkeypatch.setattr(h.c2, "read_from_cpu", lambda **kw: (_ for _ in ()).throw(RuntimeError("c2 h2d boom")))
        req_f4 = _FakeReq(
            req_id=912,
            token_ids=rec_ok.token_ids + [1],
            block_hashs=rec_ok.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[912] = req_f4
        assert h.l2.maybe_start_restores([req_f4], h.ctx) == 1
        _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(h.c2, "read_from_cpu", orig_c2_read)
        assert h.radix.get_tree_total_tokens_num() == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2

        # --- Fix #3: Mid-commit failure after 1 dup page + 1 newly linked page (no double-free / no leak!) ---
        # Pre-populate page 0 as a concurrent leader duplicate.
        p0_mems = h.att_mgr.full_att_allocator.alloc(h.big_page_tokens)
        p0_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(1)
        h.radix.insert(
            torch.tensor(rec_ok.token_ids[: h.big_page_tokens], dtype=torch.int64, device="cpu"),
            p0_mems,
            block_hashs=rec_ok.hashes[: h.big_page_num],
            block_state_idxs=[None] * h.big_page_num,
            len_to_big_page_id=SortedDict({h.big_page_tokens: p0_slots[0]}),
            l2_eligible=False,
        )
        req_f3 = _FakeReq(
            req_id=913,
            token_ids=rec_ok.token_ids + [1],
            block_hashs=rec_ok.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        # Force cold restore of pages 0..3 by bypassing the HBM page-0 guard via direct restore start on empty tree
        # then inserting page 0 BEFORE commit!
        h.radix.clear_tree_nodes()
        h.ctx.requests_mapping[913] = req_f3
        assert h.l2.maybe_start_restores([req_f3], h.ctx) == 1
        # Now insert page 0 as concurrent leader before commit!
        p0_mems = h.att_mgr.full_att_allocator.alloc(h.big_page_tokens)
        p0_slots = h.att_mgr.bounded_att_big_page_allocator.alloc(1)
        h.radix.insert(
            torch.tensor(rec_ok.token_ids[: h.big_page_tokens], dtype=torch.int64, device="cpu"),
            p0_mems,
            block_hashs=rec_ok.hashes[: h.big_page_num],
            block_state_idxs=[None] * h.big_page_num,
            len_to_big_page_id=SortedDict({h.big_page_tokens: p0_slots[0]}),
            l2_eligible=False,
        )
        orig_insert_single = h.radix.insert_single_big_page_child
        call_count = [0]

        def _fail_on_third(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 3:
                raise RuntimeError("injected commit error on page 2")
            return orig_insert_single(*args, **kwargs)

        monkeypatch.setattr(h.radix, "insert_single_big_page_child", _fail_on_third)
        committed_partial = _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(h.radix, "insert_single_big_page_child", orig_insert_single)
        # Page 0 was dup (freed), page 1 committed (+512), pages 2..3 detached-freed on error!
        assert committed_partial == h.big_page_tokens
        assert h.radix.get_tree_total_tokens_num() == 2 * h.big_page_tokens
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16

        # --- Fix #1: Concurrent on_flush_cache() vs poll_transfers() never double-releases ring/slab ---
        errors: List[Exception] = []
        stop = threading.Event()

        def _flusher():
            try:
                for _ in range(25):
                    h.l2.on_flush_cache()
                    time.sleep(0.0005)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        t = threading.Thread(target=_flusher)
        t.start()
        for k in range(12):
            if stop.is_set():
                break
            _insert_filled_pages(h, num_big_pages=1, seed=950 + k, l2_eligible=True, fragmented=False)
            for _ in range(5):
                h.l2.poll_transfers(h.ctx)
                time.sleep(0.0002)
        t.join()
        assert not errors, f"Concurrent flush race raised: {errors}"
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_codex_reaudit_five_p1_regressions(monkeypatch):
    """Covers all 5 re-audit P1 regressions: _add_node rollback, public flush_cache race, setup catch, failure suppress, shared-ancestor union pin cap."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 2,  # 2-page union cap
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        # 1. Shared-ancestor union pin cap: parent P (spill A) + child C (spill B); A finishes -> B still pins P+C (1024)!
        rec_chain = _insert_filled_pages(h, num_big_pages=2, seed=961, l2_eligible=False, fragmented=False)
        rec_disjoint = _insert_filled_pages(h, num_big_pages=1, seed=962, l2_eligible=False, fragmented=False)
        node_c = rec_chain.leaf
        node_p = node_c.parent
        h.radix.enqueue_l2_spill_candidate(node_p)
        h.radix.enqueue_l2_spill_candidate(node_c)
        h.l2._maybe_launch_spills(h.ctx)  # Spill A on P
        h.l2._maybe_launch_spills(h.ctx)  # Spill B on C (shares P; union = 1024 <= cap)
        assert len(h.l2._inflight_spills) == 2
        # Finish Spill A's HBM ref ONLY (keep Spill B's HBM ref held!)
        sp_a = h.l2._inflight_spills[0]
        if sp_a.d2h_event is not None:
            sp_a.d2h_event.synchronize()
        h.radix.dec_node_ref_counter(sp_a.node)
        sp_a.hbm_ref_released = True
        h.l2.store.finish_write_slot(sp_a.slab_slot, sp_a.generation, success=False)
        h.l2.store.release_ring_slot(sp_a.ring_slot)
        h.l2._inflight_spills.pop(0)
        # Now ring has 1 free slot AND Spill B still pins BOTH P and C (union = 1024 == cap).
        # Disjoint 1-page candidate would raise union to 1536 > 1024 -> MUST be dropped!
        h.radix.enqueue_l2_spill_candidate(rec_disjoint.leaf)
        h.l2._maybe_launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 1  # Disjoint spill blocked!
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # Prepare a 4-page prefix in L2 with generous pin cap for remaining tests.
        h.l2.config = HostPrefixL2Config(
            enabled=True,
            min_tokens=512 * 4,
            min_restore_tokens=512,
            max_pages_override=16,
            ring_slots=2,
            max_pages_per_restore=4,
            max_restore_wait_s=2.0,
            max_spill_pin_tokens=512 * 8,
            spill_headroom_tokens=0,
            restore_headroom_tokens=0,
            advise_hugepage=False,
            spill_start_free_frac=1.0,
        )
        rec = _insert_filled_pages(h, num_big_pages=4, seed=963, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # 2. _add_node(new_child) raising inside insert_single_big_page_child rolls back tree link cleanly!
        req_rb = _FakeReq(
            req_id=971,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[971] = req_rb
        assert h.l2.maybe_start_restores([req_rb], h.ctx) == 1
        orig_add_node = h.radix._add_node
        target_hash = rec.hashes[2 * h.big_page_num - 1]  # Fail on 2nd big page's _add_node!

        def _boom_on_page1_add(node):
            if getattr(node, "page_hash", None) == target_hash:
                raise RuntimeError("injected _add_node failure")
            return orig_add_node(node)

        monkeypatch.setattr(h.radix, "_add_node", _boom_on_page1_add)
        committed = _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(h.radix, "_add_node", orig_add_node)
        assert committed == h.big_page_tokens  # Page 0 committed; page 1 rolled back cleanly!
        assert h.radix.get_tree_total_tokens_num() == h.big_page_tokens
        # Verify page 1 is NOT dangling in page 0's children!
        p0_node = h.radix.root_node.children[rec.hashes[h.big_page_num - 1]]
        assert target_hash not in p0_node.children
        # 4. Also verify failed restore suppressed req_rb so next tick does NOT restart & starve it!
        assert h.l2.maybe_start_restores([req_rb], h.ctx) == 0
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16

        # 3. Recoverable setup failure inside _try_start_restore_for_req does NOT raise out of maybe_start_restores!
        class _BadPromptIds:
            @property
            def arr(self):
                raise RuntimeError("injected shm prompt copy failure")

        req_bad = _FakeReq(
            req_id=972,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_bad.shm_req.shm_prompt_ids = _BadPromptIds()
        h.ctx.requests_mapping[972] = req_bad
        assert h.l2.maybe_start_restores([req_bad], h.ctx) == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert all(m.pin_count == 0 for m in h.l2.store._slots)

        # 5. Public radix.flush_cache() concurrent with scheduler poll_transfers() -> zero deque mutation or race!
        errors: List[Exception] = []
        stop = threading.Event()

        def _public_flusher():
            try:
                for _ in range(20):
                    h.radix.flush_cache()
                    time.sleep(0.0005)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        t = threading.Thread(target=_public_flusher)
        t.start()
        for k in range(10):
            if stop.is_set():
                break
            with h.radix._l2_flush_lock:
                _insert_filled_pages(h, num_big_pages=1, seed=980 + k, l2_eligible=True, fragmented=False)
            for _ in range(4):
                h.l2.poll_transfers(h.ctx)
                time.sleep(0.0002)
        t.join()
        assert not errors, f"Public flush_cache race raised: {errors}"
        _poll_until_idle(h.l2, h.ctx)
        h.radix.flush_cache()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_verifier74_six_safety_regressions(monkeypatch):
    """Covers all 6 @verifier #74 fixes: sentinel 10M block_num, from_env short-circuit, per-page free, event.record fallback, coalescing common-prefix, close() idempotency."""
    # --- #2: from_env() short-circuits when LIGHTLLM_ENABLE_HOST_PREFIX_L2=0 even with invalid budget ---
    monkeypatch.setenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "0")
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_BUDGET_GB", "invalid-not-a-float")
    cfg_disabled = HostPrefixL2Config.from_env()
    assert cfg_disabled.enabled is False
    monkeypatch.delenv("LIGHTLLM_HOST_PREFIX_L2_BUDGET_GB", raising=False)

    # --- #1: Sentinel linear_att_page_block_num=10_000_000, budget < page_bytes, zero-capacity big_alloc ---
    h0 = _make_harness(device="cpu", token_capacity=4096, big_page_capacity=8)
    try:
        # Sentinel 10_000_000 -> big_page_tokens > total_token_num & max_req_total_len -> fail-closed None!
        orig_blk_num = h0.backend.args.linear_att_page_block_num
        h0.backend.args.linear_att_page_block_num = 10_000_000
        h0.backend.args.max_req_total_len = 262144
        assert HostPrefixL2Manager.maybe_create(
            h0.backend, config=HostPrefixL2Config(enabled=True, budget_bytes=64 * 1024**3, advise_hugepage=False)
        ) is None
        h0.backend.args.linear_att_page_block_num = orig_blk_num
        # Budget smaller than 1 page -> fail-closed None (never clamps max(1, ...))!
        assert HostPrefixL2Manager.maybe_create(
            h0.backend, config=HostPrefixL2Config(enabled=True, budget_bytes=128, max_pages_override=0, advise_hugepage=False)
        ) is None
        # Zero-capacity big_page_allocator -> fail-closed None!
        orig_big_alloc = h0.att_mgr.bounded_att_big_page_allocator
        h0.att_mgr.bounded_att_big_page_allocator = _SlotAllocator(0)
        assert HostPrefixL2Manager.maybe_create(
            h0.backend, config=HostPrefixL2Config(enabled=True, max_pages_override=4, advise_hugepage=False)
        ) is None
        h0.att_mgr.bounded_att_big_page_allocator = orig_big_alloc
    finally:
        h0.l2.close()

    # --- #3, #4, #5, #6 on real CUDA harness ---
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 4,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 8,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        # #4: CUDA Event.record() raising during spill D2H falls back to stream polling with zero leaks!
        rec_e = _insert_filled_pages(h, num_big_pages=1, seed=1001, l2_eligible=True, fragmented=False)
        orig_event_cls = torch.cuda.Event

        class _BoomEvent:
            def record(self, stream=None):
                raise RuntimeError("injected event.record failure")

        monkeypatch.setattr(torch.cuda, "Event", _BoomEvent)
        _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(torch.cuda, "Event", orig_event_cls)
        assert h.l2.spills_completed == 0
        assert h.l2.store.free_ring_slot_count == 2
        assert h.radix.get_refed_tokens_num() == 0
        h.radix.clear_tree_nodes()

        # Populate valid 4-page prefix in L2 for #4(restore), #5, #3, #6.
        rec = _insert_filled_pages(h, num_big_pages=4, seed=1002, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 4
        h.radix.clear_tree_nodes()

        # #4 (restore): Event.record() raising during H2D falls back to stream polling with zero leaks!
        req_ev = _FakeReq(
            req_id=1010,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping[1010] = req_ev
        monkeypatch.setattr(torch.cuda, "Event", _BoomEvent)
        assert h.l2.maybe_start_restores([req_ev], h.ctx) == 1
        _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(torch.cuda, "Event", orig_event_cls)
        assert h.radix.get_tree_total_tokens_num() == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2

        # #5: Divergent follower sharing only 1 of 4 pages must NOT coalesce/stall behind 4-page leader!
        req_leader = _FakeReq(
            req_id=1011,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        # Diverges after page 0 (shares only 1 page of leader's 4 pages -> 1*2 < 4!)
        div_hashes = list(rec.hashes[: h.big_page_num]) + _make_hashes(9999, 3 * h.big_page_num)
        req_div = _FakeReq(
            req_id=1012,
            token_ids=rec.token_ids[: h.big_page_tokens] + [88888 + i for i in range(3 * h.big_page_tokens + 1)],
            block_hashs=div_hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        # Follower matching 2 of 4 pages (2*2 >= 4) DOES coalesce with exact waiter_target_end == 2*512!
        part_hashes = list(rec.hashes[: 2 * h.big_page_num]) + _make_hashes(9998, 2 * h.big_page_num)
        req_part = _FakeReq(
            req_id=1013,
            token_ids=rec.token_ids[: 2 * h.big_page_tokens] + [77777 + i for i in range(2 * h.big_page_tokens + 1)],
            block_hashs=part_hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {1011: req_leader, 1012: req_div, 1013: req_part}
        assert h.l2.maybe_start_restores([req_leader], h.ctx) == 1
        assert len(h.l2._inflight_restores) == 1
        # Divergent follower (1/4 shared) does NOT attach to leader's 4-page tx (Waiter set stays {1011})!
        h.l2.maybe_start_restores([req_div], h.ctx)
        assert 1012 not in h.l2._inflight_restores[0].waiter_req_ids
        # Partial follower (2/4 shared) attaches with exact shared waiter_target_end = 2 * big_page_tokens!
        h.l2.maybe_start_restores([req_part], h.ctx)
        assert 1013 in h.l2._inflight_restores[0].waiter_req_ids
        assert h.l2._inflight_restores[0].waiter_target_end[1013] == 2 * h.big_page_tokens
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # #3: Per-page free in _free_detached_restore_resources does not call torch.cat & preserves handles on failure
        orig_cat = torch.cat
        cat_called = [False]

        def _forbid_cat(*args, **kwargs):
            cat_called[0] = True
            return orig_cat(*args, **kwargs)

        mems_p0 = h.att_mgr.full_att_allocator.alloc(h.big_page_tokens)
        mems_p1 = h.att_mgr.full_att_allocator.alloc(h.big_page_tokens)
        slots_2 = h.att_mgr.bounded_att_big_page_allocator.alloc(2)
        from lightllm.common.kv_cache.host_prefix_l2 import _InflightRestore, _RestorePageState

        dummy_tx = _InflightRestore(
            waiter_req_ids=set(),
            waiter_started_at={},
            waiter_target_end={},
            restoring_keys=frozenset(),
            generation=1,
            start_len=0,
            target_end=2 * h.big_page_tokens,
            ancestor_node=None,
            token_ids=torch.zeros((0,), dtype=torch.int64),
            pages=[
                _RestorePageState((1, 512), 512, -1, mems_p0, slots_2[0]),
                _RestorePageState((2, 1024), 1024, -1, mems_p1, slots_2[1]),
            ],
        )
        monkeypatch.setattr(torch, "cat", _forbid_cat)
        h.l2._free_detached_restore_resources(dummy_tx)
        monkeypatch.setattr(torch, "cat", orig_cat)
        assert not cat_called[0]
        assert dummy_tx.pages[0].kv_mems_cpu is None and dummy_tx.pages[0].big_page_slot == -1
        assert dummy_tx.pages[1].kv_mems_cpu is None and dummy_tx.pages[1].big_page_slot == -1
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16

        # #6: close() is idempotent, unregisters flush callback, clears candidates, and guards post-close calls!
        assert h.l2.on_flush_cache in h.radix._flush_callbacks
        h.l2.close()
        h.l2.close()  # Idempotent!
        assert h.l2.on_flush_cache not in h.radix._flush_callbacks
        assert len(h.radix._l2_spill_candidates) == 0
        assert h.l2.poll_transfers(h.ctx) == 0
        assert h.l2.maybe_start_restores([req_leader], h.ctx) == 0
        assert not h.l2.has_waiting_reqs()
        assert not h.l2.is_req_waiting_restore(1011, time.monotonic())
    finally:
        h.l2.close()


# ---------------------------------------------------------------------------
# CP-Safe Host-DRAM L2 Cache Tests (Shared Slab + Lockstep Collective)
# ---------------------------------------------------------------------------


class _ThreadCollective:
    """In-process barrier-based int64 collective for deterministic multi-rank CP L2 testing."""

    def __init__(self, world_size: int) -> None:
        self.world_size = int(world_size)
        self._barrier = threading.Barrier(self.world_size)
        self._lock = threading.Lock()
        self._slots: dict[int, "np.ndarray"] = {}
        self._bcast_val = None

    def make_rank(self, rank: int):
        return _ThreadCollectiveRank(self, rank)


class _ThreadCollectiveRank:
    def __init__(self, parent: _ThreadCollective, rank: int) -> None:
        self._p = parent
        self.rank = int(rank)
        self.world_size = parent.world_size

    def broadcast_int64(self, values, src: int = 0, out=None, timeout_sec=None):
        import numpy as np

        arr = np.asarray(values, dtype=np.int64)
        if self.rank == src:
            self._p._bcast_val = arr.copy()
        self._p._barrier.wait()
        res = self._p._bcast_val.copy()
        self._p._barrier.wait()
        if out is not None:
            np.copyto(out, res)
            return out
        return res

    def all_reduce_int64(self, values, op: str = "sum", out=None, timeout_sec=None):
        import numpy as np

        arr = np.asarray(values, dtype=np.int64)
        with self._p._lock:
            self._p._slots[self.rank] = arr.copy()
        self._p._barrier.wait()
        res = self._p._slots[0].copy()
        for r in range(1, self.world_size):
            if op == "min":
                np.minimum(res, self._p._slots[r], out=res)
            elif op == "max":
                np.maximum(res, self._p._slots[r], out=res)
            elif op == "sum":
                np.add(res, self._p._slots[r], out=res)
            elif op == "bor":
                np.bitwise_or(res, self._p._slots[r], out=res)
            elif op == "band":
                np.bitwise_and(res, self._p._slots[r], out=res)
            else:
                raise ValueError(f"Unsupported op {op}")
        self._p._barrier.wait()
        if out is not None:
            np.copyto(out, res)
            return out
        return res

    def close(self, unlink: bool = False) -> None:
        pass


def _run_parallel_ranks(world_size: int, fn):
    """Run ``fn(rank)`` concurrently across ``world_size`` threads and re-raise any error."""
    results = [None] * world_size
    errors = [None] * world_size

    def _target(r: int):
        try:
            results[r] = fn(r)
        except BaseException as exc:
            errors[r] = exc

    threads = [threading.Thread(target=_target, args=(r,), daemon=True) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive(), "CP L2 test thread deadlocked"
    for r, err in enumerate(errors):
        if err is not None:
            raise err
    return results


def _make_cp_rank_bundle(
    *,
    cp_rank: int,
    cp_size: int,
    hash_page_size: int = 128,
    big_page_num: int = 4,
    token_capacity: int = 8192,
    big_page_capacity: int = 16,
    device: str = "cuda",
    enable_prefill_cp: bool = True,
    enable_rl: bool = False,
    nnodes: int = 1,
    dp_rank_in_node: int = 0,
    dp_size_in_node: int = 1,
    extra_c1_layers: Tuple[Tuple[int, ...], ...] = ((20,),),
):
    c1 = CompressedAttentionState(
        layout_config=CompressedAttentionConfig(
            logical_layer_groups=extra_c1_layers,
            compress_ratio=1,
            kv_dim=512,
            rope_dim=64,
            block_token_size=hash_page_size,
            indexer_dim=128,
            tp_rank=cp_rank,
            tp_world_size=cp_size,
        ),
        page_size=hash_page_size,
        device=device,
    )
    c2 = CompressedAttentionState(
        layout_config=CompressedAttentionConfig(
            logical_layer_groups=((2, 8, 14),),
            compress_ratio=2,
            kv_dim=512,
            rope_dim=64,
            block_token_size=hash_page_size,
            indexer_dim=128,
            tp_rank=cp_rank,
            tp_world_size=cp_size,
        ),
        page_size=hash_page_size,
        device=device,
    )
    c1.state_name = "compressed_c1"
    c2.state_name = "compressed_c2"
    c1.allocate_storage(token_capacity)
    c2.allocate_storage(token_capacity)

    swa = FP8E8M0SlidingWindowState(
        config=FP8E8M0SlidingWindowConfig(
            logical_layer_ids=(0, 1, 2),
            window_size=128,
            kv_dim=512,
            rope_dim=64,
            tp_rank=cp_rank,
            tp_world_size=cp_size,
        ),
        request_capacity=4,
        mtp_step=0,
        device=device,
    )
    swa.state_name = "swa"
    swa.initialize_page_pools(
        big_page_capacity=big_page_capacity,
        small_page_capacity=4,
        device="cpu",
        pin_memory=(device == "cuda"),
    )

    zero_comp = WindowCompressorState(
        config=WindowCompressorStateConfig(
            logical_layer_ids=(2, 8, 14),
            window_size=2,
            compress_stride=2,
            candidate_dim=512,
            target="kv",
            tp_rank=cp_rank,
            tp_world_size=cp_size,
        ),
        request_capacity=4,
        mtp_step=0,
        device=device,
    )
    zero_comp.state_name = "window_comp_zero"
    zero_comp.initialize_page_pools(big_page_capacity=big_page_capacity, device="cpu", pin_memory=False)

    full_alloc = _TokenAllocator(token_capacity)
    big_alloc = _SlotAllocator(big_page_capacity)
    small_alloc = _SlotAllocator(4)
    att_mgr = SimpleNamespace(
        full_att_allocator=full_alloc,
        bounded_att_big_page_allocator=big_alloc,
        bounded_att_small_page_allocator=small_alloc,
        get_full_attention_states=lambda: (c1, c2),
        get_bounded_attention_states=lambda: (swa, zero_comp),
    )
    radix = HybridAttPagedRadixCache(
        total_token_num=token_capacity,
        rank_in_node=cp_rank,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        att_state_manager=att_mgr,
        hot_pin_min_hits=0,
        hot_pin_max_fraction=0.0,
    )
    args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_cp=enable_prefill_cp,
        enable_rl=enable_rl,
        nnodes=nnodes,
        linear_att_hash_page_size=hash_page_size,
        linear_att_page_block_num=big_page_num,
        page_size=hash_page_size,
        enable_cpu_cache=False,
        enable_prompt_logprobs=False,
        enable_return_routed_experts=False,
        cpu_cache_token_page_size=256,
    )
    model = SimpleNamespace(
        att_state_manager=att_mgr,
        enable_prefill_cp=enable_prefill_cp,
        cp_rank_=cp_rank if enable_prefill_cp else 0,
        cp_size_=cp_size if enable_prefill_cp else 1,
    )
    backend = SimpleNamespace(
        args=args,
        dp_world_size=cp_size,
        rank_in_dp=cp_rank,
        dp_rank_in_node=dp_rank_in_node,
        dp_size_in_node=dp_size_in_node,
        nnodes=nnodes,
        is_hybrid_att_model=True,
        radix_cache=radix,
        model=model,
        host_prefix_l2=None,
    )
    overlap_stream = torch.cuda.Stream() if device == "cuda" else None
    ctx = SimpleNamespace(
        radix_cache=radix,
        att_state_manager=att_mgr,
        args=args,
        backend=backend,
        is_hybrid_att_model=True,
        radix_cache_insert_epoch=0,
        requests_mapping={},
        infer_req_ids=[],
        get_overlap_stream=lambda: overlap_stream,
        get_can_alloc_token_num=lambda: (
            att_mgr.full_att_allocator.can_use_mem_size
            + int(radix.get_tree_total_tokens_num() - radix.get_refed_tokens_num())
        ),
    )
    return SimpleNamespace(
        backend=backend,
        ctx=ctx,
        radix=radix,
        att_mgr=att_mgr,
        c1=c1,
        c2=c2,
        swa=swa,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        big_page_tokens=hash_page_size * big_page_num,
    )


def test_cp_l2_fail_closed_gates_and_layout_fingerprint(monkeypatch, tmp_path):
    """CP L2 fails closed on ALLOW_CP=0, enable_rl, nnodes>1, fingerprint mismatch, ENOSPC, and unlinks slab."""
    import os
    from lightllm.common.kv_cache import host_prefix_l2 as l2_mod

    shm_dir = str(tmp_path)
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=2048,
        min_restore_tokens=512,
        max_pages_override=4,
        ring_slots=2,
        max_pages_per_restore=8,
        spill_start_free_frac=1.0,
    )

    # 1. ALLOW_CP=0 -> disabled immediately
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "0")
    b0 = _make_cp_rank_bundle(cp_rank=0, cp_size=2, device="cpu")
    assert HostPrefixL2Manager.maybe_create(b0.backend, config=cfg, shm_dir=shm_dir) is None

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")

    # 2. enable_rl=True -> disabled coherently across CP group
    coll = _ThreadCollective(2)
    bundles = [_make_cp_rank_bundle(cp_rank=r, cp_size=2, device="cpu", enable_rl=True) for r in range(2)]
    res = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    assert res == [None, None]

    # 3. nnodes=2 -> disabled coherently
    coll = _ThreadCollective(2)
    bundles = [_make_cp_rank_bundle(cp_rank=r, cp_size=2, device="cpu", nnodes=2) for r in range(2)]
    res = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    assert res == [None, None]

    # 4. Layout fingerprint mismatch (rank 1 has different layer groups) -> disabled coherently
    coll = _ThreadCollective(2)
    bundles = [
        _make_cp_rank_bundle(cp_rank=0, cp_size=2, device="cpu", extra_c1_layers=((20,),)),
        _make_cp_rank_bundle(cp_rank=1, cp_size=2, device="cpu", extra_c1_layers=((21,),)),
    ]
    res = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    assert res == [None, None]

    # 5. Insufficient /dev/shm free bytes -> disabled coherently with 0 leaked files
    monkeypatch.setattr(l2_mod, "_get_shm_free_bytes", lambda _p="/dev/shm": 1024)
    coll = _ThreadCollective(2)
    bundles = [_make_cp_rank_bundle(cp_rank=r, cp_size=2, device="cpu") for r in range(2)]
    res = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    assert res == [None, None]
    assert [f for f in os.listdir(shm_dir) if "lightllm_l2_slab" in f] == []

    # 6. Valid CP2 bootstrap succeeds, unlinks named slab file BEFORE mapping, and peers have RO mmap!
    monkeypatch.undo()
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")
    coll = _ThreadCollective(2)
    bundles = [_make_cp_rank_bundle(cp_rank=r, cp_size=2, device="cpu") for r in range(2)]
    mgrs = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    try:
        assert mgrs[0] is not None and mgrs[1] is not None
        assert mgrs[0].is_cp_mode and mgrs[1].is_cp_mode
        # Unlink-before-allocate invariant: 0 named slab files remain on disk while live!
        assert [f for f in os.listdir(shm_dir) if "lightllm_l2_slab" in f] == []
        # Shared memory verification: leader write is immediately visible to follower's RO mapping!
        mgrs[0].store.slab[0, :16].copy_(torch.arange(16, dtype=torch.uint8))
        assert torch.equal(mgrs[1].store.slab[0, :16], torch.arange(16, dtype=torch.uint8))
        assert mgrs[0]._shared_slab.is_leader is True
        assert mgrs[1]._shared_slab.is_leader is False
    finally:
        for m in mgrs:
            if m is not None:
                m.close()


def test_cp_l2_lockstep_spill_restore_timeout_coalesce_and_faults(monkeypatch, tmp_path):
    """Deterministic CP4 lockstep: 128-bit hashes, START_CONT (>18 pages), slow-reader slab pin,
    leader-only timeout, pre-mutation vote preserving allocator order, and fatal commit divergence."""
    from lightllm.common.kv_cache.host_prefix_l2 import _hash_to_i64_pair, _i64_pair_to_hash

    # Verify 128-bit hash roundtrip including MSB=1 bit patterns.
    for h in (0, 1, (1 << 63) | 7, (1 << 127) | (1 << 64) | 0xDEADBEEF12345678, (1 << 128) - 1):
        lo, hi = _hash_to_i64_pair(h)
        assert _i64_pair_to_hash(lo, hi) == h

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")
    cp_size = 4
    hash_page_size = 128
    big_page_num = 1  # big_page_tokens = 128 so 20 pages fits fast & exercises OP_START + OP_START_CONT!
    big_page_tokens = hash_page_size * big_page_num
    num_pages = 20  # > 17 header page capacity -> forces OP_START_CONT!
    token_capacity = big_page_tokens * 32
    big_page_capacity = 32

    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=big_page_tokens * 2,
        min_restore_tokens=big_page_tokens,
        max_pages_override=24,
        ring_slots=2,
        max_pages_per_restore=24,
        max_restore_wait_s=5.0,
        max_spill_pin_tokens=big_page_tokens * 24,
        spill_headroom_tokens=big_page_tokens,
        restore_headroom_tokens=big_page_tokens,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
    )

    coll = _ThreadCollective(cp_size)
    bundles = [
        _make_cp_rank_bundle(
            cp_rank=r,
            cp_size=cp_size,
            hash_page_size=hash_page_size,
            big_page_num=big_page_num,
            token_capacity=token_capacity,
            big_page_capacity=big_page_capacity,
            device="cpu",
        )
        for r in range(cp_size)
    ]
    mgrs = _run_parallel_ranks(
        cp_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=str(tmp_path)
        ),
    )
    assert all(m is not None for m in mgrs)
    for r in range(cp_size):
        bundles[r].backend.host_prefix_l2 = mgrs[r]

    # Patch full states on CPU so write_to_cpu / read_from_cpu operate directly on CPU tensors.
    for b in bundles:
        for state in b.att_mgr.get_full_attention_states():
            def _make_cpu_io(st):
                def _w(token_indices, cpu_page_buffers, cpu_page_indices, layout, cpu_page_ready_flags=None):
                    slot = cpu_page_indices[0]
                    reg = layout.regions[0]
                    dst = cpu_page_buffers[slot, reg.byte_start : reg.byte_end].view(reg.shape)
                    dst.copy_(st.storage[:, token_indices])

                def _r(cpu_page_buffers, cpu_page_indices, token_indices, layout):
                    slot = cpu_page_indices[0]
                    reg = layout.regions[0]
                    src = cpu_page_buffers[slot, reg.byte_start : reg.byte_end].view(reg.shape)
                    st.storage[:, token_indices] = src

                st.write_to_cpu = _w
                st.read_from_cpu = _r

            _make_cpu_io(state)

    try:
        # 1. Idle ticks (empty req list) execute PROGRESS + ADMIT cleanly across all 4 ranks.
        def _step_idle(r: int):
            mgrs[r].poll_transfers(bundles[r].ctx)
            mgrs[r].maybe_start_restores([], bundles[r].ctx)

        _run_parallel_ranks(cp_size, _step_idle)

        # 2. Populate 20 big pages with 128-bit hashes & deterministic bytes identically across all 4 ranks,
        #    spill from leader ONLY, and verify lockstep radix refcounts!
        torch.manual_seed(777)
        total_toks = num_pages * big_page_tokens
        prompt_ids = list(range(100, 100 + total_toks + 5))
        hashes_128 = [((1 << 127) | ((i + 1) * 0x9E3779B97F4A7C15) | ((i + 7) << 65)) for i in range(num_pages)]
        ref_c1 = torch.randint(1, 250, (1, total_toks, 1, bundles[0].c1.config.token_slot_bytes), dtype=torch.uint8)
        ref_c2 = torch.randint(1, 250, (1, total_toks, 1, bundles[0].c2.config.token_slot_bytes), dtype=torch.uint8)
        ref_swa = torch.randint(1, 250, (num_pages, *bundles[0].swa.big_pages_pool.buffer.shape[1:]), dtype=torch.uint8)

        for r in range(cp_size):
            b = bundles[r]
            mems = b.att_mgr.full_att_allocator.alloc(total_toks)
            slots = b.att_mgr.bounded_att_big_page_allocator.alloc(num_pages)
            b.c1.storage[:, mems] = ref_c1
            b.c2.storage[:, mems] = ref_c2
            for p_i, s_id in enumerate(slots):
                b.swa.big_pages_pool.buffer[s_id].copy_(ref_swa[p_i])
            len_to_big = SortedDict({(i + 1) * big_page_tokens: slots[i] for i in range(num_pages)})
            b.radix.insert(
                key=torch.tensor(prompt_ids[:total_toks], dtype=torch.int64),
                value=mems,
                block_hashs=hashes_128,
                block_state_idxs=[None] * num_pages,
                len_to_big_page_id=len_to_big,
                l2_eligible=True,
            )

        # Pump PROGRESS + ADMIT until all 20 pages are spilled to shared slab & all spill pins released.
        for _ in range(40):
            _run_parallel_ranks(cp_size, lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([], bundles[r].ctx)))
            if mgrs[0].spills_completed == num_pages and not mgrs[0]._inflight_spills:
                break
        assert mgrs[0].spills_completed == num_pages
        for r in range(1, cp_size):
            assert mgrs[r].spills_completed == 0  # Only leader spills!
            assert len(mgrs[r]._cp_peer_spill_pins) == 0  # All peer spill pins released in lockstep!
            assert len(bundles[r].radix._l2_spill_candidates) == 0  # Identical FIFO consumption!

        # 3. Evict HBM & poison storage/pool on ALL 4 ranks!
        for r in range(cp_size):
            b = bundles[r]
            b.radix.clear_tree_nodes()
            b.c1.storage.fill_(0x5A)
            b.c2.storage.fill_(0x5A)
            b.swa.big_pages_pool.buffer.fill_(0x5A)

        # 4. Pre-mutation vote test: rank 3 marks req 500 ineligible -> ZERO ranks evict/alloc, slab unpinned!
        reqs_500 = [
            _FakeReq(
                500, prompt_ids, hashes_128, hash_page_size=hash_page_size, big_page_num=big_page_num, radix_cache=bundles[r].radix
            )
            for r in range(cp_size)
        ]
        reqs_500[3].skip_radix_cache = True
        for r in range(cp_size):
            bundles[r].ctx.requests_mapping = {500: reqs_500[r]}
        free_before = [list(bundles[r].att_mgr.full_att_allocator._free[:8]) for r in range(cp_size)]
        started = _run_parallel_ranks(
            cp_size,
            lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_500[r]], bundles[r].ctx))[1],
        )
        assert started == [0, 0, 0, 0]
        assert [list(bundles[r].att_mgr.full_att_allocator._free[:8]) for r in range(cp_size)] == free_before
        assert all(meta.pin_count == 0 for meta in mgrs[0].store._slots)

        # 5. Slow-reader slab protection + OP_START_CONT (20 pages) + coalesced follower JOIN!
        gate_r3 = threading.Event()
        orig_copy_r3 = mgrs[3]._copy_slab_to_ring

        def _slow_copy_r3(slab_slot: int, ring_slot: int):
            gate_r3.wait(timeout=5.0)
            return orig_copy_r3(slab_slot, ring_slot)

        mgrs[3]._copy_slab_to_ring = _slow_copy_r3

        reqs_501 = [
            _FakeReq(
                501, prompt_ids, hashes_128, hash_page_size=hash_page_size, big_page_num=big_page_num, radix_cache=bundles[r].radix
            )
            for r in range(cp_size)
        ]
        reqs_502 = [
            _FakeReq(
                502, prompt_ids, hashes_128, hash_page_size=hash_page_size, big_page_num=big_page_num, radix_cache=bundles[r].radix
            )
            for r in range(cp_size)
        ]
        for r in range(cp_size):
            bundles[r].ctx.requests_mapping = {501: reqs_501[r], 502: reqs_502[r]}

        started = _run_parallel_ranks(
            cp_size,
            lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_501[r], reqs_502[r]], bundles[r].ctx))[1],
        )
        assert started == [1, 1, 1, 1]
        # Second ADMIT coalesces req 502 onto req 501's active 20-page TX!
        _run_parallel_ranks(
            cp_size,
            lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_501[r], reqs_502[r]], bundles[r].ctx)),
        )
        for r in range(cp_size):
            assert mgrs[r].is_req_waiting_restore(501, 0.0)
            assert mgrs[r].is_req_waiting_restore(502, 0.0)

        # Pump while rank 3 is blocked: ranks 0..2 finish all 20 pages, yet leader MUST hold all slab pins
        # and NO rank may commit until rank 3 finishes!
        for _ in range(15):
            committed = _run_parallel_ranks(
                cp_size,
                lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_501[r], reqs_502[r]], bundles[r].ctx))[0],
            )
            assert committed == [0, 0, 0, 0]
        assert sum(1 for m in mgrs[0].store._slots if m.pin_count > 0) == num_pages

        # Release rank 3 -> ALL 4 ranks finish & commit on the EXACT SAME tick with bit-exact bytes!
        gate_r3.set()
        total_committed = [0] * cp_size
        for _ in range(200):
            committed = _run_parallel_ranks(
                cp_size,
                lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_501[r], reqs_502[r]], bundles[r].ctx))[0],
            )
            for r in range(cp_size):
                total_committed[r] += committed[r]
            if not mgrs[0]._inflight_restores:
                break
            time.sleep(0.002)
        assert total_committed == [total_toks] * cp_size
        assert all(m.pin_count == 0 for m in mgrs[0].store._slots)
        assert len({bundles[r].ctx.radix_cache_insert_epoch for r in range(cp_size)}) == 1
        assert len({tuple(bundles[r].att_mgr.full_att_allocator._free) for r in range(cp_size)}) == 1

        # Verify bit-exact restored bytes on ALL 4 ranks!
        for r in range(cp_size):
            b = bundles[r]
            node, mlen, mems = b.radix.match_prefix(
                torch.tensor(prompt_ids[:total_toks], dtype=torch.int64),
                block_hashs=hashes_128,
                update_refs=False,
                return_mem_indexes=True,
            )
            assert mlen == total_toks
            assert torch.equal(b.c1.storage[:, mems], ref_c1)
            assert torch.equal(b.c2.storage[:, mems], ref_c2)
            # Walk up big-page nodes to verify SWA checkpoints match ref_swa!
            cur = node
            for p_i in range(num_pages - 1, -1, -1):
                assert torch.equal(b.swa.big_pages_pool.buffer[cur.big_page_buffer_idx], ref_swa[p_i])
                cur = cur.parent

        # 6. Leader-only timeout test: follower clock is ignored, leader clock drops waiter on ALL ranks!
        for r in range(cp_size):
            mgrs[r].config = replace(mgrs[r].config, max_restore_wait_s=0.15)
            bundles[r].radix.clear_tree_nodes()
        gate_timeout = threading.Event()
        for r in range(cp_size):
            orig_fn = mgrs[r]._copy_slab_to_ring

            def _make_blocked(fn):
                def _blk(slab_slot, ring_slot):
                    gate_timeout.wait(timeout=5.0)
                    return fn(slab_slot, ring_slot)
                return _blk

            mgrs[r]._copy_slab_to_ring = _make_blocked(orig_fn)

        reqs_503 = [
            _FakeReq(
                503, prompt_ids, hashes_128, hash_page_size=hash_page_size, big_page_num=big_page_num, radix_cache=bundles[r].radix
            )
            for r in range(cp_size)
        ]
        for r in range(cp_size):
            bundles[r].ctx.requests_mapping = {503: reqs_503[r]}
        _run_parallel_ranks(
            cp_size,
            lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_503[r]], bundles[r].ctx)),
        )
        # Even with huge local `now`, follower `is_req_waiting_restore` stays True until leader broadcasts timeout!
        assert all(mgrs[r].is_req_waiting_restore(503, 1e12) for r in range(cp_size))
        time.sleep(0.18)  # Exceed max_restore_wait_s=0.15 on leader
        _run_parallel_ranks(
            cp_size,
            lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_503[r]], bundles[r].ctx)),
        )
        assert all(not mgrs[r].is_req_waiting_restore(503, 0.0) for r in range(cp_size))
        # Unblock worker & drain global abort cleanly!
        gate_timeout.set()
        for _ in range(20):
            _run_parallel_ranks(
                cp_size,
                lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([], bundles[r].ctx)),
            )
            if not mgrs[0]._inflight_restores:
                break
        assert all(not mgrs[r]._inflight_restores for r in range(cp_size))
        assert all(m.pin_count == 0 for m in mgrs[0].store._slots)

        # 7. Mid-commit divergence detection: force rank 2 commit failure -> fatal RuntimeError on ALL ranks!
        for r in range(cp_size):
            mgrs[r].config = replace(mgrs[r].config, max_restore_wait_s=5.0)
            mgrs[r]._copy_slab_to_ring = lambda s, ring, m=mgrs[r]: _copy_cpu_tensor(m.store.ring_buffer[ring], m.store.slab[s])
            bundles[r].radix.clear_tree_nodes()
        reqs_504 = [
            _FakeReq(
                504, prompt_ids, hashes_128, hash_page_size=hash_page_size, big_page_num=big_page_num, radix_cache=bundles[r].radix
            )
            for r in range(cp_size)
        ]
        for r in range(cp_size):
            bundles[r].ctx.requests_mapping = {504: reqs_504[r]}
        _run_parallel_ranks(
            cp_size,
            lambda r: (mgrs[r].poll_transfers(bundles[r].ctx), mgrs[r].maybe_start_restores([reqs_504[r]], bundles[r].ctx)),
        )
        # Inject failure on rank 2's insert_single_big_page_child
        def _boom(*args, **kwargs):
            raise RuntimeError("injected mid-commit failure")

        bundles[2].radix.insert_single_big_page_child = _boom
        rank_errors = [None] * cp_size
        for _ in range(200):
            threads = []
            step_errs = [None] * cp_size

            def _step_commit(r: int):
                try:
                    mgrs[r].poll_transfers(bundles[r].ctx)
                    mgrs[r].maybe_start_restores([reqs_504[r]], bundles[r].ctx)
                except BaseException as exc:
                    step_errs[r] = exc

            for r in range(cp_size):
                t = threading.Thread(target=_step_commit, args=(r,), daemon=True)
                t.start()
                threads.append(t)
            for t in threads:
                t.join(timeout=10.0)
                assert not t.is_alive()
            if any(e is not None for e in step_errs):
                rank_errors = step_errs
                break
            time.sleep(0.002)
        assert all(isinstance(e, RuntimeError) and "commit diverged" in str(e) for e in rank_errors), rank_errors
    finally:
        for m in mgrs:
            m.close()


def test_cp_l2_verifier108_seven_regressions(monkeypatch, tmp_path):
    """Regressions for #108: deterministic fallback service name, unlink OSError fail-closed,
    min_restore_tokens parity, multi-spill cumulative pin cap, post-alloc cleanup, CUDA .query()
    exception reaching collective, and duplicate-page free ownership."""
    import errno
    import os
    from lightllm.common.kv_cache.host_prefix_l2 import _InflightRestore, _InflightSpill, _RestorePageState

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")
    shm_dir = str(tmp_path)
    base_cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=256,
        min_restore_tokens=128,
        max_pages_override=8,
        ring_slots=2,
        max_pages_per_restore=8,
        max_spill_pin_tokens=256,
        spill_headroom_tokens=256,
        restore_headroom_tokens=128,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
    )

    # 1. Unset LIGHTLLM_UNIQUE_SERVICE_NAME_ID uses deterministic fallback ("l2cp") across distinct PIDs.
    orig_svc = os.environ.get("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "")
    orig_getpid = os.getpid
    pid_counter = [1000]

    def _distinct_pid():
        pid_counter[0] += 1
        return pid_counter[0]

    coll = _ThreadCollective(2)
    bundles = [
        _make_cp_rank_bundle(cp_rank=r, cp_size=2, hash_page_size=128, big_page_num=1, token_capacity=1024, big_page_capacity=8, device="cpu")
        for r in range(2)
    ]
    monkeypatch.delenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", raising=False)
    monkeypatch.setattr(os, "getpid", _distinct_pid)
    mgrs = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=base_cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    monkeypatch.setattr(os, "getpid", orig_getpid)
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", orig_svc)
    assert all(m is not None for m in mgrs)
    for m in mgrs:
        m.close()

    # 2. os.unlink raising non-ENOENT OSError fails closed BEFORE ftruncate!
    ftruncate_called = [False]
    orig_unlink = os.unlink
    orig_ftruncate = os.ftruncate
    created_paths = []

    def _fail_unlink(p):
        if "lightllm_l2_slab" in str(p):
            created_paths.append(p)
            raise OSError(errno.EPERM, "injected unlink error")
        return orig_unlink(p)

    def _track_ftruncate(fd, size):
        ftruncate_called[0] = True
        return orig_ftruncate(fd, size)

    monkeypatch.setattr(os, "unlink", _fail_unlink)
    monkeypatch.setattr(os, "ftruncate", _track_ftruncate)
    coll = _ThreadCollective(2)
    bundles = [
        _make_cp_rank_bundle(cp_rank=r, cp_size=2, hash_page_size=128, big_page_num=1, token_capacity=1024, big_page_capacity=8, device="cpu")
        for r in range(2)
    ]
    res = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=base_cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    monkeypatch.setattr(os, "unlink", orig_unlink)
    monkeypatch.setattr(os, "ftruncate", orig_ftruncate)
    for p in created_paths:
        if os.path.exists(p):
            orig_unlink(p)
    assert res == [None, None]
    assert not ftruncate_called[0]

    # 3. Config parity: min_restore_tokens mismatch fails closed coherently across CP group!
    coll = _ThreadCollective(2)
    bundles = [
        _make_cp_rank_bundle(cp_rank=r, cp_size=2, hash_page_size=128, big_page_num=1, token_capacity=1024, big_page_capacity=8, device="cpu")
        for r in range(2)
    ]
    cfgs = [base_cfg, replace(base_cfg, min_restore_tokens=256)]
    res = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=cfgs[r], cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    assert res == [None, None]

    # Build a live CP2 pair for regressions #4, #5, #6, #7.
    coll = _ThreadCollective(2)
    bundles = [
        _make_cp_rank_bundle(cp_rank=r, cp_size=2, hash_page_size=128, big_page_num=1, token_capacity=1024, big_page_capacity=8, device="cpu")
        for r in range(2)
    ]
    mgrs = _run_parallel_ranks(
        2, lambda r: HostPrefixL2Manager.maybe_create(bundles[r].backend, config=base_cfg, cp_collective=coll.make_rank(r), shm_dir=shm_dir)
    )
    assert all(m is not None for m in mgrs)
    for b in bundles:
        for st in b.att_mgr.get_full_attention_states():
            st.write_to_cpu = lambda *a, **kw: None
            st.read_from_cpu = lambda *a, **kw: None

    try:
        # 4. Multi-spill scan (max_spills_per_step=4) enforces cumulative union pin cap (256 toks = 2 pages max)!
        for r in range(2):
            b = bundles[r]
            for branch_i in range(4):
                mems = b.att_mgr.full_att_allocator.alloc(128)
                slots = b.att_mgr.bounded_att_big_page_allocator.alloc(1)
                toks = torch.full((128,), branch_i + 10, dtype=torch.int64)
                b.radix.insert(
                    key=toks,
                    value=mems,
                    block_hashs=[5000 + branch_i],
                    block_state_idxs=[None],
                    len_to_big_page_id=SortedDict({128: slots[0]}),
                    l2_eligible=True,
                )
        # With ring_slots=2 and max_spill_pin_tokens=256, staging 3rd independent 128-tok page must NOT exceed 256!
        # Verify directly via _leader_prepare_spill_progress_cp with ring_slots=4 (free_ring_slots=4) so pin cap is the binding limit!
        mgrs[0].store._free_ring_slots.extend([2, 3])
        _rel, _ready, popped, launched = mgrs[0]._leader_prepare_spill_progress_cp(bundles[0].ctx)
        assert popped == 4
        assert len(launched) == 2  # Strictly capped at 2 * 128 == 256 == max_spill_pin_tokens!
        assert mgrs[0].spills_dropped >= 2
        # Clean up staged leader slots/pins before next sub-test.
        for _, sp in launched:
            mgrs[0].store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
            mgrs[0].store.release_ring_slot(sp.ring_slot)
        mgrs[0].store._free_ring_slots.clear()
        mgrs[0].store._free_ring_slots.extend([0, 1])
        for r in range(2):
            bundles[r].radix.clear_tree_nodes()

        # 5. Post-alloc failure on rank 1 unwinds local allocs AND rank 0's tx/waiter/slab pins before raising!
        prompt_ids = list(range(1, 300))
        hashes = [9001, 9002]
        slot0, gen0 = mgrs[0].store.reserve_write_slot((9001, 128))
        mgrs[0].store.finish_write_slot(slot0, gen0, success=True)
        slot1, gen1 = mgrs[0].store.reserve_write_slot((9002, 256))
        mgrs[0].store.finish_write_slot(slot1, gen1, success=True)
        reqs = [_FakeReq(701, prompt_ids, hashes, hash_page_size=128, big_page_num=1, radix_cache=bundles[r].radix) for r in range(2)]
        for r in range(2):
            bundles[r].ctx.requests_mapping = {701: reqs[r]}
        orig_big_alloc_r1 = bundles[1].att_mgr.bounded_att_big_page_allocator.alloc
        bundles[1].att_mgr.bounded_att_big_page_allocator.alloc = lambda n: (_ for _ in ()).throw(RuntimeError("injected alloc boom"))
        errs = [None, None]

        def _try_admit(r: int):
            try:
                mgrs[r].maybe_start_restores([reqs[r]], bundles[r].ctx)
            except BaseException as exc:
                errs[r] = exc

        threads = [threading.Thread(target=_try_admit, args=(r,), daemon=True) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        bundles[1].att_mgr.bounded_att_big_page_allocator.alloc = orig_big_alloc_r1
        assert all(isinstance(e, RuntimeError) and "allocation diverged" in str(e) for e in errs)
        # Zero leaks on BOTH ranks: allocators completely restored, no dangling tx/waiters, 0 pinned slab slots!
        for r in range(2):
            assert bundles[r].att_mgr.full_att_allocator.can_use_mem_size == 1024
            assert bundles[r].att_mgr.bounded_att_big_page_allocator.free_count == 8
            assert not mgrs[r]._inflight_restores
            assert not mgrs[r]._waiting_req_ids
        assert all(m.pin_count == 0 for m in mgrs[0].store._slots)

        # 6. CUDA .query() exception on h2d_event (rank 1) & d2h_event (rank 0) with confirmable sync still reaches collective!
        class _BoomEvent:
            def query(self):
                raise RuntimeError("injected CUDA event query error")

            def synchronize(self):
                return None

        # (6a) Restore h2d_event.query() throws on rank 1 -> both ranks reach collective & abort cleanly!
        for r in range(2):
            mems = bundles[r].att_mgr.full_att_allocator.alloc(128)
            bslots = bundles[r].att_mgr.bounded_att_big_page_allocator.alloc(1)
            rslot = mgrs[r].store.acquire_ring_slot()
            p = _RestorePageState(
                key=(9001, 128),
                prefix_end=128,
                slab_slot=slot0 if r == 0 else slot0,
                kv_mems_cpu=mems,
                big_page_slot=bslots[0],
                ring_slot=rslot,
                h2d_event=_BoomEvent() if r == 1 else None,
                stage="h2d_copy" if r == 1 else "done",
            )
            if r == 0:
                mgrs[0].store.release_ring_slot(rslot)
                p.ring_slot = None
                mgrs[0].store._slots[slot0].pin_count += 1
            tx = _InflightRestore(
                waiter_req_ids={701},
                waiter_started_at={701: time.monotonic()},
                waiter_target_end={701: 128},
                restoring_keys=frozenset({(9001, 128)}),
                generation=mgrs[0].store.generation,
                start_len=0,
                target_end=128,
                ancestor_node=None,
                token_ids=torch.zeros((128,), dtype=torch.int64),
                pages=[p],
                txid=888,
            )
            mgrs[r]._inflight_restores.append(tx)
            mgrs[r]._waiting_req_ids[701] = tx
        # Two PROGRESS ticks: tick 1 detects rank 1 local_failed & aborts; tick 2 drains & frees everything!
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        for r in range(2):
            assert not mgrs[r]._inflight_restores
            assert bundles[r].att_mgr.full_att_allocator.can_use_mem_size == 1024
            assert bundles[r].att_mgr.bounded_att_big_page_allocator.free_count == 8
            assert mgrs[r].store.free_ring_slot_count == 2
        assert mgrs[0].store._slots[slot0].pin_count == 0

        # (6b) Spill d2h_event.query() throws on leader -> reaches _sync_spills_cp & releases HBM ref in lockstep!
        from lightllm.common.kv_cache.host_prefix_l2 import _CpPeerSpillPin

        for r in range(2):
            b = bundles[r]
            mems = b.att_mgr.full_att_allocator.alloc(128)
            bslots = b.att_mgr.bounded_att_big_page_allocator.alloc(1)
            b.radix.insert(
                key=torch.arange(128, dtype=torch.int64),
                value=mems,
                block_hashs=[9999],
                block_state_idxs=[None],
                len_to_big_page_id=SortedDict({128: bslots[0]}),
                l2_eligible=False,
            )
            node = b.radix.root_node.children[9999]
            b.radix.add_node_ref_counter(node)
            if r == 0:
                rslot = mgrs[0].store.acquire_ring_slot()
                sslot, sgen = mgrs[0].store.reserve_write_slot((9999, 128))
                mgrs[0]._inflight_spills.append(
                    _InflightSpill(
                        node=node,
                        key=(9999, 128),
                        slab_slot=sslot,
                        ring_slot=rslot,
                        generation=sgen,
                        d2h_event=_BoomEvent(),
                        txid=999,
                    )
                )
            else:
                mgrs[1]._cp_peer_spill_pins[999] = _CpPeerSpillPin(txid=999, node=node)
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        for r in range(2):
            assert bundles[r].radix.root_node.children[9999].ref_counter == 0
        assert not mgrs[0]._inflight_spills
        assert not mgrs[1]._cp_peer_spill_pins
        assert mgrs[0].store.free_ring_slot_count == 2

        # 7. Duplicate-page commit preserves big_page_slot if full_att_allocator.free() raises!
        b0 = bundles[0]
        dup_mems = b0.att_mgr.full_att_allocator.alloc(128)
        dup_bslots = b0.att_mgr.bounded_att_big_page_allocator.alloc(1)
        dup_page = _RestorePageState(
            key=(9999, 128), prefix_end=128, slab_slot=-1, kv_mems_cpu=dup_mems, big_page_slot=dup_bslots[0], stage="done"
        )
        dup_tx = _InflightRestore(
            waiter_req_ids=set(),
            waiter_started_at={},
            waiter_target_end={},
            restoring_keys=frozenset({(9999, 128)}),
            generation=mgrs[0].store.generation,
            start_len=0,
            target_end=128,
            ancestor_node=None,
            token_ids=torch.arange(128, dtype=torch.int64),
            pages=[dup_page],
            txid=1001,
        )
        orig_free = b0.att_mgr.full_att_allocator.free
        fail_once = [True]

        def _flaky_free(x):
            if fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("injected free failure")
            return orig_free(x)

        b0.att_mgr.full_att_allocator.free = _flaky_free
        c_ok, _, _ = mgrs[0]._commit_restore_tx_cp(dup_tx, b0.ctx)
        b0.att_mgr.full_att_allocator.free = orig_free
        assert c_ok == 0
        # Because ownership was NOT cleared before free() succeeded, except handler's _free_detached_restore_resources
        # cleanly freed BOTH kv_mems_cpu and big_page_slot with zero leak!
        assert dup_page.kv_mems_cpu is None and dup_page.big_page_slot == -1
        assert b0.att_mgr.full_att_allocator.can_use_mem_size == 1024 - 128  # Only radix node 9999 remains
        assert b0.att_mgr.bounded_att_big_page_allocator.free_count == 8 - 1
    finally:
        for m in mgrs:
            m.close()


def _mp_cp_l2_gpu_worker(rank: int, cp_size: int, service_name: str, nonce: int, shm_dir: str, out_dir: str):
    """Real multi-GPU spawned worker proving CP L2 spill -> shared slab -> restore -> nonleader PD pack."""
    import os
    from lightllm.distributed.shm_collectives import ShmNodeCollective
    from lightllm.common.attention_state.manager import AttentionStateManager
    from lightllm.common.attention_state import pd_operator as pd_op_mod
    from lightllm.server.router.model_infer.mode_backend.pd.resource_io import copy_page

    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    os.environ["LIGHTLLM_ENABLE_HOST_PREFIX_L2"] = "1"
    os.environ["LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP"] = "1"
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name

    hash_page_size = 128
    big_page_num = 4
    big_page_tokens = hash_page_size * big_page_num  # 512
    num_pages = 4
    total_toks = num_pages * big_page_tokens  # 2048
    token_capacity = big_page_tokens * 8  # 4096
    big_page_capacity = 8

    # Use real AttentionStateManager so real PD copy_page works on non-leader GPU!
    os.environ["LIGHTLLM_START_ARGS"] = json.dumps(
        asdict(StartArgs(cpu_cache_token_page_size=256, pd_kv_page_size=big_page_tokens, enable_dp_prompt_cache_fetch=False))
    )
    get_env_start_args.cache_clear()
    pd_op_mod.get_env_start_args = lambda: SimpleNamespace(pd_kv_page_size=big_page_tokens)

    c1 = CompressedAttentionState(
        layout_config=CompressedAttentionConfig(
            logical_layer_groups=((20,),),
            compress_ratio=1,
            kv_dim=512,
            rope_dim=64,
            block_token_size=hash_page_size,
            indexer_dim=128,
            tp_rank=rank,
            tp_world_size=cp_size,
        ),
        page_size=hash_page_size,
        device=device,
    )
    c2 = CompressedAttentionState(
        layout_config=CompressedAttentionConfig(
            logical_layer_groups=((2, 8, 14),),
            compress_ratio=2,
            kv_dim=512,
            rope_dim=64,
            block_token_size=hash_page_size,
            indexer_dim=128,
            tp_rank=rank,
            tp_world_size=cp_size,
        ),
        page_size=hash_page_size,
        device=device,
    )
    c1.allocate_storage(token_capacity)
    c2.allocate_storage(token_capacity)
    swa = FP8E8M0SlidingWindowState(
        config=FP8E8M0SlidingWindowConfig(
            logical_layer_ids=(0, 1, 2),
            window_size=128,
            kv_dim=512,
            rope_dim=64,
            tp_rank=rank,
            tp_world_size=cp_size,
        ),
        request_capacity=4,
        mtp_step=0,
        device=device,
    )
    swa.initialize_page_pools(big_page_capacity=big_page_capacity, small_page_capacity=4, device="cpu", pin_memory=True)
    comp = WindowCompressorState(
        config=WindowCompressorStateConfig(
            logical_layer_ids=(2, 8, 14),
            window_size=2,
            compress_stride=2,
            candidate_dim=512,
            target="kv",
            tp_rank=rank,
            tp_world_size=cp_size,
        ),
        request_capacity=4,
        mtp_step=0,
        device=device,
    )
    comp.initialize_page_pools(big_page_capacity=big_page_capacity, device="cpu", pin_memory=False)

    att_mgr = AttentionStateManager(request_capacity=4)
    att_mgr.register_state("main", c1)
    att_mgr.register_state("main", c2)
    att_mgr.register_state("main", swa)
    att_mgr.register_state("main", comp)
    att_mgr.finish_state_registration()
    att_mgr.full_att_allocator = _TokenAllocator(token_capacity, reverse_free_order=True)
    att_mgr.bounded_att_big_page_allocator = _SlotAllocator(big_page_capacity)
    att_mgr.bounded_att_small_page_allocator = _SlotAllocator(4)

    radix = HybridAttPagedRadixCache(
        total_token_num=token_capacity,
        rank_in_node=rank,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        att_state_manager=att_mgr,
        hot_pin_min_hits=0,
        hot_pin_max_fraction=0.0,
    )
    args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_cp=True,
        enable_rl=False,
        nnodes=1,
        linear_att_hash_page_size=hash_page_size,
        linear_att_page_block_num=big_page_num,
        page_size=hash_page_size,
        enable_cpu_cache=False,
        enable_prompt_logprobs=False,
        enable_return_routed_experts=False,
        cpu_cache_token_page_size=256,
    )
    backend = SimpleNamespace(
        args=args,
        dp_world_size=cp_size,
        rank_in_dp=rank,
        dp_rank_in_node=0,
        dp_size_in_node=1,
        nnodes=1,
        is_hybrid_att_model=True,
        radix_cache=radix,
        model=SimpleNamespace(att_state_manager=att_mgr, enable_prefill_cp=True, cp_rank_=rank, cp_size_=cp_size),
        host_prefix_l2=None,
    )
    overlap_stream = torch.cuda.Stream(device=device)
    ctx = SimpleNamespace(
        radix_cache=radix,
        att_state_manager=att_mgr,
        args=args,
        backend=backend,
        is_hybrid_att_model=True,
        radix_cache_insert_epoch=0,
        requests_mapping={},
        infer_req_ids=[],
        get_overlap_stream=lambda: overlap_stream,
        get_can_alloc_token_num=lambda: (
            att_mgr.full_att_allocator.can_use_mem_size
            + int(radix.get_tree_total_tokens_num() - radix.get_refed_tokens_num())
        ),
    )

    coll = ShmNodeCollective(
        name="l2_mp_test",
        rank=rank,
        world_size=cp_size,
        max_elems=64,
        create=(rank == 0),
        service_name=service_name,
        generation=str(nonce),
        shm_dir=shm_dir,
    )
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=big_page_tokens * 2,
        min_restore_tokens=big_page_tokens,
        max_pages_override=8,
        ring_slots=2,
        max_pages_per_restore=8,
        max_restore_wait_s=5.0,
        max_spill_pin_tokens=big_page_tokens * 8,
        spill_headroom_tokens=big_page_tokens,
        restore_headroom_tokens=big_page_tokens,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    l2 = HostPrefixL2Manager.maybe_create(backend, config=cfg, cp_collective=coll, shm_dir=shm_dir)
    assert l2 is not None and l2.is_cp_mode
    backend.host_prefix_l2 = l2

    try:
        # Build fragmented physical pages with identical deterministic data on ALL GPUs.
        gen_cpu = torch.Generator(device="cpu").manual_seed(2026)
        ref_c1 = torch.randint(1, 250, (1, total_toks, 1, c1.config.token_slot_bytes), dtype=torch.uint8, generator=gen_cpu)
        ref_c2 = torch.randint(1, 250, (1, total_toks, 1, c2.config.token_slot_bytes), dtype=torch.uint8, generator=gen_cpu)
        ref_swa = torch.randint(1, 250, (num_pages, *swa.big_pages_pool.buffer.shape[1:]), dtype=torch.uint8, generator=gen_cpu)

        # Fragment allocator free list identically across all CP ranks!
        frag_a = att_mgr.full_att_allocator.alloc(big_page_tokens)
        frag_b = att_mgr.full_att_allocator.alloc(big_page_tokens)
        att_mgr.full_att_allocator.free(frag_a)
        mems = att_mgr.full_att_allocator.alloc(total_toks)
        att_mgr.full_att_allocator.free(frag_b)
        slots = att_mgr.bounded_att_big_page_allocator.alloc(num_pages)

        c1.storage[:, mems.to(device)] = ref_c1.to(device)
        c2.storage[:, mems.to(device)] = ref_c2.to(device)
        for p_i, s_id in enumerate(slots):
            swa.big_pages_pool.buffer[s_id].copy_(ref_swa[p_i])
        torch.cuda.synchronize(device)

        # Capture leader's pre-eviction PD page 0 reference bytes.
        page_bytes = att_mgr.get_pd_operator().get_page_bytes()
        if rank == 0:
            ref_pd = torch.zeros((1, page_bytes), dtype=torch.uint8, device=device)
            copy_page(
                node_att_managers=[att_mgr],
                pd_page_buffers=ref_pd,
                pd_page_index=0,
                dp_rank_in_node=0,
                tp_world_size=1,
                token_indices=mems[:big_page_tokens].to(device),
                write_to_pd_page=True,
                task_kind="kv",
            )
            torch.cuda.synchronize(device)
            torch.save(ref_pd.cpu(), os.path.join(out_dir, "ref_pd.pt"))

        prompt_ids = list(range(1000, 1000 + total_toks + 17))
        hashes_128 = [((1 << 126) | ((i + 1) * 0xBF58476D1CE4E5B9)) for i in range(num_pages * big_page_num)]
        len_to_big = SortedDict({(i + 1) * big_page_tokens: slots[i] for i in range(num_pages)})
        radix.insert(
            key=torch.tensor(prompt_ids[:total_toks], dtype=torch.int64),
            value=mems,
            block_hashs=hashes_128,
            block_state_idxs=[None] * (num_pages * big_page_num),
            len_to_big_page_id=len_to_big,
            l2_eligible=True,
        )

        # Pump until all 4 pages spill to shared /dev/shm slab (ONLY rank 0 spills!).
        for _ in range(100):
            l2.poll_transfers(ctx)
            l2.maybe_start_restores([], ctx)
            done_flag = 1 if (rank == 0 and l2.spills_completed == num_pages and not l2._inflight_spills) else 0
            if int(coll.all_reduce_int64([done_flag], op="max")[0]) == 1:
                break
            time.sleep(0.002)
        if rank == 0:
            assert l2.spills_completed == num_pages
        else:
            assert l2.spills_completed == 0
            assert len(l2._cp_peer_spill_pins) == 0

        # Evict HBM & POISON all GPU storage and CPU big_pages_pool on EVERY rank!
        radix.clear_tree_nodes()
        c1.storage.fill_(0x5A)
        c2.storage.fill_(0x5A)
        swa.big_pages_pool.buffer.fill_(0x5A)
        torch.cuda.synchronize(device)

        # Cold request arrives on all CP ranks -> lockstep restore from shared /dev/shm slab!
        req = _FakeReq(
            901, prompt_ids, hashes_128, hash_page_size=hash_page_size, big_page_num=big_page_num, radix_cache=radix
        )
        ctx.requests_mapping = {901: req}
        started = l2.maybe_start_restores([req], ctx)
        assert started == 1
        assert l2.is_req_waiting_restore(901, 0.0)

        committed = 0
        for _ in range(200):
            committed += l2.poll_transfers(ctx)
            l2.maybe_start_restores([req], ctx)
            if not l2._inflight_restores:
                break
            time.sleep(0.002)
        assert committed == total_toks
        assert not l2.is_req_waiting_restore(901, 0.0)
        torch.cuda.synchronize(device)

        # Verify bit-exact GPU KV + CPU SWA restoration on EVERY GPU!
        node, mlen, restored_mems = radix.match_prefix(
            torch.tensor(prompt_ids[:total_toks], dtype=torch.int64),
            block_hashs=hashes_128,
            update_refs=False,
            return_mem_indexes=True,
        )
        assert mlen == total_toks
        assert torch.equal(c1.storage[:, restored_mems.to(device)].cpu(), ref_c1)
        assert torch.equal(c2.storage[:, restored_mems.to(device)].cpu(), ref_c2)
        cur = node
        for p_i in range(num_pages - 1, -1, -1):
            assert torch.equal(swa.big_pages_pool.buffer[cur.big_page_buffer_idx], ref_swa[p_i])
            cur = cur.parent

        # Verify identical allocator free-list & radix epoch across all CP ranks!
        free_digest = hash(tuple(att_mgr.full_att_allocator._free)) & 0x3FFFFFFFFFFFFFFF
        check = coll.all_reduce_int64([free_digest, ctx.radix_cache_insert_epoch], op="min")
        check_max = coll.all_reduce_int64([free_digest, ctx.radix_cache_insert_epoch], op="max")
        assert int(check[0]) == int(check_max[0]) and int(check[1]) == int(check_max[1])

        # Non-leader hardware PD check: pack restored KV page 0 from non-leader GPU (rank == cp_size - 1)
        # using resource_io._enable_all_regions_write path (via local replica) & verify byte-exact match!
        if rank == cp_size - 1:
            # Build minimal rank0-replicated view + our restored non-leader att_mgr to exercise prefer_local_replica_rank.
            from lightllm.server.router.model_infer.mode_backend.pd.resource_io import _enable_all_regions_write

            got_pd = torch.zeros((1, page_bytes), dtype=torch.uint8, device=device)
            op = att_mgr.get_pd_operator()
            write_layouts = _enable_all_regions_write(op.get_pd_full_att_page_layouts())
            for st in att_mgr.get_full_attention_states():
                st.write_to_pd_page(
                    token_indices=restored_mems[:big_page_tokens].to(device),
                    pd_page_buffers=got_pd,
                    pd_page_index=0,
                    layout=write_layouts[st.state_name],
                )
            torch.cuda.synchronize(device)
            ref_pd = torch.load(os.path.join(out_dir, "ref_pd.pt"), weights_only=True)
            assert torch.equal(got_pd.cpu(), ref_pd), "Non-leader GPU L2-restored PD page mismatch!"
        coll.barrier()
    finally:
        l2.close()
        coll.close(unlink=(rank == 0))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires >= 2 CUDA GPUs for real multi-GPU CP L2 test",
)
@pytest.mark.parametrize("cp_size", [2, 4])
def test_real_multigpu_h200_cp_l2_spill_restore_and_nonleader_pd(cp_size, tmp_path):
    """Real spawned multi-GPU H200 CP2/CP4 test: ShmNodeCollective + shared /dev/shm slab +
    fragmented C1/C2/SWA spill->evict->poison->restore + non-leader PD byte-exact check."""
    import os
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < cp_size:
        pytest.skip(f"Requires {cp_size} CUDA GPUs, only {torch.cuda.device_count()} visible")

    shm_dir = str(tmp_path / "shm")
    out_dir = str(tmp_path / "out")
    os.makedirs(shm_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    service_name = f"cp_l2_mp_{cp_size}_{uuid.uuid4().hex[:8]}"
    nonce = 123456789 + cp_size

    mp.spawn(
        _mp_cp_l2_gpu_worker,
        args=(cp_size, service_name, nonce, shm_dir, out_dir),
        nprocs=cp_size,
        join=True,
    )
    # Zero leaked slab or collective files after clean exit!
    assert [f for f in os.listdir(shm_dir) if "lightllm_l2_slab" in f] == []


def test_cp_l2_p1_cuda_query_errors_fail_closed(monkeypatch, tmp_path):
    """P1 hardening: CUDA .query() errors never falsely advance to stage='done' or release
    ring slots / HBM refs without confirmed completion, and non-aborted txs skip drain check."""
    from lightllm.common.kv_cache.host_prefix_l2 import (
        _CpPeerSpillPin,
        _InflightRestore,
        _InflightSpill,
        _RestorePageState,
    )

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=256,
        min_restore_tokens=128,
        max_pages_override=8,
        ring_slots=2,
        max_pages_per_restore=8,
        max_spill_pin_tokens=256,
        spill_headroom_tokens=128,
        restore_headroom_tokens=128,
        spill_start_free_frac=1.0,
    )
    coll = _ThreadCollective(2)
    bundles = [
        _make_cp_rank_bundle(
            cp_rank=r, cp_size=2, hash_page_size=128, big_page_num=1, token_capacity=1024, big_page_capacity=8, device="cpu"
        )
        for r in range(2)
    ]
    mgrs = _run_parallel_ranks(
        2,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=str(tmp_path)
        ),
    )
    assert all(m is not None for m in mgrs)
    for b in bundles:
        for st in b.att_mgr.get_full_attention_states():
            st.write_to_cpu = lambda *a, **kw: None
            st.read_from_cpu = lambda *a, **kw: None

    try:
        slot0, gen0 = mgrs[0].store.reserve_write_slot((8101, 128))
        mgrs[0].store.finish_write_slot(slot0, gen0, success=True)
        prompt_ids = list(range(1, 300))
        reqs = [
            _FakeReq(801, prompt_ids, [8101], hash_page_size=128, big_page_num=1, radix_cache=bundles[r].radix)
            for r in range(2)
        ]
        for r in range(2):
            bundles[r].ctx.requests_mapping = {801: reqs[r]}

        # (1a) Non-aborted restore: _is_tx_locally_drained_cp is skipped; if called directly on a
        # failing event it sets local_failed=True, returns False, and never clears handles/advances to done.
        class _PendingThenBoomEvent:
            def __init__(self) -> None:
                self.query_calls = 0

            def query(self):
                self.query_calls += 1
                if self.query_calls == 1:
                    return False
                raise RuntimeError("injected query error after pending")

            def synchronize(self):
                raise RuntimeError("injected sync error")

        ev_1a = _PendingThenBoomEvent()
        for r in range(2):
            mems = bundles[r].att_mgr.full_att_allocator.alloc(128)
            bslots = bundles[r].att_mgr.bounded_att_big_page_allocator.alloc(1)
            rslot = mgrs[r].store.acquire_ring_slot()
            p = _RestorePageState(
                key=(8101, 128),
                prefix_end=128,
                slab_slot=slot0,
                kv_mems_cpu=mems,
                big_page_slot=bslots[0],
                ring_slot=rslot if r == 1 else None,
                h2d_event=ev_1a if r == 1 else None,
                cuda_submitted=(r == 1),
                stage="h2d_copy" if r == 1 else "done",
            )
            if r == 0:
                mgrs[0].store.release_ring_slot(rslot)
                mgrs[0].store._slots[slot0].pin_count += 1
            tx = _InflightRestore(
                waiter_req_ids={801},
                waiter_started_at={801: time.monotonic()},
                waiter_target_end={801: 128},
                restoring_keys=frozenset({(8101, 128)}),
                generation=mgrs[0].store.generation,
                start_len=0,
                target_end=128,
                ancestor_node=None,
                token_ids=torch.arange(128, dtype=torch.int64),
                pages=[p],
                txid=1101,
            )
            mgrs[r]._inflight_restores.append(tx)
            mgrs[r]._waiting_req_ids[801] = tx

        committed = _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        assert committed == [0, 0]
        # _is_tx_locally_drained_cp was skipped for non-aborted tx -> query() called exactly once!
        assert ev_1a.query_calls == 1
        tx1 = mgrs[1]._inflight_restores[0]
        assert tx1.local_failed is False and tx1.aborted is False
        assert tx1.pages[0].h2d_event is ev_1a and tx1.pages[0].cuda_submitted is True
        assert tx1.pages[0].stage == "h2d_copy"

        # Direct call to _is_tx_locally_drained_cp on query error marks local_failed and preserves handles.
        assert mgrs[1]._is_tx_locally_drained_cp(tx1) is False
        assert tx1.local_failed is True
        assert tx1.pages[0].h2d_event is ev_1a and tx1.pages[0].cuda_submitted is True

        # Next tick must abort (never falsely commit or release unproven ring/HBM/slab pins).
        committed = _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        assert committed == [0, 0]
        assert all(m._inflight_restores[0].aborted for m in mgrs)
        assert all(bundles[r].radix.get_tree_total_tokens_num() == 0 for r in range(2))
        assert tx1.pages[0].stage != "done"
        assert tx1.pages[0].h2d_event is ev_1a
        assert tx1.pages[0].ring_slot is not None
        assert mgrs[1].store.free_ring_slot_count == 1
        assert mgrs[0].store._slots[slot0].pin_count == 1

        # Tick 2 while sync still fails: still fail-closed (no ring/HBM/slab UAF).
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        assert len(mgrs[0]._inflight_restores) == 1 and len(mgrs[1]._inflight_restores) == 1
        assert tx1.pages[0].ring_slot is not None
        assert mgrs[1].store.free_ring_slot_count == 1
        assert mgrs[0].store._slots[slot0].pin_count == 1

        # Once synchronize() succeeds (CUDA completion confirmed), abort drains & frees all resources cleanly.
        ev_1a.synchronize = lambda: None
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        for r in range(2):
            assert not mgrs[r]._inflight_restores
            assert bundles[r].att_mgr.full_att_allocator.can_use_mem_size == 1024
            assert bundles[r].att_mgr.bounded_att_big_page_allocator.free_count == 8
            assert mgrs[r].store.free_ring_slot_count == 2
        assert mgrs[0].store._slots[slot0].pin_count == 0

        # (1b) Restore _advance_local_restores_cp query()+sync() failure fails closed on first tick.
        class _StickyBoomEvent:
            def __init__(self) -> None:
                self.allow_sync = False

            def query(self):
                raise RuntimeError("injected sticky CUDA query error")

            def synchronize(self):
                if not self.allow_sync:
                    raise RuntimeError("injected sticky CUDA sync error")

        ev_1b = _StickyBoomEvent()
        for r in range(2):
            mems = bundles[r].att_mgr.full_att_allocator.alloc(128)
            bslots = bundles[r].att_mgr.bounded_att_big_page_allocator.alloc(1)
            rslot = mgrs[r].store.acquire_ring_slot()
            p = _RestorePageState(
                key=(8101, 128),
                prefix_end=128,
                slab_slot=slot0,
                kv_mems_cpu=mems,
                big_page_slot=bslots[0],
                ring_slot=rslot if r == 1 else None,
                h2d_event=ev_1b if r == 1 else None,
                cuda_submitted=(r == 1),
                stage="h2d_copy" if r == 1 else "done",
            )
            if r == 0:
                mgrs[0].store.release_ring_slot(rslot)
                mgrs[0].store._slots[slot0].pin_count += 1
            tx = _InflightRestore(
                waiter_req_ids={801},
                waiter_started_at={801: time.monotonic()},
                waiter_target_end={801: 128},
                restoring_keys=frozenset({(8101, 128)}),
                generation=mgrs[0].store.generation,
                start_len=0,
                target_end=128,
                ancestor_node=None,
                token_ids=torch.arange(128, dtype=torch.int64),
                pages=[p],
                txid=1102,
            )
            mgrs[r]._inflight_restores.append(tx)
            mgrs[r]._waiting_req_ids[801] = tx

        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        tx1b = mgrs[1]._inflight_restores[0]
        assert tx1b.local_failed is True and tx1b.aborted is True
        assert tx1b.pages[0].stage == "h2d_copy"
        assert tx1b.pages[0].h2d_event is ev_1b and tx1b.pages[0].ring_slot is not None
        assert mgrs[1].store.free_ring_slot_count == 1
        assert mgrs[0].store._slots[slot0].pin_count == 1
        ev_1b.allow_sync = True
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        assert all(not m._inflight_restores for m in mgrs)
        assert all(m.store.free_ring_slot_count == 2 for m in mgrs)
        assert mgrs[0].store._slots[slot0].pin_count == 0

        # (1c) Spill d2h_event query()+sync() failure keeps HBM ref & ring slot held while still
        # completing _sync_spills_cp collective across ranks.
        ev_spill = _StickyBoomEvent()
        for r in range(2):
            b = bundles[r]
            mems = b.att_mgr.full_att_allocator.alloc(128)
            bslots = b.att_mgr.bounded_att_big_page_allocator.alloc(1)
            b.radix.insert(
                key=torch.arange(128, dtype=torch.int64),
                value=mems,
                block_hashs=[8201],
                block_state_idxs=[None],
                len_to_big_page_id=SortedDict({128: bslots[0]}),
                l2_eligible=False,
            )
            node = b.radix.root_node.children[8201]
            b.radix.add_node_ref_counter(node)
            if r == 0:
                rslot = mgrs[0].store.acquire_ring_slot()
                sslot, sgen = mgrs[0].store.reserve_write_slot((8201, 128))
                mgrs[0]._inflight_spills.append(
                    _InflightSpill(
                        node=node,
                        key=(8201, 128),
                        slab_slot=sslot,
                        ring_slot=rslot,
                        generation=sgen,
                        d2h_event=ev_spill,
                        cuda_submitted=True,
                        txid=1201,
                    )
                )
            else:
                mgrs[1]._cp_peer_spill_pins[1201] = _CpPeerSpillPin(txid=1201, node=node)

        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        assert len(mgrs[0]._inflight_spills) == 1
        assert mgrs[0]._inflight_spills[0].failed is True
        assert mgrs[0]._inflight_spills[0].d2h_event is ev_spill
        assert bundles[0].radix.root_node.children[8201].ref_counter == 1
        assert bundles[1].radix.root_node.children[8201].ref_counter == 1
        assert 1201 in mgrs[1]._cp_peer_spill_pins
        assert mgrs[0].store.free_ring_slot_count == 1
        assert mgrs[0].store.lookup_and_pin_prefix([(8201, 128)]) == []

        # Once sync succeeds, lockstep release drops spill cleanly without publishing to L2.
        ev_spill.allow_sync = True
        _run_parallel_ranks(2, lambda r: mgrs[r].poll_transfers(bundles[r].ctx))
        assert not mgrs[0]._inflight_spills
        assert not mgrs[1]._cp_peer_spill_pins
        assert bundles[0].radix.root_node.children[8201].ref_counter == 0
        assert bundles[1].radix.root_node.children[8201].ref_counter == 0
        assert mgrs[0].store.free_ring_slot_count == 2
        assert not mgrs[0].store.contains_key((8201, 128))
    finally:
        for m in mgrs:
            m.close()


def test_cp_l2_p1_admit_eviction_exception_and_mid_commit_unpin(monkeypatch, tmp_path):
    """P1 hardening: rank-local eviction exception between ADMIT votes fails closed without peer hang,
    follower spill replay drains through _OP_END before raising, and mid-commit divergence unpins leader
    slab slots and clears waiter/inflight state."""
    from lightllm.common.kv_cache.host_prefix_l2 import _InflightSpill

    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "1")
    cp_size = 4
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=256,
        min_restore_tokens=128,
        max_pages_override=8,
        ring_slots=2,
        max_pages_per_restore=8,
        max_spill_pin_tokens=256,
        spill_headroom_tokens=128,
        restore_headroom_tokens=128,
        spill_start_free_frac=1.0,
    )
    coll = _ThreadCollective(cp_size)
    bundles = [
        _make_cp_rank_bundle(
            cp_rank=r,
            cp_size=cp_size,
            hash_page_size=128,
            big_page_num=1,
            token_capacity=1024,
            big_page_capacity=8,
            device="cpu",
        )
        for r in range(cp_size)
    ]
    mgrs = _run_parallel_ranks(
        cp_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, cp_collective=coll.make_rank(r), shm_dir=str(tmp_path)
        ),
    )
    assert all(m is not None for m in mgrs)
    for b in bundles:
        for st in b.att_mgr.get_full_attention_states():
            st.write_to_cpu = lambda *a, **kw: None
            st.read_from_cpu = lambda *a, **kw: None

    try:
        slot0, gen0 = mgrs[0].store.reserve_write_slot((9101, 128))
        mgrs[0].store.finish_write_slot(slot0, gen0, success=True)
        slot1, gen1 = mgrs[0].store.reserve_write_slot((9102, 256))
        mgrs[0].store.finish_write_slot(slot1, gen1, success=True)

        prompt_ids = list(range(1, 400))
        hashes = [9101, 9102]
        reqs = [
            _FakeReq(901, prompt_ids, hashes, hash_page_size=128, big_page_num=1, radix_cache=bundles[r].radix)
            for r in range(cp_size)
        ]
        for r in range(cp_size):
            bundles[r].ctx.requests_mapping = {901: reqs[r]}

        # (2a) Rank 2 raises MemoryError in free_radix_cache_to_get_enough_token between the two ADMIT
        # all_reduce_int64 calls -> all 4 CP ranks reach the second vote, raise RuntimeError coherently
        # with zero hang or silent tree divergence, and leader unpins all slab slots cleanly.
        orig_evict_r2 = bundles[2].radix.free_radix_cache_to_get_enough_token

        def _oom_evict(_tokens):
            raise MemoryError("injected eviction MemoryError on rank 2")

        bundles[2].radix.free_radix_cache_to_get_enough_token = _oom_evict
        evict_errs = [None] * cp_size

        def _try_admit_evict(r: int):
            try:
                mgrs[r].maybe_start_restores([reqs[r]], bundles[r].ctx)
            except BaseException as exc:
                evict_errs[r] = exc

        threads = [threading.Thread(target=_try_admit_evict, args=(r,), daemon=True) for r in range(cp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "CP rank deadlocked on eviction exception between ADMIT votes"
        bundles[2].radix.free_radix_cache_to_get_enough_token = orig_evict_r2

        assert all(isinstance(e, RuntimeError) and "eviction diverged" in str(e) for e in evict_errs), evict_errs
        assert isinstance(evict_errs[2].__cause__, MemoryError)
        assert all(m.pin_count == 0 for m in mgrs[0].store._slots)
        for r in range(cp_size):
            assert not mgrs[r]._inflight_restores
            assert not mgrs[r]._waiting_req_ids
            assert bundles[r].att_mgr.full_att_allocator.can_use_mem_size == 1024
            assert bundles[r].att_mgr.bounded_att_big_page_allocator.free_count == 8

        # (2b) Mid-commit failure on page 1 of rank 2 raises commit diverged on all ranks AND cleanly
        # unpins leader slab slots, clears waiters, and removes the failed tx from _inflight_restores.
        started = _run_parallel_ranks(cp_size, lambda r: mgrs[r].maybe_start_restores([reqs[r]], bundles[r].ctx))
        assert started == [1, 1, 1, 1]
        assert sum(m.pin_count for m in mgrs[0].store._slots) == 2

        orig_insert_r2 = bundles[2].radix.insert_single_big_page_child
        insert_calls_r2 = [0]

        def _fail_second_page(*args, **kwargs):
            insert_calls_r2[0] += 1
            if insert_calls_r2[0] == 2:
                raise RuntimeError("injected mid-commit failure on page 2")
            return orig_insert_r2(*args, **kwargs)

        bundles[2].radix.insert_single_big_page_child = _fail_second_page
        rank_errors = [None] * cp_size
        for _ in range(100):
            step_errs = [None] * cp_size

            def _step(r: int):
                try:
                    mgrs[r].poll_transfers(bundles[r].ctx)
                except BaseException as exc:
                    step_errs[r] = exc

            threads = [threading.Thread(target=_step, args=(r,), daemon=True) for r in range(cp_size)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
                assert not t.is_alive(), "CP rank deadlocked during mid-commit failure"
            if any(e is not None for e in step_errs):
                rank_errors = step_errs
                break
            time.sleep(0.002)

        bundles[2].radix.insert_single_big_page_child = orig_insert_r2
        assert all(isinstance(e, RuntimeError) and "commit diverged" in str(e) for e in rank_errors), rank_errors
        # Leader slab pins are cleanly released in finally, and waiters / _inflight_restores have no zombies.
        assert all(m.pin_count == 0 for m in mgrs[0].store._slots)
        for r in range(cp_size):
            assert not mgrs[r]._waiting_req_ids
            assert not mgrs[r]._inflight_restores
        # Rank 2 inserted page 0 (128 tokens, 1 big page) and freed page 1 cleanly (zero allocator leak).
        assert bundles[2].att_mgr.full_att_allocator.can_use_mem_size == 1024 - 128
        assert bundles[2].att_mgr.bounded_att_big_page_allocator.free_count == 8 - 1

        # (2c) Follower spill replay error drains through _OP_END and propagates via collective
        # replay_ok vote so leader and all peers fail coherently without stranding leader in ADMIT.
        for r in range(cp_size):
            bundles[r].radix.clear_tree_nodes()
        b0 = bundles[0]
        mems0 = b0.att_mgr.full_att_allocator.alloc(128)
        bslot0 = b0.att_mgr.bounded_att_big_page_allocator.alloc(1)
        b0.radix.insert(
            key=torch.arange(128, dtype=torch.int64),
            value=mems0,
            block_hashs=[9301],
            block_state_idxs=[None],
            len_to_big_page_id=SortedDict({128: bslot0[0]}),
            l2_eligible=False,
        )
        node0 = b0.radix.root_node.children[9301]
        b0.radix.add_node_ref_counter(node0)
        rslot = mgrs[0].store.acquire_ring_slot()
        sslot, sgen = mgrs[0].store.reserve_write_slot((9301, 128))
        mgrs[0]._inflight_spills.append(
            _InflightSpill(
                node=node0,
                key=(9301, 128),
                slab_slot=sslot,
                ring_slot=rslot,
                generation=sgen,
                d2h_event=None,
                txid=4444,
            )
        )
        # Deliberately omit _cp_peer_spill_pins[4444] on rank 2 ONLY while ranks 1 and 3 are healthy:
        # all 4 CP ranks (including leader and healthy followers) must fail coherently without hanging.
        for r in (1, 3):
            br = bundles[r]
            mr = br.att_mgr.full_att_allocator.alloc(128)
            bsr = br.att_mgr.bounded_att_big_page_allocator.alloc(1)
            br.radix.insert(
                key=torch.arange(128, dtype=torch.int64),
                value=mr,
                block_hashs=[9301],
                block_state_idxs=[None],
                len_to_big_page_id=SortedDict({128: bsr[0]}),
                l2_eligible=False,
            )
            nr = br.radix.root_node.children[9301]
            br.radix.add_node_ref_counter(nr)
            from lightllm.common.kv_cache.host_prefix_l2 import _CpPeerSpillPin

            mgrs[r]._cp_peer_spill_pins[4444] = _CpPeerSpillPin(txid=4444, node=nr)
        spill_errs = [None] * cp_size

        def _poll_spill(r: int):
            try:
                mgrs[r].poll_transfers(bundles[r].ctx)
            except BaseException as exc:
                spill_errs[r] = exc

        threads = [threading.Thread(target=_poll_spill, args=(r,), daemon=True) for r in range(cp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "CP leader/peers deadlocked on follower spill replay error"
        assert isinstance(spill_errs[0], RuntimeError) and "spill replay diverged" in str(spill_errs[0])
        assert isinstance(spill_errs[1], RuntimeError) and "spill replay diverged" in str(spill_errs[1])
        assert isinstance(spill_errs[2], RuntimeError) and "missing spill pin" in str(spill_errs[2])
        assert isinstance(spill_errs[3], RuntimeError) and "spill replay diverged" in str(spill_errs[3])
    finally:
        for m in mgrs:
            m.close()


def test_cp_l2_p2_close_shm_collectives_and_slab_fd_cleanup(monkeypatch, tmp_path):
    """P2 hardening: ModeBackend/DPChunkedPrefillBackend.close_shm_collectives() closes host_prefix_l2
    idempotently, and _SharedShmSlab.create_collective closes raw fd/mmap on timeout/exception before
    finalizer installation."""
    import errno
    import os
    from lightllm.common.kv_cache.host_prefix_l2 import _SharedShmSlab
    from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
    from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend

    # (3a) close_shm_collectives() on ModeBackend and DPChunkedPrefillBackend closes host_prefix_l2 idempotently
    # and still closes remaining SHM collectives even if host_prefix_l2.close() raises.
    class _SpyL2:
        def __init__(self, fail: bool = False) -> None:
            self.calls = 0
            self.fail = fail

        def close(self) -> None:
            self.calls += 1
            if self.fail:
                raise RuntimeError("injected l2 close error")

    class _SpyColl:
        def __init__(self, fail: bool = False) -> None:
            self._is_creator = True
            self.closed = 0
            self.fail = fail

        def close(self, unlink: bool = False) -> None:
            self.closed += 1
            if self.fail:
                raise RuntimeError("injected collective close error")

    base_b = object.__new__(ModeBackend)
    spy_l2_base = _SpyL2()
    spy_tp_base = _SpyColl()
    base_b.host_prefix_l2 = spy_l2_base
    base_b._shm_tp_sched = spy_tp_base
    base_b.close_shm_collectives()
    base_b.close_shm_collectives()
    assert spy_l2_base.calls == 1
    assert base_b.host_prefix_l2 is None
    assert spy_tp_base.closed == 1

    dp_b = object.__new__(DPChunkedPrefillBackend)
    spy_l2_dp = _SpyL2(fail=True)
    spy_io_dp = _SpyColl(fail=True)
    spy_tp_dp = _SpyColl()
    dp_b.host_prefix_l2 = spy_l2_dp
    dp_b._shm_node_io = spy_io_dp
    dp_b._shm_tp_sched = spy_tp_dp
    dp_b._shm_collectives_initialized = True
    dp_b.close_shm_collectives()
    dp_b.close_shm_collectives()
    assert spy_l2_dp.calls == 1
    assert dp_b.host_prefix_l2 is None
    assert spy_io_dp.closed == 1 and dp_b._shm_node_io is None
    assert spy_tp_dp.closed == 1 and dp_b._shm_tp_sched is None
    assert dp_b._shm_collectives_initialized is False

    # (3b) _SharedShmSlab.create_collective closes raw fd & mmap on collective timeout before finalizer install.
    cfg = HostPrefixL2Config(enabled=True, max_pages_override=2, advise_hugepage=False)
    orig_open = os.open

    # Case i: timeout on the final all_reduce_int64 (after open + unlink + ftruncate + mmap).
    opened_fds_final: list[int] = []

    def _track_open_final(path, flags, *args, **kwargs):
        fd = orig_open(path, flags, *args, **kwargs)
        if "lightllm_l2_slab" in str(path):
            opened_fds_final.append(fd)
        return fd

    class _TimeoutFinalAllReduce:
        def __init__(self, inner):
            self._inner = inner
            self._ar_calls = 0

        def broadcast_int64(self, values, src=0, out=None, timeout_sec=None):
            return self._inner.broadcast_int64(values, src=src, out=out, timeout_sec=timeout_sec)

        def all_reduce_int64(self, values, op="sum", out=None, timeout_sec=None):
            self._ar_calls += 1
            if self._ar_calls == 2:
                raise TimeoutError("injected timeout on final map_ok all_reduce_int64")
            return self._inner.all_reduce_int64(values, op=op, out=out, timeout_sec=timeout_sec)

    monkeypatch.setattr(os, "open", _track_open_final)
    coll = _ThreadCollective(2)
    errs = [None, None]

    def _run_create_final(r: int):
        try:
            _SharedShmSlab.create_collective(
                cp_collective=_TimeoutFinalAllReduce(coll.make_rank(r)),
                cp_rank=r,
                dp_rank_in_node=0,
                dp_size_in_node=1,
                num_pages=2,
                page_bytes=4096,
                config=cfg,
                service_name="test_fd_final",
                nonce=777001,
                shm_dir=str(tmp_path),
            )
        except BaseException as exc:
            errs[r] = exc

    threads = [threading.Thread(target=_run_create_final, args=(r,), daemon=True) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    monkeypatch.setattr(os, "open", orig_open)

    assert all(isinstance(e, TimeoutError) for e in errs)
    assert len(opened_fds_final) == 2
    for fd in opened_fds_final:
        with pytest.raises(OSError) as exc_info:
            os.fstat(fd)
        assert exc_info.value.errno == errno.EBADF
    assert [f for f in os.listdir(tmp_path) if "lightllm_l2_slab" in f] == []

    # Case ii: timeout on initial broadcast_int64 after leader os.open -> closes fd AND unlinks rendezvous path.
    opened_fds_early: list[int] = []

    def _track_open_early(path, flags, *args, **kwargs):
        fd = orig_open(path, flags, *args, **kwargs)
        if "lightllm_l2_slab" in str(path):
            opened_fds_early.append(fd)
        return fd

    class _TimeoutEarlyBroadcast:
        def broadcast_int64(self, values, src=0, out=None, timeout_sec=None):
            raise TimeoutError("injected timeout on create_meta broadcast_int64")

        def all_reduce_int64(self, values, op="sum", out=None, timeout_sec=None):
            raise AssertionError("should not reach all_reduce_int64")

    monkeypatch.setattr(os, "open", _track_open_early)
    with pytest.raises(TimeoutError):
        _SharedShmSlab.create_collective(
            cp_collective=_TimeoutEarlyBroadcast(),
            cp_rank=0,
            dp_rank_in_node=0,
            dp_size_in_node=1,
            num_pages=2,
            page_bytes=4096,
            config=cfg,
            service_name="test_fd_early",
            nonce=777002,
            shm_dir=str(tmp_path),
        )
    monkeypatch.setattr(os, "open", orig_open)
    assert len(opened_fds_early) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds_early[0])
    assert exc_info.value.errno == errno.EBADF
    assert [f for f in os.listdir(tmp_path) if "lightllm_l2_slab" in f] == []

    # Case iii: os.fstat raises right after leader os.open -> closes fd AND unlinks rendezvous path.
    opened_fds_fstat: list[int] = []
    orig_fstat = os.fstat

    def _track_open_fstat(path, flags, *args, **kwargs):
        fd = orig_open(path, flags, *args, **kwargs)
        if "lightllm_l2_slab" in str(path):
            opened_fds_fstat.append(fd)
        return fd

    def _boom_fstat(fd):
        if fd in opened_fds_fstat:
            raise OSError(errno.EIO, "injected fstat error")
        return orig_fstat(fd)

    monkeypatch.setattr(os, "open", _track_open_fstat)
    monkeypatch.setattr(os, "fstat", _boom_fstat)
    coll_fstat = _ThreadCollective(2)
    res_fstat = _run_parallel_ranks(
        2,
        lambda r: _SharedShmSlab.create_collective(
            cp_collective=coll_fstat.make_rank(r),
            cp_rank=r,
            dp_rank_in_node=0,
            dp_size_in_node=1,
            num_pages=2,
            page_bytes=4096,
            config=cfg,
            service_name="test_fd_fstat",
            nonce=777003,
            shm_dir=str(tmp_path),
        ),
    )
    monkeypatch.setattr(os, "open", orig_open)
    monkeypatch.setattr(os, "fstat", orig_fstat)
    assert res_fstat == [None, None]
    assert len(opened_fds_fstat) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds_fstat[0])
    assert exc_info.value.errno == errno.EBADF
    assert [f for f in os.listdir(tmp_path) if "lightllm_l2_slab" in f] == []


# ---------------------------------------------------------------------------
# 10. P0 Progressive Commit, Copied Small-Tail Restore & Spill Unblocking Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_progressive_commit_preserves_prefix_on_timeout_early_release_and_late_join():
    """Verify progressive contiguous-prefix commit, early short-follower release, late nonzero-offset join, and timeout preservation."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=6,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=6, seed=9101, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 6
        h.radix.clear_tree_nodes()

        # Leader wants all 6 big pages; short follower wants only the first 4 big pages (shares >= 50%).
        leader = _FakeReq(
            req_id=9101,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        short_follower = _FakeReq(
            req_id=9102,
            token_ids=rec.token_ids[: 4 * h.big_page_tokens] + [2],
            block_hashs=rec.hashes[: 4 * h.big_page_num],
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {leader.req_id: leader, short_follower.req_id: short_follower}

        assert h.l2.maybe_start_restores([leader, short_follower], h.ctx) == 1
        assert len(h.l2._inflight_restores) == 1
        tx = h.l2._inflight_restores[0]
        assert leader.req_id in tx.waiter_req_ids
        assert short_follower.req_id in tx.waiter_req_ids

        # Advance until first 2 pages publish progressively (ring_slots=2 -> wave 1 publishes pages 0..1).
        deadline = time.monotonic() + 5.0
        while tx.published_count < 2 and time.monotonic() < deadline:
            h.l2.poll_transfers(h.ctx)
            time.sleep(0.001)
        assert tx.published_count >= 2
        assert h.radix.get_tree_total_tokens_num() >= 2 * h.big_page_tokens
        assert tx.start_len == 0  # Base remains immutable.

        # Late follower already matched pages 0..1 in HBM and joins the in-flight tx at nonzero offset=2!
        late_follower = _FakeReq(
            req_id=9103,
            token_ids=rec.token_ids + [3],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        late_follower._hybrid_match_radix_cache()
        assert late_follower.cur_kv_len == tx.published_end
        h.ctx.requests_mapping[late_follower.req_id] = late_follower
        assert h.l2.maybe_start_restores([late_follower], h.ctx) == 0
        if tx.published_count < 6:
            assert late_follower.req_id in tx.waiter_req_ids
            assert tx.waiter_target_end[late_follower.req_id] == 6 * h.big_page_tokens

        # Advance until page 4 publishes -> short_follower MUST be released early while leader continues!
        while tx.published_count < 4 and time.monotonic() < deadline:
            h.l2.poll_transfers(h.ctx)
            time.sleep(0.001)
        assert tx.published_count >= 4
        assert not h.l2.is_req_waiting_restore_readonly(short_follower.req_id)

        # Now time out leader & late_follower mid-tx (if still waiting) -> already-published >=4 pages MUST stay in radix!
        far_future = time.monotonic() + 100.0
        h.l2.is_req_waiting_restore(leader.req_id, far_future)
        h.l2.is_req_waiting_restore(late_follower.req_id, far_future)
        _poll_until_idle(h.l2, h.ctx)
        assert h.radix.get_tree_total_tokens_num() >= 4 * h.big_page_tokens
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)

        if late_follower.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(late_follower.shared_kv_node)
            late_follower.shared_kv_node = None
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_progressive_commit_failure_and_flush_with_inflight_h2d(monkeypatch):
    """Astra F2: insertion failure & flush with 1 published page, 1 H2D page, and 1 queued page drain with 0 leaks."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=4, seed=9201, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        req = _FakeReq(
            req_id=9201,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req.req_id: req}
        assert h.l2.maybe_start_restores([req], h.ctx) == 1
        tx = h.l2._inflight_restores[0]

        # Wait for page 0 cpu_copy done, inject commit failure on page 1 while pages 2..3 remain queued.
        orig_insert = h.radix.insert_single_big_page_child
        calls = {"n": 0}

        def _fail_second_insert(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected page-1 commit failure")
            return orig_insert(*args, **kwargs)

        monkeypatch.setattr(h.radix, "insert_single_big_page_child", _fail_second_insert)
        _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(h.radix, "insert_single_big_page_child", orig_insert)

        # Page 0 was safely published and preserved; pages 1..3 drained cleanly with 0 allocator leaks.
        assert h.radix.get_tree_total_tokens_num() == h.big_page_tokens
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
        assert h.radix.get_refed_tokens_num() == 0

        # Now test on_flush_cache() mid-progressive-restore (after wave 1 published, wave 2 in flight).
        h.radix.clear_tree_nodes()
        req2 = _FakeReq(
            req_id=9202,
            token_ids=rec.token_ids + [2],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req2.req_id: req2}
        assert h.l2.maybe_start_restores([req2], h.ctx) == 1
        tx2 = h.l2._inflight_restores[0]
        deadline = time.monotonic() + 5.0
        while tx2.published_count < 2 and time.monotonic() < deadline:
            h.l2.poll_transfers(h.ctx)
            time.sleep(0.001)
        h.radix.flush_cache()
        assert h.radix.get_tree_total_tokens_num() == 0
        assert h.radix.get_refed_tokens_num() == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_copied_small_tail_restore_root_and_big_ancestor():
    """Astra F1: clean copied-tail HBM hits (root+tail and big-ancestor+tail) restore big pages from L2 and rematch cleanly."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=4,
        max_pages_per_restore=8,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        ctx = h.ctx
        ctx.probe_hybrid_prefix_len = InferenceContext.probe_hybrid_prefix_len.__get__(ctx, InferenceContext)
        ctx.release_unstarted_prefix_cache = InferenceContext.release_unstarted_prefix_cache.__get__(
            ctx, InferenceContext
        )
        ctx._free_req_mem_without_radix_insert = InferenceContext._free_req_mem_without_radix_insert.__get__(
            ctx, InferenceContext
        )
        ctx.try_rematch_unstarted_req = InferenceContext.try_rematch_unstarted_req.__get__(ctx, InferenceContext)

        # Insert 4 big pages and spill all 4 to L2.
        rec = _insert_filled_pages(h, num_big_pages=4, seed=9301, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 4

        # Case A: root + copied small-page tail (shared_kv_node=None, cur_kv_len=hash_page_size, hold_kv_len=hash_page_size).
        h.radix.clear_tree_nodes()
        priv_tail_a = h.att_mgr.full_att_allocator.alloc(h.hash_page_size)
        assert priv_tail_a is not None
        req_a = _FakeReq(
            req_id=9301,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            cur_kv_len=h.hash_page_size,
            shared_kv_node=None,
            tail_small_page_buffer_id=None,
        )
        req_a.token_index.set_mems(priv_tail_a)
        h.ctx.requests_mapping = {req_a.req_id: req_a}
        assert h.l2.maybe_start_restores([req_a], h.ctx) == 1
        committed_a = _poll_until_idle(h.l2, h.ctx)
        assert committed_a == 4 * h.big_page_tokens
        # Rematch frees private tail and upgrades req_a to all 4 restored big pages!
        assert h.ctx.try_rematch_unstarted_req(req_a) is True
        assert req_a.cur_kv_len == 4 * h.big_page_tokens
        assert req_a.shared_kv_node is not None and req_a.shared_kv_node.is_big_page_node()
        h.radix.dec_node_ref_counter(req_a.shared_kv_node)
        req_a.shared_kv_node = None

        # Case B: big-page ancestor (page 0 in HBM) + copied small-page tail (cur_kv_len = 512 + 128 = 640).
        h.radix.clear_tree_nodes()
        rec_p0 = _insert_filled_pages(h, num_big_pages=1, seed=9301, l2_eligible=False, fragmented=False)
        node_p0 = rec_p0.leaf
        h.radix.add_node_ref_counter(node_p0)
        priv_tail_b = h.att_mgr.full_att_allocator.alloc(h.hash_page_size)
        assert priv_tail_b is not None
        req_b = _FakeReq(
            req_id=9302,
            token_ids=rec.token_ids + [2],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            cur_kv_len=h.big_page_tokens + h.hash_page_size,
            shared_kv_node=node_p0,
            tail_small_page_buffer_id=None,
        )
        req_b.token_index.set_mems(torch.cat([rec_p0.mems, priv_tail_b]))
        h.ctx.requests_mapping = {req_b.req_id: req_b}
        assert h.l2.maybe_start_restores([req_b], h.ctx) == 1
        committed_b = _poll_until_idle(h.l2, h.ctx)
        assert committed_b == 3 * h.big_page_tokens  # Pages 1..3 restored cleanly onto node_p0!
        assert h.ctx.try_rematch_unstarted_req(req_b) is True
        assert req_b.cur_kv_len == 4 * h.big_page_tokens
        h.radix.dec_node_ref_counter(req_b.shared_kv_node)
        req_b.shared_kv_node = None

        # Case C: net gain < min_restore_tokens must be skipped (e.g. only 1 page in L2 = 512, cur_kv_len = 128 -> gain=384 < 512).
        h.radix.clear_tree_nodes()
        h.l2.store.invalidate_all()
        rec_1p = _insert_filled_pages(h, num_big_pages=1, seed=9302, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        req_c = _FakeReq(
            req_id=9303,
            token_ids=rec_1p.token_ids + [1] * 2048,
            block_hashs=rec_1p.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            cur_kv_len=h.hash_page_size,
            shared_kv_node=None,
        )
        h.ctx.requests_mapping = {req_c.req_id: req_c}
        assert h.l2.maybe_start_restores([req_c], h.ctx) == 0

        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_transient_pin_cap_defers_instead_of_permanent_drop():
    """Astra F6: transient exclusive pin-cap contention defers the 2nd spill until the 1st finishes instead of dropping."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 2,  # Fits one 2-page path at a time, NOT two concurrently!
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        max_spills_per_step=2,
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec1 = _insert_filled_pages(h, num_big_pages=2, seed=9401, l2_eligible=False, fragmented=False)
        rec2 = _insert_filled_pages(h, num_big_pages=2, seed=9402, l2_eligible=False, fragmented=False)
        h.radix.enqueue_l2_spill_candidate(rec1.leaf)
        h.radix.enqueue_l2_spill_candidate(rec2.leaf)
        # Step 1: launches rec1.leaf; rec2.leaf is deferred (not dropped!) because rec1 holds 1024 == cap.
        h.l2._maybe_launch_spills(h.ctx)
        assert len(h.l2._inflight_spills) == 1
        assert h.l2.spills_dropped == 0
        # Subsequent polls finish rec1 then automatically spill deferred rec2!
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 2
        assert h.l2.store.contains_key((rec1.hashes[2 * h.big_page_num - 1], 2 * h.big_page_tokens))
        assert h.l2.store.contains_key((rec2.hashes[2 * h.big_page_num - 1], 2 * h.big_page_tokens))
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_rotating_scan_reaches_tail_with_64_reqs_and_multipoll_failure_sets_rematch(monkeypatch):
    """Verifier findings #2 & #4: 64-req rotating cursor reaches tail index 63; multi-poll partial failure triggers rematch."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=4, seed=9501, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # Build 64 eligible requests: indices 0..62 miss L2, index 63 hits L2!
        reqs = []
        for idx in range(63):
            miss_hashes = _make_hashes(seed=9600 + idx, num_small_pages=4 * h.big_page_num)
            reqs.append(
                _FakeReq(
                    req_id=9600 + idx,
                    token_ids=list(range(4 * h.big_page_tokens + 1)),
                    block_hashs=miss_hashes,
                    hash_page_size=h.hash_page_size,
                    big_page_num=h.big_page_num,
                    radix_cache=h.radix,
                )
            )
        hit_req = _FakeReq(
            req_id=9663,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        reqs.append(hit_req)
        h.ctx.requests_mapping = {r.req_id: r for r in reqs}

        # Within at most 4 calls (16 rotating probes/call across 48 tail entries), index 63 MUST be probed and started.
        started_total = 0
        for _ in range(4):
            started_total += h.l2.maybe_start_restores(reqs, h.ctx)
            if started_total > 0:
                break
        assert started_total == 1
        assert h.l2.is_req_waiting_restore_readonly(hit_req.req_id)

        # Finding #4: wait for wave 1 (pages 0..1) to publish, then inject failure on wave 2 (page 2) on a later poll.
        tx = h.l2._inflight_restores[0]
        deadline = time.monotonic() + 5.0
        while tx.published_count < 2 and time.monotonic() < deadline:
            h.l2.poll_transfers(h.ctx)
            time.sleep(0.001)
        assert tx.published_count == 2
        epoch_before_fail = h.ctx.radix_cache_insert_epoch
        h.l2.consume_rematch_needed()  # Clear any prior flag

        orig_insert = h.radix.insert_single_big_page_child

        def _fail_next_wave(*args, **kwargs):
            raise RuntimeError("injected wave-2 failure on later poll")

        monkeypatch.setattr(h.radix, "insert_single_big_page_child", _fail_next_wave)
        _poll_until_idle(h.l2, h.ctx)
        monkeypatch.setattr(h.radix, "insert_single_big_page_child", orig_insert)

        # Even though wave 2 published 0 pages on the failing poll, wave 1's published prefix MUST bump epoch & rematch!
        assert h.ctx.radix_cache_insert_epoch > epoch_before_fail
        assert h.l2.consume_rematch_needed() is True
        assert h.radix.get_tree_total_tokens_num() == 2 * h.big_page_tokens
        assert h.radix.get_refed_tokens_num() == 0
        assert h.l2.store.free_ring_slot_count == 2
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_pre_loop_timeout_rematch_updates_budget_and_encoder_only_prefill(monkeypatch):
    """Verifier finding #1: timed-out L2 waiter is rematched BEFORE can_alloc_token_num snapshot and encoder_only_prefill."""
    import lightllm.server.router.model_infer.mode_backend.base_backend as bb_mod

    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=2,
        max_pages_per_restore=4,
        max_restore_wait_s=0.05,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=512,
        restore_headroom_tokens=512,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=4, seed=9701, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # Request length = 2*512 + 256 (1280) with chunk=512:
        # - Before rematch (cur_kv_len=0): chunked_end=512 < 1280 -> non-final (allowed by encoder_only_prefill=True).
        # - After progressive wave-1 rematch (cur_kv_len=1024): chunked_end=1280 >= 1280 -> FINAL (must be skipped by encoder_only_prefill=True!).
        req = _FakeReq(
            req_id=9701,
            token_ids=rec.token_ids[: 2 * h.big_page_tokens] + list(range(256)),
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req.get_chuncked_input_token_len = lambda: min(req.shm_req.input_len, req.cur_kv_len + 512)
        h.ctx.requests_mapping = {req.req_id: req}

        ctx = h.ctx
        ctx.probe_hybrid_prefix_len = InferenceContext.probe_hybrid_prefix_len.__get__(ctx, InferenceContext)
        ctx.release_unstarted_prefix_cache = InferenceContext.release_unstarted_prefix_cache.__get__(
            ctx, InferenceContext
        )
        ctx._free_req_mem_without_radix_insert = InferenceContext._free_req_mem_without_radix_insert.__get__(
            ctx, InferenceContext
        )
        ctx.try_rematch_unstarted_req = InferenceContext.try_rematch_unstarted_req.__get__(ctx, InferenceContext)
        ctx.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda reqs: None)
        ctx.filter_reqs = lambda finished_reqs: None
        ctx.pause_reqs = lambda pause_reqs, is_master_in_dp: None
        ctx.recover_paused_reqs = lambda paused_reqs, is_master_in_dp: None
        monkeypatch.setattr(bb_mod, "g_infer_context", ctx)

        # Manually start restore of 4 pages via a longer leader and join req with 4-page target, OR start on req with 4 pages:
        req_long = _FakeReq(
            req_id=9702,
            token_ids=rec.token_ids + [9],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        # Give req a 3-big-page length (1536+256=1792 -> 3 big pages probe) so wave 1 (2 pages=1024) is partial!
        req.shm_req.input_len = 2 * h.big_page_tokens + 256
        req_long.shm_req.input_len = 4 * h.big_page_tokens + 1
        h.ctx.requests_mapping = {req.req_id: req, req_long.req_id: req_long}
        assert h.l2.maybe_start_restores([req_long], h.ctx) == 1
        tx = h.l2._inflight_restores[0]
        # Attach req as waiter targeting 3 pages (1536) so wave 1 (1024) doesn't satisfy it yet, then let it time out!
        now0 = time.monotonic()
        tx.waiter_req_ids.add(req.req_id)
        tx.waiter_started_at[req.req_id] = now0 - 1.0  # Already past max_restore_wait_s=0.05!
        tx.waiter_target_end[req.req_id] = 3 * h.big_page_tokens
        h.l2._waiting_req_ids[req.req_id] = tx

        # Publish wave 1 (pages 0..1 = 1024 tokens) into radix_cache while keeping tx alive.
        deadline = time.monotonic() + 5.0
        while tx.published_count < 2 and time.monotonic() < deadline:
            h.l2.poll_transfers(h.ctx)
            time.sleep(0.001)
        assert tx.published_count >= 2

        backend = object.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            run_mode="prefill",
            enable_cpu_cache=False,
            page_size=128,
            chunked_prefill_size=512,
            batch_max_tokens=8192,
            linear_att_hash_page_size=h.hash_page_size,
            linear_att_page_block_num=h.big_page_num,
            enable_prefill_decode_mixed=False,
        )
        backend.is_master_in_dp = True
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.enable_prefill_decode_mixed = False
        backend.batch_max_tokens = 8192
        backend.enable_prefill_inflight_coalesce = False
        backend.enable_prefill_progressive_radix_publish = False
        backend.prefill_timelog = None
        backend.host_prefix_l2 = h.l2
        backend.radix_cache = h.radix
        backend._enable_radix_tree_timer_merge = False
        backend._radix_tree_merge_counter = 0
        backend._radix_tree_merge_update_delta = 100
        backend.prefill_queue_strategy = SimpleNamespace(
            use_adaptive_chunk_budget=False,
            reorder=lambda rs, **kw: list(rs),
        )
        backend._report_prefill_first_last_chunk = lambda req_obj: None
        backend._copy_req_token_indexes_to_gpu = lambda rs: None
        backend._sync_tp_monotonic_now = lambda: time.monotonic()

        # Run _get_classed_reqs with encoder_only_prefill=True:
        # Pre-loop expiry MUST rematch req to cur_kv_len=1024 BEFORE encoder_only_prefill check,
        # so req (now final chunk: 1024+512 >= 1280) is skipped rather than admitted into an encoder-only step!
        prefill_reqs, _, _ = backend._get_classed_reqs(req_ids=[req.req_id], no_decode=True, encoder_only_prefill=True)
        assert req.cur_kv_len == 2 * h.big_page_tokens
        assert prefill_reqs == []

        if req.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(req.shared_kv_node)
            req.shared_kv_node = None
        h.l2.is_req_waiting_restore(req_long.req_id, time.monotonic() + 10.0)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_two_tier_hot_eviction_protects_reused_prefix_and_ancestors():
    """Hit-protected 2-tier LRU preserves restored prefixes under cold floods and demotes tails before roots."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=12,  # hot_max_pages = int(12 * 0.25) = 3
        ring_slots=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
        hot_evict_max_fraction=0.25,
    )
    h = _make_harness(device="cuda", token_capacity=16384, big_page_capacity=32, config=cfg)
    try:
        # Spill 3-page prefix A, evict from HBM, restore A -> promotes A0, A1, A2 into hot tier.
        rec_a = _insert_filled_pages(h, num_big_pages=3, seed=9801, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        req_a = _FakeReq(
            req_id=9801,
            token_ids=rec_a.token_ids + [1],
            block_hashs=rec_a.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req_a.req_id: req_a}
        assert h.l2.maybe_start_restores([req_a], h.ctx) == 1
        assert _poll_until_idle(h.l2, h.ctx) == 3 * h.big_page_tokens
        if req_a.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(req_a.shared_kv_node)
            req_a.shared_kv_node = None
        h.radix.clear_tree_nodes()

        a_keys = [
            (rec_a.hashes[(p + 1) * h.big_page_num - 1], (p + 1) * h.big_page_tokens) for p in range(3)
        ]
        assert all(h.l2.store.contains_key(k) for k in a_keys)

        # Flood with 12 one-turn cold pages (3x4): hot prefix A MUST survive completely!
        for seed in (9802, 9803, 9804):
            _insert_filled_pages(h, num_big_pages=4, seed=seed, l2_eligible=True, fragmented=False)
            _poll_until_idle(h.l2, h.ctx)
            h.radix.clear_tree_nodes()
        assert all(h.l2.store.contains_key(k) for k in a_keys)

        # Promote a 2-page prefix E into hot tier (cap=3): A's tail A2 demotes BEFORE root A0!
        rec_e = _insert_filled_pages(h, num_big_pages=2, seed=9805, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        req_e = _FakeReq(
            req_id=9805,
            token_ids=rec_e.token_ids + [1],
            block_hashs=rec_e.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req_e.req_id: req_e}
        assert h.l2.maybe_start_restores([req_e], h.ctx) == 1
        assert _poll_until_idle(h.l2, h.ctx) == 2 * h.big_page_tokens
        if req_e.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(req_e.shared_kv_node)
            req_e.shared_kv_node = None
        h.radix.clear_tree_nodes()

        assert a_keys[0] in h.l2.store._hot_lru
        assert a_keys[2] not in h.l2.store._hot_lru
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_pre_media_pure_text_prefix_spill_and_restore_fail_closed():
    """Multimodal requests spill/restore ONLY strictly pre-media pure-text pages and fail closed on invalid metadata."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
        max_spills_per_step=4,
    )
    h = _make_harness(device="cuda", token_capacity=16384, big_page_capacity=32, config=cfg)
    try:
        # 4 big pages (2048 tokens); image starts at token 1152 (inside page 2: [1024, 1536)).
        # mm_input_spans is empty (production disable_chunked_mm_input=False case!).
        mm_start = 2 * h.big_page_tokens + 128
        rec = _insert_filled_pages(h, num_big_pages=4, seed=9811, l2_eligible=False, fragmented=False)
        h.radix.clear_tree_nodes()

        mm_req_good = _FakeReq(
            req_id=9811,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            mm_input_spans=(),
            multimodal_params=SimpleNamespace(images=[{"start_idx": mm_start}], audios=[]),
        )
        mm_req_bad = _FakeReq(
            req_id=9812,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            mm_input_spans=(),
            multimodal_params=SimpleNamespace(images=[object()], audios=[]),
        )
        # Malformed bounds: inverted span (start >= end), end > input_len, and media start_idx == input_len.
        input_len = len(rec.token_ids) + 1
        mm_req_inverted = _FakeReq(
            req_id=9813,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            mm_input_spans=((mm_start, mm_start - 16),),
        )
        mm_req_oob_end = _FakeReq(
            req_id=9814,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            mm_input_spans=((mm_start, input_len + 1),),
        )
        mm_req_eq_len = _FakeReq(
            req_id=9815,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            mm_input_spans=(),
            multimodal_params=SimpleNamespace(images=[{"start_idx": input_len}], audios=[]),
        )
        assert h.l2.get_pre_media_text_limit(mm_req_good) == mm_start
        assert h.l2.get_pre_media_text_limit(mm_req_bad) == 0
        assert h.l2.get_pre_media_text_limit(mm_req_inverted) == 0
        assert h.l2.get_pre_media_text_limit(mm_req_oob_end) == 0
        assert h.l2.get_pre_media_text_limit(mm_req_eq_len) == 0

        ctx = h.ctx
        ctx._is_req_l2_eligible = InferenceContext._is_req_l2_eligible.__get__(ctx, InferenceContext)
        assert ctx._is_req_l2_eligible(mm_req_good) is True
        assert ctx._is_req_l2_eligible(mm_req_bad) is False
        assert ctx._is_req_l2_eligible(mm_req_inverted) is False
        assert ctx._is_req_l2_eligible(mm_req_oob_end) is False
        assert ctx._is_req_l2_eligible(mm_req_eq_len) is False

        big_slots = list(h.att_mgr.bounded_att_big_page_allocator.alloc(4))
        kv_slots = h.att_mgr.full_att_allocator.alloc(4 * h.big_page_tokens)
        len_to_big = SortedDict({(p_idx + 1) * h.big_page_tokens: slot for p_idx, slot in enumerate(big_slots)})
        h.radix.insert(
            torch.tensor(rec.token_ids, dtype=torch.int64, device="cpu"),
            kv_slots,
            block_hashs=rec.hashes,
            block_state_idxs=[None] * len(rec.hashes),
            len_to_big_page_id=len_to_big,
            l2_eligible=True,
            l2_max_prefix_len=mm_start,
        )
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 2
        keys = [(rec.hashes[(p + 1) * h.big_page_num - 1], (p + 1) * h.big_page_tokens) for p in range(4)]
        assert h.l2.store.contains_key(keys[0]) and h.l2.store.contains_key(keys[1])
        assert not h.l2.store.contains_key(keys[2]) and not h.l2.store.contains_key(keys[3])

        # Spill all 4 pages via text-only req, then confirm mm_req_good STILL restores ONLY pages 0..1 (< mm_start).
        h.radix.clear_tree_nodes()
        _insert_filled_pages(h, num_big_pages=4, seed=9811, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert all(h.l2.store.contains_key(k) for k in keys)
        h.radix.clear_tree_nodes()

        h.ctx.requests_mapping = {
            mm_req_good.req_id: mm_req_good,
            mm_req_bad.req_id: mm_req_bad,
            mm_req_inverted.req_id: mm_req_inverted,
            mm_req_oob_end.req_id: mm_req_oob_end,
            mm_req_eq_len.req_id: mm_req_eq_len,
        }
        assert h.l2.maybe_start_restores([mm_req_bad, mm_req_inverted, mm_req_oob_end, mm_req_eq_len], h.ctx) == 0
        assert h.l2.maybe_start_restores([mm_req_good], h.ctx) == 1
        restored = _poll_until_idle(h.l2, h.ctx)
        assert restored == 2 * h.big_page_tokens
        if mm_req_good.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(mm_req_good.shared_kv_node)
            mm_req_good.shared_kv_node = None
        h.radix.clear_tree_nodes()
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_post_reorder_priority_eligible_head_scan_and_spill_skip_budget(monkeypatch):
    """Post-reorder L2 probe sees scheduler-promoted warm req; head scan skips <min_tokens; spill skips resident pages."""
    import lightllm.server.router.model_infer.mode_backend.base_backend as bb_mod
    from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend

    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=64,
        ring_slots=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 32,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
        max_spills_per_step=1,
        max_spill_scan_per_step=8,
    )
    h = _make_harness(device="cuda", token_capacity=16384, big_page_capacity=32, config=cfg)
    try:
        rec = _insert_filled_pages(h, num_big_pages=2, seed=9821, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        # 20 short <min_tokens reqs + 40 cold reqs + 1 warm L2-hit req at the very end; reorder promotes warm_req!
        short_reqs = [
            _FakeReq(
                req_id=9830 + i,
                token_ids=[i] * 256,
                block_hashs=[i, i + 1],
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(20)
        ]
        cold_reqs = [
            _FakeReq(
                req_id=9860 + i,
                token_ids=[50000 + i] * 1280,
                block_hashs=[900000 + i * 16 + j for j in range(10)],
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(40)
        ]
        warm_req = _FakeReq(
            req_id=9999,
            token_ids=rec.token_ids + [1],
            block_hashs=rec.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        all_reqs = short_reqs + cold_reqs + [warm_req]
        for r in all_reqs:
            r.prefill_need_token_num = lambda is_chuncked_prefill=True, _r=r: (_r.shm_req.input_len, _r.shm_req.input_len)
            r.get_chuncked_input_token_len = lambda _r=r: min(_r.shm_req.input_len, _r.cur_kv_len + 512)
            r.fit_prefill_chunk = lambda q_lim, can_alloc, _r=r: (_r.cur_kv_len + min(q_lim, _r.shm_req.input_len - _r.cur_kv_len), min(q_lim, _r.shm_req.input_len - _r.cur_kv_len), min(q_lim, _r.shm_req.input_len - _r.cur_kv_len))
            r.get_used_tokens = lambda _r=r: _r.cur_kv_len
            r.is_uninitialized = lambda: False
            r.need_kv_trans_for_decode_node = lambda: False
            r.has_prompt_cache_need_load = lambda: False
        ctx = h.ctx
        ctx.requests_mapping = {r.req_id: r for r in all_reqs}
        ctx.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda rs: None)
        ctx.filter_reqs = lambda finished_reqs=None: None
        ctx.pause_reqs = lambda rs, is_master_in_dp: None
        ctx.recover_paused_reqs = lambda rs, is_master_in_dp: None
        ctx.get_can_alloc_token_num = lambda: 16384
        monkeypatch.setattr(bb_mod, "g_infer_context", ctx)

        backend = object.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            run_mode="prefill",
            enable_cpu_cache=False,
            page_size=128,
            chunked_prefill_size=512,
            batch_max_tokens=512,
            linear_att_hash_page_size=h.hash_page_size,
            linear_att_page_block_num=h.big_page_num,
            enable_prefill_decode_mixed=False,
        )
        backend.is_master_in_dp = True
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.enable_prefill_decode_mixed = False
        backend.batch_max_tokens = 512
        backend.enable_prefill_inflight_coalesce = False
        backend.enable_prefill_progressive_radix_publish = False
        backend.prefill_timelog = None
        backend.host_prefix_l2 = h.l2
        backend.radix_cache = h.radix
        backend._enable_radix_tree_timer_merge = False
        backend._radix_tree_merge_counter = 0
        backend._radix_tree_merge_update_delta = 100
        # Reorder puts 20 short reqs first, then promoted warm_req, then 40 cold reqs.
        backend.prefill_queue_strategy = SimpleNamespace(
            use_adaptive_chunk_budget=False,
            reorder=lambda rs, **kw: short_reqs + [warm_req] + cold_reqs,
        )
        backend._report_prefill_first_last_chunk = lambda req_obj: None
        backend._copy_req_token_indexes_to_gpu = lambda rs: None
        backend._sync_tp_monotonic_now = lambda: time.monotonic()

        # First tick MUST start L2 restore for warm_req despite 20 short reqs ahead and 40 cold reqs originally ahead!
        backend._get_classed_reqs(req_ids=[r.req_id for r in all_reqs], no_decode=True)
        assert h.l2.is_req_waiting_restore_readonly(warm_req.req_id) is True
        assert _poll_until_idle(h.l2, h.ctx) == 2 * h.big_page_tokens
        if warm_req.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(warm_req.shared_kv_node)
            warm_req.shared_kv_node = None
        h.radix.clear_tree_nodes()

        # Verify spill scan skips 40 already-in-L2 entries (exceeding max_spill_scan_per_step=8) and spills new page!
        rec_existing = _insert_filled_pages(h, num_big_pages=2, seed=9822, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        existing_node = rec_existing.leaf
        assert existing_node.is_big_page_node()
        rec_new = _insert_filled_pages(h, num_big_pages=1, seed=9823, l2_eligible=True, fragmented=False)
        h.radix._l2_spill_candidates.extendleft([existing_node] * 40)
        h.l2.poll_transfers(h.ctx)
        assert len(h.l2._inflight_spills) == 1
        _poll_until_idle(h.l2, h.ctx)
        new_key = (rec_new.hashes[h.big_page_num - 1], h.big_page_tokens)
        assert h.l2.store.contains_key(new_key)
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_multiworker_out_of_order_abort_and_flush_ownership():
    """Multi-worker copy_workers=4 preserves exact slab pin, ring slot, KV, and big-page ownership across abort/flush."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=4,
        copy_workers=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        spill_policy="hot_mru",
        max_spills_per_step=4,
        max_restores_per_step=2,
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        assert h.l2._copy_workers == 4
        rec1 = _insert_filled_pages(h, num_big_pages=4, seed=9851, l2_eligible=True, fragmented=False)
        rec2 = _insert_filled_pages(h, num_big_pages=4, seed=9852, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.spills_completed == 8
        h.radix.clear_tree_nodes()

        req1 = _FakeReq(
            req_id=9851,
            token_ids=rec1.token_ids + [1],
            block_hashs=rec1.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req2 = _FakeReq(
            req_id=9852,
            token_ids=rec2.token_ids + [1],
            block_hashs=rec2.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req1.req_id: req1, req2.req_id: req2}
        assert h.l2.maybe_start_restores([req1, req2], h.ctx) == 2

        # Abort req1 mid-flight and flush cache while multi-worker copies are in flight!
        req1.infer_aborted = True
        h.l2.on_flush_cache()
        _poll_until_idle(h.l2, h.ctx)
        for r in (req1, req2):
            if r.shared_kv_node is not None:
                h.radix.dec_node_ref_counter(r.shared_kv_node)
                r.shared_kv_node = None
        h.radix.clear_tree_nodes()

        # Verify ZERO leaks across every ownership domain.
        assert h.l2.store.free_ring_slot_count == 4
        assert all(m.pin_count == 0 for m in h.l2.store._slots)
        assert len(h.l2._inflight_restores) == 0 and len(h.l2._inflight_spills) == 0
        assert len(h.l2._waiting_req_ids) == 0
        assert h.att_mgr.full_att_allocator.can_use_mem_size == 8192
        assert h.att_mgr.bounded_att_big_page_allocator.free_count == 16
        snap = h.l2.get_telemetry_snapshot()
        assert snap["l2_pages_used"] == 0 and snap["l2_waiters"] == 0 and snap["l2_spills_total"] == 8
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_head_scan_cap_rotates_past_512_short_reqs_and_rejected_probe_does_not_promote_slru():
    """Head pass caps at 256 when queue > 512 so rotation reaches tail; rejected probes do not promote SLRU."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512 * 2,
        min_restore_tokens=512,
        max_pages_override=12,  # hot_max_pages = 3
        ring_slots=4,
        max_pages_per_restore=4,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=512 * 16,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
        hot_evict_max_fraction=0.25,
    )
    h = _make_harness(device="cuda", token_capacity=16384, big_page_capacity=32, config=cfg)
    try:
        # 1) Spill prefix A (3 pages) and B (3 pages); restore A to fill _hot_lru (cap=3).
        rec_a = _insert_filled_pages(h, num_big_pages=3, seed=9901, l2_eligible=True, fragmented=False)
        rec_b = _insert_filled_pages(h, num_big_pages=3, seed=9902, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        req_a = _FakeReq(
            req_id=9901,
            token_ids=rec_a.token_ids + [1],
            block_hashs=rec_a.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_b = _FakeReq(
            req_id=9902,
            token_ids=rec_b.token_ids + [1],
            block_hashs=rec_b.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req_a.req_id: req_a, req_b.req_id: req_b}
        assert h.l2.maybe_start_restores([req_a], h.ctx) == 1
        assert _poll_until_idle(h.l2, h.ctx) == 3 * h.big_page_tokens
        if req_a.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(req_a.shared_kv_node)
            req_a.shared_kv_node = None
        h.radix.clear_tree_nodes()

        a_keys = [(rec_a.hashes[(p + 1) * h.big_page_num - 1], (p + 1) * h.big_page_tokens) for p in range(3)]
        b_keys = [(rec_b.hashes[(p + 1) * h.big_page_num - 1], (p + 1) * h.big_page_tokens) for p in range(3)]
        assert set(h.l2.store._hot_lru.keys()) == set(a_keys)

        # Probe req_b when can_alloc == 0 (restore rejected): MUST NOT promote B or displace A from _hot_lru!
        orig_can_alloc = h.ctx.get_can_alloc_token_num
        h.ctx.get_can_alloc_token_num = lambda: 0
        try:
            assert h.l2.maybe_start_restores([req_b], h.ctx) == 0
        finally:
            h.ctx.get_can_alloc_token_num = orig_can_alloc
        assert set(h.l2.store._hot_lru.keys()) == set(a_keys)
        assert all(k not in h.l2.store._hot_lru for k in b_keys)

        # 2) Queue of 600 reqs where 0..550 are short (<min_tokens) and idx 580 is req_b:
        #    head pass caps at 256, so rotating pass advances cursor and reaches idx 580!
        short_reqs = [
            _FakeReq(
                req_id=10000 + i,
                token_ids=[i] * 256,
                block_hashs=[i, i + 1],
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(599)
        ]
        queue = short_reqs[:580] + [req_b] + short_reqs[580:]
        h.ctx.requests_mapping = {r.req_id: r for r in queue}
        h.l2._restore_scan_offset = 0
        started_total = 0
        offsets = []
        for _ in range(3):
            started_total += h.l2.maybe_start_restores(queue, h.ctx)
            offsets.append(h.l2._restore_scan_offset)
            if started_total > 0:
                break
        assert started_total == 1
        assert any(off > 0 for off in offsets)
        assert _poll_until_idle(h.l2, h.ctx) == 3 * h.big_page_tokens
        if req_b.shared_kv_node is not None:
            h.radix.dec_node_ref_counter(req_b.shared_kv_node)
            req_b.shared_kv_node = None
        h.radix.clear_tree_nodes()
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_leaf_only_eviction_prevents_root_decapitation_and_orphan_zombies():
    """Prefix-tree leaf-only eviction trims tail leaves instead of decapitating shallow ancestors."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512,
        min_restore_tokens=512,
        max_pages_override=5,
        ring_slots=4,
        max_pages_per_restore=8,
        max_restore_wait_s=2.0,
        max_spill_pin_tokens=8192,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
        max_restores_per_step=4,
        hot_evict_max_fraction=0.0,
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        store = h.l2.store

        # 1) Direct store proof: insert 4-page chain A1->A2->A3->A4 in root-to-leaf order
        #    (so A1 is oldest in _cold_lru), then insert 2 unrelated pages B1, B2 into 5-slot slab.
        #    Eviction MUST evict tail leaf A4 (NOT root A1!), leaving A1->A2->A3 reachable!
        a_keys = [(100 + i, (i + 1) * h.big_page_tokens) for i in range(4)]
        for idx, k in enumerate(a_keys):
            parent = a_keys[idx - 1] if idx > 0 else None
            res = store.reserve_write_slot(k, parent_key=parent)
            assert res is not None
            store.finish_write_slot(res[0], res[1], success=True)

        b1 = (201, h.big_page_tokens)
        b2 = (202, 2 * h.big_page_tokens)
        r_b1 = store.reserve_write_slot(b1, parent_key=None)
        assert r_b1 is not None
        store.finish_write_slot(r_b1[0], r_b1[1], success=True)
        # 5/5 full -> next write must evict A4 (oldest leaf), keeping A1..A3 intact.
        r_b2 = store.reserve_write_slot(b2, parent_key=b1)
        assert r_b2 is not None
        store.finish_write_slot(r_b2[0], r_b2[1], success=True)

        assert store.is_key_ready(a_keys[0])
        assert store.is_key_ready(a_keys[1])
        assert store.is_key_ready(a_keys[2])
        assert not store.is_key_ready(a_keys[3])

        # Lookup contiguous prefix of A still hits 3/4 pages (75%!) instead of 0% zombie decapitation.
        pinned = store.lookup_and_pin_prefix(a_keys)
        assert [p[0] for p in pinned] == a_keys[:3]
        for _, sid, _ in pinned:
            store.unpin_read_slot(sid)

        # 2) Touching A3 (now leaf of A) makes B2 the older leaf, so next write C1 evicts B2, not A3!
        assert store.touch_key(a_keys[2]) is True
        c1 = (301, h.big_page_tokens)
        r_c1 = store.reserve_write_slot(c1, parent_key=None)
        assert r_c1 is not None
        store.finish_write_slot(r_c1[0], r_c1[1], success=True)
        assert store.is_key_ready(a_keys[2])
        assert not store.is_key_ready(b2)
        assert store.is_key_ready(b1)

        # 3) Parent self-eviction guard: writing child A4 with parent_key=A3 when all other leaves
        #    are pinned must NOT evict its own parent A3.
        pinned_others = store.lookup_and_pin_prefix([b1]) + store.lookup_and_pin_prefix([c1])
        assert len(pinned_others) == 2
        assert store.reserve_write_slot(a_keys[3], parent_key=a_keys[2]) is None
        assert store.is_key_ready(a_keys[2])
        for _, sid, _ in pinned_others:
            store.unpin_read_slot(sid)

        # 4) Failed parent write & orphan adoption cleanly preserve tree invariants.
        store.invalidate_all()
        child_k = (402, 2 * h.big_page_tokens)
        parent_k = (401, h.big_page_tokens)
        rc = store.reserve_write_slot(child_k, parent_key=parent_k)
        assert rc is not None
        store.finish_write_slot(rc[0], rc[1], success=True)
        assert parent_k in store._orphan_children
        rp = store.reserve_write_slot(parent_k, parent_key=None)
        assert rp is not None
        assert parent_k not in store._orphan_children
        # Failing parent write detaches child back to orphan map without leaving dangling parent_slot.
        store.finish_write_slot(rp[0], rp[1], success=False)
        assert store._slots[rc[0]].parent_slot == -1
        assert parent_k in store._orphan_children

        # 5) Over-capacity 2-slot slab spilling 5-page chain P1..P5: P3 is rejected to protect P2,
        #    and descendants P4/P5 (whose parents are absent) MUST NOT evict P1/P2 with orphans!
        cfg2 = HostPrefixL2Config(
            enabled=True,
            min_tokens=512,
            min_restore_tokens=512,
            max_pages_override=2,
            ring_slots=4,
            max_pages_per_restore=8,
            max_restore_wait_s=2.0,
            max_spill_pin_tokens=8192,
            spill_headroom_tokens=0,
            restore_headroom_tokens=0,
            advise_hugepage=False,
            spill_start_free_frac=1.0,
            max_spills_per_step=4,
            max_restores_per_step=4,
            hot_evict_max_fraction=0.0,
        )
        store2 = HostPrefixL2Store(h.l2.layout, cfg2, use_cuda_pin=False)
        chain5 = [(500 + i, (i + 1) * h.big_page_tokens) for i in range(5)]
        for idx, k in enumerate(chain5):
            parent = chain5[idx - 1] if idx > 0 else None
            res = store2.reserve_write_slot(k, parent_key=parent)
            if res is not None:
                store2.finish_write_slot(res[0], res[1], success=True)
        assert store2.is_key_ready(chain5[0])
        assert store2.is_key_ready(chain5[1])
        assert not store2.is_key_ready(chain5[2])
        assert not store2.is_key_ready(chain5[3])
        assert not store2.is_key_ready(chain5[4])
        pinned2 = store2.lookup_and_pin_prefix(chain5)
        assert [p[0] for p in pinned2] == chain5[:2]
        for _, sid, _ in pinned2:
            store2.unpin_read_slot(sid)

        # 6) End-to-end manager test: spill 4-page prefix A (root->leaf), flood 2 pages of B in
        #    5-page slab, clear HBM, restore A -> recovers 3/4 contiguous pages (A1..A3)!
        store.invalidate_all()
        rec_a = _insert_filled_pages(h, num_big_pages=4, seed=710, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert store.ready_page_count == 4
        h.radix.clear_tree_nodes()

        _insert_filled_pages(h, num_big_pages=2, seed=720, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert store.ready_page_count == 5
        h.radix.clear_tree_nodes()

        req_a = _FakeReq(
            req_id=9701,
            token_ids=rec_a.token_ids + [1],
            block_hashs=rec_a.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {req_a.req_id: req_a}
        assert h.l2.maybe_start_restores([req_a], h.ctx) == 1
        committed = _poll_until_idle(h.l2, h.ctx)
        assert committed == 3 * h.big_page_tokens
        h.radix.clear_tree_nodes()
    finally:
        h.l2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_l2_restore_cap_defers_verified_hit_and_respects_timeout():
    """When max_restores_per_step saturates, verified L2 hits defer instead of starting cold prefill."""
    cfg = HostPrefixL2Config(
        enabled=True,
        min_tokens=512,
        min_restore_tokens=512,
        max_pages_override=16,
        ring_slots=4,
        max_pages_per_restore=8,
        max_restore_wait_s=0.5,
        max_spill_pin_tokens=8192,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
        advise_hugepage=False,
        spill_start_free_frac=1.0,
        max_spills_per_step=4,
        max_restores_per_step=1,  # Cap at 1 launch/step so 2nd hit triggers deferred waiter guard.
    )
    h = _make_harness(device="cuda", token_capacity=8192, big_page_capacity=16, config=cfg)
    try:
        rec_a = _insert_filled_pages(h, num_big_pages=2, seed=810, l2_eligible=True, fragmented=False)
        rec_b = _insert_filled_pages(h, num_big_pages=2, seed=820, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        assert h.l2.store.ready_page_count == 4
        h.radix.clear_tree_nodes()

        req_a = _FakeReq(
            req_id=9801,
            token_ids=rec_a.token_ids + [1],
            block_hashs=rec_a.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_b = _FakeReq(
            req_id=9802,
            token_ids=rec_b.token_ids + [1],
            block_hashs=rec_b.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        cold_tokens = [99999 + i for i in range(2 * h.big_page_tokens + 1)]
        cold_hashes = [88888 + i for i in range(2 * h.big_page_num)]
        req_cold = _FakeReq(
            req_id=9803,
            token_ids=cold_tokens,
            block_hashs=cold_hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {r.req_id: r for r in (req_a, req_b, req_cold)}

        # Step 1: req_a launches (started==1); req_b is a verified L2 hit -> deferred; req_cold is NOT deferred.
        assert h.l2.maybe_start_restores([req_a, req_b, req_cold], h.ctx) == 1
        now = time.monotonic()
        assert h.l2.is_req_waiting_restore(req_a.req_id, now) is True
        assert h.l2.is_req_waiting_restore(req_b.req_id, now) is True
        assert h.l2.is_req_waiting_restore_readonly(req_b.req_id) is True
        assert h.l2.is_req_waiting_restore(req_cold.req_id, now) is False
        assert h.l2.get_telemetry_snapshot()["l2_waiters"] == 2
        orig_b_start = h.l2._deferred_restore_waiters[req_b.req_id][0]

        # Step 2: req_b now launches its real restore and inherits its original wait start timestamp.
        assert h.l2.maybe_start_restores([req_a, req_b, req_cold], h.ctx) == 1
        assert req_b.req_id not in h.l2._deferred_restore_waiters
        assert req_b.req_id in h.l2._waiting_req_ids
        assert h.l2._waiting_req_ids[req_b.req_id].waiter_started_at[req_b.req_id] == orig_b_start
        committed = _poll_until_idle(h.l2, h.ctx)
        assert committed == 4 * h.big_page_tokens
        h.radix.clear_tree_nodes()

        # Timeout check: a deferred waiter that exceeds max_restore_wait_s expires cleanly and is suppressed.
        req_a2 = _FakeReq(
            req_id=9811,
            token_ids=rec_a.token_ids + [2],
            block_hashs=rec_a.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_b2 = _FakeReq(
            req_id=9812,
            token_ids=rec_b.token_ids + [2],
            block_hashs=rec_b.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {r.req_id: r for r in (req_a2, req_b2)}
        assert h.l2.maybe_start_restores([req_a2, req_b2], h.ctx) == 1
        assert req_b2.req_id in h.l2._deferred_restore_waiters
        future_now = time.monotonic() + 2.0
        expired = h.l2.expire_timed_out_waiters([req_b2.req_id], future_now)
        assert expired == [req_b2.req_id]
        assert req_b2.req_id not in h.l2._deferred_restore_waiters
        assert h.l2._timed_out_req_targets[req_b2.req_id] == 2 * h.big_page_tokens
        # 3) Partial L2 gain below min_restore_tokens (e.g. 1 ready 512-tok page with 256-tok copied HBM tail
        #    -> net gain 256 < min_restore_tokens=512) MUST NOT be deferred; verified hit records exact verified_end.
        h.l2.on_flush_cache()
        h.radix.clear_tree_nodes()
        rec_p1 = _insert_filled_pages(h, num_big_pages=1, seed=830, l2_eligible=True, fragmented=False)
        rec_p2 = _insert_filled_pages(h, num_big_pages=2, seed=840, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        req_lead = _FakeReq(
            req_id=9820,
            token_ids=rec_p2.token_ids + [1],
            block_hashs=rec_p2.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        # Prompt is 2 big pages long (1024), only page 1 (512) is in L2, and req already has cur_kv_len=256 copied tail.
        # Net gain = 512 - 256 = 256 < min_restore_tokens (512) -> must NOT defer!
        req_small_gain = _FakeReq(
            req_id=9821,
            token_ids=rec_p1.token_ids + [77] * h.big_page_tokens + [1],
            block_hashs=rec_p1.hashes + [7770 + i for i in range(h.big_page_num)],
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
            cur_kv_len=h.big_page_tokens // 2,
        )
        # Same 1-page L2 hit with cur_kv_len=0 (net gain 512 >= 512) -> deferred with exact verified_end=512 (not 1024!).
        req_exact_end = _FakeReq(
            req_id=9822,
            token_ids=rec_p1.token_ids + [88] * h.big_page_tokens + [1],
            block_hashs=rec_p1.hashes + [8880 + i for i in range(h.big_page_num)],
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {r.req_id: r for r in (req_lead, req_small_gain, req_exact_end)}
        assert h.l2.maybe_start_restores([req_lead, req_small_gain, req_exact_end], h.ctx) == 1
        assert req_small_gain.req_id not in h.l2._deferred_restore_waiters
        assert req_exact_end.req_id in h.l2._deferred_restore_waiters
        assert h.l2._deferred_restore_waiters[req_exact_end.req_id][1] == h.big_page_tokens

        # 4) Rotating scan saturation (65 eligible reqs): req_exact_end stays deferred even when cursor moves past it!
        filler_reqs = [
            _FakeReq(
                req_id=9900 + i,
                token_ids=[50000 + i] * (2 * h.big_page_tokens + 1),
                block_hashs=[60000 + i * 8 + j for j in range(2 * h.big_page_num)],
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(64)
        ]
        big_queue = filler_reqs[:25] + [req_exact_end] + filler_reqs[25:]
        h.ctx.requests_mapping = {r.req_id: r for r in [req_lead] + big_queue}
        # Saturate ring/cap so req_exact_end cannot launch on this tick, yet must remain deferred across rotation!
        h.l2.config = replace(h.l2.config, ring_slots=1)
        h.l2.store.ring_slots = 1
        h.l2._restore_scan_offset = 40
        assert h.l2.maybe_start_restores(big_queue, h.ctx) == 0
        assert req_exact_end.req_id in h.l2._deferred_restore_waiters

        # 5) Concurrent HBM publication of req_exact_end's first missing page before next tick ->
        #    revalidation drops deferral AND signals consume_rematch_needed()==True so scheduler rematches immediately!
        h.l2.consume_rematch_needed()
        _insert_filled_pages(h, num_big_pages=1, seed=830, l2_eligible=False, fragmented=False)
        assert h.l2.maybe_start_restores(big_queue, h.ctx) == 0
        assert req_exact_end.req_id not in h.l2._deferred_restore_waiters
        assert h.l2.consume_rematch_needed() is True

        # 6) Bounded probe budget under saturated ring with 40 accumulated deferred waiters + 64 fresh reqs:
        #    total _try_start_restore_for_req calls per tick MUST stay <= 32, unvisited deferred waiters
        #    keep their original timestamps, and round-robin rotation visits all 40 waiters within 3 ticks.
        h.l2.on_flush_cache()
        h.radix.clear_tree_nodes()
        rec_shared = _insert_filled_pages(h, num_big_pages=2, seed=860, l2_eligible=True, fragmented=False)
        rec_lead2 = _insert_filled_pages(h, num_big_pages=2, seed=870, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()

        h.l2.config = replace(h.l2.config, ring_slots=1, max_restores_per_step=1, max_restore_wait_s=10.0)
        h.l2.store.ring_slots = 1
        req_lead2 = _FakeReq(
            req_id=9850,
            token_ids=rec_lead2.token_ids + [1],
            block_hashs=rec_lead2.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        # 40 distinct deferred waiters (all hitting rec_shared in L2) + 64 fresh cold reqs.
        deferred_reqs = [
            _FakeReq(
                req_id=11000 + i,
                token_ids=rec_shared.token_ids + [i + 1],
                block_hashs=rec_shared.hashes,
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(40)
        ]
        all_reqs = [req_lead2] + deferred_reqs + filler_reqs
        h.ctx.requests_mapping = {r.req_id: r for r in all_reqs}
        assert h.l2.maybe_start_restores([req_lead2], h.ctx) == 1
        # Seed all 40 deferred waiters with distinct monotonic timestamps.
        base_ts = time.monotonic() - 0.1
        orig_ts = {}
        for i, dr in enumerate(deferred_reqs):
            ts_i = base_ts + i * 1e-4
            orig_ts[dr.req_id] = ts_i
            h.l2._deferred_restore_waiters[dr.req_id] = (ts_i, 2 * h.big_page_tokens)

        probed_per_tick = []
        revalidated_seen = set()
        orig_try = h.l2._try_start_restore_for_req

        def _counting_try(req, ctx, allow_launch=True, *, prev_deferred=None):
            probed_per_tick[-1] += 1
            if prev_deferred is not None and req.req_id in prev_deferred:
                revalidated_seen.add(req.req_id)
            return orig_try(req, ctx, allow_launch, prev_deferred=prev_deferred)

        h.l2._try_start_restore_for_req = _counting_try
        try:
            for _ in range(3):
                probed_per_tick.append(0)
                assert h.l2.maybe_start_restores(deferred_reqs + filler_reqs, h.ctx) == 0
                assert probed_per_tick[-1] <= 32
                assert len(h.l2._deferred_restore_waiters) == 40
                for rid, (ts_kept, _) in h.l2._deferred_restore_waiters.items():
                    assert ts_kept == orig_ts[rid]
        finally:
            h.l2._try_start_restore_for_req = orig_try
        # Fair round-robin (16/tick) covers all 40 deferred waiters within 3 ticks.
        assert len(revalidated_seen) == 40

        # 7) 17-waiter ring-free regression: when the ring frees (0 inflight restores) and the first 16
        #    deferred waiters are already published in HBM (launching 0 restores), waiter #17 MUST be
        #    retained in _deferred_restore_waiters with its original timestamp (not bulk-cleared into
        #    cold prefill) and launch its L2 restore on the next tick.
        h.l2.on_flush_cache()
        h.radix.clear_tree_nodes()
        rec_l2_17 = _insert_filled_pages(h, num_big_pages=2, seed=880, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        # Keep rec_hbm_16 resident in HBM so waiters #1..#16 hit HBM (0 L2 launches).
        rec_hbm_16 = _insert_filled_pages(h, num_big_pages=2, seed=890, l2_eligible=False, fragmented=False)
        h.l2.config = replace(h.l2.config, ring_slots=1, max_restores_per_step=1, max_restore_wait_s=10.0)
        h.l2.store.ring_slots = 1
        assert len(h.l2._inflight_restores) == 0

        hbm_waiters = [
            _FakeReq(
                req_id=12000 + i,
                token_ids=rec_hbm_16.token_ids + [i + 1],
                block_hashs=rec_hbm_16.hashes,
                hash_page_size=h.hash_page_size,
                big_page_num=h.big_page_num,
                radix_cache=h.radix,
            )
            for i in range(16)
        ]
        waiter_17 = _FakeReq(
            req_id=12099,
            token_ids=rec_l2_17.token_ids + [1],
            block_hashs=rec_l2_17.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        all_17 = hbm_waiters + [waiter_17]
        h.ctx.requests_mapping = {r.req_id: r for r in all_17}
        ts_17 = time.monotonic() - 0.05
        for i, wr in enumerate(hbm_waiters):
            h.l2._deferred_restore_waiters[wr.req_id] = (ts_17 - 0.01 + i * 1e-4, 2 * h.big_page_tokens)
        h.l2._deferred_restore_waiters[waiter_17.req_id] = (ts_17, 2 * h.big_page_tokens)

        # Tick 1: probes #1..#16 (already in HBM -> 0 launches), retains #17 with original timestamp.
        assert h.l2.maybe_start_restores(all_17, h.ctx) == 0
        assert list(h.l2._deferred_restore_waiters.keys()) == [waiter_17.req_id]
        assert h.l2._deferred_restore_waiters[waiter_17.req_id][0] == ts_17
        assert h.l2.is_req_waiting_restore(waiter_17.req_id, time.monotonic()) is True

        # Tick 2: waiter #17 is popped first and launches its L2 restore cleanly.
        assert h.l2.maybe_start_restores(all_17, h.ctx) == 1
        assert waiter_17.req_id in h.l2._waiting_req_ids
        assert waiter_17.req_id not in h.l2._deferred_restore_waiters

        # 8) Grammar-sync / output-constraint & withheld-from-ready_reqs guards:
        #    requests not ready for prefill must NOT launch L2 restores ahead of runnable reqs.
        h.l2.on_flush_cache()
        h.radix.clear_tree_nodes()
        rec_guard = _insert_filled_pages(h, num_big_pages=2, seed=900, l2_eligible=True, fragmented=False)
        _poll_until_idle(h.l2, h.ctx)
        h.radix.clear_tree_nodes()
        h.l2.config = replace(h.l2.config, ring_slots=2, max_restores_per_step=2, max_restore_wait_s=0.5)
        h.l2.store.ring_slots = 2

        req_grammar = _FakeReq(
            req_id=12101,
            token_ids=rec_guard.token_ids + [1],
            block_hashs=rec_guard.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_grammar._grammar_sync_pending = True

        req_constraint = _FakeReq(
            req_id=12102,
            token_ids=rec_guard.token_ids + [2],
            block_hashs=rec_guard.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_constraint.is_output_constraint_ready = lambda: False

        req_withheld = _FakeReq(
            req_id=12103,
            token_ids=rec_guard.token_ids + [3],
            block_hashs=rec_guard.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        req_runnable = _FakeReq(
            req_id=12104,
            token_ids=rec_guard.token_ids + [4],
            block_hashs=rec_guard.hashes,
            hash_page_size=h.hash_page_size,
            big_page_num=h.big_page_num,
            radix_cache=h.radix,
        )
        h.ctx.requests_mapping = {
            r.req_id: r for r in (req_grammar, req_constraint, req_withheld, req_runnable)
        }
        now_g = time.monotonic()
        h.l2._deferred_restore_waiters[req_grammar.req_id] = (now_g, 2 * h.big_page_tokens)
        h.l2._deferred_restore_waiters[req_constraint.req_id] = (now_g, 2 * h.big_page_tokens)
        h.l2._deferred_restore_waiters[req_withheld.req_id] = (now_g, 2 * h.big_page_tokens)
        # Only req_grammar, req_constraint, req_runnable are passed in ready_reqs (req_withheld omitted).
        assert h.l2.maybe_start_restores([req_grammar, req_constraint, req_runnable], h.ctx) == 1
        assert req_grammar.req_id not in h.l2._waiting_req_ids
        assert req_constraint.req_id not in h.l2._waiting_req_ids
        assert req_withheld.req_id not in h.l2._waiting_req_ids
        assert req_runnable.req_id in h.l2._waiting_req_ids

        # 9) Expiring an unvisited deferred waiter via is_req_waiting_restore marks _rematch_needed=True.
        h.l2.consume_rematch_needed()
        h.l2._deferred_restore_waiters[12199] = (now_g - 5.0, 2 * h.big_page_tokens)
        assert h.l2.is_req_waiting_restore(12199, now_g) is False
        assert 12199 not in h.l2._deferred_restore_waiters
        assert h.l2._timed_out_req_targets.get(12199, 0) >= 2 * h.big_page_tokens
        assert h.l2.consume_rematch_needed() is True

        # Flush clears any remaining waiters cleanly.
        h.l2.on_flush_cache()
        assert not h.l2.has_waiting_reqs()
    finally:
        h.l2.close()
