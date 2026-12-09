"""Unit and real-multiprocessing tests for Node-Shared Host-DRAM L2 (DP8 Prefill)."""

from __future__ import annotations

from dataclasses import asdict
import gc
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import signal
import struct
import threading
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
import uuid

import numpy as np
import pytest
from sortedcontainers import SortedDict
import torch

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
    HOST_PREFIX_L2_NODE_BUDGET_GB_ENV,
    HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV,
    HOST_PREFIX_L2_NODE_SHARED_ENV,
    HostPrefixL2Config,
    HostPrefixL2Layout,
    HostPrefixL2Manager,
    NodeSharedL2StatusReader,
    _HDR_COLD_COUNT,
    _HDR_FREE_COUNT,
    _HDR_HOT_COUNT,
    _HDR_READY_COUNT,
    _HDR_TX_IN_PROGRESS,
    _HDR_WRITING_COUNT,
    _NodeSharedL2Index,
    _NodeSharedShmBundle,
    _compute_node_shared_meta_layout,
    is_node_shared_host_l2_enabled,
)
from lightllm.distributed.shm_collectives import ShmNodeCollective
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.multi_level_kv_cache import CacheTier
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.server.router.model_infer.infer_batch import InferenceContext
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name
from lightllm.utils.profiler import PrefillTimeLog


@pytest.fixture(autouse=True)
def _init_start_args(monkeypatch):
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(asdict(StartArgs(cpu_cache_token_page_size=256, enable_dp_prompt_cache_fetch=False))),
    )
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_nsl2_{uuid.uuid4().hex[:8]}")
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()
    yield
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()


# ---------------------------------------------------------------------------
# Lightweight in-process harness helpers (thread-barrier collective + fake GPU)
# ---------------------------------------------------------------------------


class _TokenAllocator:
    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._free: List[int] = list(range(size))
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
            assert idx not in self._allocated
            self._allocated.add(idx)
        return torch.tensor(taken, dtype=torch.int64, device="cpu")

    def free(self, idxs: torch.Tensor) -> None:
        if idxs is None or idxs.numel() == 0:
            return
        vals = [int(x) for x in idxs.detach().cpu().tolist()]
        for idx in vals:
            assert idx in self._allocated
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
            assert s not in self._allocated
            self._allocated.add(s)
        return taken

    def free(self, slots: List[int]) -> None:
        for s in slots:
            s_int = int(s)
            assert s_int in self._allocated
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


class _ThreadNodeCollective:
    """In-process multi-thread collective matching ShmNodeCollective int64 API."""

    def __init__(self, world_size: int) -> None:
        self.world_size = int(world_size)
        self._lock = threading.Lock()
        self._bar = threading.Barrier(self.world_size)
        self._bufs: Dict[int, np.ndarray] = {}

    def make_rank(self, rank: int) -> "_ThreadNodeCollectiveRank":
        return _ThreadNodeCollectiveRank(self, rank)

    def all_reduce_int64(self, rank: int, values, op: str = "min", out: Optional[np.ndarray] = None) -> np.ndarray:
        arr = np.asarray(values, dtype=np.int64).copy()
        with self._lock:
            self._bufs[rank] = arr
        self._bar.wait()
        stacked = np.stack([self._bufs[r] for r in range(self.world_size)], axis=0)
        if op == "min":
            res = np.min(stacked, axis=0)
        elif op == "max":
            res = np.max(stacked, axis=0)
        elif op == "sum":
            res = np.sum(stacked, axis=0)
        else:
            raise ValueError(f"Unsupported op {op}")
        self._bar.wait()
        if out is not None:
            np.copyto(out, res)
            return out
        return res

    def broadcast_int64(self, rank: int, values, src: int = 0, out: Optional[np.ndarray] = None) -> np.ndarray:
        arr = np.asarray(values, dtype=np.int64).copy()
        with self._lock:
            self._bufs[rank] = arr
        self._bar.wait()
        res = self._bufs[int(src)].copy()
        self._bar.wait()
        if out is not None:
            np.copyto(out, res)
            return out
        return res


class _ThreadNodeCollectiveRank:
    def __init__(self, parent: _ThreadNodeCollective, rank: int) -> None:
        self._parent = parent
        self.rank = int(rank)

    def all_reduce_int64(self, values, op: str = "min", out: Optional[np.ndarray] = None) -> np.ndarray:
        return self._parent.all_reduce_int64(self.rank, values, op=op, out=out)

    def broadcast_int64(self, values, src: int = 0, out: Optional[np.ndarray] = None) -> np.ndarray:
        return self._parent.broadcast_int64(self.rank, values, src=src, out=out)


def _run_threaded(world_size: int, fn):
    results: Dict[int, object] = {}
    errors: Dict[int, BaseException] = {}

    def _worker(r: int):
        try:
            results[r] = fn(r)
        except BaseException as exc:  # pragma: no cover
            errors[r] = exc

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive(), "worker thread deadlocked"
    if errors:
        first_rank = min(errors)
        raise errors[first_rank]
    return [results[r] for r in range(world_size)]


def _build_hybrid_rank_bundle(
    *,
    dp_rank_in_node: int,
    dp_size_in_node: int,
    hash_page_size: int = 128,
    big_page_num: int = 4,
    total_tokens: int = 8192,
    big_slots: int = 16,
    enable_cpu_cache: bool = False,
    kv_dim: int = 512,
    device: Optional[str] = None,
):
    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    big_page_tokens = hash_page_size * big_page_num
    full_alloc = _TokenAllocator(total_tokens)
    big_alloc = _SlotAllocator(big_slots)
    small_alloc = _SlotAllocator(8)

    c1_cfg = CompressedAttentionConfig(
        logical_layer_groups=((1,),),
        compress_ratio=4,
        kv_dim=kv_dim,
        rope_dim=64,
        block_token_size=16,
        indexer_dim=128,
    )
    c2_cfg = CompressedAttentionConfig(
        logical_layer_groups=((2,),),
        compress_ratio=128,
        kv_dim=kv_dim,
        rope_dim=64,
        block_token_size=128,
        indexer_dim=0,
    )
    c1 = CompressedAttentionState(layout_config=c1_cfg, page_size=hash_page_size, device=resolved_dev)
    c1.state_name = "compressed_c1"
    c1.allocate_storage(token_capacity=total_tokens)
    c2 = CompressedAttentionState(layout_config=c2_cfg, page_size=hash_page_size, device=resolved_dev)
    c2.state_name = "compressed_c2"
    c2.allocate_storage(token_capacity=total_tokens)

    swa_state = FP8E8M0SlidingWindowState(
        config=FP8E8M0SlidingWindowConfig(logical_layer_ids=(0, 1), window_size=128, kv_dim=kv_dim, rope_dim=64),
        request_capacity=4,
        mtp_step=0,
        device=resolved_dev,
    )
    swa_state.state_name = "fp8_e8m0_swa"
    swa_state.initialize_page_pools(
        big_page_capacity=big_slots,
        small_page_capacity=8,
        device="cpu",
        pin_memory=(resolved_dev == "cuda"),
    )

    wc_state = WindowCompressorState(
        config=WindowCompressorStateConfig(
            logical_layer_ids=(0,),
            window_size=2,
            compress_stride=2,
            candidate_dim=64,
            target="kv",
        ),
        request_capacity=4,
        mtp_step=0,
        device=resolved_dev,
    )
    wc_state.state_name = "window_comp_zero"
    wc_state.initialize_page_pools(big_page_capacity=big_slots, device="cpu", pin_memory=False)

    att_mgr = SimpleNamespace(
        full_att_allocator=full_alloc,
        bounded_att_big_page_allocator=big_alloc,
        bounded_att_small_page_allocator=small_alloc,
        get_full_attention_states=lambda: (c1, c2),
        get_bounded_attention_states=lambda: (swa_state, wc_state),
    )

    radix = HybridAttPagedRadixCache(
        total_token_num=total_tokens,
        rank_in_node=dp_rank_in_node,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        att_state_manager=att_mgr,
        hot_pin_min_hits=0,
        hot_pin_max_fraction=0.0,
    )

    args = SimpleNamespace(
        run_mode="prefill",
        enable_cpu_cache=enable_cpu_cache,
        enable_prompt_logprobs=False,
        enable_return_routed_experts=False,
        linear_att_hash_page_size=hash_page_size,
        linear_att_page_block_num=big_page_num,
        max_req_total_len=max(total_tokens * 4, 8192),
        page_size=hash_page_size,
        cpu_cache_token_page_size=256,
        nnodes=1,
        node_rank=0,
    )
    model = SimpleNamespace(att_state_manager=att_mgr)
    backend = SimpleNamespace(
        args=args,
        model=model,
        radix_cache=radix,
        is_hybrid_att_model=True,
        dp_world_size=1,
        dp_rank_in_node=dp_rank_in_node,
        dp_size_in_node=dp_size_in_node,
        node_world_size=dp_size_in_node,
        node_rank=0,
        node_gloo_group=None,
        host_prefix_l2=None,
    )

    def _get_can_alloc_token_num():
        return full_alloc.can_use_mem_size + int(radix.get_tree_total_tokens_num() - radix.get_refed_tokens_num())

    overlap_stream = torch.cuda.Stream() if resolved_dev == "cuda" else None
    ctx = SimpleNamespace(
        backend=backend,
        args=args,
        is_hybrid_att_model=True,
        radix_cache=radix,
        att_state_manager=att_mgr,
        requests_mapping={},
        radix_cache_insert_epoch=0,
        get_can_alloc_token_num=_get_can_alloc_token_num,
        get_overlap_stream=lambda: overlap_stream,
    )
    ctx._get_req_l2_spill_bounds = lambda req: InferenceContext._get_req_l2_spill_bounds(ctx, req)
    return SimpleNamespace(
        backend=backend,
        ctx=ctx,
        radix=radix,
        att_mgr=att_mgr,
        c1=c1,
        c2=c2,
        swa_state=swa_state,
        full_alloc=full_alloc,
        big_alloc=big_alloc,
        big_page_tokens=big_page_tokens,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
    )


def _make_hashes(tokens: List[int], hash_page_size: int) -> List[int]:
    hashes: List[int] = []
    running = 0x123456789ABCDEF0
    for start in range(0, len(tokens) - (len(tokens) % hash_page_size), hash_page_size):
        chunk = tokens[start : start + hash_page_size]
        h = hashlib.blake2b(f"{running}|{chunk}".encode("utf-8"), digest_size=16).digest()
        running = int.from_bytes(h, "little")
        hashes.append(running)
    return hashes


def _make_req(
    req_id: int,
    tokens: List[int],
    hash_page_size: int,
    *,
    cur_kv_len: int = 0,
    shared_kv_node=None,
):
    hashes = _make_hashes(tokens, hash_page_size)
    shm_req = SimpleNamespace(
        input_len=len(tokens),
        hybrid_token_hash_list=_DummyHashList(hashes),
        shm_prompt_ids=_DummyPromptIds(list(tokens)),
        shm_cur_kv_len=cur_kv_len,
    )
    tok_idx = _DummyTokenIndex()
    req = SimpleNamespace(
        req_id=req_id,
        req_idx=req_id,
        shm_req=shm_req,
        cur_kv_len=cur_kv_len,
        hold_kv_len=cur_kv_len,
        hybrid_cache_len=len(tokens) - 1,
        shared_kv_node=shared_kv_node,
        tail_small_page_buffer_id=None,
        hybrid_len_to_big_page_id=SortedDict(),
        token_index=tok_idx,
        filter_mark=False,
        infer_aborted=False,
        finish_status=_DummyFinishStatus(False),
        wait_pause=False,
        paused=False,
        is_slave_req=lambda: False,
        sampling_param=SimpleNamespace(disable_prompt_cache=False),
        skip_radix_cache=False,
        cache_tiers=(CacheTier.GPU,),
        cpu_cache_load_task_status=_DummyTaskStatus(),
        cpu_cache_offload_task_status=_DummyTaskStatus(),
        mm_input_spans=[],
        multimodal_params=None,
        _prefill_started=False,
        get_input_token_ids=lambda: list(tokens),
    )
    return req, hashes


def _seed_page_payload(
    bundle, mem_indices: torch.Tensor, big_slot: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_toks = int(mem_indices.numel())
    c1_ref = torch.randint(0, 256, (1, n_toks, 1, bundle.c1.config.token_slot_bytes), dtype=torch.uint8, generator=g)
    c2_ref = torch.randint(0, 256, (1, n_toks, 1, bundle.c2.config.token_slot_bytes), dtype=torch.uint8, generator=g)
    idx_dev = mem_indices.to(device=bundle.c1.storage.device)
    bundle.c1.storage[:, idx_dev] = c1_ref.to(device=bundle.c1.storage.device)
    bundle.c2.storage[:, idx_dev] = c2_ref.to(device=bundle.c2.storage.device)
    if bundle.c1.storage.is_cuda:
        torch.cuda.synchronize()

    swa_buf = bundle.swa_state.big_pages_pool.buffer
    swa_vals = torch.randint(0, 256, size=tuple(swa_buf.shape[1:]), generator=g, dtype=torch.uint8)
    swa_buf[big_slot].copy_(swa_vals)
    return c1_ref.clone(), c2_ref.clone(), swa_vals.clone()


def _insert_prefix_pages(bundle, tokens: List[int], num_pages: int, *, seed_base: int = 100):
    bpt = bundle.big_page_tokens
    total_toks = num_pages * bpt
    hashes = _make_hashes(tokens[:total_toks], bundle.hash_page_size)
    mems = bundle.full_alloc.alloc(total_toks)
    assert mems is not None
    big_slots = bundle.big_alloc.alloc(num_pages)
    assert big_slots is not None
    expected = {}
    len_to_big = SortedDict()
    for p in range(num_pages):
        p_mems = mems[p * bpt : (p + 1) * bpt]
        c1_snap, c2_snap, swa_snap = _seed_page_payload(bundle, p_mems, big_slots[p], seed=seed_base + p)
        page_end = (p + 1) * bpt
        len_to_big[page_end] = big_slots[p]
        expected[page_end] = (c1_snap, c2_snap, swa_snap)
    key = torch.tensor(tokens[:total_toks], dtype=torch.int64, device="cpu")
    bundle.radix.insert(
        key,
        mems,
        block_hashs=hashes,
        block_state_idxs=[None] * len(hashes),
        len_to_big_page_id=len_to_big,
        l2_eligible=True,
    )
    return expected


def _drain_l2_until(mgr: HostPrefixL2Manager, ctx, pred, max_polls: int = 200) -> None:
    for _ in range(max_polls):
        mgr.poll_transfers(ctx)
        if pred():
            return
        time.sleep(0.002)
    raise AssertionError("Timed out draining HostPrefixL2Manager")


# ---------------------------------------------------------------------------
# 1. Config, Env Parsing & Fail-Closed Handshake Tests
# ---------------------------------------------------------------------------


def test_node_shared_env_config_and_helper(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", raising=False)
    monkeypatch.delenv(HOST_PREFIX_L2_NODE_SHARED_ENV, raising=False)
    monkeypatch.delenv(HOST_PREFIX_L2_NODE_BUDGET_GB_ENV, raising=False)
    monkeypatch.delenv(HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV, raising=False)

    assert is_node_shared_host_l2_enabled() is False
    cfg_off = HostPrefixL2Config.from_env()
    assert cfg_off.enabled is False
    assert cfg_off.node_shared is False

    # NODE_SHARED alone without base enablement MUST stay disabled.
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "1")
    assert is_node_shared_host_l2_enabled() is False
    assert HostPrefixL2Config.from_env().enabled is False

    # Base enabled, NODE_SHARED="true" MUST stay False (strict == "1" parity with dp_balancer).
    monkeypatch.setenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "1")
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "true")
    assert is_node_shared_host_l2_enabled() is False
    assert HostPrefixL2Config.from_env().node_shared is False

    # F10: Malformed node-shared-only env vars MUST be ignored when NODE_SHARED=0 (default-OFF safety).
    monkeypatch.setenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "1")
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "0")
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_BUDGET_GB_ENV, "not_a_float")
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV, "not_a_bool")
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_BUDGET_GB", "120")
    assert is_node_shared_host_l2_enabled() is False
    cfg_priv = HostPrefixL2Config.from_env()
    assert cfg_priv.enabled is True
    assert cfg_priv.node_shared is False
    assert cfg_priv.effective_node_shared_eager_spill is False

    # Both enabled => node_shared=True, eager spill defaults OFF (F1), node budget falls back to BUDGET_GB.
    monkeypatch.delenv(HOST_PREFIX_L2_NODE_BUDGET_GB_ENV, raising=False)
    monkeypatch.delenv(HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV, raising=False)
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "1")
    assert is_node_shared_host_l2_enabled() is True
    cfg_ns = HostPrefixL2Config.from_env()
    assert cfg_ns.node_shared is True
    assert cfg_ns.effective_node_shared_eager_spill is False
    assert cfg_ns.effective_node_budget_bytes == 120 * 1024**3

    # Explicit node budget & eager spill opt-in.
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_BUDGET_GB_ENV, "256")
    monkeypatch.setenv(HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV, "1")
    cfg_override = HostPrefixL2Config.from_env()
    assert cfg_override.effective_node_budget_bytes == 256 * 1024**3
    assert cfg_override.effective_node_shared_eager_spill is True


def test_node_shared_unlink_before_allocate_and_fail_closed(tmp_path, monkeypatch):
    shm_dir = str(tmp_path)
    world_size = 4

    # (a) Default OFF (node_shared=False) keeps private mode even when dp_size_in_node=4.
    b_priv = _build_hybrid_rank_bundle(dp_rank_in_node=0, dp_size_in_node=4)
    cfg_priv = HostPrefixL2Config(enabled=True, node_shared=False, max_pages_override=4, min_tokens=8, min_restore_tokens=8)
    mgr_priv = HostPrefixL2Manager.maybe_create(b_priv.backend, config=cfg_priv, shm_dir=shm_dir)
    assert mgr_priv is not None
    assert mgr_priv.is_node_shared is False
    assert mgr_priv.is_cp_mode is False
    mgr_priv.close()

    # (b) Happy-path node-shared init unlinks BOTH slab and meta files before returning (only 64B status beacon exists
    # while running, and 0 files remain after close()).
    bundles = [_build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size) for r in range(world_size)]
    coll = _ThreadNodeCollective(world_size)
    cfg = HostPrefixL2Config(
        enabled=True,
        node_shared=True,
        max_pages_override=8,
        min_tokens=8,
        min_restore_tokens=8,
        ring_slots=2,
    )
    reader = NodeSharedL2StatusReader(shm_dir=shm_dir, retry_interval_s=0.0, pid_check_interval_s=0.0)
    assert reader.get_status() is None
    assert reader.has_ready_pages() is False

    mgrs = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, node_collective=coll.make_rank(r), shm_dir=shm_dir
        ),
    )
    assert all(m is not None and m.is_node_shared for m in mgrs)
    live_files = os.listdir(shm_dir)
    assert all("_nodeslab_" not in f and "_nodemeta_" not in f for f in live_files), (
        f"Expected slab & meta unlinked-before-allocate, found {live_files}"
    )
    st = reader.get_status()
    assert st is not None and st["active"] == 1 and st["ready_pages"] == 0 and st["capacity"] == 8
    assert reader.has_ready_pages() is False
    for m in mgrs:
        m.close()
    assert reader.get_status() is None
    reader.close()
    assert os.listdir(shm_dir) == [], f"Expected 0 files after close(), found {os.listdir(shm_dir)}"

    # (c) Fail-closed when one rank fails eligibility (enable_cpu_cache=True on rank 2): ALL ranks return None cleanly.
    bundles_bad = [
        _build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size, enable_cpu_cache=(r == 2))
        for r in range(world_size)
    ]
    coll2 = _ThreadNodeCollective(world_size)
    res_bad = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles_bad[r].backend, config=cfg, node_collective=coll2.make_rank(r), shm_dir=shm_dir
        ),
    )
    assert all(m is None for m in res_bad)
    assert os.listdir(shm_dir) == []

    # (d) Fail-closed on layout fingerprint mismatch (rank 3 has different kv_dim).
    bundles_fp = [
        _build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size, kv_dim=(256 if r == 3 else 512))
        for r in range(world_size)
    ]
    coll3 = _ThreadNodeCollective(world_size)
    res_fp = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles_fp[r].backend, config=cfg, node_collective=coll3.make_rank(r), shm_dir=shm_dir
        ),
    )
    assert all(m is None for m in res_fp)
    assert os.listdir(shm_dir) == []

    # (e) Fail-closed on insufficient /dev/shm headroom.
    import lightllm.common.kv_cache.host_prefix_l2 as l2_mod

    monkeypatch.setattr(l2_mod, "_get_shm_free_bytes", lambda _path: 1024)
    coll4 = _ThreadNodeCollective(world_size)
    cfg_budget = HostPrefixL2Config(enabled=True, node_shared=True, budget_bytes=64 * 1024 * 1024, min_tokens=8, min_restore_tokens=8)
    res_oom = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg_budget, node_collective=coll4.make_rank(r), shm_dir=shm_dir
        ),
    )
    assert all(m is None for m in res_oom)
    assert os.listdir(shm_dir) == []

    # (f) Fail-closed when node_gloo_group is unavailable and no node_collective injected.
    assert HostPrefixL2Manager.maybe_create(bundles[0].backend, config=cfg, shm_dir=shm_dir) is None


# ---------------------------------------------------------------------------
# 2. Cross-Rank Restore, Dedup, Cold-Start Progressive Spill & Bit-Exact Integrity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CompressedAttentionState packed transfers require CUDA")
def test_cross_rank_spill_dedup_restore_and_bit_exact_payload(tmp_path):
    shm_dir = str(tmp_path)
    world_size = 4
    bundles = [_build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size) for r in range(world_size)]
    coll = _ThreadNodeCollective(world_size)
    cfg = HostPrefixL2Config(
        enabled=True,
        node_shared=True,
        node_shared_eager_spill=True,
        max_pages_override=12,
        min_tokens=1024,
        min_restore_tokens=512,
        spill_start_free_frac=0.10,  # HBM is >60% free -> tests opt-in cold-start eager spill!
        max_spills_per_step=4,
        max_restores_per_step=2,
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
    for b, m in zip(bundles, mgrs):
        b.backend.host_prefix_l2 = m

    try:
        bpt = bundles[0].big_page_tokens  # 512
        tokens = [100 + i for i in range(bpt * 3 + 64)]  # 3 full big pages (1536 tokens) + 64 tail tokens
        expected = _insert_prefix_pages(bundles[0], tokens, num_pages=3, seed_base=777)

        # Even though Rank 0 HBM is >60% free (> spill_start_free_frac=0.10), eager spill spills all 3 pages!
        _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: mgrs[0].spills_completed == 3)
        assert mgrs[0].store.ready_page_count == 3
        assert mgrs[1].store.ready_page_count == 3

        # Dedup check: Rank 2 inserts the same 3 pages and tries to spill -> ZERO D2H write_to_cpu calls!
        d2h_calls = 0
        orig_write = bundles[2].c1.write_to_cpu

        def _spy_write(*args, **kwargs):
            nonlocal d2h_calls
            d2h_calls += 1
            return orig_write(*args, **kwargs)

        bundles[2].c1.write_to_cpu = _spy_write
        _insert_prefix_pages(bundles[2], tokens, num_pages=3, seed_base=999)
        mgrs[2].poll_transfers(bundles[2].ctx)
        assert d2h_calls == 0, "Sibling rank must skip D2H copy on shared L2 dedup hit"
        assert mgrs[2].spill_dedup_skips == 3
        assert mgrs[2].spills_dropped == 0
        assert mgrs[2].store.ready_page_count == 3

        # Cross-rank restore on cold Rank 1 (empty radix cache -> restores all 3 pages written by Rank 0).
        req1, hashes1 = _make_req(req_id=42, tokens=tokens, hash_page_size=bundles[1].hash_page_size)
        bundles[1].ctx.requests_mapping[42] = req1
        started = mgrs[1].maybe_start_restores([req1], bundles[1].ctx)
        assert started == 1
        assert mgrs[1].is_req_waiting_restore_readonly(42) is True
        _drain_l2_until(mgrs[1], bundles[1].ctx, lambda: mgrs[1].restores_completed == 1)
        assert mgrs[1].is_req_waiting_restore_readonly(42) is False
        assert mgrs[1].restored_tokens_total == bpt * 3
        assert mgrs[1].cross_rank_restore_hits == 3

        # Verify bit-exact C1, C2, and SWA bounded-state payloads committed into Rank 1's HybridAttPagedRadixCache!
        if bundles[1].c1.storage.is_cuda:
            torch.cuda.synchronize()
        cur = bundles[1].radix.root_node
        for page_idx in range(3):
            page_end = (page_idx + 1) * bpt
            blk_idx = page_end // bundles[1].hash_page_size - 1
            child = cur.children[hashes1[blk_idx]]
            assert child.node_prefix_total_len == page_end
            exp_c1, exp_c2, exp_swa = expected[page_end]
            idx_dev = child.token_mem_index_value.to(device=bundles[1].c1.storage.device)
            got_c1 = bundles[1].c1.storage[:, idx_dev].cpu()
            got_c2 = bundles[1].c2.storage[:, idx_dev].cpu()
            got_swa = bundles[1].swa_state.big_pages_pool.buffer[child.big_page_buffer_idx]
            assert torch.equal(got_c1, exp_c1), f"C1 KV payload mismatch at page_end={page_end}"
            assert torch.equal(got_c2, exp_c2), f"C2 KV payload mismatch at page_end={page_end}"
            assert torch.equal(got_swa, exp_swa), f"SWA bounded payload mismatch at page_end={page_end}"
            cur = child

        # Telemetry snapshot checks.
        snap1 = mgrs[1].get_telemetry_snapshot()
        assert snap1["l2_node_shared"] == 1
        assert snap1["l2_cross_rank_restore_hits_total"] == 3
        assert snap1["l2_shared_cross_rank_restore_hits_total"] == 3
        assert snap1["l2_shared_dedup_skips_total"] == 3
        assert snap1["l2_shared_pages_used"] == 3
        assert snap1["l2_shared_pages_capacity"] == 12

        # Clean close of Rank 2 must NOT wipe READY entries for live Ranks 0 & 1.
        mgrs[2].close()
        assert mgrs[0].store.ready_page_count == 3
        assert mgrs[1].store.ready_page_count == 3
    finally:
        for m in mgrs:
            m.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CompressedAttentionState packed transfers require CUDA")
def test_cold_start_progressive_spill_and_anti_thrash_gate(tmp_path):
    shm_dir = str(tmp_path)
    world_size = 2
    bundles = [_build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size) for r in range(world_size)]
    coll = _ThreadNodeCollective(world_size)
    cfg = HostPrefixL2Config(
        enabled=True,
        node_shared=True,
        node_shared_eager_spill=True,
        max_pages_override=8,
        min_tokens=1024,
        min_restore_tokens=512,
        spill_start_free_frac=0.05,  # HBM is very free (cold start)
        max_spills_per_step=2,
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
    for b, m in zip(bundles, mgrs):
        b.backend.host_prefix_l2 = m

    try:
        bpt = bundles[0].big_page_tokens  # 512
        # Simulate an in-flight chunked prefill on Rank 0 that reached 2*bpt (1024 tokens) of a 4*bpt prompt.
        tokens = [500 + i for i in range(bpt * 4)]
        req0, hashes0 = _make_req(req_id=7, tokens=tokens, hash_page_size=bundles[0].hash_page_size, cur_kv_len=bpt * 2)
        mems0 = bundles[0].full_alloc.alloc(bpt * 2)
        big_slots0 = bundles[0].big_alloc.alloc(2)
        assert mems0 is not None and big_slots0 is not None
        req0.token_index.set_mems(mems0)
        exp0 = {}
        for p in range(2):
            p_mems = mems0[p * bpt : (p + 1) * bpt]
            exp0[(p + 1) * bpt] = _seed_page_payload(bundles[0], p_mems, big_slots0[p], seed=1234 + p)
            req0.hybrid_len_to_big_page_id[(p + 1) * bpt] = big_slots0[p]

        published = InferenceContext.progressive_publish_hybrid_prefix(
            bundles[0].ctx, req0, publish_interval_tokens=bpt * 2
        )
        assert published == bpt * 2
        assert len(bundles[0].radix._l2_spill_candidates) == 2

        # Kick off eager spill right after progressive publish (same hook as base_backend._get_classed_reqs).
        mgrs[0].maybe_launch_eager_spills(bundles[0].ctx)
        assert len(mgrs[0]._inflight_spills) == 2
        _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: mgrs[0].spills_completed == 2)

        # Sibling Rank 1 immediately restores those progressive-published pages mid-prefill!
        req1, _ = _make_req(req_id=8, tokens=tokens, hash_page_size=bundles[1].hash_page_size)
        bundles[1].ctx.requests_mapping[8] = req1
        assert mgrs[1].maybe_start_restores([req1], bundles[1].ctx) == 1
        _drain_l2_until(mgrs[1], bundles[1].ctx, lambda: mgrs[1].restores_completed == 1)
        assert mgrs[1].restored_tokens_total == bpt * 2
        assert mgrs[1].cross_rank_restore_hits == 2

        # Anti-thrash check: when eager_spill is active on cold HBM (> spill_start_free_frac) AND a foreground
        # restore is in flight, eager spill defers so PCIe stays dedicated to H2D restore.
        tokens_b = [900 + i for i in range(bpt * 4)]
        _insert_prefix_pages(bundles[0], tokens_b, num_pages=1, seed_base=4321)
        mgrs[0]._inflight_restores.append(SimpleNamespace(aborted=False, pages=[]))
        try:
            mgrs[0].maybe_launch_eager_spills(bundles[0].ctx)
            assert len(mgrs[0]._inflight_spills) == 0, "Eager spill should yield when foreground restore is active"
        finally:
            mgrs[0]._inflight_restores.clear()
        mgrs[0].maybe_launch_eager_spills(bundles[0].ctx)
        assert len(mgrs[0]._inflight_spills) == 1
        _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: mgrs[0].spills_completed == 3)
    finally:
        for m in mgrs:
            m.close()


# ---------------------------------------------------------------------------
# 3. Prefix-Safe SLRU Eviction, Pin Safety, Flush/Generation & Crash Recovery
# ---------------------------------------------------------------------------


def test_prefix_safe_slru_eviction_pin_safety_and_flush_invalidation(tmp_path):
    shm_dir = str(tmp_path)
    coll = _ThreadNodeCollective(2)
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=4, hot_evict_max_fraction=0.25)
    bundles = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=4,
            page_bytes=256,
            hot_max_pages=2,
            layout_fp=123456,
            config=cfg,
            service_name="evict_test",
            nonce=98765,
            shm_dir=shm_dir,
        ),
    )
    assert all(b is not None for b in bundles)
    idx0, idx1 = bundles[0].index, bundles[1].index
    try:
        # Insert 3-page prefix [8192, 16384, 24576] + 1-page prefix [8192] (fills all 4 slots in COLD).
        keys_a = [(1001, 8192), (1002, 16384), (1003, 24576)]
        key_b = (2001, 8192)
        for k in keys_a + [key_b]:
            s, gen, dedup = idx0.reserve_write_slot_ex(k)
            assert s is not None and not dedup
            idx0.finish_write_slot(s, gen, success=True)
        assert idx0.ready_page_count == 4

        # Evict one entry for key_c: prefix-safe cold eviction must evict deepest tail (24576), NOT root (8192)!
        s_c, gen_c, dedup_c = idx1.reserve_write_slot_ex((3001, 8192))
        assert s_c is not None and not dedup_c
        idx1.finish_write_slot(s_c, gen_c, success=True)
        assert idx0.contains_key((1001, 8192)) is True
        assert idx0.contains_key((1002, 16384)) is True
        assert idx0.contains_key((1003, 24576)) is False
        assert idx0.get_shared_stats()["evictions_total"] == 1

        # Pin ALL 4 slots (3 read-pinned by idx1 + 1 read-pinned by idx0): new write MUST NOT evict any pinned slot!
        pinned1 = idx1.lookup_and_pin_prefix([(1001, 8192), (1002, 16384)])
        pinned_b = idx1.lookup_and_pin_prefix([key_b])
        pinned_c = idx0.lookup_and_pin_prefix([(3001, 8192)])
        assert len(pinned1) == 2 and len(pinned_b) == 1 and len(pinned_c) == 1

        s_fail, _, dedup_fail = idx0.reserve_write_slot_ex((4001, 8192))
        assert s_fail is None and dedup_fail is False

        # Unpin ONLY key_b -> now reserve_write_slot_ex MUST evict ONLY key_b's slot.
        b_slot = pinned_b[0][1]
        idx1.unpin_read_slot(b_slot)
        s_d, gen_d, _ = idx0.reserve_write_slot_ex((4001, 8192))
        assert s_d == b_slot

        # Flush/invalidate_all while s_d is WRITING and pinned1 + pinned_c are read-pinned!
        # None of those 4 pinned slots may enter the free list until unpinned/finished!
        new_gen = idx1.invalidate_all()
        assert new_gen == 2
        assert idx0.generation == 2
        assert idx0.ready_page_count == 0
        assert int(idx0._header[_HDR_FREE_COUNT]) == 0, "Pinned/writing slots must stay off free list after invalidate"

        # Finish old-gen write + unpin all readers -> all 4 slots cleanly return to free list!
        idx0.finish_write_slot(s_d, gen_d, success=True)
        for _, slot_id, _ in pinned1:
            idx1.unpin_read_slot(slot_id)
        idx0.unpin_read_slot(pinned_c[0][1])
        assert int(idx0._header[_HDR_FREE_COUNT]) == 4
        assert int(idx0._header[_HDR_WRITING_COUNT]) == 0
        assert int(idx0._slot_pin_count.sum()) == 0
    finally:
        for b in bundles:
            b.close()


def test_interrupted_tx_recovery_preserves_live_pins(tmp_path):
    shm_dir = str(tmp_path)
    coll = _ThreadNodeCollective(2)
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=4)
    bundles = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=4,
            page_bytes=128,
            hot_max_pages=0,
            layout_fp=5555,
            config=cfg,
            service_name="txrec_test",
            nonce=4444,
            shm_dir=shm_dir,
        ),
    )
    idx0, idx1 = bundles[0].index, bundles[1].index
    try:
        s0, g0, _ = idx0.reserve_write_slot_ex((11, 8192))
        idx0.finish_write_slot(s0, g0, success=True)
        s1, g1, _ = idx0.reserve_write_slot_ex((12, 8192))
        idx0.finish_write_slot(s1, g1, success=True)

        # Rank 0 holds a live read pin on s0; simulate dead rank 1 holding a pin on s1 AND interrupted tx_in_progress!
        pinned0 = idx0.lookup_and_pin_prefix([(11, 8192)])
        pinned1 = idx1.lookup_and_pin_prefix([(12, 8192)])
        assert len(pinned0) == 1 and len(pinned1) == 1

        idx0._rank_pids[1] = 999_999_999  # guaranteed dead PID
        idx0._header[_HDR_TX_IN_PROGRESS] = 2  # simulate rank 1 SIGKILL mid-mutation

        # Next operation on live rank 0 automatically recovers!
        assert idx0.contains_key((11, 8192)) is False
        assert int(idx0._header[_HDR_TX_IN_PROGRESS]) == 0
        # Live rank 0's pinned slot s0 MUST stay off the free list (zero UAF), while dead rank 1's s1 IS reclaimed!
        assert int(idx0._slot_pin_count[s0]) == 1
        assert int(idx0._slot_in_free[s0]) == 0
        assert int(idx0._slot_pin_count[s1]) == 0
        assert int(idx0._slot_in_free[s1]) == 1
        assert int(idx0._header[_HDR_FREE_COUNT]) == 3

        idx0.unpin_read_slot(s0)
        assert int(idx0._header[_HDR_FREE_COUNT]) == 4

        # Regression #3: mid-unregister_rank SIGKILL where rank_active[1] == 0 already, yet lingering
        # slot_rank_pins[:, 1] > 0 AND tx_in_progress != 0 -> recovery MUST reclaim rank 1's lingering pins!
        s2, g2, _ = idx0.reserve_write_slot_ex((21, 8192))
        idx0.finish_write_slot(s2, g2, success=True)
        s3, g3, _ = idx0.reserve_write_slot_ex((22, 8192))
        idx0.finish_write_slot(s3, g3, success=True)
        p0_live = idx0.lookup_and_pin_prefix([(21, 8192)])
        p1_linger = idx1.lookup_and_pin_prefix([(22, 8192)])
        assert len(p0_live) == 1 and len(p1_linger) == 1

        idx0._rank_active[1] = 0
        idx0._rank_pids[1] = 0
        idx0._header[_HDR_TX_IN_PROGRESS] = 2

        assert idx0.contains_key((21, 8192)) is False
        assert int(idx0._header[_HDR_TX_IN_PROGRESS]) == 0
        assert int(idx0._slot_pin_count[s2]) == 1
        assert int(idx0._slot_in_free[s2]) == 0
        assert int(idx0._slot_pin_count[s3]) == 0
        assert int(idx0._slot_in_free[s3]) == 1
        assert int(idx0._header[_HDR_FREE_COUNT]) == 3

        idx0.unpin_read_slot(s2)
        assert int(idx0._header[_HDR_FREE_COUNT]) == 4
    finally:
        for b in bundles:
            b.close()


def test_failed_index_init_retains_caller_fd_and_concurrent_reads_vs_close(tmp_path):
    """Regressions #1 and #2: failed __init__ never double-closes caller fd/mm; concurrent reads vs close are safe."""
    # (1) Failed _NodeSharedL2Index.__init__ (mismatched layout_fp + undersized mmap) leaves caller fd/mm intact after GC.
    _ht_cap, _offsets, meta_bytes = _compute_node_shared_meta_layout(num_pages=4, num_ranks=2)
    path = os.path.join(str(tmp_path), "init_fail_meta")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.unlink(path)
    os.ftruncate(fd, meta_bytes)
    mm = mmap.mmap(fd, meta_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    _NodeSharedL2Index.initialize_shm_buffer(
        mm, num_pages=4, page_bytes=128, num_ranks=2, hot_max_pages=0, layout_fp=1111
    )

    with pytest.raises(ValueError, match="header validation failed"):
        _NodeSharedL2Index(
            meta_fd=fd,
            meta_mm=mm,
            rank=0,
            num_ranks=2,
            num_pages=4,
            page_bytes=128,
            hot_max_pages=0,
            layout_fp=9999,  # intentional mismatch
        )
    gc.collect()
    # Caller's fd and mm MUST still be open and valid (no finalizer closed them, no exported view BufferError).
    assert os.fstat(fd).st_size == meta_bytes
    assert not mm.closed
    mm.close()
    os.close(fd)

    # (2) Concurrent header reads racing with close() must never raise TypeError or BufferError.
    coll = _ThreadNodeCollective(2)
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=4)
    bundles = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=4,
            page_bytes=128,
            hot_max_pages=0,
            layout_fp=3333,
            config=cfg,
            service_name="close_race",
            nonce=2222,
            shm_dir=str(tmp_path),
        ),
    )
    idx0 = bundles[0].index
    s0, g0, _ = idx0.reserve_write_slot_ex((77, 8192))
    idx0.finish_write_slot(s0, g0, success=True)

    stop = threading.Event()
    errors: List[BaseException] = []

    def _reader():
        try:
            while not stop.is_set():
                _ = idx0.generation
                _ = idx0.has_ready_entries()
                _ = idx0.ready_page_count
                _ = idx0.get_shared_stats()
                try:
                    pinned = idx0.lookup_and_pin_prefix([(77, 8192)])
                    for _, slot_id, _ in pinned:
                        try:
                            idx0.unpin_read_slot(slot_id)
                        except RuntimeError:
                            pass
                except RuntimeError:
                    # Expected once close() transitions index to closed state.
                    pass
        except BaseException as exc:
            errors.append(exc)

    readers = [threading.Thread(target=_reader) for _ in range(4)]
    for t in readers:
        t.start()
    time.sleep(0.02)
    bundles[0].close()
    time.sleep(0.02)
    stop.set()
    for t in readers:
        t.join(timeout=5.0)
        assert not t.is_alive()
    bundles[1].close()
    assert errors == [], f"Unexpected race errors during close(): {errors}"


# ---------------------------------------------------------------------------
# 4. Real Multiprocessing Stress Test (8 OS Workers) & SIGKILL Crash Test
# ---------------------------------------------------------------------------


def _make_deterministic_payload(key_hash: int, prefix_end: int, page_bytes: int) -> bytes:
    """Build a self-verifying byte payload (header + deterministic body + blake2b checksum)."""
    assert page_bytes >= 64
    hdr = struct.pack("<QQQ", key_hash & 0xFFFFFFFFFFFFFFFF, (key_hash >> 64) & 0xFFFFFFFFFFFFFFFF, prefix_end)
    body_len = page_bytes - 24 - 16
    seed = hashlib.blake2b(hdr, digest_size=32).digest()
    repeats = (body_len + len(seed) - 1) // len(seed)
    body = (seed * repeats)[:body_len]
    digest = hashlib.blake2b(hdr + body, digest_size=16).digest()
    return hdr + body + digest


def _verify_deterministic_payload(buf: bytes, key_hash: int, prefix_end: int) -> bool:
    if len(buf) < 40:
        return False
    lo, hi, pe = struct.unpack_from("<QQQ", buf, 0)
    if lo != (key_hash & 0xFFFFFFFFFFFFFFFF) or hi != ((key_hash >> 64) & 0xFFFFFFFFFFFFFFFF) or pe != prefix_end:
        return False
    expected_digest = hashlib.blake2b(buf[:-16], digest_size=16).digest()
    return buf[-16:] == expected_digest


def _mp_stress_worker(
    rank: int,
    world_size: int,
    shm_dir: str,
    service_name: str,
    nonce: int,
    num_pages: int,
    page_bytes: int,
    rounds: int,
    out_q,
):
    coll = ShmNodeCollective(
        name="nsl2_mp_stress",
        rank=rank,
        world_size=world_size,
        max_elems=16,
        create=(rank == 0),
        attach_timeout_sec=30.0,
        default_timeout_sec=30.0,
        service_name=service_name,
        generation=str(nonce),
        shm_dir=shm_dir,
    )
    bundle = None
    try:
        cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=num_pages)
        bundle = _NodeSharedShmBundle.create_collective(
            node_collective=coll,
            dp_rank_in_node=rank,
            dp_size_in_node=world_size,
            num_pages=num_pages,
            page_bytes=page_bytes,
            hot_max_pages=max(2, num_pages // 4),
            layout_fp=0x5A5A5A5A,
            config=cfg,
            service_name=service_name,
            nonce=nonce,
            shm_dir=shm_dir,
        )
        assert bundle is not None, f"rank {rank} failed to create NodeSharedShmBundle"
        slab = bundle.slab.tensor
        idx = bundle.index

        # Barrier so all 8 processes start hammering concurrently.
        coll.all_reduce_int64([1], op="min")

        rng = np.random.default_rng(1000 + rank * 37)
        reads_verified = 0
        writes_completed = 0
        dedup_hits = 0
        cross_hits = 0

        # Shared hot prefixes (all ranks read/write -> heavy dedup & cross-rank reads) + private cold keys (eviction pressure).
        hot_prefixes = [
            [(10_000 + p_id * 100 + step, (step + 1) * 8192) for step in range(3)]
            for p_id in range(4)
        ]

        for step in range(rounds):
            op = int(rng.integers(0, 100))
            if op < 45:
                # Spill a hot shared prefix page (triggers concurrent dedup across ranks) or a cold unique page (triggers eviction).
                if op < 25:
                    pref = hot_prefixes[int(rng.integers(0, len(hot_prefixes)))]
                    key = pref[int(rng.integers(0, len(pref)))]
                else:
                    key = (1_000_000 + rank * 100_000 + step, 8192 * (1 + int(rng.integers(0, 4))))
                if idx.contains_or_touch_key(key):
                    dedup_hits += 1
                    continue
                slot_id, gen, is_dedup = idx.reserve_write_slot_ex(key)
                if slot_id is None:
                    if is_dedup:
                        dedup_hits += 1
                    continue
                try:
                    payload = _make_deterministic_payload(key[0], key[1], page_bytes)
                    # Write into slab slot while exclusively WRITING + pinned.
                    slab[slot_id].copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                    # Verify our slot was NEVER evicted or corrupted during write!
                    assert int(idx._slot_pin_count[slot_id]) >= 1
                    idx.finish_write_slot(slot_id, gen, success=True)
                    writes_completed += 1
                except BaseException:
                    idx.finish_write_slot(slot_id, gen, success=False)
                    raise
            elif op < 97:
                # Cross-rank lookup, pin, copy out, verify bit-exact checksum, promote, unpin!
                pref = hot_prefixes[int(rng.integers(0, len(hot_prefixes)))]
                pinned = idx.lookup_and_pin_prefix(pref)
                if not pinned:
                    continue
                try:
                    gen = pinned[0][2]
                    for key, slot_id, _g in pinned:
                        # Copy payload while slot is pinned; verify bit-exact integrity (catches ANY UAF/torn write!).
                        raw = bytes(slab[slot_id].numpy().tobytes())
                        assert _verify_deterministic_payload(raw, key[0], key[1]), (
                            f"CORRUPTED payload on rank {rank} slot {slot_id} key={key}"
                        )
                        reads_verified += 1
                    ch, _sh = idx.promote_prefix_keys([k for k, _, _ in pinned], generation=gen)
                    cross_hits += ch
                finally:
                    for _, slot_id, _ in pinned:
                        idx.unpin_read_slot(slot_id)
            else:
                # Occasional full invalidation under active concurrent reads/writes from sibling processes!
                if rank == 0 and step % 40 == 0:
                    idx.invalidate_all()

        # Final barrier after all workers finish: check global invariants on rank 0 before closing!
        coll.all_reduce_int64([1], op="min")
        stats = None
        if rank == 0:
            stats = idx.get_shared_stats()
            assert stats["writing_count"] == 0, f"Leaked writing_count: {stats}"
            assert stats["free_count"] + stats["ready_count"] == num_pages, f"Slot leak: {stats}"
            assert int(idx._slot_pin_count.sum()) == 0, f"Leaked pins: {int(idx._slot_pin_count.sum())}"
            assert int(idx._header[_HDR_COLD_COUNT]) + int(idx._header[_HDR_HOT_COUNT]) == stats["ready_count"]
        coll.all_reduce_int64([1], op="min")
        out_q.put(
            {
                "rank": rank,
                "ok": True,
                "reads_verified": reads_verified,
                "writes_completed": writes_completed,
                "dedup_hits": dedup_hits,
                "cross_hits": cross_hits,
                "stats": stats,
            }
        )
    except BaseException as exc:
        out_q.put({"rank": rank, "ok": False, "error": repr(exc)})
    finally:
        if bundle is not None:
            bundle.close()
        coll.close(unlink=(rank == 0))


def test_real_multiprocessing_8_workers_concurrent_stress(tmp_path):
    """8 real OS processes concurrently spilling, deduping, restoring, evicting & invalidating."""
    shm_dir = str(tmp_path)
    world_size = 8
    num_pages = 16
    page_bytes = 4096
    rounds = 180
    service_name = f"mp8_{uuid.uuid4().hex[:8]}"
    nonce = int(uuid.uuid4().int & ((1 << 61) - 1)) + 1

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_stress_worker,
            args=(r, world_size, shm_dir, service_name, nonce, num_pages, page_bytes, rounds, out_q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()

    results = []
    for _ in range(world_size):
        results.append(out_q.get(timeout=60.0))

    for p in procs:
        p.join(timeout=15.0)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"

    for res in results:
        assert res["ok"], f"Rank {res['rank']} failed: {res.get('error')}"

    total_reads = sum(r["reads_verified"] for r in results)
    total_writes = sum(r["writes_completed"] for r in results)
    total_dedups = sum(r["dedup_hits"] for r in results)
    total_cross = sum(r["cross_hits"] for r in results)
    r0_stats = next(r["stats"] for r in results if r["rank"] == 0)

    assert total_writes > 50
    assert total_reads > 100
    assert total_dedups > 20
    assert total_cross > 20
    assert r0_stats["evictions_total"] > 0
    assert r0_stats["dedup_skips_total"] > 0
    assert total_cross > 0
    # Verify ZERO leaked files in shm_dir after clean exit of all 8 processes!
    assert os.listdir(shm_dir) == [], f"Leftover SHM files: {os.listdir(shm_dir)}"


def _mp_sigkill_victim_worker(shm_dir: str, service_name: str, nonce: int, ready_q):
    coll = ShmNodeCollective(
        name="nsl2_sigkill",
        rank=1,
        world_size=2,
        max_elems=16,
        create=False,
        attach_timeout_sec=20.0,
        default_timeout_sec=20.0,
        service_name=service_name,
        generation=str(nonce),
        shm_dir=shm_dir,
    )
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=2)
    bundle = _NodeSharedShmBundle.create_collective(
        node_collective=coll,
        dp_rank_in_node=1,
        dp_size_in_node=2,
        num_pages=2,
        page_bytes=256,
        hot_max_pages=0,
        layout_fp=7777,
        config=cfg,
        service_name=service_name,
        nonce=nonce,
        shm_dir=shm_dir,
    )
    assert bundle is not None
    idx = bundle.index
    # Wait until rank 0 has published key (100, 8192) into slot 0.
    coll.all_reduce_int64([1], op="min")
    # Pin slot 0 for reading AND reserve slot 1 as WRITING (both slots now pinned by rank 1!).
    pinned = idx.lookup_and_pin_prefix([(100, 8192)])
    assert len(pinned) == 1
    s_w, _g_w, _d_w = idx.reserve_write_slot_ex((200, 8192))
    assert s_w is not None
    ready_q.put(os.getpid())
    # Sleep indefinitely until SIGKILLed by parent.
    while True:
        time.sleep(10.0)


def test_real_subprocess_sigkill_reclaims_stale_pins_and_writing_slots(tmp_path):
    """SIGKILLing a sibling holding BOTH read pins and WRITING slots causes zero deadlock and full reclamation."""
    shm_dir = str(tmp_path)
    service_name = f"sigkill_{uuid.uuid4().hex[:8]}"
    nonce = int(uuid.uuid4().int & ((1 << 61) - 1)) + 1

    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    victim = ctx.Process(target=_mp_sigkill_victim_worker, args=(shm_dir, service_name, nonce, ready_q))
    victim.start()

    coll = ShmNodeCollective(
        name="nsl2_sigkill",
        rank=0,
        world_size=2,
        max_elems=16,
        create=True,
        attach_timeout_sec=20.0,
        default_timeout_sec=20.0,
        service_name=service_name,
        generation=str(nonce),
        shm_dir=shm_dir,
    )
    bundle = None
    try:
        cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=2)
        bundle = _NodeSharedShmBundle.create_collective(
            node_collective=coll,
            dp_rank_in_node=0,
            dp_size_in_node=2,
            num_pages=2,
            page_bytes=256,
            hot_max_pages=0,
            layout_fp=7777,
            config=cfg,
            service_name=service_name,
            nonce=nonce,
            shm_dir=shm_dir,
        )
        assert bundle is not None
        idx = bundle.index

        # Rank 0 writes key (100, 8192) -> READY, then signals rank 1.
        s0, g0, _ = idx.reserve_write_slot_ex((100, 8192))
        assert s0 is not None
        idx.finish_write_slot(s0, g0, success=True)
        coll.all_reduce_int64([1], op="min")

        # Wait until victim holds read pin on (100, 8192) and WRITING on (200, 8192).
        victim_pid = ready_q.get(timeout=20.0)
        assert victim_pid == victim.pid
        # Before SIGKILL: all 2 slots are pinned by LIVE rank 1 -> rank 0 cannot allocate a 3rd key!
        s_blocked, _, dedup_blocked = idx.reserve_write_slot_ex((300, 8192))
        assert s_blocked is None and dedup_blocked is False

        # SIGKILL victim! Even BEFORE wait/join (zombie state!), rank 0 detects dead PID & reclaims!
        os.kill(victim_pid, signal.SIGKILL)
        # Brief wait for kernel to mark victim Z/reaped.
        victim.join(timeout=10.0)

        # 1. Trying to spill (200, 8192) that dead rank 1 left WRITING immediately reclaims & succeeds!
        s_rec, g_rec, is_dedup = idx.reserve_write_slot_ex((200, 8192))
        assert s_rec is not None and is_dedup is False
        idx.finish_write_slot(s_rec, g_rec, success=True)

        # 2. Rank 1's stale read pin on slot 0 was ALSO reclaimed, so rank 0 can now evict and write (300, 8192)!
        s3, g3, _ = idx.reserve_write_slot_ex((300, 8192))
        assert s3 is not None
        idx.finish_write_slot(s3, g3, success=True)

        stats = idx.get_shared_stats()
        assert stats["dead_rank_reclaims_total"] >= 1
        assert stats["writing_count"] == 0
        assert stats["ready_count"] == 2
        assert int(idx._slot_pin_count.sum()) == 0
    finally:
        if victim.is_alive():
            os.kill(victim.pid, signal.SIGKILL)
            victim.join(timeout=5.0)
        if bundle is not None:
            bundle.close()
        coll.close(unlink=True)
    assert os.listdir(shm_dir) == []


# ---------------------------------------------------------------------------
# 5. PrefillTimeLog Telemetry Integration Test
# ---------------------------------------------------------------------------


def test_prefill_timelog_node_shared_l2_metrics():
    # Private mode keeps exact existing fields (no l2_node_shared noise).
    tl_priv = PrefillTimeLog(every=1, rank=0, dp_size=8)
    ctx_priv = tl_priv.begin(local_tokens=1024)
    rep_priv = tl_priv.finish(
        requests=1,
        skip_decoder=False,
        ctx=ctx_priv,
        l2_stats={
            "l2_spills_total": 2,
            "l2_spills_dropped_total": 0,
            "l2_restores_total": 1,
            "l2_restored_toks_total": 8192,
            "l2_pages_used": 2,
            "l2_waiters": 0,
            "l2_node_shared": 0,
        },
    )
    assert rep_priv is not None
    assert rep_priv["l2_spills"] == 2
    assert "l2_node_shared" not in rep_priv

    # Node-shared mode reports both rank-local and explicit node-wide l2_shared_* metrics.
    tl_ns = PrefillTimeLog(every=1, rank=0, dp_size=8)
    ctx_ns1 = tl_ns.begin(local_tokens=4096)
    rep_ns1 = tl_ns.finish(
        requests=2,
        skip_decoder=False,
        ctx=ctx_ns1,
        l2_stats={
            "l2_spills_total": 4,
            "l2_spills_dropped_total": 0,
            "l2_restores_total": 2,
            "l2_restored_toks_total": 16384,
            "l2_pages_used": 10,
            "l2_waiters": 0,
            "l2_node_shared": 1,
            "l2_dedup_skips_total": 2,
            "l2_cross_rank_restore_hits_total": 1,
            "l2_shared_spills_total": 12,
            "l2_shared_dedup_skips_total": 5,
            "l2_shared_foreign_dedup_skips_total": 4,
            "l2_shared_cross_rank_restore_hits_total": 3,
            "l2_shared_evictions_total": 1,
            "l2_shared_pages_used": 10,
            "l2_shared_pages_capacity": 64,
        },
    )
    assert rep_ns1 is not None
    assert rep_ns1["l2_node_shared"] == 1
    assert rep_ns1["l2_dedup_skips"] == 2
    assert rep_ns1["l2_cross_rank_hits"] == 1
    assert rep_ns1["l2_shared_spills"] == 12
    assert rep_ns1["l2_shared_dedup_skips"] == 5
    assert rep_ns1["l2_shared_foreign_dedup_skips"] == 4
    assert rep_ns1["l2_shared_cross_rank_hits"] == 3
    assert rep_ns1["l2_shared_evictions"] == 1
    assert rep_ns1["l2_shared_pages_used"] == 10
    assert rep_ns1["l2_shared_pages_capacity"] == 64

    # Second window checks delta computation.
    ctx_ns2 = tl_ns.begin(local_tokens=4096)
    rep_ns2 = tl_ns.finish(
        requests=2,
        skip_decoder=False,
        ctx=ctx_ns2,
        l2_stats={
            "l2_spills_total": 6,
            "l2_spills_dropped_total": 0,
            "l2_restores_total": 3,
            "l2_restored_toks_total": 24576,
            "l2_pages_used": 12,
            "l2_waiters": 1,
            "l2_node_shared": 1,
            "l2_dedup_skips_total": 3,
            "l2_cross_rank_restore_hits_total": 2,
            "l2_shared_spills_total": 18,
            "l2_shared_dedup_skips_total": 9,
            "l2_shared_foreign_dedup_skips_total": 7,
            "l2_shared_cross_rank_restore_hits_total": 7,
            "l2_shared_evictions_total": 3,
            "l2_shared_pages_used": 12,
            "l2_shared_pages_capacity": 64,
        },
    )
    assert rep_ns2 is not None
    assert rep_ns2["l2_dedup_skips"] == 1
    assert rep_ns2["l2_cross_rank_hits"] == 1
    assert rep_ns2["l2_shared_spills"] == 6
    assert rep_ns2["l2_shared_dedup_skips"] == 4
    assert rep_ns2["l2_shared_foreign_dedup_skips"] == 3
    assert rep_ns2["l2_shared_cross_rank_hits"] == 4
    assert rep_ns2["l2_shared_evictions"] == 2
    assert rep_ns2["l2_shared_pages_used"] == 12


# ---------------------------------------------------------------------------
# 6. Astra Finding Regressions (F1, F2 beacon, F3, F4, F5, F6, F9)
# ---------------------------------------------------------------------------


def test_f4_prealloc_default_on_and_opt_out(tmp_path, monkeypatch):
    """F4: node-shared defaults posix_fallocate ON (opt-out PREALLOC=0)."""
    if not hasattr(os, "posix_fallocate"):
        pytest.skip("posix_fallocate unavailable on platform")
    calls: List[int] = []
    orig_fallocate = os.posix_fallocate

    def _spy_fallocate(fd, offset, length):
        calls.append(int(length))
        return orig_fallocate(fd, offset, length)

    monkeypatch.setattr(os, "posix_fallocate", _spy_fallocate)
    monkeypatch.delenv("LIGHTLLM_HOST_PREFIX_L2_PREALLOC", raising=False)

    coll = _ThreadNodeCollective(2)
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=4)
    bundles = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=4,
            page_bytes=256,
            hot_max_pages=0,
            layout_fp=1010,
            config=cfg,
            service_name="f4_on",
            nonce=1111,
            shm_dir=str(tmp_path),
        ),
    )
    assert all(b is not None for b in bundles)
    assert len(calls) == 2 and (4 * 256) in calls
    for b in bundles:
        b.close()

    # Opt-out via LIGHTLLM_HOST_PREFIX_L2_PREALLOC=0 skips posix_fallocate.
    calls.clear()
    monkeypatch.setenv("LIGHTLLM_HOST_PREFIX_L2_PREALLOC", "0")
    coll2 = _ThreadNodeCollective(2)
    bundles2 = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll2.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=4,
            page_bytes=256,
            hot_max_pages=0,
            layout_fp=1010,
            config=cfg,
            service_name="f4_off",
            nonce=2222,
            shm_dir=str(tmp_path),
        ),
    )
    assert all(b is not None for b in bundles2)
    assert calls == []
    for b in bundles2:
        b.close()


def test_f5_base_exception_and_failed_recovery_poison_tx_flag(tmp_path):
    """F5: BaseException triggers recovery; failed recovery leaves _HDR_TX_IN_PROGRESS non-zero (poisoned)."""
    coll = _ThreadNodeCollective(2)
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=4)
    bundles = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=4,
            page_bytes=128,
            hot_max_pages=0,
            layout_fp=2020,
            config=cfg,
            service_name="f5_test",
            nonce=3333,
            shm_dir=str(tmp_path),
        ),
    )
    idx0 = bundles[0].index
    try:
        s0, g0, _ = idx0.reserve_write_slot_ex((10, 8192))
        idx0.finish_write_slot(s0, g0, success=True)
        assert idx0.generation == 1

        # (a) BaseException (KeyboardInterrupt) inside mutating _locked triggers fail-closed recovery & bumps gen.
        with pytest.raises(KeyboardInterrupt):
            with idx0._locked(mutating=True):
                raise KeyboardInterrupt("simulated ctrl-c mid-tx")
        assert idx0.generation == 2
        assert int(idx0._header[_HDR_TX_IN_PROGRESS]) == 0
        assert idx0.ready_page_count == 0

        # (b) If _recover_corrupted_tx_locked itself raises, _HDR_TX_IN_PROGRESS MUST remain poisoned (!= 0).
        orig_recover = idx0._recover_corrupted_tx_locked

        def _broken_recover():
            raise RuntimeError("recovery failed")

        idx0._recover_corrupted_tx_locked = _broken_recover
        with pytest.raises(RuntimeError, match="recovery failed"):
            with idx0._locked(mutating=True):
                raise ValueError("mid-tx fault")
        assert int(idx0._header[_HDR_TX_IN_PROGRESS]) == 1, "Failed recovery must leave tx_in_progress poisoned!"

        # Restore working recovery -> next operation detects poisoned flag and recovers cleanly.
        idx0._recover_corrupted_tx_locked = orig_recover
        assert idx0.contains_key((10, 8192)) is False
        assert int(idx0._header[_HDR_TX_IN_PROGRESS]) == 0
        assert idx0.generation == 3
    finally:
        for b in bundles:
            b.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CompressedAttentionState packed transfers require CUDA")
def test_f1_f2_f3_f6_f9_lockfree_filter_progressive_o1_beacon_promote_fault_and_committed_hits(tmp_path, monkeypatch):
    """Combined regression covering F1 (O(1) progressive + lock-free filter), F2 beacon, F3, F6, and F9."""
    import fcntl

    shm_dir = str(tmp_path)
    world_size = 2
    bundles = [_build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size) for r in range(world_size)]
    coll = _ThreadNodeCollective(world_size)
    cfg = HostPrefixL2Config(
        enabled=True,
        node_shared=True,
        node_shared_eager_spill=True,
        max_pages_override=8,
        min_tokens=1024,
        min_restore_tokens=512,
        spill_start_free_frac=0.05,
        max_spills_per_step=2,
        ring_slots=2,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
    )
    reader = NodeSharedL2StatusReader(shm_dir=shm_dir, retry_interval_s=0.0, pid_check_interval_s=0.0)
    mgrs = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, node_collective=coll.make_rank(r), shm_dir=shm_dir
        ),
    )
    for b, m in zip(bundles, mgrs):
        b.backend.host_prefix_l2 = m

    try:
        assert reader.has_ready_pages() is False
        bpt = bundles[0].big_page_tokens  # 512

        # F1 part A: progressive_publish_hybrid_prefix at step 2 (shared_kv_len > 0) enqueues ONLY the 2 new pages!
        tokens = [700 + i for i in range(bpt * 5)]
        req0, _ = _make_req(req_id=101, tokens=tokens, hash_page_size=bundles[0].hash_page_size, cur_kv_len=bpt * 2)
        mems0 = bundles[0].full_alloc.alloc(bpt * 4)
        big_slots0 = bundles[0].big_alloc.alloc(4)
        assert mems0 is not None and big_slots0 is not None
        req0.token_index.set_mems(mems0)
        for p in range(4):
            _seed_page_payload(bundles[0], mems0[p * bpt : (p + 1) * bpt], big_slots0[p], seed=2000 + p)
            req0.hybrid_len_to_big_page_id[(p + 1) * bpt] = big_slots0[p]

        pub1 = InferenceContext.progressive_publish_hybrid_prefix(bundles[0].ctx, req0, publish_interval_tokens=bpt * 2)
        assert pub1 == bpt * 2
        assert len(bundles[0].radix._l2_spill_candidates) == 2
        _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: mgrs[0].spills_completed == 2)
        # F2 beacon immediately reflects ready_pages == 2!
        assert reader.has_ready_pages() is True
        assert reader.get_status()["ready_pages"] == 2

        # Advance request to 4*bpt -> progressive publish must enqueue ONLY 2 new pages (NOT 4!).
        req0.cur_kv_len = bpt * 4
        req0.hold_kv_len = bpt * 4
        pub2 = InferenceContext.progressive_publish_hybrid_prefix(bundles[0].ctx, req0, publish_interval_tokens=bpt * 2)
        assert pub2 == bpt * 2
        assert len(bundles[0].radix._l2_spill_candidates) == 2, "Must not re-enqueue already-published ancestors!"
        _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: mgrs[0].spills_completed == 4)
        assert reader.get_status()["ready_pages"] == 4

        # F1 part B: re-enqueuing already-spilled ancestors triggers ZERO fcntl.flock calls on Rank 0!
        cur_node = req0.shared_kv_node
        while cur_node is not None and cur_node is not bundles[0].radix.root_node:
            bundles[0].radix.enqueue_l2_spill_candidate(cur_node)
            cur_node = cur_node.parent
        flock_calls = 0
        orig_flock = fcntl.flock

        def _spy_flock(fd, op):
            nonlocal flock_calls
            flock_calls += 1
            return orig_flock(fd, op)

        monkeypatch.setattr(fcntl, "flock", _spy_flock)
        mgrs[0].launch_spills(bundles[0].ctx)
        monkeypatch.setattr(fcntl, "flock", orig_flock)
        assert flock_calls == 0, f"Lock-free _known_spilled_keys should avoid flock completely, got {flock_calls}"
        assert len(bundles[0].radix._l2_spill_candidates) == 0

        # F3: If promote_prefix_keys raises during _try_start_restore_for_req, NO tx is registered and ALL resources
        # (KV tokens, big-page slots, slab pins) unwind cleanly with zero double-free/UAF!
        kv_before = bundles[1].full_alloc.can_use_mem_size
        big_before = bundles[1].big_alloc.free_count
        pins_before = int(mgrs[1]._node_shared_index._slot_pin_count.sum())
        req_f3, _ = _make_req(req_id=202, tokens=tokens, hash_page_size=bundles[1].hash_page_size)
        bundles[1].ctx.requests_mapping[202] = req_f3

        orig_promote = mgrs[1].store.promote_prefix_keys

        def _boom_promote(*args, **kwargs):
            raise RuntimeError("injected promote failure")

        mgrs[1].store.promote_prefix_keys = _boom_promote
        try:
            started_f3 = mgrs[1].maybe_start_restores([req_f3], bundles[1].ctx)
        finally:
            mgrs[1].store.promote_prefix_keys = orig_promote

        assert started_f3 == 0
        assert len(mgrs[1]._inflight_restores) == 0
        assert 202 not in mgrs[1]._waiting_req_ids
        assert bundles[1].full_alloc.can_use_mem_size == kv_before
        assert bundles[1].big_alloc.free_count == big_before
        assert int(mgrs[1]._node_shared_index._slot_pin_count.sum()) == pins_before

        # F9: Admitted restore that aborts BEFORE commit MUST record 0 cross-rank hits!
        req_abort, _ = _make_req(req_id=203, tokens=tokens, hash_page_size=bundles[1].hash_page_size)
        bundles[1].ctx.requests_mapping[203] = req_abort
        assert mgrs[1].maybe_start_restores([req_abort], bundles[1].ctx) == 1
        assert mgrs[1].cross_rank_restore_hits == 0
        assert mgrs[1].store.get_shared_stats()["cross_rank_restore_hits_total"] == 0
        req_abort.infer_aborted = True
        _drain_l2_until(mgrs[1], bundles[1].ctx, lambda: len(mgrs[1]._inflight_restores) == 0)
        assert mgrs[1].cross_rank_restore_hits == 0
        assert mgrs[1].store.get_shared_stats()["cross_rank_restore_hits_total"] == 0

        # F6: poll_transfers(launch_spills=False) does NOT steal ring slots before maybe_start_restores!
        tokens_extra = [950 + i for i in range(bpt * 3)]
        _insert_prefix_pages(bundles[1], tokens_extra, num_pages=2, seed_base=6000)
        mgrs[1].poll_transfers(bundles[1].ctx, launch_spills=False)
        assert len(mgrs[1]._inflight_spills) == 0, "poll_transfers(launch_spills=False) must not launch spills"
        assert mgrs[1].store.free_ring_slot_count == 2

        req_ok, _ = _make_req(req_id=204, tokens=tokens, hash_page_size=bundles[1].hash_page_size)
        bundles[1].ctx.requests_mapping[204] = req_ok
        assert mgrs[1].maybe_start_restores([req_ok], bundles[1].ctx) == 1
        _drain_l2_until(mgrs[1], bundles[1].ctx, lambda: mgrs[1].restores_completed == 1)
        # Committed cross-rank hits now accurately equal 4 committed foreign pages!
        assert mgrs[1].cross_rank_restore_hits == 4
        assert mgrs[1].cross_rank_restored_tokens_total == 4 * bpt
        assert mgrs[1].store.get_shared_stats()["cross_rank_restore_hits_total"] == 4
    finally:
        reader.close()
        for m in mgrs:
            m.close()


def test_r2_02_interrupted_write_and_lookup_do_not_leak_pins(tmp_path):
    """R2-02: exceptions mid-reserve_write_slot_ex or mid-lookup_and_pin_prefix_ex never leak self pins."""
    shm_dir = str(tmp_path)
    coll = _ThreadNodeCollective(2)
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=2)
    bundles = _run_threaded(
        2,
        lambda r: _NodeSharedShmBundle.create_collective(
            node_collective=coll.make_rank(r),
            dp_rank_in_node=r,
            dp_size_in_node=2,
            num_pages=2,
            page_bytes=4096,
            hot_max_pages=1,
            layout_fp=0x2202,
            config=cfg,
            service_name="r2_02_test",
            nonce=2202,
            shm_dir=shm_dir,
        ),
    )
    assert all(b is not None for b in bundles)
    idx0 = bundles[0].index
    try:
        # 1) Inject failure inside _ht_insert_slot_locked during reserve_write_slot_ex.
        orig_ht_insert = idx0._ht_insert_slot_locked

        def _boom_ht_insert(slot_id):
            raise RuntimeError("injected HT insert failure")

        idx0._ht_insert_slot_locked = _boom_ht_insert
        with pytest.raises(RuntimeError, match="injected HT insert failure"):
            idx0.reserve_write_slot_ex((101, 512))
        idx0._ht_insert_slot_locked = orig_ht_insert

        # Recovery runs on next op: zero leaked pins and BOTH slots are reusable.
        s0, g0, _ = idx0.reserve_write_slot_ex((201, 512))
        assert s0 is not None
        idx0.finish_write_slot(s0, g0, success=True)
        s1, g1, _ = idx0.reserve_write_slot_ex((202, 1024))
        assert s1 is not None and s1 != s0
        idx0.finish_write_slot(s1, g1, success=True)
        assert int(idx0._slot_pin_count.sum()) == 0
        assert int(idx0._rank_total_pins[0]) == 0

        # 2) Inject exception mid-loop during lookup_and_pin_prefix_ex after first key is pinned.
        with pytest.raises((TypeError, ValueError)):
            idx0.lookup_and_pin_prefix_ex([(201, 512), "malformed_key"])  # type: ignore[list-item]
        assert int(idx0._slot_pin_count.sum()) == 0
        assert int(idx0._rank_total_pins[0]) == 0

        # Next op recovers cleanly and both slots remain usable.
        s2, g2, _ = idx0.reserve_write_slot_ex((301, 512))
        assert s2 is not None
        idx0.finish_write_slot(s2, g2, success=True)
        assert int(idx0._slot_pin_count.sum()) == 0
    finally:
        for b in bundles:
            b.close()


def test_r2_06_status_beacon_incarnation_and_restat_switch(tmp_path):
    """R2-06: beacon exposes incarnation=nonce and reader re-stats to switch on overlapping restart."""
    from lightllm.common.kv_cache.host_prefix_l2 import _NodeSharedShmBundle

    class _SingleRankColl:
        def broadcast_int64(self, arr, src=0, out=None):
            return out if out is not None else arr

        def all_reduce_int64(self, arr, op="min"):
            return arr

    shm_dir = str(tmp_path)
    svc = "r2_06_restart_svc"
    cfg = HostPrefixL2Config(enabled=True, node_shared=True, max_pages_override=2)
    reader = NodeSharedL2StatusReader(service_name=svc, shm_dir=shm_dir, retry_interval_s=0.0, pid_check_interval_s=0.0)
    b1 = _NodeSharedShmBundle.create_collective(
        node_collective=_SingleRankColl(),
        dp_rank_in_node=0,
        dp_size_in_node=1,
        num_pages=2,
        page_bytes=4096,
        hot_max_pages=1,
        layout_fp=0x2206,
        config=cfg,
        service_name=svc,
        nonce=11111,
        shm_dir=shm_dir,
        big_page_tokens=512,
    )
    assert b1 is not None
    b2 = None
    try:
        st1 = reader.get_status()
        assert st1 is not None
        assert st1["incarnation"] == 11111
        assert st1["generation"] == 1

        # Overlapping restart under the same service_name replaces the beacon path with a new inode & nonce.
        b2 = _NodeSharedShmBundle.create_collective(
            node_collective=_SingleRankColl(),
            dp_rank_in_node=0,
            dp_size_in_node=1,
            num_pages=2,
            page_bytes=4096,
            hot_max_pages=1,
            layout_fp=0x2206,
            config=cfg,
            service_name=svc,
            nonce=22222,
            shm_dir=shm_dir,
            big_page_tokens=512,
        )
        assert b2 is not None
        st2 = reader.get_status()
        assert st2 is not None
        assert st2["incarnation"] == 22222
        assert st2["generation"] == 1

        # Closing b2 unlinks the beacon path -> reader immediately fails closed via re-stat.
        b2.close()
        b2 = None
        assert reader.get_status() is None
    finally:
        reader.close()
        if b2 is not None:
            b2.close()
        b1.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for packed KV transfer")
def test_r2_01_r2_07_r2_09_manager_edge_cases(tmp_path, monkeypatch):
    """Verify R2-07 (WRITING not memoized in _known_spilled_keys), R2-09 (telemetry error safe), and R2-01 (OOM rollback)."""
    shm_dir = str(tmp_path)
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_r2_manager_edges")
    world_size = 2
    coll = _ThreadNodeCollective(world_size)
    bundles = [_build_hybrid_rank_bundle(dp_rank_in_node=r, dp_size_in_node=world_size) for r in range(world_size)]
    cfg = HostPrefixL2Config(
        enabled=True,
        node_shared=True,
        node_shared_eager_spill=False,
        max_pages_override=4,
        min_tokens=512,
        min_restore_tokens=512,
        spill_start_free_frac=1.0,
        ring_slots=2,
        spill_headroom_tokens=0,
        restore_headroom_tokens=0,
    )
    mgrs = _run_threaded(
        world_size,
        lambda r: HostPrefixL2Manager.maybe_create(
            bundles[r].backend, config=cfg, node_collective=coll.make_rank(r), shm_dir=shm_dir
        ),
    )
    for b, m in zip(bundles, mgrs):
        b.backend.host_prefix_l2 = m

    try:
        bpt = bundles[0].big_page_tokens
        tokens = [1200 + i for i in range(bpt * 2)]
        _insert_prefix_pages(bundles[1], tokens, num_pages=1, seed_base=9000)
        node1 = bundles[1].radix._l2_spill_candidates[0]
        key_w = (int(node1.page_hash), int(node1.node_prefix_total_len))

        # R2-07: Rank 0 holds key_w in WRITING -> Rank 1 dedup-skips WITHOUT memoizing key_w!
        s_w, g_w, is_dedup_w = mgrs[0].store.reserve_write_slot_ex(key_w)
        assert s_w is not None and not is_dedup_w
        mgrs[1].launch_spills(bundles[1].ctx)
        assert key_w not in mgrs[1]._known_spilled_keys, "WRITING key must not be memoized in _known_spilled_keys"

        # Rank 0 aborts the write (no eviction/generation bump) -> Rank 1 re-enqueues and spills key_w cleanly!
        mgrs[0].store.finish_write_slot(s_w, g_w, success=False)
        bundles[1].radix.enqueue_l2_spill_candidate(node1)
        _drain_l2_until(mgrs[1], bundles[1].ctx, lambda: mgrs[1].spills_completed == 1)
        assert key_w in mgrs[1]._known_spilled_keys

        # R2-01: OOM while registering into _waiting_req_ids rolls back _inflight_restores & all allocations.
        class _BoomDict(dict):
            def __setitem__(self, k, v):
                raise MemoryError("injected waiting_req_ids OOM")

        kv_before = bundles[0].full_alloc.can_use_mem_size
        big_before = bundles[0].big_alloc.free_count
        pins_before = int(mgrs[0]._node_shared_index._slot_pin_count.sum())
        req_oom, _ = _make_req(req_id=301, tokens=tokens, hash_page_size=bundles[0].hash_page_size)
        bundles[0].ctx.requests_mapping[301] = req_oom
        orig_waiting = mgrs[0]._waiting_req_ids
        mgrs[0]._waiting_req_ids = _BoomDict()
        try:
            started_oom = mgrs[0].maybe_start_restores([req_oom], bundles[0].ctx)
        finally:
            mgrs[0]._waiting_req_ids = orig_waiting
        assert started_oom == 0
        assert len(mgrs[0]._inflight_restores) == 0
        assert bundles[0].full_alloc.can_use_mem_size == kv_before
        assert bundles[0].big_alloc.free_count == big_before
        assert int(mgrs[0]._node_shared_index._slot_pin_count.sum()) == pins_before

        # R2-09: telemetry error inside record_committed_restore_hits must NOT double-count or fail commit.
        req_r209, _ = _make_req(req_id=302, tokens=tokens, hash_page_size=bundles[0].hash_page_size)
        bundles[0].ctx.requests_mapping[302] = req_r209
        orig_rec = mgrs[0].store.record_committed_restore_hits

        def _boom_rec(*args, **kwargs):
            raise RuntimeError("injected telemetry failure")

        mgrs[0].store.record_committed_restore_hits = _boom_rec
        try:
            assert mgrs[0].maybe_start_restores([req_r209], bundles[0].ctx) == 1
            _drain_l2_until(mgrs[0], bundles[0].ctx, lambda: len(mgrs[0]._inflight_restores) == 0)
        finally:
            mgrs[0].store.record_committed_restore_hits = orig_rec

        assert mgrs[0].restores_completed == 1
        assert mgrs[0].cross_rank_restore_hits == 1
        assert mgrs[0].cross_rank_restored_tokens_total == bpt
    finally:
        for m in mgrs:
            m.close()
