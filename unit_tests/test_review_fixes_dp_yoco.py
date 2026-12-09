"""CPU-runnable regression tests for DP cross-rank prefix fetch and YoCo multi-layer SWA fixes.

Covers:
1. [P1] Cross-DP prefix fetch remote IPC ``src_token_indices`` race:
   - ``prepare_kv_trans_batches()`` pre-allocates local output buffers for multi-task
     batches without reading remote IPC ``src_token_indices`` before ``dist.barrier()``.
   - Post-prepare / pre-barrier remote updates are faithfully observed inside ``kv_trans()``.
   - Single-task batches retain zero-copy views.
   - End-to-end two-phase threaded fetch observes remote uploads completed before NCCL barrier.
   - Exceptions inside ``kv_trans()`` still enter the exit NCCL barrier and roll back cleanly.

2. [P1] YoCo multi-layer SWA decoder exact light-cone tail window:
   - Exact causal light-cone formula ``W + (L_dec - 1) * (W - 1)`` (2541 for DeepSeek-V4.1).
   - Multi-layer SWA numerical parity vs a TRUE full un-sliced multi-layer baseline on BOTH
     final prompt logits AND all subsequent decode steps (single-chunk, chunked prefill,
     prefix-hit clamping, poisoned decoder SWA cache, and mixed batches).
   - ``DeepseekV41InferStateInfo.init_decoder_state()`` separates multi-layer ``tail_window``
     from single-layer ``swa_window`` passed to ``bound_swa_replay()``, including Prefill CP
     and DSpark ``ModelMtpOutputCollector`` / ``DSparkProposer`` handoff.
   - ``_yoco_chunk_too_small`` disables YoCo skip, tail clamping, encoder-only SWA checkpoints,
     ``prepare_prefill_inputs`` tail computation, and ``YoCoPhaseBatcher`` cleanly with no
     silent wrong outputs.
   - Encoder-only SWA checkpoint mode with ``LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER=0``
     still bounds decoder SWA reads to ``b_ready_cache_len`` on prefix-cache hits.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state import (
    FP8E8M0SlidingWindowState,
)
from lightllm.common.attention_state.allocators.state_page_allocator import StatePageAllocator
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.models.deepseek_v41.model import (
    DeepseekV41LayerHiddenCollector,
    DeepseekV41TpPartModel,
    compute_yoco_decoder_tail_window,
)
from lightllm.models.deepseek_v41.prefill_cp import PrefillCPPlan
from lightllm.server.router.model_infer.infer_batch import InferReq, InferenceContext
from lightllm.server.router.model_infer.mode_backend import generic_pre_process
from lightllm.server.router.model_infer.mode_backend.dp_backend import (
    dp_shared_kv_trans,
    impl as dp_impl,
)
from lightllm.server.router.model_infer.mode_backend.dp_backend.dp_shared_kv_trans import (
    DPKVSharedMoudle,
    TransTask,
)
from lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher import (
    create_yoco_phase_batcher,
)
from lightllm.server.router.model_infer.mtp_speculative.proposers.dspark import DSparkProposer


# ============================================================================
# Helpers
# ============================================================================


def _make_shared_dp_harness(num_ranks: int, dp_size: int, big_page_tokens: int = 8, max_big_pages: int = 4):
    max_reqs = 8
    return {
        "barrier": threading.Barrier(num_ranks),
        "shared_req_infos": SimpleNamespace(arr=np.full((max_reqs, dp_size, 2), -1, dtype=np.int64)),
        "shared_req_big_page_ids": (
            SimpleNamespace(arr=np.full((max_reqs, dp_size, max_big_pages), -1, dtype=np.int64))
            if big_page_tokens > 0 and max_big_pages > 0
            else None
        ),
        "shared_probe_kv_lens": SimpleNamespace(arr=np.full((max_reqs, dp_size), -1, dtype=np.int64)),
        "shared_probe_status": SimpleNamespace(arr=np.zeros((num_ranks, 5), dtype=np.int64)),
        "shared_phase2_status": SimpleNamespace(arr=np.zeros((num_ranks,), dtype=np.int64)),
        "shared_phase2_accept": SimpleNamespace(arr=np.zeros((max_reqs, num_ranks), dtype=np.int64)),
        "max_req_num": max_reqs,
    }


def _make_dp_mod(harness, backend, dp_rank: int, dp_size: int, node_world_size: int, big_page_tokens: int = 8):
    mod = DPKVSharedMoudle.__new__(DPKVSharedMoudle)
    mod.backend = backend
    mod.dp_rank_in_node = dp_rank
    mod.dp_size_in_node = dp_size
    mod.node_world_size = node_world_size
    mod.big_page_tokens = big_page_tokens
    mod.max_req_num = harness["max_req_num"]
    mod.shared_req_infos = harness["shared_req_infos"]
    mod.shared_req_big_page_ids = harness["shared_req_big_page_ids"]
    mod.shared_probe_kv_lens = harness["shared_probe_kv_lens"]
    mod.shared_probe_status = harness["shared_probe_status"]
    mod.shared_phase2_status = harness["shared_phase2_status"]
    mod.shared_phase2_accept = harness["shared_phase2_accept"]
    mod.sync_node_barrier = lambda: harness["barrier"].wait()
    return mod


def _make_v41_tail_state(
    b_q_lens,
    b_ready_lens,
    has_output_cpu,
    *,
    swa_window: int = 128,
    prefill_decoder_window: int | None = None,
    tail_token_num: int | None = None,
    cp_size: int = 1,
    cp_rank: int = 0,
):
    class FakePrefillAttState:
        HOLD_SWA_SLOT = 999

        def __init__(self):
            self.init_calls = 0

        def init_state(self):
            self.init_calls += 1

    b_q = torch.tensor(b_q_lens, dtype=torch.int32)
    b_ready = torch.tensor(b_ready_lens, dtype=torch.int32)
    b_seq = b_ready + b_q
    cu_q = torch.zeros((len(b_q_lens) + 1,), dtype=torch.int32)
    cu_q[1:] = torch.cumsum(b_q, dim=0)
    total_q = int(cu_q[-1].item())

    pos_list, batch_list, req_list = [], [], []
    for idx, (r, q) in enumerate(zip(b_ready_lens, b_q_lens)):
        pos_list.append(torch.arange(r, r + q, dtype=torch.int32))
        batch_list.append(torch.full((q,), idx, dtype=torch.int32))
        req_list.append(torch.full((q,), idx + 1, dtype=torch.int32))
    positions = torch.cat(pos_list)
    tok_to_batch = torch.cat(batch_list)
    sparse_req = torch.cat(req_list)

    swa_indices = torch.full((total_q, swa_window), -1, dtype=torch.int32)
    swa_lengths = torch.empty((total_q,), dtype=torch.int32)
    for row in range(total_q):
        p = int(positions[row].item())
        length = min(p + 1, swa_window)
        swa_lengths[row] = length
        swa_indices[row, :length] = torch.arange(p, p - length, -1, dtype=torch.int32)

    state = DeepseekV41InferStateInfo()
    state.is_prefill = True
    state.return_all_prompt_logics = False
    state.batch_size = len(b_q_lens)
    state.total_token_num = int(b_seq.sum().item())
    state.max_q_seq_len = max(b_q_lens)
    state.max_kv_seq_len = int(b_seq.max().item())
    state.max_cache_len = max(b_ready_lens)
    req_to_tok = torch.zeros((100, 1), dtype=torch.int32)
    state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=99, req_to_token_indexs=req_to_tok)
    state.att_state_manager = SimpleNamespace(
        get_state=lambda **_kw: SimpleNamespace(config=SimpleNamespace(window_size=swa_window))
    )
    state.att_state_role = "main"
    state.first_logical_layer_id = 0
    state.prefill_att_state = FakePrefillAttState()
    state.b_req_idx = torch.arange(1, len(b_q_lens) + 1, dtype=torch.int32)
    state.b_seq_len = b_seq
    state.b_q_seq_len = b_q
    state.b_ready_cache_len = b_ready
    state.b_q_start_loc = cu_q[:-1]
    state.b1_cu_q_seq_len = cu_q
    state.input_ids = torch.arange(1000, 1000 + total_q, dtype=torch.int64)
    state.position_ids = positions
    state.mem_index = torch.arange(total_q, dtype=torch.int32)
    state.dsv4_sparse_req_idx = sparse_req
    state._dsv4_token_to_batch_idx = tok_to_batch
    state.position_cos_sliding = torch.ones((total_q, 4))
    state.position_sin_sliding = torch.zeros((total_q, 4))
    state.position_cos_compress = torch.ones((total_q, 4))
    state.position_sin_compress = torch.zeros((total_q, 4))
    state.dsv4_swa_write_slots = torch.arange(total_q, dtype=torch.int32)
    state.dsv4_swa_runtime_write_slots = torch.arange(2000, 2000 + total_q, dtype=torch.int32)
    state.dsv4_swa_indices = swa_indices
    state.dsv4_swa_lengths = swa_lengths
    state.dsv4_image_left = None
    state.dsv4_image_right = None
    state.v41_sparse_selection = None
    state.candidate_block_indices = None
    state.engram_embedding_row_ids = torch.arange(total_q * 2, dtype=torch.int64).view(total_q, 2)
    state.engram_prefetch = None
    state.b_prefill_has_output_cpu = list(has_output_cpu)
    state.prefill_decoder_window = prefill_decoder_window
    state.prefill_tail_token_num = tail_token_num
    state.yoco_decoder_tail_slice = True
    if cp_size > 1:
        cp_plan = PrefillCPPlan.create_interleave(
            global_num_tokens=total_q,
            cp_rank=cp_rank,
            cp_size=cp_size,
            device=torch.device("cpu"),
        )
        state._apply_cp_plan_to_state(cp_plan)
    return state


# ============================================================================
# Bug 1: Cross-DP prefix fetch remote IPC src_token_indices read after barrier
# ============================================================================


def test_cross_dp_multi_task_prepare_defers_remote_src_read_until_kv_trans(monkeypatch):
    """Multi-task batches pulling from the same src_dp_rank must pre-allocate a local buffer
    in prepare_kv_trans_batches() and ONLY read/cat remote src_token_indices inside kv_trans().
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Simulated remote IPC req_to_token_indices table starts filled with stale garbage (-999).
    remote_ipc_table = torch.full((4, 16), -999, dtype=torch.int32)
    copied = []

    class _FakeOp:
        def copy_from_dp(
            self,
            *,
            remote_att_manager,
            src_token_indices,
            dst_token_indices,
            src_big_page_ids,
            dst_big_page_ids,
            src_req_indices,
            dst_req_indices,
        ):
            copied.append(
                {
                    "src_buf": src_token_indices,
                    "src_vals": src_token_indices.clone().tolist(),
                    "dst_vals": dst_token_indices.clone().tolist(),
                    "src_reqs": list(src_req_indices),
                    "dst_reqs": list(dst_req_indices),
                }
            )

    backend = SimpleNamespace(
        is_master_in_dp=True,
        node_nccl_group="nccl",
        dp_att_state_managers={1: object()},
        model=SimpleNamespace(att_state_manager=SimpleNamespace(get_dp_shared_operator=lambda: _FakeOp())),
    )
    dp_mod = DPKVSharedMoudle.__new__(DPKVSharedMoudle)
    dp_mod.backend = backend
    dp_mod.big_page_tokens = 0

    req_a = SimpleNamespace(req_idx=10, cur_kv_len=0, hold_kv_len=4, shm_req=SimpleNamespace(shm_cur_kv_len=0))
    req_b = SimpleNamespace(req_idx=11, cur_kv_len=0, hold_kv_len=6, shm_req=SimpleNamespace(shm_cur_kv_len=0))
    tasks = [
        TransTask(
            dst_req=req_a,
            src_dp_rank=1,
            src_req_idx=0,
            src_token_indices=remote_ipc_table[0, 0:4],
            dst_token_indices=torch.tensor([100, 101, 102, 103], dtype=torch.int32),
            src_big_page_ids=[],
            dst_big_page_ids=[],
        ),
        TransTask(
            dst_req=req_b,
            src_dp_rank=1,
            src_req_idx=2,
            src_token_indices=remote_ipc_table[2, 2:8],
            dst_token_indices=torch.tensor([200, 201, 202, 203, 204, 205], dtype=torch.int32),
            src_big_page_ids=[],
            dst_big_page_ids=[],
        ),
    ]

    # Step 1: Prepare BEFORE barrier while remote IPC table still holds stale -999 values.
    prepared = dp_mod.prepare_kv_trans_batches(tasks)
    assert len(prepared) == 1
    src_dp, grouped_tasks, prealloc_src_buf, prepared_dst = prepared[0]
    assert src_dp == 1
    assert len(grouped_tasks) == 2
    assert prealloc_src_buf.shape == (10,)
    assert prealloc_src_buf.dtype == torch.int32
    assert prepared_dst.tolist() == [100, 101, 102, 103, 200, 201, 202, 203, 204, 205]

    # Step 2: Remote rank finishes async H2D upload BEFORE dist.barrier().
    remote_ipc_table[0, 0:4] = torch.tensor([501, 502, 503, 504], dtype=torch.int32)
    remote_ipc_table[2, 2:8] = torch.tensor([601, 602, 603, 604, 605, 606], dtype=torch.int32)

    # Step 3: kv_trans() runs AFTER dist.barrier() and must read the updated remote values into prealloc_src_buf.
    barriers = []
    with patch("torch.distributed.barrier", side_effect=lambda **kw: barriers.append(kw)):
        dp_mod.kv_trans(trans_tasks=tasks, prepared_batches=prepared)

    assert len(barriers) == 1
    assert len(copied) == 1
    assert copied[0]["src_buf"] is prealloc_src_buf
    assert copied[0]["src_vals"] == [501, 502, 503, 504, 601, 602, 603, 604, 605, 606]
    assert copied[0]["dst_vals"] == [100, 101, 102, 103, 200, 201, 202, 203, 204, 205]
    assert req_a.cur_kv_len == 4 and req_b.cur_kv_len == 6


def test_cross_dp_single_task_preserves_zero_copy_view_and_observes_post_prepare_update(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    remote_ipc_table = torch.full((2, 8), -777, dtype=torch.int32)
    copied = []

    class _FakeOp:
        def copy_from_dp(self, *, src_token_indices, dst_token_indices, **_kw):
            copied.append((src_token_indices, src_token_indices.clone().tolist(), dst_token_indices.tolist()))

    backend = SimpleNamespace(
        is_master_in_dp=True,
        node_nccl_group="nccl",
        dp_att_state_managers={1: object()},
        model=SimpleNamespace(att_state_manager=SimpleNamespace(get_dp_shared_operator=lambda: _FakeOp())),
    )
    dp_mod = DPKVSharedMoudle.__new__(DPKVSharedMoudle)
    dp_mod.backend = backend
    dp_mod.big_page_tokens = 0

    src_view = remote_ipc_table[1, 1:5]
    req = SimpleNamespace(req_idx=3, cur_kv_len=0, hold_kv_len=4, shm_req=SimpleNamespace(shm_cur_kv_len=0))
    task = TransTask(
        dst_req=req,
        src_dp_rank=1,
        src_req_idx=1,
        src_token_indices=src_view,
        dst_token_indices=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        src_big_page_ids=[],
        dst_big_page_ids=[],
    )

    prepared = dp_mod.prepare_kv_trans_batches([task])
    assert prepared[0][2] is src_view
    assert prepared[0][2].data_ptr() == src_view.data_ptr()

    remote_ipc_table[1, 1:5] = torch.tensor([81, 82, 83, 84], dtype=torch.int32)
    with patch("torch.distributed.barrier"):
        dp_mod.kv_trans(trans_tasks=[task], prepared_batches=prepared)

    assert len(copied) == 1
    assert copied[0][0] is src_view
    assert copied[0][1] == [81, 82, 83, 84]
    assert copied[0][2] == [10, 11, 12, 13]


def test_cross_dp_two_phase_end_to_end_multi_task_updates_before_nccl_barrier(monkeypatch):
    """End-to-end 2-rank threaded _run_two_phase_cross_dp_kv_fetch with 2 accepted candidates
    from the same src_dp_rank=1 where rank 1 finishes writing remote indices AFTER rank 0 calls
    prepare_kv_trans_batches() and BEFORE dist.barrier(node_nccl_group) completes.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=8, max_big_pages=4)
    nccl_barrier = threading.Barrier(2)
    rank0_prepared_evt = threading.Event()

    # Shared remote IPC table for src_dp=1 starts poisoned with -999 until rank 1 completes H2D upload.
    shared_src_table = torch.full((8, 32), -999, dtype=torch.int32)
    expected_r0 = list(range(1000, 1008))
    expected_r1 = list(range(2000, 2016))
    copied_on_rank0 = []
    errors = []
    reqs = [(901, 0, None, 0), (902, 1, None, 0)]
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    with patch.object(dp_impl, "g_infer_context", _DispatchCtx()), patch.object(
        dp_shared_kv_trans, "g_infer_context", _DispatchCtx()
    ), patch("torch.distributed.barrier", side_effect=lambda **_kw: nccl_barrier.wait()):

        def _worker(rank: int):
            try:
                backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
                backend.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=False, page_size=4)
                backend.dp_rank_in_node = rank
                backend.rank_in_node = rank
                backend.is_master_in_dp = True
                backend.is_hybrid_att_model = True
                backend.support_overlap = False
                backend.node_nccl_group = "nccl"
                backend.prefill_timelog = None
                backend.logger = MagicMock()
                backend.dp_att_state_managers = {0: object(), 1: object()}
                backend.dp_req_to_token_indices = {
                    0: torch.zeros((8, 32), dtype=torch.int32),
                    1: shared_src_table,
                }
                big_alloc = StatePageAllocator(8)

                class _FakeOp:
                    def copy_from_dp(self, *, src_token_indices, dst_token_indices, **_kw):
                        copied_on_rank0.append((src_token_indices.clone().tolist(), dst_token_indices.clone().tolist()))

                backend.model = SimpleNamespace(
                    att_state_manager=SimpleNamespace(
                        bounded_att_big_page_allocator=big_alloc,
                        get_dp_shared_operator=lambda: _FakeOp(),
                    )
                )

                def _copy_to_gpu(participating_reqs):
                    if rank == 1:
                        # Force rank 1's H2D upload to land AFTER rank 0's prepare_kv_trans_batches()!
                        assert rank0_prepared_evt.wait(timeout=5.0)
                        for req in participating_reqs:
                            if req.req_id == 901:
                                shared_src_table[req.req_idx, :8] = torch.tensor(expected_r0, dtype=torch.int32)
                            elif req.req_id == 902:
                                shared_src_table[req.req_idx, :16] = torch.tensor(expected_r1, dtype=torch.int32)

                backend._copy_req_token_indexes_to_gpu = _copy_to_gpu
                dp_mod = _make_dp_mod(harness, backend, dp_rank=rank, dp_size=2, node_world_size=2, big_page_tokens=8)
                if rank == 0:
                    orig_prepare = dp_mod.prepare_kv_trans_batches

                    def _wrapped_prepare(tasks):
                        res = orig_prepare(tasks)
                        rank0_prepared_evt.set()
                        return res

                    dp_mod.prepare_kv_trans_batches = _wrapped_prepare
                backend.dp_kv_shared_module = dp_mod

                next_alloc = [100]

                def _make_req(r_id, cur_len):
                    req_idx = 2 if r_id == 901 else 5
                    ti = SimpleNamespace(token_index_len=cur_len, gpu_index_submitted_len=cur_len)
                    big_map = {8: 1} if cur_len == 8 else ({8: 2, 16: 3} if cur_len == 16 else {})
                    r = SimpleNamespace(
                        req_id=r_id,
                        req_idx=req_idx,
                        cur_kv_len=cur_len,
                        hold_kv_len=cur_len,
                        shared_kv_node=None,
                        hybrid_len_to_big_page_id=big_map,
                        shm_req=SimpleNamespace(shm_cur_kv_len=cur_len),
                        token_index=ti,
                        get_cur_total_len=lambda: 32,
                        kv_cache_alloc_need=lambda target, cl=cur_len: target - cl,
                    )

                    def _alloc(n):
                        start = next_alloc[0]
                        next_alloc[0] += n
                        ti.token_index_len += n
                        r.hold_kv_len += n
                        return torch.arange(start, start + n, dtype=torch.int32)

                    r.alloc_kv_mem = _alloc
                    return r

                tls.ctx = SimpleNamespace(
                    is_hybrid_att_model=True,
                    radix_cache=object(),
                    shm_req_manager=object(),
                    req_manager=SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=8)),
                    att_state_manager=SimpleNamespace(
                        bounded_att_big_page_allocator=big_alloc,
                        full_att_allocator=SimpleNamespace(free=lambda _t: None),
                    ),
                    get_can_alloc_token_num=lambda: 64,
                    is_shm_req_cross_dp_fetch_eligible=lambda _shm_req: True,
                    probe_hybrid_prefix_len_fast=lambda shm_idx, _mm: (
                        (8 if shm_idx == 0 else 16) if rank == 1 else 0,
                        True,
                    ),
                    add_reqs=lambda rs, init_prefix_cache=True: [
                        _make_req(r[0], (8 if r[0] == 901 else 16) if rank == 1 else 0) for r in rs
                    ],
                    _filter=lambda finished_request_ids, modify_shm_finish_state=True: None,
                )
                backend._init_reqs(reqs)
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=_worker, args=(0,))
        t1 = threading.Thread(target=_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=5)
        t1.join(timeout=5)

    assert not errors
    assert len(copied_on_rank0) == 1
    assert copied_on_rank0[0][0] == expected_r0 + expected_r1


def test_cross_dp_kv_trans_post_barrier_copy_failure_still_hits_exit_barrier(monkeypatch):
    """If populating src_token_indices via slice copy_ raises inside kv_trans(), dist.barrier()
    still runs so peer ranks never hang and the error propagates to trigger staged_allocs rollback.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    barriers = []
    backend = SimpleNamespace(
        is_master_in_dp=True,
        node_nccl_group="nccl",
        dp_att_state_managers={1: object()},
        model=SimpleNamespace(att_state_manager=SimpleNamespace(get_dp_shared_operator=lambda: MagicMock())),
    )
    dp_mod = DPKVSharedMoudle.__new__(DPKVSharedMoudle)
    dp_mod.backend = backend
    dp_mod.big_page_tokens = 0

    req_a = SimpleNamespace(req_idx=0, cur_kv_len=0, hold_kv_len=2, shm_req=SimpleNamespace(shm_cur_kv_len=0))
    req_b = SimpleNamespace(req_idx=1, cur_kv_len=0, hold_kv_len=2, shm_req=SimpleNamespace(shm_cur_kv_len=0))
    tasks = [
        TransTask(req_a, 1, 0, torch.tensor([1, 2], dtype=torch.int32), torch.tensor([10, 11], dtype=torch.int32), [], []),
        TransTask(req_b, 1, 1, torch.tensor([3, 4], dtype=torch.int32), torch.tensor([12, 13], dtype=torch.int32), [], []),
    ]
    prepared = dp_mod.prepare_kv_trans_batches(tasks)

    class _FailingSrcBuf:
        def __getitem__(self, _idx):
            raise RuntimeError("copy boom")

    failing_prepared = [(prepared[0][0], prepared[0][1], _FailingSrcBuf(), prepared[0][3])]
    with patch("torch.distributed.barrier", side_effect=lambda **kw: barriers.append(kw)):
        with pytest.raises(RuntimeError, match="copy boom"):
            dp_mod.kv_trans(trans_tasks=tasks, prepared_batches=failing_prepared)

    assert len(barriers) == 1
    assert req_a.cur_kv_len == 0 and req_b.cur_kv_len == 0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
def test_cross_dp_multi_gpu_allocates_local_src_buffer_and_observes_post_prepare_remote_updates():
    """Verify multi-GPU CUDA behavior: when task.src_token_indices lives on remote cuda:0 while
    the current rank runs on local cuda:1, prepare_kv_trans_batches() allocates src_token_indices
    on local cuda:1 (never remote cuda:0), and kv_trans() copies post-prepare updates from cuda:0
    onto local cuda:1's current stream.
    """
    prev_dev = torch.cuda.current_device()
    try:
        # Remote peer DP rank owns cuda:0 table, initialized with stale -999 sentinels.
        remote_table = torch.full((4, 16), -999, dtype=torch.int32, device="cuda:0")
        torch.cuda.synchronize("cuda:0")

        # Local owner DP rank runs on cuda:1.
        torch.cuda.set_device(1)
        copied = []

        class _FakeOp:
            def copy_from_dp(self, *, src_token_indices, dst_token_indices, **_kw):
                assert src_token_indices.device == torch.device("cuda:1")
                assert dst_token_indices.device == torch.device("cuda:1")
                copied.append(
                    (
                        src_token_indices,
                        src_token_indices.cpu().tolist(),
                        dst_token_indices.cpu().tolist(),
                    )
                )

        backend = SimpleNamespace(
            is_master_in_dp=True,
            node_nccl_group="nccl",
            dp_att_state_managers={0: object()},
            model=SimpleNamespace(att_state_manager=SimpleNamespace(get_dp_shared_operator=lambda: _FakeOp())),
        )
        dp_mod = DPKVSharedMoudle.__new__(DPKVSharedMoudle)
        dp_mod.backend = backend
        dp_mod.big_page_tokens = 0

        req_a = SimpleNamespace(req_idx=1, cur_kv_len=0, hold_kv_len=4, shm_req=SimpleNamespace(shm_cur_kv_len=0))
        req_b = SimpleNamespace(req_idx=2, cur_kv_len=0, hold_kv_len=6, shm_req=SimpleNamespace(shm_cur_kv_len=0))
        tasks = [
            TransTask(
                dst_req=req_a,
                src_dp_rank=0,
                src_req_idx=0,
                src_token_indices=remote_table[0, 0:4],
                dst_token_indices=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
                src_big_page_ids=[],
                dst_big_page_ids=[],
            ),
            TransTask(
                dst_req=req_b,
                src_dp_rank=0,
                src_req_idx=2,
                src_token_indices=remote_table[2, 2:8],
                dst_token_indices=torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.int32),
                src_big_page_ids=[],
                dst_big_page_ids=[],
            ),
        ]

        # Prepare on cuda:1 BEFORE barrier while cuda:0 still holds stale -999.
        prepared = dp_mod.prepare_kv_trans_batches(tasks)
        assert len(prepared) == 1
        prealloc_src_buf = prepared[0][2]
        assert prealloc_src_buf.device == torch.device("cuda:1")
        assert prealloc_src_buf.shape == (10,)
        assert prepared[0][3].device == torch.device("cuda:1")

        # Simulate remote cuda:0 finishing H2D upload before dist.barrier().
        remote_table[0, 0:4] = torch.tensor([701, 702, 703, 704], dtype=torch.int32, device="cuda:0")
        remote_table[2, 2:8] = torch.tensor([801, 802, 803, 804, 805, 806], dtype=torch.int32, device="cuda:0")
        torch.cuda.synchronize("cuda:0")

        # Run kv_trans on cuda:1 after barrier.
        with patch("torch.distributed.barrier"):
            dp_mod.kv_trans(trans_tasks=tasks, prepared_batches=prepared)
        torch.cuda.synchronize("cuda:1")

        assert len(copied) == 1
        assert copied[0][0] is prealloc_src_buf
        assert copied[0][1] == [701, 702, 703, 704, 801, 802, 803, 804, 805, 806]
        assert copied[0][2] == [10, 11, 12, 13, 20, 21, 22, 23, 24, 25]
        assert req_a.cur_kv_len == 4 and req_b.cur_kv_len == 6
    finally:
        torch.cuda.set_device(prev_dev)


# ============================================================================
# Bug 2: YoCo multi-layer SWA decoder exact light-cone tail window
# ============================================================================


@pytest.mark.parametrize(
    "cfg,layers_num,expected",
    [
        ({"sliding_window": 128, "kv_source_layer_ids": [19, 20], "n_layer": 40}, None, 2541),
        ({"sliding_window": 128, "kv_source_layer_ids": [19, 20], "num_hidden_layers": 40}, None, 2541),
        ({"sliding_window": 128, "kv_source_layer_ids": [19, 20], "compress_ratios": [0] * 40}, None, 2541),
        ({"sliding_window": 128, "kv_source_layer_ids": [19, 20]}, 40, 2541),
        ({"sliding_window": 128, "kv_source_layer_ids": [1, 2], "n_layer": 4}, None, 255),
        ({"sliding_window": 8, "kv_source_layer_ids": [1, 2], "n_layer": 5}, None, 22),
        ({"sliding_window": 128, "kv_source_layer_ids": [19, 20], "n_layer": 21}, None, 128),
        ({"sliding_window": 128}, None, 128),
    ],
)
def test_compute_yoco_decoder_tail_window_exact_light_cone_formula(cfg, layers_num, expected):
    assert compute_yoco_decoder_tail_window(cfg, layers_num=layers_num) == expected


@pytest.mark.parametrize(
    "num_enc,num_dec,window,prompt_len,chunk_size,page_size",
    [
        (2, 3, 8, 60, 28, 8),   # tail = 8 + 2*7 = 22
        (2, 4, 8, 80, 36, 8),   # tail = 8 + 3*7 = 29
        (2, 2, 16, 70, 40, 8),  # tail = 16 + 1*15 = 31
    ],
)
def test_multilayer_swa_decoder_parity_vs_true_unsliced_baseline_including_decode_steps(
    num_enc, num_dec, window, prompt_len, chunk_size, page_size
):
    """Compare YoCo tail-sliced multi-layer SWA decoder against a TRUE un-sliced full-decoder
    baseline across final logits, all decoder layers' SWA caches, and 5 subsequent decode steps.
    """
    torch.manual_seed(42 + num_dec * 10 + window)
    d_model = 12
    vocab = 24
    decode_steps = 5
    tail_window = window + (num_dec - 1) * (window - 1)
    assert chunk_size >= tail_window

    enc_wq = [torch.randn(d_model, d_model) * 0.2 for _ in range(num_enc)]
    enc_wk = [torch.randn(d_model, d_model) * 0.2 for _ in range(num_enc)]
    enc_wv = [torch.randn(d_model, d_model) * 0.2 for _ in range(num_enc)]
    dec_wq = [torch.randn(d_model, d_model) * 0.2 for _ in range(num_dec)]
    dec_wk = [torch.randn(d_model, d_model) * 0.2 for _ in range(num_dec)]
    dec_wv = [torch.randn(d_model, d_model) * 0.2 for _ in range(num_dec)]
    lm_head = torch.randn(d_model, vocab) * 0.2

    emb = torch.randn(prompt_len, d_model)
    decode_embs = torch.randn(decode_steps, d_model)

    def _swa_forward(x, start_pos, wq, wk, wv, ring_k, ring_v, bound_start=0):
        T = x.shape[0]
        q = x @ wq
        k_new = x @ wk
        v_new = x @ wv
        hist_start = max(bound_start, start_pos - window + 1)
        hist_len = max(0, start_pos - hist_start)
        if hist_len > 0:
            idx = torch.arange(hist_start, start_pos) % window
            k_all = torch.cat([ring_k[idx], k_new], dim=0)
            v_all = torch.cat([ring_v[idx], v_new], dim=0)
        else:
            k_all, v_all = k_new, v_new
        out = torch.empty_like(x)
        for i in range(T):
            pos = start_pos + i
            first = max(bound_start, pos - window + 1)
            lo = first - hist_start
            hi = pos - hist_start + 1
            scores = (q[i : i + 1] @ k_all[lo:hi].T) / (d_model ** 0.5)
            out[i] = x[i] + (torch.softmax(scores, dim=-1) @ v_all[lo:hi]).squeeze(0)
        keep = min(T, window)
        pos_ids = torch.arange(start_pos + T - keep, start_pos + T)
        ring_k[pos_ids % window] = k_new[-keep:]
        ring_v[pos_ids % window] = v_new[-keep:]
        return out

    def _decode_k_steps(enc_rk, enc_rv, dec_rk, dec_rv):
        logits = []
        pos = prompt_len
        for step in range(decode_steps):
            h = decode_embs[step : step + 1]
            for l in range(num_enc):
                h = _swa_forward(h, pos, enc_wq[l], enc_wk[l], enc_wv[l], enc_rk[l], enc_rv[l])
            for l in range(num_dec):
                h = _swa_forward(h, pos, dec_wq[l], dec_wk[l], dec_wv[l], dec_rk[l], dec_rv[l])
            logits.append((h[0] @ lm_head).clone())
            pos += 1
        return torch.stack(logits, dim=0)

    def _run_true_unsliced_baseline():
        enc_rk = [torch.zeros(window, d_model) for _ in range(num_enc)]
        enc_rv = [torch.zeros(window, d_model) for _ in range(num_enc)]
        dec_rk = [torch.zeros(window, d_model) for _ in range(num_dec)]
        dec_rv = [torch.zeros(window, d_model) for _ in range(num_dec)]
        h = emb
        for l in range(num_enc):
            h = _swa_forward(h, 0, enc_wq[l], enc_wk[l], enc_wv[l], enc_rk[l], enc_rv[l])
        for l in range(num_dec):
            h = _swa_forward(h, 0, dec_wq[l], dec_wk[l], dec_wv[l], dec_rk[l], dec_rv[l], bound_start=0)
        prefill_logits = (h[-1] @ lm_head).clone()
        dec_k_snap = [t.clone() for t in dec_rk]
        dec_v_snap = [t.clone() for t in dec_rv]
        decode_logits = _decode_k_steps(enc_rk, enc_rv, dec_rk, dec_rv)
        return prefill_logits, dec_k_snap, dec_v_snap, decode_logits

    def _run_yoco(chunk_ends, yoco_tail_len):
        enc_rk = [torch.zeros(window, d_model) for _ in range(num_enc)]
        enc_rv = [torch.zeros(window, d_model) for _ in range(num_enc)]
        # Poison decoder SWA buffers to ensure bound_swa_replay blocks any pre-tail reads.
        dec_rk = [torch.full((window, d_model), 1e4) for _ in range(num_dec)]
        dec_rv = [torch.full((window, d_model), -1e4) for _ in range(num_dec)]
        cur = 0
        prefill_logits = None
        for end in chunk_ends:
            h = emb[cur:end]
            for l in range(num_enc):
                h = _swa_forward(h, cur, enc_wq[l], enc_wk[l], enc_wv[l], enc_rk[l], enc_rv[l])
            if end == prompt_len:
                t_len = min(end - cur, yoco_tail_len)
                t_start = end - t_len
                hd = h[-t_len:]
                for l in range(num_dec):
                    hd = _swa_forward(
                        hd, t_start, dec_wq[l], dec_wk[l], dec_wv[l], dec_rk[l], dec_rv[l], bound_start=t_start
                    )
                prefill_logits = (hd[-1] @ lm_head).clone()
            cur = end
        dec_k_snap = [t.clone() for t in dec_rk]
        dec_v_snap = [t.clone() for t in dec_rv]
        decode_logits = _decode_k_steps(enc_rk, enc_rv, dec_rk, dec_rv)
        return prefill_logits, dec_k_snap, dec_v_snap, decode_logits

    ref_logits, ref_dk, ref_dv, ref_dec_logits = _run_true_unsliced_baseline()

    # Negative check: single-window tail slicing (W) diverges on multi-layer decoder!
    bad_logits, bad_dk, _, bad_dec_logits = _run_yoco([prompt_len], yoco_tail_len=window)
    assert not torch.allclose(bad_logits, ref_logits, atol=1e-4)
    assert not torch.allclose(bad_dk[-1], ref_dk[-1], atol=1e-4)
    assert not torch.allclose(bad_dec_logits, ref_dec_logits, atol=1e-4)

    # (1) Single-chunk prefill with exact light-cone tail slicing.
    y_logits, y_dk, y_dv, y_dec_logits = _run_yoco([prompt_len], yoco_tail_len=tail_window)
    assert torch.allclose(y_logits, ref_logits, atol=1e-5)
    assert torch.allclose(y_dec_logits, ref_dec_logits, atol=1e-5)
    for l in range(num_dec):
        assert torch.allclose(y_dk[l], ref_dk[l], atol=1e-5)
        assert torch.allclose(y_dv[l], ref_dv[l], atol=1e-5)

    # (2) Chunked prefill using real InferReq._adjust_yoco_chunk_end().
    fake_ctx = SimpleNamespace(
        backend=SimpleNamespace(model=SimpleNamespace(yoco_decoder_tail_window=tail_window, prefill_replay_window=0))
    )
    with patch("lightllm.server.router.model_infer.infer_batch.g_infer_context", fake_ctx):
        req = InferReq.__new__(InferReq)
        req.cur_kv_len = 0
        req.cur_output_len = 0
        req.mm_input_spans = []
        req.prefill_chunk_end = None
        req.args = SimpleNamespace(chunked_prefill_size=chunk_size, page_size=page_size)
        req.shm_req = SimpleNamespace(input_len=prompt_len)
        chunks = []
        while req.cur_kv_len < prompt_len:
            end = req.get_chuncked_input_token_len()
            assert end > req.cur_kv_len
            chunks.append(end)
            req.cur_kv_len = end
    assert len(chunks) >= 2
    assert (chunks[-1] - chunks[-2]) >= tail_window

    c_logits, c_dk, c_dv, c_dec_logits = _run_yoco(chunks, yoco_tail_len=tail_window)
    assert torch.allclose(c_logits, ref_logits, atol=1e-5)
    assert torch.allclose(c_dec_logits, ref_dec_logits, atol=1e-5)
    for l in range(num_dec):
        assert torch.allclose(c_dk[l], ref_dk[l], atol=1e-5)
        assert torch.allclose(c_dv[l], ref_dv[l], atol=1e-5)

    # (3) Clamped prefix hit leaving >= tail_window tokens (encoder-only checkpoint).
    clamped_prefix = ((prompt_len - tail_window) // page_size) * page_size
    assert clamped_prefix > 0 and (prompt_len - clamped_prefix) >= tail_window
    p_logits, p_dk, p_dv, p_dec_logits = _run_yoco([clamped_prefix, prompt_len], yoco_tail_len=tail_window)
    assert torch.allclose(p_logits, ref_logits, atol=1e-5)
    assert torch.allclose(p_dec_logits, ref_dec_logits, atol=1e-5)
    for l in range(num_dec):
        assert torch.allclose(p_dk[l], ref_dk[l], atol=1e-5)
        assert torch.allclose(p_dv[l], ref_dv[l], atol=1e-5)


def test_init_decoder_state_uses_multilayer_tail_window_and_swa_window_separately():
    """Verify init_decoder_state() slices to multi-layer tail_window (e.g. 2541) while
    bound_swa_replay() still clamps per-token SWA visibility using swa_window (128).
    """
    swa_window = 128
    tail_window = 2541

    # (a) Single long finishing request (q_len = 4096 > 2541).
    state = _make_v41_tail_state(
        [4096],
        [0],
        [True],
        swa_window=swa_window,
        prefill_decoder_window=tail_window,
        tail_token_num=tail_window,
    )
    rows = state.init_decoder_state()
    assert rows == slice(-tail_window, None)
    dec = state.decoder_state
    assert dec.input_ids.shape == (tail_window,)
    assert dec.b_q_seq_len.tolist() == [tail_window]
    assert dec.b_ready_cache_len.tolist() == [4096 - tail_window]
    assert dec.max_q_seq_len == tail_window
    # First 128 positions ramp 1..128; remaining 2413 positions see full 128-token SWA window!
    expected_swa_lens = list(range(1, swa_window + 1)) + [swa_window] * (tail_window - swa_window)
    assert dec.dsv4_swa_lengths.tolist() == expected_swa_lens
    assert dec.dsv4_swa_indices[0, 0].item() == 4096 - tail_window
    assert dec.dsv4_swa_indices[0, 1].item() == -1
    assert dec.dsv4_swa_indices[swa_window - 1, swa_window - 1].item() == 4096 - tail_window

    # (b) Multi-request mixed batch: req0 skipped (400), req1 finishing (3000 -> 2541), req2 finishing (200 -> 200).
    mixed = _make_v41_tail_state(
        [400, 3000, 200],
        [1000, 0, 500],
        [False, True, True],
        swa_window=swa_window,
        prefill_decoder_window=tail_window,
        tail_token_num=tail_window + 200,
    )
    m_rows = mixed.init_decoder_state()
    m_dec = mixed.decoder_state
    assert m_rows.numel() == tail_window + 200
    assert m_dec.b_q_seq_len.tolist() == [0, tail_window, 200]
    assert m_dec.b_ready_cache_len.tolist() == [1400, 3000 - tail_window, 500]
    assert m_dec.max_q_seq_len == tail_window
    assert m_dec.dsv4_swa_lengths[:tail_window].tolist() == expected_swa_lens
    assert m_dec.dsv4_swa_lengths[tail_window:].tolist() == (
        list(range(1, swa_window + 1)) + [swa_window] * (200 - swa_window)
    )

    # (c) CP=2 tail slicing + HiddenCollector + DSparkProposer handoff preserves tail max_q_seq_len (255, not 128).
    cp_tail = 255
    cp_state = _make_v41_tail_state(
        [400],
        [0],
        [True],
        swa_window=swa_window,
        prefill_decoder_window=cp_tail,
        tail_token_num=cp_tail,
        cp_size=2,
        cp_rank=0,
    )
    cp_rows = cp_state.init_decoder_state()
    assert cp_rows == slice(-cp_tail, None)
    cp_dec = cp_state.decoder_state
    assert cp_dec.max_q_seq_len == cp_tail
    assert cp_dec.cp_plan.global_num_tokens == cp_tail
    assert cp_dec.cp_global_swa_lengths.tolist() == (
        list(range(1, swa_window + 1)) + [swa_window] * (cp_tail - swa_window)
    )

    non_cp = _make_v41_tail_state(
        [400],
        [0],
        [True],
        swa_window=swa_window,
        prefill_decoder_window=cp_tail,
        tail_token_num=cp_tail,
    )
    non_cp.init_decoder_state()
    collector = DeepseekV41LayerHiddenCollector.__new__(DeepseekV41LayerHiddenCollector)
    collector.layer_ids = frozenset({10, 25})
    collector.model = SimpleNamespace(
        config={"hidden_size": 8, "kv_source_layer_ids": [19, 20]},
        data_type=torch.bfloat16,
        pre_infer=SimpleNamespace(_tpsp_allgather=lambda input, infer_state: input),
    )
    non_cp.decoder_state.need_dp_prefill_balance = False
    collector.layer_hiddens = [
        torch.ones((400, 8), dtype=torch.bfloat16),
        torch.ones((cp_tail, 8), dtype=torch.bfloat16),
    ]
    mtp_out = collector.finish_output(non_cp)
    assert mtp_out.spec_hidden.shape == (cp_tail, 16)
    assert mtp_out.spec_hidden_prefill_max_q_seq_len == cp_tail

    forwarded = []
    draft_model = SimpleNamespace(config={"sliding_window": 128}, forward=lambda inp: forwarded.append(inp))
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer.backend = SimpleNamespace(draft_models=[draft_model])
    target_input = SimpleNamespace(
        is_prefill=True,
        b_position_delta=None,
        b_req_idx=non_cp.b_req_idx,
        input_ids=non_cp.input_ids,
        b_ready_cache_len=non_cp.b_ready_cache_len,
        b_prefill_start_loc=non_cp.b_q_start_loc,
        max_q_seq_len=400,
        max_kv_seq_len=400,
        max_cache_len=0,
        b_prefill_has_output_cpu=[True],
        mtp_draft_input_hiddens=None,
    )
    proposer.fill_draft_model_kv_state(
        target_model_input=target_input,
        target_model_output=SimpleNamespace(mtp_collector=mtp_out),
        target_next_token_ids=torch.tensor([7], dtype=torch.int64),
    )
    assert len(forwarded) == 1
    assert forwarded[0].max_q_seq_len == cp_tail
    assert forwarded[0].max_cache_len == 400 - cp_tail


def test_yoco_chunk_too_small_guard_disables_skip_tail_checkpoints_and_phase_batcher(monkeypatch):
    """For 40-layer DeepSeek-V4.1 (required_decoder_tail=2541), chunked_prefill_size < 2541
    must cleanly disable YoCo skip, tail clamping, encoder-only checkpoints, prepare_prefill_inputs
    tail sizing, and YoCoPhaseBatcher so there are never silent wrong outputs.
    """
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", "1")
    monkeypatch.setenv("LIGHTLLM_YOCO_PHASE_BATCHING", "1")
    monkeypatch.setattr(
        "lightllm.common.attention_state.bounded_att.utils.get_env_start_args",
        lambda: SimpleNamespace(enable_dp_prompt_cache_fetch=False),
    )
    monkeypatch.setattr("lightllm.models.deepseek_v41.model.DeepseekV4Workspace", lambda _m: None)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.dist_group_manager",
        SimpleNamespace(new_deepep_group=lambda **_k: None, get_moe_quant_methods=lambda _w: []),
    )

    v41_cfg = {
        "n_layer": 40,
        "kv_source_layer_ids": [19, 20],
        "compress_ratios": [0] * 19 + [2, 1] + [0] * 19,
        "sliding_window": 128,
        "head_dim": 576,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "n_routed_experts": 1,
        "hidden_size": 16,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 16,
    }

    def _build_model(chunk_size: int):
        model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
        model.is_mtp_draft_model = False
        model.return_all_prompt_logics = False
        model.args = SimpleNamespace(chunked_prefill_size=chunk_size, disable_chunked_prefill=False)
        model.config = dict(v41_cfg)
        model.trans_layers_weight = []
        model._init_to_get_rotary = lambda: None
        model._init_custom()
        return model

    # Case A: chunked_prefill_size=2048 < 2541 -> disabled cleanly everywhere.
    small_model = _build_model(2048)
    assert small_model.prefill_decoder_window == 2541
    assert small_model._yoco_chunk_too_small is True
    assert small_model.yoco_decoder_tail_window == 0

    states_small = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=v41_cfg,
        args=SimpleNamespace(
            mtp_step=0, enable_prompt_logprobs=False, chunked_prefill_size=2048, disable_chunked_prefill=False
        ),
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=2,
        device="cpu",
    )
    swa_small = next(s for s in states_small if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_small.config.checkpoint_layer_count is None
    assert swa_small.config.effective_checkpoint_layer_count == 40

    fake_ctx = SimpleNamespace(backend=SimpleNamespace(model=small_model))
    monkeypatch.setattr(generic_pre_process, "g_infer_context", fake_ctx)
    orig_empty = torch.empty
    monkeypatch.setattr(
        generic_pre_process.torch,
        "empty",
        lambda *args, pin_memory=False, **kwargs: orig_empty(*args, **kwargs),
    )
    req = SimpleNamespace(
        req_idx=1,
        cur_kv_len=0,
        multimodal_params={"images": [], "audios": []},
        take_token_lookback=lambda: [],
        get_chuncked_input_token_ids=lambda: np.arange(2048, dtype=np.int64),
        get_input_token_ids=lambda: np.arange(2048, dtype=np.int64),
        get_cur_total_len=lambda: 5000,
    )
    mi, _ = generic_pre_process.prepare_prefill_inputs([req], is_chuncked_mode=True)
    assert mi.prefill_tail_token_num is None

    batcher_small = create_yoco_phase_batcher(
        SimpleNamespace(run_mode="prefill", dp_size=4, disable_chunked_prefill=False, model=small_model)
    )
    assert batcher_small is None

    # Case B: chunked_prefill_size=4096 >= 2541 -> enabled with exact 2541 tail window.
    ok_model = _build_model(4096)
    assert ok_model.prefill_decoder_window == 2541
    assert ok_model._yoco_chunk_too_small is False
    assert ok_model.yoco_decoder_tail_window == 2541

    states_ok = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=v41_cfg,
        args=SimpleNamespace(
            mtp_step=0, enable_prompt_logprobs=False, chunked_prefill_size=4096, disable_chunked_prefill=False
        ),
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=2,
        device="cpu",
    )
    swa_ok = next(s for s in states_ok if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_ok.config.checkpoint_layer_count == 20


def test_encoder_only_swa_checkpoint_without_skip_decoder_bounds_swa_reads(monkeypatch):
    """When LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT=1 and LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER=0,
    prefill chunks with ready_cache_len > 0 must still bound decoder SWA reads to b_ready_cache_len
    without dropping any rows, for both non-CP and CP=2.
    """
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "0")
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", "1")

    base_state = _make_v41_tail_state([300], [512], [True], swa_window=128, prefill_decoder_window=255)
    base_state.yoco_decoder_tail_slice = False
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.model.DeepseekV4TpPartModel._create_inferstate",
        lambda self, model_input, microbatch_index=0: base_state,
    )

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.is_mtp_draft_model = False
    model.return_all_prompt_logics = False
    model._yoco_chunk_too_small = False
    model.prefill_decoder_window = 255
    state = model._create_inferstate(SimpleNamespace(b_prefill_has_output_cpu=[True]))
    assert state.yoco_decoder_tail_slice is False
    assert state.skip_decoder is False
    assert state.yoco_encoder_only_swa_bound is True

    # Run boundary layer 20 and verify decoder receives bounded SWA lengths starting at pos=512 (no rows dropped).
    seen = []
    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.layer_num_ = 20
    layer.decoder_start_layer = 20
    layer.is_kv_source = False
    layer.next_engram = None
    layer.hc_mult = 2
    layer.embed_dim_ = 4
    layer._hc_attn_in = lambda x, st, lw: (x, x, x, x, x)
    layer.context_attention_forward = lambda x, st, lw: seen.append((x.shape[0], st.dsv4_swa_lengths.tolist())) or x
    layer._hc_ffn_in = lambda x, res, rm, pm, ap, lw: (x, res, rm, pm, ap)
    layer._ffn = lambda x, st, lw: x
    layer._hc_ffn_out = lambda x, res, rm, pm, fp: (x, fp)

    layer.context_forward(torch.ones((300, 8)), state, SimpleNamespace())
    assert len(seen) == 1
    assert seen[0][0] == 300
    assert seen[0][1] == list(range(1, 129)) + [128] * (300 - 128)
    # Original encoder state stays intact.
    assert state.dsv4_swa_lengths.tolist() == [128] * 300

    # Same bound-only path under Prefill CP=2.
    cp_state = _make_v41_tail_state([300], [512], [True], swa_window=128, prefill_decoder_window=255, cp_size=2, cp_rank=0)
    cp_state.yoco_decoder_tail_slice = False
    cp_state.yoco_encoder_only_swa_bound = True
    cp_dec = cp_state.init_decoder_bound_only_state()
    assert cp_dec.cp_global_swa_lengths.tolist() == list(range(1, 129)) + [128] * (300 - 128)
    assert cp_dec.dsv4_swa_lengths.tolist() == cp_dec.cp_global_swa_lengths[0::2].tolist()


def test_build_decoder_tail_rows_large_multilayer_window_cpu_and_optional_cuda():
    """Verify tiled build_decoder_tail_rows handles multi-layer tail_window=2541 cleanly."""
    from lightllm.models.deepseek_v41.triton_kernel.attention import (
        build_decoder_lengths,
        build_decoder_tail_rows,
    )

    tail_window = 2541
    q_lens = torch.tensor([600, 3000, 1200, 4096], dtype=torch.int32)
    seq_lens = torch.tensor([1600, 3000, 5000, 4096], dtype=torch.int32)
    has_out = torch.tensor([False, True, True, True], dtype=torch.bool)
    cu_q = torch.nn.functional.pad(q_lens.cumsum(0, dtype=torch.int32), (1, 0))

    dec_q, dec_ready, dec_cu = build_decoder_lengths(q_lens, seq_lens, tail_window, has_output=has_out)
    assert dec_q.tolist() == [0, 2541, 1200, 2541]
    assert dec_ready.tolist() == [1600, 459, 3800, 1555]
    total_tail = int(dec_cu[-1].item())
    assert total_tail == 2541 + 1200 + 2541

    rows_cpu = build_decoder_tail_rows(cu_q, dec_cu, total_tail, tail_window)
    expected = torch.cat(
        [
            torch.arange(600 + 3000 - 2541, 600 + 3000, dtype=torch.int64),
            torch.arange(3600, 4800, dtype=torch.int64),
            torch.arange(4800 + 4096 - 2541, 4800 + 4096, dtype=torch.int64),
        ]
    )
    assert torch.equal(rows_cpu, expected)

    if torch.cuda.is_available():
        dec_q_g, dec_ready_g, dec_cu_g = build_decoder_lengths(
            q_lens.cuda(), seq_lens.cuda(), tail_window, has_output=has_out.cuda()
        )
        rows_gpu = build_decoder_tail_rows(cu_q.cuda(), dec_cu_g, total_tail, tail_window)
        assert torch.equal(dec_q_g.cpu(), dec_q)
        assert torch.equal(dec_ready_g.cpu(), dec_ready)
        assert torch.equal(rows_gpu.cpu(), expected)

