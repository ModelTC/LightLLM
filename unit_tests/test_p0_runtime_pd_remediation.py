"""Regression test suite for Wave-3b P0 + P1-KERN-01 runtime, model accuracy, memory, and PD safety fixes.

Covers:
1. [P0-MOD-01] YoCo skip_decoder SWA under-fill (1 <= q_last < 128) + replay safety.
2. [P0-MOD-02] copy_kv_index_to_req.py int32 overflow at 1M context (AST + real H200 CUDA test).
3. [P0-MEM-01] /dev/shm grammar/logprobs leak + AtomicShmLock SIGKILL/timeout + PD pause_reqs UAF.
4. [P0-PD-01] Decode NIXL RDMA WRITE timeout margin (Decode > Prefill) + dst_page_index quarantine.
5. [P0-PD-02] NixlKVTransporter thread-safe refcounted remote_agents lifecycle across 5 threads.
6. [P1-KERN-01] Non-CP (DP8) multi-request fp8_mqa_logits BLOCK_Q=4 guard.
"""

from __future__ import annotations

import ast
import inspect
import multiprocessing as mp
import os
import pickle
import queue
import signal
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from lightllm.common.basemodel.triton_kernel import copy_kv_index_to_req as copy_kv_mod
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
from lightllm.models.deepseek_v41.layer_infer.indexer import DeepseekV41IndexInfer
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.atomic_lock import AtomicShmLock, AtomicShmLockDeadlockError
from lightllm.server.core.objs.req import Req
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.pd_io_struct import (
    PDAgentMetadata,
    PDChunckedTransTask,
    get_pd_transfer_timeout_secs,
)
from lightllm.server.router.model_infer.infer_batch import InferReq, InferenceContext
from lightllm.server.router.model_infer.mode_backend import generic_pre_process
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import (
    decode_trans_process as decode_trans_mod,
)
from lightllm.server.router.model_infer.mode_backend.pd.nixl_kv_transporter import NixlKVTransporter
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_impl import (
    PDChunkedPrefillForPrefillNode,
)
from lightllm.utils import envs_utils, shm_utils


# ============================================================================
# 1. [P0-MOD-01] YoCo skip_decoder SWA under-fill (1 <= q_last < 128)
# ============================================================================


@pytest.mark.parametrize(
    "skip_dec,enc_ckpt,is_draft,all_lp,expect_window",
    [
        ("0", "0", False, False, 0),
        ("1", "0", False, False, 128),
        ("0", "1", False, False, 128),
        ("1", "1", False, False, 128),
        ("1", "1", True, False, 0),
        ("1", "1", False, True, 0),
    ],
)
def test_p0_mod_01_deepseek_v41_sets_prefill_replay_window(
    monkeypatch, skip_dec, enc_ckpt, is_draft, all_lp, expect_window
):
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", skip_dec)
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", enc_ckpt)
    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.is_mtp_draft_model = is_draft
    model.return_all_prompt_logics = all_lp
    model.config = {
        "sliding_window": 128,
        "n_routed_experts": 1,
        "hidden_size": 16,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 16,
    }
    model.trans_layers_weight = []
    model._init_to_get_rotary = lambda: None
    monkeypatch.setattr("lightllm.models.deepseek_v41.model.DeepseekV4Workspace", lambda _m: None)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.dist_group_manager",
        SimpleNamespace(
            new_deepep_group=lambda **_k: None,
            get_moe_quant_methods=lambda _w: [],
        ),
    )
    model._init_custom()
    assert model.prefill_replay_window == expect_window
    assert model.prefill_decoder_window == (0 if is_draft else 128)


def test_p0_mod_01_get_prefill_input_start_and_prepare_prefill_inputs(monkeypatch):
    fake_ctx = SimpleNamespace(
        backend=SimpleNamespace(model=SimpleNamespace(prefill_decoder_window=128, prefill_replay_window=128)),
        token_lookback_depth=2,
    )
    monkeypatch.setattr("lightllm.server.router.model_infer.infer_batch.g_infer_context", fake_ctx)
    monkeypatch.setattr(generic_pre_process, "g_infer_context", fake_ctx)
    orig_empty = torch.empty
    monkeypatch.setattr(
        generic_pre_process.torch,
        "empty",
        lambda *args, pin_memory=False, **kwargs: orig_empty(*args, **kwargs),
    )
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")

    def _make_req(req_idx, total_len, chunk_end, cur_kv_len):
        req = InferReq.__new__(InferReq)
        req.req_idx = req_idx
        req.cur_kv_len = cur_kv_len
        req.cur_output_len = 0
        req.mm_input_spans = []
        req.multimodal_params = {"images": [], "audios": []}
        req.token_lookback_taken = False
        prompt_arr = np.arange(total_len, dtype=np.int64)
        req.shm_req = SimpleNamespace(
            input_len=total_len,
            shm_prompt_ids=SimpleNamespace(arr=prompt_arr),
        )
        req.prefill_chunk_end = chunk_end
        req.args = SimpleNamespace(chunked_prefill_size=8192)
        return req

    # 1) Intermediate chunk with small remainder (4096 -> 4128 of 8192): MUST NOT replay (preserves skip_decoder).
    inter_req = _make_req(1, total_len=8192, chunk_end=4128, cur_kv_len=4096)
    assert inter_req.get_prefill_input_start(4128) == 4096

    # 2) Final chunk with q_last >= 128 (4096 -> 4224 of 4224): MUST NOT replay.
    full_tail_req = _make_req(2, total_len=4224, chunk_end=4224, cur_kv_len=4096)
    assert full_tail_req.get_prefill_input_start(4224) == 4096

    # 3) Final chunk with 1 <= q_last < 128 (4096 -> 4104 of 4104, q_last=8): MUST replay [3968, 4104) (136 >= 128).
    short_tail_req = _make_req(3, total_len=4104, chunk_end=4104, cur_kv_len=4096)
    assert short_tail_req.get_prefill_input_start(4104) == 3968

    # 4) Short prefix + short remainder (cur_kv_len=64, total=100): replays from 0 so all 100 slots populate.
    small_req = _make_req(4, total_len=100, chunk_end=100, cur_kv_len=64)
    assert small_req.get_prefill_input_start(100) == 0

    mi, _ = generic_pre_process.prepare_prefill_inputs([inter_req, short_tail_req], is_chuncked_mode=True)
    assert mi.b_prefill_has_output_cpu == [False, True]
    assert mi.b_ready_cache_len.tolist() == [4096, 3968]
    assert mi.b_prefill_orig_ready_cache_len_cpu == [4096, 4096]
    assert mi.b_seq_len.tolist() == [4128, 4104]
    # Lookback for short_tail_req restores positions [3966, 3967] preceding replay start 3968!
    short_tail_lookback = [row for row in mi.token_lookback if row[0] == 3]
    assert short_tail_lookback == [(3, 3966, 3966), (3, 3967, 3967)]
    # Decoder tail size is 128 (full SWA window!) for short_tail_req, 0 for inter_req.
    assert mi.prefill_tail_token_num == 128
    assert mi.prefill_active_q_len_mod4_aligned is True

    # Non-replayed batch has zero overhead (b_prefill_orig_ready_cache_len_cpu is None).
    mi_plain, _ = generic_pre_process.prepare_prefill_inputs([full_tail_req], is_chuncked_mode=True)
    assert mi_plain.b_prefill_orig_ready_cache_len_cpu is None


def test_p0_mod_01_replay_masks_encoder_swa_and_global_kv_writes_while_populating_decoder_swa(monkeypatch):
    # Verify encoder layers preserve cached SWA & global KV for replayed positions [3968..4095],
    # while decoder layers write all 128 tail positions [3976..4103] into decoder SWA runtime ring.
    state = DeepseekV41InferStateInfo()
    state.is_prefill = True
    state.batch_size = 1
    state.b_req_idx = torch.tensor([1], dtype=torch.int32)
    state.b_ready_cache_len = torch.tensor([3968], dtype=torch.int32)
    state.b_orig_ready_cache_len = torch.tensor([4096], dtype=torch.int32)
    state.b_seq_len = torch.tensor([4104], dtype=torch.int32)
    state.b_q_seq_len = torch.tensor([136], dtype=torch.int32)
    state.b1_cu_q_seq_len = torch.tensor([0, 136], dtype=torch.int32)
    state.b_q_start_loc = torch.tensor([0], dtype=torch.int32)
    state.max_q_seq_len = 136
    state.max_kv_seq_len = 4104
    state.max_cache_len = 3968
    state.total_token_num = 4104
    state.input_ids = torch.arange(3968, 4104, dtype=torch.int64)
    state.position_ids = torch.arange(3968, 4104, dtype=torch.int32)
    state.mem_index = torch.arange(1000, 1136, dtype=torch.int32)
    state.dsv4_sparse_req_idx = torch.ones((136,), dtype=torch.int32)
    state._dsv4_token_to_batch_idx = torch.zeros((136,), dtype=torch.int32)
    state.position_cos_sliding = torch.ones((136, 4))
    state.position_sin_sliding = torch.zeros((136, 4))
    state.position_cos_compress = torch.ones((136, 4))
    state.position_sin_compress = torch.zeros((136, 4))
    state.dsv4_image_left = None
    state.dsv4_image_right = None
    state.v41_sparse_selection = None
    state.candidate_block_indices = None
    state.b_prefill_has_output_cpu = [True]
    state.prefill_tail_token_num = 128
    state.yoco_decoder_tail_slice = True
    req_table = torch.zeros((10, 4), dtype=torch.int32)
    req_table[9, 0] = 777
    state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=9, req_to_token_indexs=req_table)
    state.att_state_role = "main"
    state.first_logical_layer_id = 0
    state.att_state_manager = SimpleNamespace(
        get_state=lambda **_kw: SimpleNamespace(config=SimpleNamespace(window_size=128))
    )
    state.prefill_att_state = SimpleNamespace(HOLD_SWA_SLOT=999, init_state=lambda: None)

    def _fake_build_swa_indices(**kw):
        pos = kw["position_ids"]
        n = pos.numel()
        for r in range(n):
            p = int(pos[r].item())
            kw["swa_lengths"][r] = 128
            kw["swa_indices"][r, :] = torch.arange(p, p - 128, -1, dtype=torch.int32)
        kw["swa_write_slots"].copy_(torch.arange(n, dtype=torch.int32))
        kw["swa_runtime_write_slots"].copy_(torch.where(pos >= 4104 - 128, pos % 128 + 128, -1))

    monkeypatch.setattr("lightllm.models.deepseek_v41.infer_struct.build_swa_indices", _fake_build_swa_indices)
    state._init_swa_metadata(model=None)

    # Encoder SWA bounded to >= 3968: pos 3968 has length 1 (no aliased <3968 slots!), pos 4095 has length 128.
    assert state.dsv4_swa_lengths[0].item() == 1
    assert state.dsv4_swa_lengths[127].item() == 128
    assert state.dsv4_swa_lengths[-1].item() == 128
    # Replayed positions [3968..4095] (first 128 rows) masked in replay_mask and encoder runtime write slots.
    assert state.dsv4_prefill_replay_mask[:128].all().item()
    assert not state.dsv4_prefill_replay_mask[128:].any().item()
    assert (state.dsv4_encoder_swa_runtime_write_slots[:128] == -1).all().item()
    assert (state.dsv4_encoder_swa_runtime_write_slots[128:] >= 128).all().item()

    # Decoder state slices last 128 rows [3976..4103] with ALL 128 runtime SWA slots populated!
    rows = state.init_decoder_state()
    dec = state.decoder_state
    assert rows == slice(-128, None)
    assert dec.position_ids[0].item() == 3976
    assert dec.position_ids[-1].item() == 4103
    assert dec.dsv4_swa_runtime_write_slots.shape == (128,)
    assert (dec.dsv4_swa_runtime_write_slots >= 128).all().item()
    assert dec.dsv4_encoder_swa_runtime_write_slots is None
    assert dec.dsv4_prefill_replay_mask is None

    # Verify _write_global_kv redirects replayed [3968..4095] to HOLD_REQUEST_ID / hold_mem_slot (777).
    captured_kv = {}
    layer20 = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer20.layer_num_ = 20
    layer20.decoder_start_layer = 20
    layer20.compress_ratio = 1
    layer20.head_dim_ = 8
    layer20.eps_ = 1e-6
    layer20.freqs_cis = None
    layer20.alloc_tensor = lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device)
    layer20.index_infer = SimpleNamespace(
        write_indexer_k=lambda latent, st, lw, *, mem_index, position_ids: captured_kv.update(
            idx_mem=mem_index.clone()
        )
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer.rotate_and_cache_compressed_kv",
        lambda latent, freqs, mem_index, pos, view, ratio, bts: captured_kv.update(kv_mem=mem_index.clone()),
    )
    state.get_compressed_kv_view = lambda _l: SimpleNamespace(kv=None)
    state.get_compressed_kv_state = lambda _l: SimpleNamespace(config=SimpleNamespace(block_token_size=64))
    lw = SimpleNamespace(
        compressor_wkv_gate_=SimpleNamespace(mm=lambda x, out: out),
        compressor_norm_=lambda x, eps: x,
    )
    layer20._write_global_kv(torch.zeros((136, 8)), state, lw)
    assert (captured_kv["idx_mem"][:128] == 777).all().item()
    assert torch.equal(captured_kv["idx_mem"][128:], torch.arange(1128, 1136, dtype=torch.int32))
    assert torch.equal(captured_kv["kv_mem"], captured_kv["idx_mem"])


# ============================================================================
# 2. [P0-MOD-02] copy_kv_index_to_req.py int32 overflow at 1M context
# ============================================================================


def test_p0_mod_02_copy_kv_index_kernels_use_int64_indexing_ast():
    src = inspect.getsource(copy_kv_mod)
    tree = ast.parse(src)
    kernel_names = {
        "_fwd_kernel_copy_kv_index_to_req",
        "_fwd_kernel_select_kv_index_from_req",
        "_fwd_kernel_copy_kv_index_to_req_prefill",
        "_fwd_kernel_select_kv_index_from_req_prefill",
    }
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in kernel_names:
            found[node.name] = ast.get_source_segment(src, node)
    assert set(found.keys()) == kernel_names
    for name, body in found.items():
        assert "tl.int64" in body, f"{name} must cast indices/strides to tl.int64"
        assert "tl.cast(stride_req_to_token_b, tl.int64)" in body, f"{name} must cast stride_req_to_token_b to int64"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 1M context GPU overflow test")
def test_p0_mod_02_copy_kv_index_cuda_above_int32_max():
    free_bytes, _ = torch.cuda.mem_get_info()
    # 2052 * 1_048_576 * 4 bytes = ~8.61 GiB; skip only on small GPUs.
    if free_bytes < 11 * (1024**3):
        pytest.skip(f"Need >= 11 GiB free GPU memory, got {free_bytes / 1024**3:.1f} GiB")

    num_reqs = 2052
    max_seq = 1_048_576  # 1M context -> row 2049 * 1M = 2,148,532,224 > INT32_MAX (2,147,483,647)
    req_to_token = torch.zeros((num_reqs, max_seq), dtype=torch.int32, device="cuda")
    try:
        # 1) Decode single-token copy & select at req_idx >= 2049 (> 2^31 element offset).
        b_req_idx = torch.tensor([2049, 2050, 2051], dtype=torch.int32, device="cuda")
        b_seq_len = torch.tensor([1, 500_000, max_seq], dtype=torch.int32, device="cuda")
        memindex = torch.tensor([11111, 22222, 33333], dtype=torch.int32, device="cuda")

        copy_kv_mod.copy_kv_index_to_req(req_to_token, b_req_idx, b_seq_len, memindex)
        selected = copy_kv_mod.select_kv_index_from_req(req_to_token, b_req_idx, b_seq_len)
        torch.cuda.synchronize()
        assert selected.tolist() == [11111, 22222, 33333]
        assert int(req_to_token[2049, 0].item()) == 11111
        assert int(req_to_token[2050, 499_999].item()) == 22222
        assert int(req_to_token[2051, max_seq - 1].item()) == 33333

        # 2) Prefill range copy & select at req_idx >= 2049 (> 2^31 element offset).
        b_ready = torch.tensor([max_seq - 64, 1024], dtype=torch.int32, device="cuda")
        b_seq_p = torch.tensor([max_seq, 1024 + 32], dtype=torch.int32, device="cuda")
        b_req_p = torch.tensor([2050, 2051], dtype=torch.int32, device="cuda")
        b_start = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
        prefill_mem = torch.arange(5000, 5000 + 96, dtype=torch.int32, device="cuda")

        copy_kv_mod.copy_kv_index_to_req_prefill(
            req_to_token, b_req_p, b_seq_p, b_ready, b_start, prefill_mem, max_q_seq_len=64
        )
        out_prefill = copy_kv_mod.select_kv_index_from_req_prefill(
            req_to_token, b_req_p, b_seq_p, b_ready, b_start, max_q_seq_len=64, token_num=96
        )
        torch.cuda.synchronize()
        assert torch.equal(out_prefill, prefill_mem)
    finally:
        del req_to_token
        torch.cuda.empty_cache()


# ============================================================================
# 3. [P0-MEM-01] /dev/shm leak + AtomicShmLock deadlock + pause_reqs UAF
# ============================================================================


def test_p0_mem_01_req_unlinks_grammar_and_output_topk_logprobs_shm(monkeypatch):
    svc = f"test_p0_mem_{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)
    envs_utils.get_unique_server_name.cache_clear()

    idx = 7
    req = Req()
    req.index_in_shm_mem = idx

    grammar_phys = shm_utils.get_service_shm_name(f"shm_grammar_{idx}")
    topk_phys = shm_utils.get_service_shm_name(f"shm_output_topk_logprobs_{idx}")
    grammar_path = f"/dev/shm/{grammar_phys}"
    topk_path = f"/dev/shm/{topk_phys}"

    try:
        # 1) Create oversized grammar + output_topk_logprobs segments.
        req.set_compiled_grammar(b"X" * 65536)
        req.sample_params = SamplingParams()
        req.sample_params.max_new_tokens = 256
        req.sample_params.output_top_logprobs = 4
        req._create_output_topk_logprobs_shm_array(topk=4)
        req.detach_shm_arrays()
        assert os.path.exists(grammar_path)
        assert os.path.exists(topk_path)

        # 2) cleanup_ephemeral_shm() (invoked on slot release) unlinks both immediately.
        req.cleanup_ephemeral_shm()
        assert not os.path.exists(grammar_path)
        assert not os.path.exists(topk_path)
        assert req.compiled_grammar_byte_len == 0

        # 3) Re-create both; calling create_logprobs_shm_array with topk=0 and set_compiled_grammar(b"") unlinks them.
        req.set_compiled_grammar(b"Y" * 32768)
        req._create_output_topk_logprobs_shm_array(topk=4)
        req.detach_shm_arrays()
        assert os.path.exists(grammar_path)
        assert os.path.exists(topk_path)

        req.set_compiled_grammar(b"")
        assert not os.path.exists(grammar_path)

        req.input_len = 8
        req.alloc_shm_numpy_len = 16
        req.sample_params.prompt_logprobs = -1
        req.sample_params.output_top_logprobs = 0
        req.create_logprobs_shm_array()
        req.detach_shm_arrays()
        assert not os.path.exists(topk_path)
    finally:
        shm_utils.unlink_shm_if_exists(f"shm_grammar_{idx}")
        shm_utils.unlink_shm_if_exists(f"shm_output_topk_logprobs_{idx}")
        shm_utils.unlink_shm_if_exists(f"shm_logprobs_{idx}")
        envs_utils.get_unique_server_name.cache_clear()


def _sigkill_lock_holder_child(service_name: str, lock_name: str, acquired_ev):
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
    envs_utils.get_unique_server_name.cache_clear()
    lock = AtomicShmLock(lock_name, timeout_sec=10.0, liveness_check_interval_sec=0.02)
    lock.__enter__()
    acquired_ev.set()
    while True:
        time.sleep(10.0)


def test_p0_mem_01_atomic_shm_lock_detects_sigkilled_holder_and_poisons(monkeypatch):
    svc = f"test_lock_dead_{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)
    envs_utils.get_unique_server_name.cache_clear()

    lock_name = f"dead_holder_{uuid.uuid4().hex[:8]}"
    lock = AtomicShmLock(lock_name, timeout_sec=10.0, liveness_check_interval_sec=0.02)
    ctx = mp.get_context("spawn")
    acquired_ev = ctx.Event()
    proc = ctx.Process(target=_sigkill_lock_holder_child, args=(svc, lock_name, acquired_ev))
    try:
        proc.start()
        assert acquired_ev.wait(timeout=10.0)
        assert lock.shm.buf.cast("i")[0] == 1
        assert lock.shm.buf.cast("i")[1] == proc.pid

        # SIGKILL holder WITHOUT joining yet (zombie state on Linux!) -> must still detect & poison fast.
        os.kill(proc.pid, signal.SIGKILL)
        t0 = time.monotonic()
        with pytest.raises(AtomicShmLockDeadlockError, match="died while holding lock|poisoned"):
            with lock:
                pass
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"Dead holder detection took too long: {elapsed:.3f}s"
        assert lock.shm.buf.cast("i")[0] == 2  # Poisoned!

        # Subsequent acquisition fails fast on poisoned lock.
        t1 = time.monotonic()
        with pytest.raises(AtomicShmLockDeadlockError, match="poisoned"):
            with lock:
                pass
        assert time.monotonic() - t1 < 0.2
    finally:
        if proc.is_alive():
            os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=5.0)
        lock.shm.close()
        try:
            lock.shm.unlink()
        except FileNotFoundError:
            pass
        envs_utils.get_unique_server_name.cache_clear()


def test_p0_mem_01_atomic_shm_lock_bounded_timeout(monkeypatch):
    svc = f"test_lock_to_{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)
    envs_utils.get_unique_server_name.cache_clear()

    lock_name = f"timeout_{uuid.uuid4().hex[:8]}"
    holder_lock = AtomicShmLock(lock_name, timeout_sec=5.0)
    waiter_lock = AtomicShmLock(lock_name, timeout_sec=0.12, liveness_check_interval_sec=0.02)
    try:
        with holder_lock:
            t0 = time.monotonic()
            with pytest.raises(AtomicShmLockDeadlockError, match="timed out"):
                with waiter_lock:
                    pass
            elapsed = time.monotonic() - t0
            assert 0.10 <= elapsed < 1.5
        # Live holder timeout MUST NOT poison the lock: after holder exits, a new acquire succeeds cleanly!
        with waiter_lock:
            assert waiter_lock.shm.buf.cast("i")[0] == 1
        assert waiter_lock.shm.buf.cast("i")[0] == 0
    finally:
        waiter_lock.shm.close()
        holder_lock.shm.close()
        try:
            holder_lock.shm.unlink()
        except FileNotFoundError:
            pass
        envs_utils.get_unique_server_name.cache_clear()


def test_p0_mem_01_prefill_pause_defers_while_pd_tasks_inflight(monkeypatch):
    # 1) PDChunkedPrefillForPrefillNode._filter_not_ready_reqs withholds wait_pause req while RDMA inflight.
    backend = PDChunkedPrefillForPrefillNode.__new__(PDChunkedPrefillForPrefillNode)
    backend.is_master_in_dp = True
    backend.info_queue = queue.Queue()
    backend.args = SimpleNamespace(pd_kv_page_size=256)

    req = SimpleNamespace(
        req_id=42,
        infer_aborted=False,
        wait_pause=True,
        paused=False,
        pd_task_num=2,
        pd_task_success_num=1,
        pd_task_failed_num=0,
        pd_trans_device_id=0,
        pd_trans_kv_start_index=512,
        cur_kv_len=512,
        shm_req=SimpleNamespace(input_len=2048, is_paused=False),
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(pd_prefill_first=False)),
        finish_status=FinishStatus(),
    )
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.base_backend.ModeBackend._filter_not_ready_reqs",
        lambda self, req_ids: [req],
    )
    assert backend._filter_not_ready_reqs([42]) == []

    # Also withheld when overlap advanced cur_kv_len by >= pd_kv_page_size before _post_handle submitted tasks.
    req.pd_task_success_num = 2
    req.cur_kv_len = 768
    assert backend._filter_not_ready_reqs([42]) == []

    # Once all tasks finished and no unsubmitted overlap pages remain, req is released for pausing.
    req.pd_trans_kv_start_index = 768
    assert backend._filter_not_ready_reqs([42]) == [req]

    # Aborted request with unsent overlap pages MUST NOT be stranded in _filter_not_ready_reqs (F5).
    req.infer_aborted = True
    req.cur_kv_len = 1024
    req.pd_trans_kv_start_index = 512
    assert backend._filter_not_ready_reqs([42]) == [req]
    req.infer_aborted = False
    req.cur_kv_len = 768
    req.pd_trans_kv_start_index = 768

    # 2) Defense-in-depth in InferenceContext.pause_reqs: skips freeing req with inflight PD tasks.
    ctx = InferenceContext()
    ctx.args = SimpleNamespace(diverse_mode=False)
    freed = []
    ctx.free_a_req_mem = lambda free_list, r: freed.append(r.req_id)
    ctx.att_state_manager = SimpleNamespace(full_att_allocator=SimpleNamespace(free=lambda _t: None))

    req_inflight = SimpleNamespace(
        req_id=101,
        wait_pause=True,
        paused=False,
        pd_task_num=3,
        pd_task_success_num=2,
        pd_task_failed_num=0,
        shm_req=SimpleNamespace(is_paused=False),
    )
    req_safe = SimpleNamespace(
        req_id=102,
        wait_pause=True,
        paused=False,
        pd_task_num=2,
        pd_task_success_num=2,
        pd_task_failed_num=0,
        shm_req=SimpleNamespace(is_paused=False),
    )
    ctx.pause_reqs([req_inflight, req_safe], is_master_in_dp=True)
    assert freed == [102]
    assert req_inflight.wait_pause is True
    assert req_inflight.paused is False
    assert req_inflight.shm_req.is_paused is False
    assert req_safe.wait_pause is False
    assert req_safe.paused is True
    assert req_safe.shm_req.is_paused is True


# ============================================================================
# 4. [P0-PD-01] Decode NIXL RDMA WRITE timeout margin & page quarantine
# ============================================================================


def test_p0_pd_01_decode_transfer_timeout_exceeds_prefill(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_PREFILL_TRANSFER_TIMEOUT_SECS", raising=False)
    monkeypatch.delenv("LIGHTLLM_PD_DECODE_TRANSFER_TIMEOUT_SECS", raising=False)
    assert get_pd_transfer_timeout_secs(is_prefill=True) == 66
    assert get_pd_transfer_timeout_secs(is_prefill=False) == 100
    assert get_pd_transfer_timeout_secs(is_prefill=False) > get_pd_transfer_timeout_secs(is_prefill=True)

    monkeypatch.setenv("LIGHTLLM_PD_PREFILL_TRANSFER_TIMEOUT_SECS", "90")
    assert get_pd_transfer_timeout_secs(is_prefill=True) == 90
    assert get_pd_transfer_timeout_secs(is_prefill=False) == 124

    monkeypatch.setenv("LIGHTLLM_PD_DECODE_TRANSFER_TIMEOUT_SECS", "150")
    assert get_pd_transfer_timeout_secs(is_prefill=False) == 150

    # F10: Explicit Decode timeout <= Prefill timeout must fail fast at startup.
    monkeypatch.setenv("LIGHTLLM_PD_DECODE_TRANSFER_TIMEOUT_SECS", "90")
    with pytest.raises(ValueError, match="must exceed"):
        get_pd_transfer_timeout_secs(is_prefill=False)
    monkeypatch.setenv("LIGHTLLM_PD_DECODE_TRANSFER_TIMEOUT_SECS", "10")
    with pytest.raises(ValueError, match="must exceed"):
        get_pd_transfer_timeout_secs(is_prefill=False)


def _make_pd_task(req_id: int, start: int = 0, end: int = 4) -> PDChunckedTransTask:
    return PDChunckedTransTask(
        request_id=req_id,
        start_kv_index=start,
        end_kv_index=end,
        time_out_secs=180,
        pd_master_node_id=1,
        prefill_dp_index=0,
        decode_dp_index=0,
        src_device_id=0,
        dst_device_id=0,
        mem_indexes=np.arange(end - start, dtype=np.int32),
        prefill_agent_name="prefill_0",
        prefill_agent_metadata=b"pmeta",
        prefill_num_pages=4,
        prefill_page_reg_desc=pickle.dumps({"memory": b"pmem", "pd_page_kind_payload_bytes": {"kv": 64}}),
        decode_agent_name="decode_0",
        decode_agent_metadata=b"dmeta",
        decode_num_pages=4,
        decode_page_reg_desc=pickle.dumps({"memory": b"dmem", "pd_page_kind_payload_bytes": {"kv": 64}}),
        first_gen_token_id=None,
        first_gen_token_logprob=None,
    )


def test_p0_pd_01_decode_quarantines_exposed_page_and_releases_on_late_done_or_cooldown():
    mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    mod._page_quarantine_cooldown_sec = 0.2
    mod._quarantine_lock = threading.Lock()
    mod._quarantined_pages = {}
    mod._quarantined_keys = {}
    mod.page_index_queue = queue.Queue()

    # Keep _parse_timeout_check_interval_sec intact (601d893419).
    assert decode_trans_mod._parse_timeout_check_interval_sec() == 0.5

    # Case 1: Exposed NIXL task fails -> page 3 is quarantined, NOT immediately recycled!
    t1 = _make_pd_task(req_id=10)
    t1.dst_page_index = 3
    t1._ready_sent = True
    t1._write_done_received = False
    mod._quarantine_or_recycle_page(t1)
    assert mod.page_index_queue.empty()
    assert 3 in mod._quarantined_pages

    # Case 2: Late WRITE done arrives -> page 3 is released IMMEDIATELY and never double-recycled.
    assert mod._release_quarantined_page_for_key(t1.get_key()) is True
    assert mod.page_index_queue.get_nowait() == 3
    assert mod.page_index_queue.empty()
    assert mod._release_quarantined_page_for_key(t1.get_key()) is False
    assert mod._drain_quarantined_pages(time.monotonic() + 10.0) == []

    # Case 3: No late done -> page 5 stays quarantined until cooldown elapses, then drains.
    t2 = _make_pd_task(req_id=11)
    t2.dst_page_index = 5
    t2._ready_sent = True
    t2._write_done_received = False
    mod._quarantine_or_recycle_page(t2)
    assert mod._drain_quarantined_pages(time.monotonic()) == []
    assert mod.page_index_queue.empty()
    released = mod._drain_quarantined_pages(time.monotonic() + 1.0)
    assert released == [5]
    assert mod.page_index_queue.get_nowait() == 5

    # Case 4: Unexposed task (_ready_sent=False) recycles immediately.
    t3 = _make_pd_task(req_id=12)
    t3.dst_page_index = 6
    t3._ready_sent = False
    mod._quarantine_or_recycle_page(t3)
    assert mod.page_index_queue.get_nowait() == 6


# ============================================================================
# 5. [P0-PD-02] NixlKVTransporter thread-safe refcounted remote_agents
# ============================================================================


class _FakeNixlAgent:
    """Thread-safe fake NIXL backend that asserts ZERO use-after-free on peers or dlist handles."""

    def __init__(self):
        self._lock = threading.Lock()
        self.active_peers = set()
        self.active_dlists = set()
        self.active_xfers = {}
        self._next_id = 100
        self.add_count = 0
        self.remove_count = 0
        self.release_dlist_count = 0
        self.uaf_errors = []

    def add_remote_agent(self, metadata: bytes) -> str:
        name = metadata.decode()
        with self._lock:
            if name in self.active_peers:
                self.uaf_errors.append(f"double add_remote_agent({name})")
            self.active_peers.add(name)
            self.add_count += 1
        return name

    def remove_remote_agent(self, name: str):
        with self._lock:
            if name not in self.active_peers:
                self.uaf_errors.append(f"remove_remote_agent({name}) when not active")
            for h, (peer, dst_dl) in self.active_xfers.items():
                if peer == name:
                    self.uaf_errors.append(f"UAF: remove_remote_agent({name}) while xfer {h} still active!")
            self.active_peers.discard(name)
            self.remove_count += 1

    def deserialize_descs(self, mem_bytes: bytes):
        return [(0x1000, 4 * 64, 0, 0)]

    def get_xfer_descs(self, pages_data, mem_type):
        return pages_data

    def prep_xfer_dlist(self, agent_name: str, descs, mem_type) -> int:
        with self._lock:
            self._next_id += 1
            hid = self._next_id
            self.active_dlists.add(hid)
            return hid

    def release_dlist_handle(self, handle: int):
        with self._lock:
            if handle not in self.active_dlists:
                self.uaf_errors.append(f"double release_dlist_handle({handle})")
            for h, (_peer, dst_dl) in self.active_xfers.items():
                if dst_dl == handle:
                    self.uaf_errors.append(f"UAF: release_dlist_handle({handle}) while xfer {h} still active!")
            self.active_dlists.discard(handle)
            self.release_dlist_count += 1

    def make_prepped_xfer(self, op, src_h, src_idx, dst_h, dst_idx, notif):
        with self._lock:
            if dst_h not in self.active_dlists:
                self.uaf_errors.append(f"UAF: make_prepped_xfer on freed dlist {dst_h}")
            self._next_id += 1
            h = self._next_id
            # Find which peer owns dst_h (best-effort single peer in tests)
            peer = next(iter(self.active_peers), None)
            self.active_xfers[h] = (peer, dst_h)
            return h

    def transfer(self, handle: int):
        with self._lock:
            if handle not in self.active_xfers:
                self.uaf_errors.append(f"transfer on unknown handle {handle}")

    def release_xfer_handle(self, handle: int):
        with self._lock:
            self.active_xfers.pop(handle, None)

    def send_notif(self, remote_agent_name: str, notif_msg: bytes):
        with self._lock:
            if remote_agent_name not in self.active_peers:
                self.uaf_errors.append(f"UAF: send_notif to removed peer {remote_agent_name}")


def _make_fake_transporter(fake_nixl: _FakeNixlAgent) -> NixlKVTransporter:
    t = NixlKVTransporter.__new__(NixlKVTransporter)
    t.node_id = 1
    t.tp_idx = 0
    t.nixl_agent = fake_nixl
    t.pd_page_kind_payload_bytes = {"kv": 64}
    t.num_pages = 4
    t.page_bytes = 64
    t.page_local_xfer_handles = {"kv": 1}
    t._cached_agent_metadata = b"prefill_0"
    t._cached_local_page_mem_desc = pickle.dumps({"memory": b"pmem", "pd_page_kind_payload_bytes": {"kv": 64}})
    t.remote_agents = {}
    t._handle_to_agent = {}
    t._remote_agents_lock = threading.Lock()
    t._agents_cond = threading.Condition(t._remote_agents_lock)
    t._closing = False
    t.page_reg_desc = object()
    return t


def test_p0_pd_02_nixl_defers_removal_until_inflight_xfers_zero():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    task1 = _make_pd_task(req_id=1)
    task1.decode_agent_metadata = b"decode_0"
    task1.src_page_index = 0
    task1.dst_page_index = 0
    task2 = _make_pd_task(req_id=2)
    task2.decode_agent_metadata = b"decode_0"
    task2.src_page_index = 1
    task2.dst_page_index = 1

    h1 = t.write_blocks_paged(task1)
    h2 = t.write_blocks_paged(task2)
    agent = t.remote_agents["decode_0"]
    assert agent.inflight_xfers == 2
    assert agent.stale is False

    # Request removal while 2 transfers are in flight -> MUST defer!
    t.remove_remote_agent("decode_0")
    assert agent.stale is True
    assert fake.remove_count == 0
    assert fake.release_dlist_count == 0
    assert "decode_0" in t.remote_agents

    # New transfer while stale + inflight > 0 must reject cleanly rather than UAF.
    with pytest.raises(RuntimeError, match="stale/reconnecting"):
        t.write_blocks_paged(task1)

    # Release h1: still 1 inflight -> must remain alive.
    t.release_xfer_handle(h1)
    assert agent.inflight_xfers == 1
    assert fake.remove_count == 0

    # Release h2: inflight reaches 0 -> deferred removal executes immediately!
    t.release_xfer_handle(h2)
    assert agent.inflight_xfers == 0
    assert fake.remove_count == 1
    assert fake.release_dlist_count == 1
    assert "decode_0" not in t.remote_agents

    # Subsequent transfer cleanly reconnects a fresh agent.
    h3 = t.write_blocks_paged(task1)
    assert fake.add_count == 2
    assert t.remote_agents["decode_0"].inflight_xfers == 1
    t.release_xfer_handle(h3)
    assert fake.uaf_errors == []


def test_p0_pd_02_nixl_5_thread_concurrent_stress_no_uaf_or_keyerror():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    stop_ev = threading.Event()
    unexpected_errors = []

    def _make_task(i: int):
        tk = _make_pd_task(req_id=i)
        tk.decode_agent_metadata = b"decode_0"
        tk.src_page_index = i % 4
        tk.dst_page_index = i % 4
        tk.error_info = "err"
        return tk

    def _worker_write():
        i = 0
        while not stop_ev.is_set():
            i += 1
            try:
                h = t.write_blocks_paged(_make_task(i))
                time.sleep(0.0005)
                t.release_xfer_handle(h)
            except RuntimeError as exc:
                if "stale/reconnecting" not in str(exc):
                    unexpected_errors.append(exc)
            except BaseException as exc:
                unexpected_errors.append(exc)

    def _worker_notif(stage: str):
        i = 0
        while not stop_ev.is_set():
            i += 1
            try:
                tk = _make_task(i)
                if stage == "req":
                    t.send_write_request_task_to_decode_node(tk)
                elif stage == "done":
                    t.send_write_done_task_to_decode_node(tk)
                else:
                    t.send_error_info_to_decode_node(tk)
            except RuntimeError as exc:
                if "stale/reconnecting" not in str(exc):
                    unexpected_errors.append(exc)
            except BaseException as exc:
                unexpected_errors.append(exc)

    def _worker_remove():
        while not stop_ev.is_set():
            try:
                t.remove_remote_agent("decode_0")
                time.sleep(0.001)
            except BaseException as exc:
                unexpected_errors.append(exc)

    threads = [
        threading.Thread(target=_worker_write),
        threading.Thread(target=_worker_write),
        threading.Thread(target=_worker_notif, args=("req",)),
        threading.Thread(target=_worker_notif, args=("done",)),
        threading.Thread(target=_worker_remove),
    ]
    for th in threads:
        th.start()
    time.sleep(0.35)
    stop_ev.set()
    for th in threads:
        th.join(timeout=5.0)

    assert unexpected_errors == [], f"Unexpected thread errors: {unexpected_errors}"
    assert fake.uaf_errors == [], f"Detected UAF errors: {fake.uaf_errors}"


# ============================================================================
# 6. [P1-KERN-01] Non-CP (DP8) multi-request fp8_mqa_logits BLOCK_Q=4 guard
# ============================================================================


@pytest.mark.parametrize(
    "q_lens,aligned_hint,cp_plan,expect_dense",
    [
        # Single-request non-CP (even unaligned q=17) -> dense safe!
        ([17], False, None, True),
        # Multi-request non-CP with all q_i % 4 == 0 -> dense safe!
        ([128, 64], True, None, True),
        # Multi-request non-CP with q_0=129 (not % 4) via CPU hint -> paged fallback!
        ([129, 64], False, None, False),
        # Multi-request non-CP with q_1=37 (not % 4) WITHOUT CPU hint -> GPU check fallback!
        ([128, 37], None, None, False),
        # Multi-request CP -> always paged fallback!
        ([128, 128], True, object(), False),
    ],
)
def test_p1_kern_01_non_cp_multi_req_block_q_guard(monkeypatch, q_lens, aligned_hint, cp_plan, expect_dense):
    indexer = DeepseekV41IndexInfer(
        layer_idx=19,
        network_config={
            "compress_ratios": [0] * 19 + [1],
            "index_topk": 64,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "rms_norm_eps": 1e-6,
            "index_source_layer_ids": [19],
            "candidate_source_layer_id": 19,
            "candidate_topk_blocks": 256,
        },
    )
    total_q = sum(q_lens)
    calls = []

    def _fake_dense(q, keys, w, starts, ends, clean_logits=False, max_seqlen_k=0):
        calls.append(("dense", q.shape[0]))
        return torch.zeros((q.shape[0], max_seqlen_k), dtype=torch.float32)

    def _fake_paged(q, cache, w, ctx, pages, sched, capacity, clean_logits=False):
        calls.append(("paged", q.shape[0]))
        return torch.zeros((q.shape[0], capacity), dtype=torch.float32)

    fake_dg = SimpleNamespace(fp8_mqa_logits=_fake_dense, fp8_paged_mqa_logits=_fake_paged)
    monkeypatch.setattr("lightllm.models.deepseek_v41.layer_infer.indexer.deep_gemm", fake_dg)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.gather_indexer_k",
        lambda *a, **k: torch.zeros((total_q, 132), dtype=torch.uint8),
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.select_indexer_topk_slots",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.select_indexer_candidates",
        lambda *a, **k: None,
    )

    indexer.alloc_tensor = lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device)
    indexer._project_indexer_q = lambda x, ql, st, lw: (
        torch.zeros((total_q, 32, 128), dtype=torch.float8_e4m3fn),
        torch.ones((total_q, 32), dtype=torch.float32),
    )

    b_req = torch.arange(len(q_lens), dtype=torch.int32)
    b_q = torch.tensor(q_lens, dtype=torch.int32)
    b_seq = torch.full((len(q_lens),), 512, dtype=torch.int32)
    tok_to_batch = torch.repeat_interleave(torch.arange(len(q_lens), dtype=torch.int32), b_q)

    def _fake_meta(layer_id, capacity, *, request_pages=False, dense_mqa=False, index_n_heads=32):
        return SimpleNamespace(
            rows_per_chunk=total_q,
            valid_lengths=torch.full((total_q,), 128, dtype=torch.int32),
            context_lengths=torch.full((total_q, 1), 128, dtype=torch.int32),
            page_rows=tok_to_batch if request_pages else None,
            row_page_table=torch.zeros((len(q_lens) if request_pages else total_q, 8), dtype=torch.int32),
            schedulers=(torch.zeros((1, 2), dtype=torch.int32),),
            next_n=1,
        )

    state = SimpleNamespace(
        is_prefill=True,
        max_q_seq_len=max(q_lens),
        max_kv_seq_len=512,
        total_token_num=512 * len(q_lens),
        b_req_idx=b_req,
        b_q_seq_len=b_q,
        b_seq_len=b_seq,
        cp_plan=cp_plan,
        prefill_q_len_mod4_aligned=aligned_hint,
        req_manager=SimpleNamespace(HOLD_REQUEST_ID=99, req_to_token_indexs=torch.zeros((4, 512), dtype=torch.int32)),
        get_compressed_kv_view=lambda _l: SimpleNamespace(indexer_k=torch.zeros((4, 64 * 132), dtype=torch.uint8)),
        get_indexer_metadata=_fake_meta,
    )

    indexer._select_indices(torch.zeros((total_q, 16)), torch.zeros((total_q, 16)), state, SimpleNamespace())
    assert calls == [("dense" if expect_dense else "paged", total_q)]


def test_p1_kern_01_multi_req_dense_rounds_chunk_step_to_block_q(monkeypatch):
    indexer = DeepseekV41IndexInfer(
        layer_idx=19,
        network_config={
            "compress_ratios": [0] * 19 + [1],
            "index_topk": 64,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "rms_norm_eps": 1e-6,
            "index_source_layer_ids": [19],
            "candidate_source_layer_id": 19,
            "candidate_topk_blocks": 256,
        },
    )
    chunk_sizes = []

    def _fake_dense(q, keys, w, starts, ends, clean_logits=False, max_seqlen_k=0):
        chunk_sizes.append(q.shape[0])
        return torch.zeros((q.shape[0], max_seqlen_k), dtype=torch.float32)

    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.deep_gemm",
        SimpleNamespace(fp8_mqa_logits=_fake_dense),
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.gather_indexer_k",
        lambda *a, **k: torch.zeros((32, 132), dtype=torch.uint8),
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.select_indexer_topk_slots",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.select_indexer_candidates",
        lambda *a, **k: None,
    )
    indexer.alloc_tensor = lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device)
    indexer._project_indexer_q = lambda x, ql, st, lw: (
        torch.zeros((24, 32, 128), dtype=torch.float8_e4m3fn),
        torch.ones((24, 32), dtype=torch.float32),
    )
    tok_to_batch = torch.cat([torch.zeros(12, dtype=torch.int32), torch.ones(12, dtype=torch.int32)])
    state = SimpleNamespace(
        is_prefill=True,
        max_q_seq_len=12,
        max_kv_seq_len=512,
        total_token_num=1024,
        b_req_idx=torch.tensor([0, 1], dtype=torch.int32),
        b_q_seq_len=torch.tensor([12, 12], dtype=torch.int32),
        b_seq_len=torch.tensor([512, 512], dtype=torch.int32),
        cp_plan=None,
        prefill_q_len_mod4_aligned=True,
        req_manager=SimpleNamespace(HOLD_REQUEST_ID=99, req_to_token_indexs=torch.zeros((4, 512), dtype=torch.int32)),
        get_compressed_kv_view=lambda _l: SimpleNamespace(indexer_k=torch.zeros((4, 64 * 132), dtype=torch.uint8)),
        # Force an unaligned rows_per_chunk=10 (< 24, 10 % 4 == 2) -> must round down to 8!
        get_indexer_metadata=lambda *_a, **_k: SimpleNamespace(
            rows_per_chunk=10,
            valid_lengths=torch.full((24,), 128, dtype=torch.int32),
            context_lengths=torch.full((24, 1), 128, dtype=torch.int32),
            page_rows=tok_to_batch,
            row_page_table=torch.zeros((2, 8), dtype=torch.int32),
            schedulers=(),
            next_n=1,
        ),
    )
    indexer._select_indices(torch.zeros((24, 16)), torch.zeros((24, 16)), state, SimpleNamespace())
    assert chunk_sizes == [8, 8, 8]


# ============================================================================
# 7. Astra Red-Team Regression Tests (F1, F3, F4, F7, F8, F9, F11)
# ============================================================================


def test_astra_f1_prefill_drops_aborted_or_expired_queued_write_before_rdma_submit():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._aborted_request_ids = {}
    mod.failed_queue = queue.Queue()
    mod.args = SimpleNamespace(pd_detail_log=False)
    submitted = []
    mod.transporter = SimpleNamespace(
        write_blocks_paged=lambda trans_task: submitted.append(trans_task.request_id) or 999,
        remove_remote_agent=lambda peer_name: None,
    )

    # 1) Task aborted after READY arrived (while sitting in write_peer_kv_queue): MUST NOT submit RDMA WRITE.
    t_aborted = _make_pd_task(req_id=501)
    t_aborted.src_page_index = 0
    t_aborted.dst_page_index = 1
    t_aborted.start_trans_time = time.time()
    mod._abort(request_id=501)
    mod._submit_write_group([t_aborted])
    assert submitted == []
    failed1 = mod.failed_queue.get_nowait()
    assert failed1.request_id == 501
    assert failed1.peer_write_quiesced is True

    # 2) Task whose READY-to-submit queue wait already exceeded transfer_time_out_secs: MUST NOT submit RDMA WRITE.
    t_expired = _make_pd_task(req_id=502)
    t_expired.src_page_index = 1
    t_expired.dst_page_index = 2
    t_expired.transfer_time_out_secs = 1
    t_expired.start_trans_time = time.time() - 5.0
    mod._submit_write_group([t_expired])
    assert submitted == []
    failed2 = mod.failed_queue.get_nowait()
    assert failed2.request_id == 502
    assert failed2.peer_write_quiesced is True


def test_astra_f4_and_f9_atomic_quarantine_before_fail_loop_and_nccl_proc_handle():
    mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    mod._page_quarantine_cooldown_sec = 60.0
    mod._quarantine_lock = threading.Lock()
    mod._quarantined_pages = {}
    mod._quarantined_keys = {}
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod.failed_queue = queue.Queue()
    mod.page_index_queue = queue.Queue()

    # F9: Timeout in _check_tasks_time_out publishes quarantine ATOMICALLY before fail_loop runs.
    t_timeout = _make_pd_task(req_id=601)
    t_timeout.dst_page_index = 7
    t_timeout._ready_sent = True
    t_timeout._write_done_received = False
    t_timeout.transfer_time_out_secs = 1
    t_timeout.start_trans_time = time.time() - 5.0
    t_timeout.shared_time_out_mark = decode_trans_mod._SharedTimeOutMark()
    mod.waiting_dict[t_timeout.get_key()] = t_timeout

    mod._check_tasks_time_out()
    # fail_loop has NOT popped from failed_queue yet, yet page 7 is ALREADY quarantined!
    assert mod.page_index_queue.empty()
    assert 7 in mod._quarantined_pages
    # Late DONE arrives BEFORE fail_loop runs -> immediately consumes quarantine and recycles page 7!
    assert mod._release_quarantined_page_for_key(t_timeout.get_key()) is True
    assert mod.page_index_queue.get_nowait() == 7
    # When fail_loop later processes the task, _quarantine_or_recycle_page is a no-op (no double recycle!).
    queued_failed = mod.failed_queue.get_nowait()
    mod._quarantine_or_recycle_page(queued_failed)
    assert mod.page_index_queue.empty()

    # F4: Local NCCL xfer_handle still in PROC state MUST stay quarantined until status != PROC.
    class _FakeNcclHandle:
        def __init__(self):
            self.status = "PROC"

        def check_status(self):
            return self.status

    h = _FakeNcclHandle()
    t_nccl = _make_pd_task(req_id=602)
    t_nccl.dst_page_index = 9
    t_nccl._ready_sent = True
    t_nccl.xfer_handle = h
    mod._quarantine_or_recycle_page(t_nccl)
    assert mod.page_index_queue.empty()
    assert mod._drain_quarantined_pages(time.monotonic() + 1000.0) == []
    assert mod._release_quarantined_page_for_key(t_nccl.get_key()) is False
    # Once NCCL recv finishes (DONE/ERR), drain releases page 9.
    h.status = "ERR"
    assert mod._drain_quarantined_pages(time.monotonic()) == [9]
    assert mod.page_index_queue.get_nowait() == 9


def test_astra_f7_f8_f11_nixl_release_failure_partial_cleanup_and_shutdown():
    fake = _FakeNixlAgent()
    fake.deregistered = 0
    fake.deregister_memory = lambda _desc: setattr(fake, "deregistered", fake.deregistered + 1)
    t = _make_fake_transporter(fake)
    task = _make_pd_task(req_id=701)
    task.decode_agent_metadata = b"decode_0"
    task.src_page_index = 0
    task.dst_page_index = 0

    # F7: If release_xfer_handle raises, keep handle mapping + inflight_xfers elevated and mark peer stale!
    h1 = t.write_blocks_paged(task)
    orig_release = fake.release_xfer_handle

    def _fail_release(handle):
        raise RuntimeError("native release failed")

    fake.release_xfer_handle = _fail_release
    with pytest.raises(RuntimeError, match="native release failed"):
        t.release_xfer_handle(h1)
    agent = t.remote_agents["decode_0"]
    assert agent.stale is True
    assert agent.inflight_xfers == 1
    assert h1 in t._handle_to_agent
    assert fake.release_dlist_count == 0
    assert fake.remove_count == 0

    # F11: If remove_remote_agent fails during finalization, stale entry stays until cleanup succeeds!
    fake.release_xfer_handle = orig_release
    orig_remove = fake.remove_remote_agent

    def _fail_remove(_name):
        raise RuntimeError("transient remove error")

    fake.remove_remote_agent = _fail_remove
    t.release_xfer_handle(h1)
    assert agent.inflight_xfers == 0
    assert "decode_0" in t.remote_agents
    assert agent.stale is True
    # Reconnect retries cleanup and fails while native remove still fails.
    with pytest.raises(RuntimeError, match="cleanup incomplete"):
        t.write_blocks_paged(task)
    # Once native remove recovers, reconnect finishes cleanup and adds fresh agent cleanly!
    fake.remove_remote_agent = orig_remove
    h2 = t.write_blocks_paged(task)
    assert fake.remove_count == 1
    assert fake.add_count == 2
    assert t.remote_agents["decode_0"].inflight_xfers == 1

    # F8: shutdown() sets _closing, rejects new work, and does NOT deregister local memory while h2 is active.
    t.shutdown(drain_timeout_sec=0.05)
    assert t._closing is True
    assert fake.deregistered == 0
    with pytest.raises(RuntimeError, match="shutting down"):
        t.write_blocks_paged(task)
    t.release_xfer_handle(h2)
    t.shutdown(drain_timeout_sec=0.05)
    assert fake.deregistered == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for decode CUDA graph capture test")
def test_astra_f3_decode_indexer_multi_row_cuda_graph_capture_has_no_host_sync(monkeypatch):
    # Verify multi-row Decode _select_indices NEVER reads a GPU scalar (.item()) during CUDA Graph capture.
    indexer = DeepseekV41IndexInfer(
        layer_idx=19,
        network_config={
            "compress_ratios": [0] * 19 + [1],
            "index_topk": 64,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "rms_norm_eps": 1e-6,
            "index_source_layer_ids": [19],
            "candidate_source_layer_id": 19,
            "candidate_topk_blocks": 256,
        },
    )
    bs = 4
    q_buf = torch.zeros((bs, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    w_buf = torch.ones((bs, 32), dtype=torch.float32, device="cuda")
    logits_buf = torch.zeros((bs, 256), dtype=torch.float32, device="cuda")

    fake_dg = SimpleNamespace(
        fp8_paged_mqa_logits=lambda *a, **k: logits_buf,
        fp8_mqa_logits=lambda *a, **k: (_ for _ in ()).throw(AssertionError("Decode must never call dense MQA")),
    )
    monkeypatch.setattr("lightllm.models.deepseek_v41.layer_infer.indexer.deep_gemm", fake_dg)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.select_indexer_topk_slots",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.indexer.select_indexer_candidates",
        lambda *a, **k: None,
    )
    indexer.alloc_tensor = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)
    indexer._project_indexer_q = lambda x, ql, st, lw: (q_buf, w_buf)

    meta = SimpleNamespace(
        rows_per_chunk=bs,
        valid_lengths=torch.full((bs,), 128, dtype=torch.int32, device="cuda"),
        context_lengths=torch.full((bs, 1), 128, dtype=torch.int32, device="cuda"),
        page_rows=None,
        row_page_table=torch.zeros((bs, 4), dtype=torch.int32, device="cuda"),
        schedulers=(torch.zeros((1, 2), dtype=torch.int32, device="cuda"),),
        next_n=1,
    )
    state = SimpleNamespace(
        is_prefill=False,
        max_q_seq_len=1,
        max_kv_seq_len=256,
        total_token_num=1024,
        b_req_idx=torch.arange(bs, dtype=torch.int32, device="cuda"),
        b_q_seq_len=torch.ones((bs,), dtype=torch.int32, device="cuda"),
        b_seq_len=torch.full((bs,), 256, dtype=torch.int32, device="cuda"),
        cp_plan=None,
        prefill_q_len_mod4_aligned=None,
        req_manager=SimpleNamespace(HOLD_REQUEST_ID=99),
        get_compressed_kv_view=lambda _l: SimpleNamespace(
            indexer_k=torch.zeros((4, 64 * 132), dtype=torch.uint8, device="cuda")
        ),
        get_indexer_metadata=lambda *_a, **_k: meta,
    )
    x = torch.zeros((bs, 16), device="cuda")
    ql = torch.zeros((bs, 16), device="cuda")

    # Warmup then real CUDA Graph capture! If .item() were called on b_q_seq_len, CUDA graph capture raises!
    indexer._select_indices(x, ql, state, SimpleNamespace())
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.cuda.graph(g):
            out_slots, out_lens = indexer._select_indices(x, ql, state, SimpleNamespace())
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    assert out_slots.shape == (bs, 1, 64)
    assert out_lens.shape == (bs,)


# ============================================================================
# 8. Astra Round-2 Red-Team Regression Tests (R2-1 .. R2-8)
# ============================================================================


def test_astra_r2_1_and_r2_5_unresolved_submit_and_deferred_prefill_release():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    t.nixl_agent.transfer = lambda _h: (_ for _ in ()).throw(RuntimeError("rdma transfer error"))
    orig_release = fake.release_xfer_handle
    fail_release = {"flag": True}

    def _maybe_fail_release(handle):
        if fail_release["flag"]:
            raise RuntimeError("native handle busy")
        return orig_release(handle)

    fake.release_xfer_handle = _maybe_fail_release

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._aborted_request_ids = {}
    mod.failed_queue = queue.Queue()
    mod.task_out_queue = queue.Queue()
    mod.page_index_queue = queue.Queue()
    mod.args = SimpleNamespace(pd_detail_log=False)
    mod.transporter = t
    sent_errors = []
    t.send_error_info_to_decode_node = lambda trans_task: sent_errors.append(
        (trans_task.get_key(), trans_task.peer_write_quiesced)
    )

    t1 = _make_pd_task(req_id=801, start=0, end=64)
    t2 = _make_pd_task(req_id=801, start=64, end=128)
    for idx, task in enumerate((t1, t2)):
        task.decode_agent_metadata = b"decode_0"
        task.src_page_index = 10 + idx
        task.dst_page_index = 20 + idx

    # R2-1: transfer() and cleanup release both raise -> UnresolvedXferSubmissionError attaches handle!
    mod._submit_write_group([t1, t2])
    f1 = mod.failed_queue.get_nowait()
    f2 = mod.failed_queue.get_nowait()
    assert f1.xfer_handle is not None and f2.xfer_handle is f1.xfer_handle
    assert f1.peer_write_quiesced is False and f2.peer_write_quiesced is False

    # R2-5: _process_fail_task catches release failure (no crash!), keeps pages withheld, sends quiesced=False.
    mod._process_fail_task(f1)
    mod._process_fail_task(f2)
    assert mod.page_index_queue.empty()
    assert all(q is False for _, q in sent_errors)
    assert len(mod._deferred_handle_cleanups) == 1

    # While release still fails, drain keeps pages withheld.
    assert mod._drain_deferred_handle_cleanups() == 0
    assert mod.page_index_queue.empty()

    # Once native release succeeds, drain recycles BOTH source pages and sends peer_write_quiesced=True for BOTH!
    fail_release["flag"] = False
    sent_errors.clear()
    assert mod._drain_deferred_handle_cleanups() == 1
    recycled = sorted([mod.page_index_queue.get_nowait(), mod.page_index_queue.get_nowait()])
    assert recycled == [10, 11]
    assert sorted(sent_errors) == sorted([(t1.get_key(), True), (t2.get_key(), True)])


def test_astra_r2_2_decode_quarantine_cooldown_positive_and_peer_fence(monkeypatch):
    # Zero or negative quarantine cooldown must be rejected.
    monkeypatch.setenv("LIGHTLLM_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_SEC", "0")
    with pytest.raises(ValueError, match="> 0"):
        decode_trans_mod._parse_page_quarantine_cooldown_sec()
    monkeypatch.setenv("LIGHTLLM_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_SEC", "-5")
    with pytest.raises(ValueError, match="> 0"):
        decode_trans_mod._parse_page_quarantine_cooldown_sec()
    monkeypatch.delenv("LIGHTLLM_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_SEC", raising=False)
    monkeypatch.delenv("LIGHTLLM_PD_PREFILL_TRANSFER_TIMEOUT_SEC", raising=False)
    assert decode_trans_mod._parse_page_quarantine_cooldown_sec() == 96.0

    # On cooldown expiry without ACK, Decode fences the unresponsive peer before recycling.
    fenced = []
    mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    mod._page_quarantine_cooldown_sec = 0.02
    mod._quarantine_require_ack = False
    mod._quarantine_lock = threading.Lock()
    mod._quarantined_pages = {}
    mod._quarantined_keys = {}
    mod.page_index_queue = queue.Queue()
    mod.transporter = SimpleNamespace(
        fence_remote_agent=lambda peer: fenced.append(peer),
        release_inbound_write_ref=lambda _k: None,
    )

    task = _make_pd_task(req_id=802)
    task.prefill_agent_name = "prefill_9"
    task.dst_page_index = 4
    task._ready_sent = True
    task._write_done_received = False
    mod._quarantine_or_recycle_page(task)
    assert mod.page_index_queue.empty()

    # In strict ACK mode, cooldown expiry does NOT recycle without DONE/quiescence ACK.
    mod._quarantine_require_ack = True
    assert mod._drain_quarantined_pages(time.monotonic() + 100.0) == []
    assert fenced == []

    # In default bounded mode, cooldown expiry fences the peer and recovers the page.
    mod._quarantine_require_ack = False
    assert mod._drain_quarantined_pages(time.monotonic() + 100.0) == [4]
    assert fenced == ["prefill_9"]
    assert mod.page_index_queue.get_nowait() == 4


def test_astra_r2_3_nccl_preserves_matched_send_after_ready_abort():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._aborted_request_ids = {}
    mod.failed_queue = queue.Queue()
    mod.args = SimpleNamespace(pd_detail_log=False)
    sent_order = []

    class _FakeNcclTransporter:
        requires_matched_send = True

        def write_blocks_paged(self, trans_task):
            sent_order.append(trans_task.request_id)
            return SimpleNamespace(check_status=lambda: "DONE")

        def remove_remote_agent(self, peer_name):
            return None

    mod.transporter = _FakeNcclTransporter()

    t1 = _make_pd_task(req_id=803)
    t1.src_page_index = 0
    t1.dst_page_index = 0
    t1.start_trans_time = time.time()
    t2 = _make_pd_task(req_id=804)
    t2.src_page_index = 1
    t2.dst_page_index = 1
    t2.start_trans_time = time.time()

    # Abort req 803 after READY was received; NCCL must still emit matched send for 803 before 804!
    mod._abort(request_id=803)
    mod._submit_write_group([t1])
    mod._submit_write_group([t2])
    assert sent_order == [803, 804]
    assert mod.failed_queue.empty()


def test_astra_r2_4_prefill_nccl_proc_source_page_quarantine():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    class _FakeNcclSendHandle:
        def __init__(self):
            self.status = "PROC"

        def check_status(self):
            return self.status

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._aborted_request_ids = {}
    mod.failed_queue = queue.Queue()
    mod.task_out_queue = queue.Queue()
    mod.page_index_queue = queue.Queue()
    mod.args = SimpleNamespace(pd_detail_log=False)
    notifs = []
    mod.transporter = SimpleNamespace(
        requires_matched_send=True,
        release_xfer_handle=lambda _h: None,
        send_error_info_to_decode_node=lambda trans_task: notifs.append(
            (trans_task.get_key(), trans_task.peer_write_quiesced)
        ),
    )

    h = _FakeNcclSendHandle()
    task = _make_pd_task(req_id=805)
    task.src_page_index = 6
    task.xfer_handle = h
    task.error_info = "time out in update_task_status_loop"

    mod._process_fail_task(task)
    # While NCCL send is still PROC, source page 6 is NOT recycled and peer_write_quiesced is False.
    assert mod.page_index_queue.empty()
    assert notifs == [(task.get_key(), False)]
    assert mod._drain_deferred_handle_cleanups() == 0
    assert mod.page_index_queue.empty()

    # Once NCCL send finishes, drain recycles source page 6 and notifies Decode with peer_write_quiesced=True.
    h.status = "DONE"
    notifs.clear()
    assert mod._drain_deferred_handle_cleanups() == 1
    assert mod.page_index_queue.get_nowait() == 6
    assert notifs == [(task.get_key(), True)]


def test_astra_r2_6_decode_shutdown_drains_inbound_write_refs_between_ready_and_done():
    fake = _FakeNixlAgent()
    fake.deregistered = 0
    fake.deregister_memory = lambda _desc: setattr(fake, "deregistered", fake.deregistered + 1)
    t = _make_fake_transporter(fake)

    t.acquire_inbound_write_ref("req_901_0_64_kv")
    # While READY->DONE is in flight, shutdown() must NOT deregister local memory!
    t.shutdown(drain_timeout_sec=0.05)
    assert fake.deregistered == 0
    with pytest.raises(RuntimeError, match="shutting down"):
        t.acquire_inbound_write_ref("req_902_0_64_kv")

    # Once DONE arrives and releases the inbound write ref, shutdown() safely deregisters memory.
    t.release_inbound_write_ref("req_901_0_64_kv")
    t.shutdown(drain_timeout_sec=0.05)
    assert fake.deregistered == 1


def test_astra_r2_7_partial_connect_rollback_failure_retained_as_stale():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    t.pd_page_kind_payload_bytes = {"kv": 1024, "att_state": 256}
    orig_prep = fake.prep_xfer_dlist
    orig_release_dlist = fake.release_dlist_handle
    orig_remove = fake.remove_remote_agent

    prep_calls = {"n": 0}

    def _fail_second_prep(agent_name, descs, mem_type):
        prep_calls["n"] += 1
        if prep_calls["n"] == 2:
            raise RuntimeError("second prep failed")
        return orig_prep(agent_name, descs, mem_type)

    fake.prep_xfer_dlist = _fail_second_prep
    fake.release_dlist_handle = lambda _h: (_ for _ in ()).throw(RuntimeError("rollback dlist failed"))
    fake.remove_remote_agent = lambda _n: (_ for _ in ()).throw(RuntimeError("rollback remove failed"))

    meta = PDAgentMetadata(
        agent_name="peer_partial",
        agent_metadata=b"peer_partial",
        num_pages=4,
        page_reg_desc=pickle.dumps(
            {
                "memory": b"mem",
                "pd_page_kind_payload_bytes": {"kv": 1024, "att_state": 256},
            }
        ),
    )

    with pytest.raises(RuntimeError, match="second prep failed"):
        t.connect_add_remote_agent(meta)

    # Surviving native agent & kv dlist handle must be tracked as stale rather than leaked!
    assert "peer_partial" in t.remote_agents
    stale = t.remote_agents["peer_partial"]
    assert stale.stale is True
    assert stale.native_removed is False
    assert stale.page_xfer_handles is not None and "kv" in stale.page_xfer_handles

    # Once native cleanup recovers, reconnect cleans up stale state and succeeds.
    fake.prep_xfer_dlist = orig_prep
    fake.release_dlist_handle = orig_release_dlist
    fake.remove_remote_agent = orig_remove
    t.connect_add_remote_agent(meta)
    assert t.remote_agents["peer_partial"].stale is False
    assert fake.remove_count == 1
    assert fake.release_dlist_count == 1


def test_astra_r2_8_atomic_lock_non_owner_release_does_not_unlock_live_holder():
    lock_name = f"p0_test_r2_8_{os.getpid()}_{int(time.time() * 1e6)}"
    lock = AtomicShmLock(lock_name, timeout_sec=0.15)
    ctx = mp.get_context("fork")
    acquired = ctx.Event()
    allow_exit = ctx.Event()

    def _holder():
        child_lock = AtomicShmLock(lock_name, timeout_sec=1.0)
        with child_lock:
            acquired.set()
            allow_exit.wait(timeout=5.0)

    proc = ctx.Process(target=_holder)
    proc.start()
    try:
        assert acquired.wait(timeout=3.0)
        # Non-owner release from parent MUST NOT unlock child's held lock!
        lock.release()
        with pytest.raises(AtomicShmLockDeadlockError, match="timed out"):
            with lock:
                pass
        allow_exit.set()
        proc.join(timeout=3.0)
        assert proc.exitcode == 0
        # After real owner exits cleanly, parent can acquire normally.
        with lock:
            pass
    finally:
        allow_exit.set()
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
        try:
            lock.shm.close()
        except Exception:
            pass
        try:
            lock.shm.unlink()
        except FileNotFoundError:
            pass
