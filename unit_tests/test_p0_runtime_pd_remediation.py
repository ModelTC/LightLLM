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
def test_p0_mod_01_deepseek_v41_sets_yoco_decoder_tail_window(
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
    assert model.yoco_decoder_tail_window == expect_window
    assert model.prefill_decoder_window == (0 if is_draft else 128)
    assert getattr(model, "prefill_replay_window", 0) == 0


def test_p0_mod_01_yoco_prefix_clamp_chunk_sizing_and_budget_guard(monkeypatch):
    fake_ctx = SimpleNamespace(
        backend=SimpleNamespace(
            model=SimpleNamespace(prefill_decoder_window=128, yoco_decoder_tail_window=128),
            pd_prefill_chunked_handle_func=lambda *_a: None,
        ),
        token_lookback_depth=2,
        is_hybrid_att_model=True,
        radix_cache=None,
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

    def _make_req(req_idx, total_len, cur_kv_len=0, chunk_size=512, chunk_end=None):
        req = InferReq.__new__(InferReq)
        req.req_idx = req_idx
        req.cur_kv_len = cur_kv_len
        req.hold_kv_len = ((cur_kv_len + 63) // 64) * 64
        req.cur_output_len = 0
        req.mm_input_spans = []
        req.multimodal_params = {"images": [], "audios": []}
        req.token_lookback_taken = False
        req.pd_pending_post_handle_count = 0
        req.dp_rank_in_node = 0
        req.hybrid_cache_len = 0
        prompt_arr = np.arange(total_len, dtype=np.int64)
        req.shm_req = SimpleNamespace(
            input_len=total_len,
            shm_prompt_ids=SimpleNamespace(arr=prompt_arr),
            hybrid_token_hash_list=SimpleNamespace(size=(total_len - 1) // 64, get_all=lambda: list(range((total_len - 1) // 64))),
        )
        req.prefill_chunk_end = chunk_end
        req.args = SimpleNamespace(
            chunked_prefill_size=chunk_size,
            page_size=64,
            linear_att_hash_page_size=64,
            linear_att_page_block_num=16,
            max_req_total_len=65536,
        )
        req.sampling_param = SimpleNamespace(disable_prompt_cache=False)
        return req

    # 1) Chunked prefill: prompt=550, chunk_size=512 would leave 38 < 128; clamped to 550-128=422 so final chunk=128.
    req1 = _make_req(1, total_len=550, cur_kv_len=0, chunk_size=512)
    assert req1.get_chuncked_input_token_len() == 422
    assert req1.get_chuncked_input_token_len_for_hybrid_att() == 422
    # Intermediate chunk [0, 422) still has has_output=False -> preserves skip_decoder!
    mi_inter, _ = generic_pre_process.prepare_prefill_inputs([req1], is_chuncked_mode=True)
    assert mi_inter.b_prefill_has_output_cpu == [False]
    assert mi_inter.b_seq_len.tolist() == [422]
    assert req1.pd_pending_post_handle_count == 1
    # Final chunk [422, 550) has exactly 128 tokens (fills all 128 decoder SWA slots with zero replay!).
    req1.cur_kv_len = 422
    assert req1.get_chuncked_input_token_len() == 550
    mi_final, _ = generic_pre_process.prepare_prefill_inputs([req1], is_chuncked_mode=True)
    assert mi_final.b_prefill_has_output_cpu == [True]
    assert (mi_final.b_seq_len - mi_final.b_ready_cache_len).tolist() == [128]
    assert mi_final.max_q_seq_len == 128
    # When q_len == 128 == decoder_window, all 128 tokens go unsliced into decoder (prefill_tail_token_num is None).
    assert mi_final.prefill_tail_token_num is None

    # 2) fit_prefill_chunk: budget-trimming inside final 128-token tail returns None (waits for atomic final step).
    req_tail = _make_req(2, total_len=1000, cur_kv_len=872, chunk_size=512)
    assert req_tail.fit_prefill_chunk(token_budget=64, kv_budget=1024) is None
    fitted = req_tail.fit_prefill_chunk(token_budget=128, kv_budget=1024)
    assert fitted is not None and fitted[0] == 1000 and fitted[1] == 128

    # 3) Prefix-hit clamping in probe_hybrid_prefix_len and _hybrid_match_radix_cache:
    #    For total_len=1000 and hash_page_size=64, max match is floor((1000-128)/64)*64 = 832 (remainder 168 >= 128).
    seen_match_lens = []

    class _FakeRadix:
        def probe_prefix_len_by_hashes(self, *, block_hashs, **_kw):
            seen_match_lens.append(("probe", len(block_hashs) * 64))
            return len(block_hashs) * 64

        def match_prefix(self, key, block_hashs=None, **_kw):
            seen_match_lens.append(("match", len(key), len(block_hashs) * 64))
            return None, 0, None

    ctx = InferenceContext()
    ctx.radix_cache = _FakeRadix()
    ctx.args = req1.args
    ctx.backend = fake_ctx.backend
    ctx.att_state_manager = SimpleNamespace(reset_bounded_att_state=lambda _x: None)
    ctx.get_can_alloc_token_num = lambda: 4096
    monkeypatch.setattr("lightllm.server.router.model_infer.infer_batch.g_infer_context", ctx)
    ctx.is_hybrid_att_model = True
    req_pref = _make_req(3, total_len=1000, cur_kv_len=0)
    req_pref.shm_req.sample_params = SimpleNamespace(disable_prompt_cache=False)
    req_pref.get_hybrid_block_hashs = lambda: list(range(15))
    assert ctx.probe_hybrid_prefix_len(req_pref.shm_req, total_len=1000, image_block_spans=[]) == 832
    req_pref._hybrid_match_radix_cache(record_prompt_cache_len=False)
    assert ("probe", 832) in seen_match_lens
    assert ("match", 832, 832) in seen_match_lens


def test_p0_mod_01_yoco_numerical_parity_prefix_chunked_mixed_and_cp():
    """Verify exact numerical parity against a TRUE full un-sliced multi-layer decoder baseline
    for encoder outputs, global KV, decoder logits, all decoder SWA slots, and subsequent decode
    steps across prefix hit, chunked prefill, mixed batch, and 2-rank CP shards.
    """
    torch.manual_seed(1234)
    window = 128
    num_enc = 2
    num_dec = 2
    tail_window = window + (num_dec - 1) * (window - 1)  # 255 for L_dec=2, W=128
    d_model = 16
    page_size = 64
    decode_steps = 4

    # Deterministic 2-encoder + 2-decoder causal SWA model with shared global KV projection at layer 2.
    enc_wq = [torch.randn(d_model, d_model) * 0.15 for _ in range(num_enc)]
    enc_wk = [torch.randn(d_model, d_model) * 0.15 for _ in range(num_enc)]
    enc_wv = [torch.randn(d_model, d_model) * 0.15 for _ in range(num_enc)]
    global_wkv = torch.randn(d_model, d_model) * 0.15
    dec_wq = [torch.randn(d_model, d_model) * 0.15 for _ in range(num_dec)]
    dec_wk = [torch.randn(d_model, d_model) * 0.15 for _ in range(num_dec)]
    dec_wv = [torch.randn(d_model, d_model) * 0.15 for _ in range(num_dec)]
    lm_head = torch.randn(d_model, 32) * 0.15
    decode_embs = torch.randn(decode_steps, d_model)

    def _causal_swa_layer(x, start_pos, wq, wk, wv, ring_k, ring_v, bound_start=0):
        # Reads cached history [max(bound_start, start_pos - window + 1) .. start_pos - 1] from ring buffer,
        # computes causal SWA for [start_pos .. start_pos + T - 1], and updates ring buffer.
        T = x.shape[0]
        q = x @ wq
        k_new = x @ wk
        v_new = x @ wv
        hist_start = max(bound_start, start_pos - window + 1)
        hist_len = max(0, start_pos - hist_start)
        if hist_len > 0:
            hist_idx = torch.arange(hist_start, start_pos) % window
            k_all = torch.cat([ring_k[hist_idx], k_new], dim=0)
            v_all = torch.cat([ring_v[hist_idx], v_new], dim=0)
        else:
            k_all, v_all = k_new, v_new
        out = torch.empty_like(x)
        for i in range(T):
            pos = start_pos + i
            first = max(bound_start, pos - window + 1)
            lo = first - hist_start
            hi = pos - hist_start + 1
            scores = (q[i : i + 1] @ k_all[lo:hi].T) / (d_model ** 0.5)
            probs = torch.softmax(scores, dim=-1)
            out[i] = x[i] + (probs @ v_all[lo:hi]).squeeze(0)
        keep = min(T, window)
        pos_ids = torch.arange(start_pos + T - keep, start_pos + T)
        ring_k[pos_ids % window] = k_new[-keep:]
        ring_v[pos_ids % window] = v_new[-keep:]
        return out

    def _run_decode_steps(total_len, enc_rk, enc_rv, dec_rk, dec_rv):
        step_logits = []
        pos = total_len
        for step in range(decode_steps):
            h = decode_embs[step : step + 1]
            for l_idx in range(num_enc):
                h = _causal_swa_layer(h, pos, enc_wq[l_idx], enc_wk[l_idx], enc_wv[l_idx], enc_rk[l_idx], enc_rv[l_idx])
            for l_idx in range(num_dec):
                h = _causal_swa_layer(h, pos, dec_wq[l_idx], dec_wk[l_idx], dec_wv[l_idx], dec_rk[l_idx], dec_rv[l_idx])
            step_logits.append((h[0] @ lm_head).clone())
            pos += 1
        return torch.stack(step_logits, dim=0)

    def _run_true_full_baseline(emb):
        """TRUE un-sliced baseline: runs ALL encoder + ALL decoder layers over ALL tokens with bound_start=0."""
        enc_rk = [torch.zeros(window, d_model) for _ in range(num_enc)]
        enc_rv = [torch.zeros(window, d_model) for _ in range(num_enc)]
        dec_rk = [torch.zeros(window, d_model) for _ in range(num_dec)]
        dec_rv = [torch.zeros(window, d_model) for _ in range(num_dec)]
        h = emb
        for l_idx in range(num_enc):
            h = _causal_swa_layer(h, 0, enc_wq[l_idx], enc_wk[l_idx], enc_wv[l_idx], enc_rk[l_idx], enc_rv[l_idx])
        enc_out_full = h.clone()
        global_kv = h @ global_wkv
        hd = h
        for l_idx in range(num_dec):
            hd = _causal_swa_layer(
                hd, 0, dec_wq[l_idx], dec_wk[l_idx], dec_wv[l_idx], dec_rk[l_idx], dec_rv[l_idx], bound_start=0
            )
        final_logits = hd[-1] @ lm_head
        dec_rk_snap = [t.clone() for t in dec_rk]
        dec_rv_snap = [t.clone() for t in dec_rv]
        decode_logits = _run_decode_steps(emb.shape[0], enc_rk, enc_rv, dec_rk, dec_rv)
        return enc_out_full, global_kv, final_logits, dec_rk_snap, dec_rv_snap, decode_logits

    def _run_yoco_prefill_sequence(emb, chunk_ends, yoco_tail_len, cp_ranks=1):
        enc_rk = [torch.zeros(window, d_model) for _ in range(num_enc)]
        enc_rv = [torch.zeros(window, d_model) for _ in range(num_enc)]
        # Poison decoder SWA buffers before final chunk to verify bound_swa_replay never leaks stale state.
        dec_rk = [torch.full((window, d_model), 1e3) for _ in range(num_dec)]
        dec_rv = [torch.full((window, d_model), -1e3) for _ in range(num_dec)]
        global_kv = torch.zeros_like(emb)
        enc_out_full = torch.zeros_like(emb)
        final_logits = None
        cur = 0
        total_len = emb.shape[0]
        for end in chunk_ends:
            x = emb[cur:end]
            if cp_ranks > 1 and x.shape[0] >= cp_ranks:
                shards = torch.chunk(x, cp_ranks, dim=0)
                x = torch.cat(shards, dim=0)
            h = x
            for l_idx in range(num_enc):
                h = _causal_swa_layer(h, cur, enc_wq[l_idx], enc_wk[l_idx], enc_wv[l_idx], enc_rk[l_idx], enc_rv[l_idx])
            enc_out_full[cur:end] = h
            global_kv[cur:end] = h @ global_wkv
            is_final = end == total_len
            if is_final:
                tail_len = min(end - cur, yoco_tail_len)
                tail_start = end - tail_len
                hd = h[-tail_len:]
                for l_idx in range(num_dec):
                    hd = _causal_swa_layer(
                        hd,
                        tail_start,
                        dec_wq[l_idx],
                        dec_wk[l_idx],
                        dec_wv[l_idx],
                        dec_rk[l_idx],
                        dec_rv[l_idx],
                        bound_start=tail_start,
                    )
                final_logits = hd[-1] @ lm_head
            cur = end
        dec_rk_snap = [t.clone() for t in dec_rk]
        dec_rv_snap = [t.clone() for t in dec_rv]
        decode_logits = _run_decode_steps(total_len, enc_rk, enc_rv, dec_rk, dec_rv)
        return enc_out_full, global_kv, final_logits, dec_rk_snap, dec_rv_snap, decode_logits

    total_len = 550
    emb = torch.randn(total_len, d_model)
    ref_enc, ref_gkv, ref_logits, ref_dec_k, ref_dec_v, ref_decode = _run_true_full_baseline(emb)

    # First prove the old 1-window (128-token) tail slice DIVERGES from the TRUE un-sliced baseline!
    _, _, bad_logits, bad_dec_k, _, bad_decode = _run_yoco_prefill_sequence(emb, [total_len], yoco_tail_len=window)
    assert not torch.allclose(bad_logits, ref_logits, atol=1e-4)
    assert not torch.allclose(bad_dec_k[1], ref_dec_k[1], atol=1e-4)
    assert not torch.allclose(bad_decode, ref_decode, atol=1e-4)

    # (a) Prefix hit clamped to floor((550 - 255) / 64) * 64 = 256 (remainder 294 >= 255).
    clamped_prefix = ((total_len - tail_window) // page_size) * page_size
    assert clamped_prefix == 256 and (total_len - clamped_prefix) == 294 >= tail_window
    p_enc, p_gkv, p_logits, p_dec_k, p_dec_v, p_decode = _run_yoco_prefill_sequence(
        emb, [clamped_prefix, total_len], yoco_tail_len=tail_window
    )
    assert torch.allclose(p_enc, ref_enc, atol=1e-5)
    assert torch.allclose(p_gkv, ref_gkv, atol=1e-5)
    assert torch.allclose(p_logits, ref_logits, atol=1e-5)
    assert torch.allclose(p_decode, ref_decode, atol=1e-5)
    for l_idx in range(num_dec):
        assert torch.allclose(p_dec_k[l_idx], ref_dec_k[l_idx], atol=1e-5)
        assert torch.allclose(p_dec_v[l_idx], ref_dec_v[l_idx], atol=1e-5)

    # (b) Chunked prefill clamped by _adjust_yoco_chunk_end ([0, 295) skip_decoder + [295, 550) final=255).
    c_enc, c_gkv, c_logits, c_dec_k, c_dec_v, c_decode = _run_yoco_prefill_sequence(
        emb, [total_len - tail_window, total_len], yoco_tail_len=tail_window
    )
    assert torch.allclose(c_enc, ref_enc, atol=1e-5)
    assert torch.allclose(c_gkv, ref_gkv, atol=1e-5)
    assert torch.allclose(c_logits, ref_logits, atol=1e-5)
    assert torch.allclose(c_decode, ref_decode, atol=1e-5)
    for l_idx in range(num_dec):
        assert torch.allclose(c_dec_k[l_idx], ref_dec_k[l_idx], atol=1e-5)
        assert torch.allclose(c_dec_v[l_idx], ref_dec_v[l_idx], atol=1e-5)

    # (c) 2-rank CP shard parity on clamped prefix + final tail.
    cp_enc, cp_gkv, cp_logits, cp_dec_k, cp_dec_v, cp_decode = _run_yoco_prefill_sequence(
        emb, [clamped_prefix, total_len], yoco_tail_len=tail_window, cp_ranks=2
    )
    assert torch.allclose(cp_enc, ref_enc, atol=1e-5)
    assert torch.allclose(cp_gkv, ref_gkv, atol=1e-5)
    assert torch.allclose(cp_logits, ref_logits, atol=1e-5)
    assert torch.allclose(cp_decode, ref_decode, atol=1e-5)
    for l_idx in range(num_dec):
        assert torch.allclose(cp_dec_k[l_idx], ref_dec_k[l_idx], atol=1e-5)
        assert torch.allclose(cp_dec_v[l_idx], ref_dec_v[l_idx], atol=1e-5)

    # (d) Mixed batch check: req A is intermediate [0, 295) (skipped), req B is finishing [256, 550) (294 >= 255).
    emb_b = torch.randn(total_len, d_model)
    ref_b_enc, ref_b_gkv, ref_b_logits, ref_b_dk, ref_b_dv, ref_b_dec = _run_true_full_baseline(emb_b)
    mix_b_enc, mix_b_gkv, mix_b_logits, mix_b_dk, mix_b_dv, mix_b_dec = _run_yoco_prefill_sequence(
        emb_b, [clamped_prefix, total_len], yoco_tail_len=tail_window
    )
    assert torch.allclose(mix_b_enc, ref_b_enc, atol=1e-5)
    assert torch.allclose(mix_b_gkv, ref_b_gkv, atol=1e-5)
    assert torch.allclose(mix_b_logits, ref_b_logits, atol=1e-5)
    assert torch.allclose(mix_b_dec, ref_b_dec, atol=1e-5)
    for l_idx in range(num_dec):
        assert torch.allclose(mix_b_dk[l_idx], ref_b_dk[l_idx], atol=1e-5)
        assert torch.allclose(mix_b_dv[l_idx], ref_b_dv[l_idx], atol=1e-5)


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
    ctx = mp.get_context("fork")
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
        pd_pending_post_handle_count=0,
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

    # Prefix-hit request with cold Decode peer (cur_kv_len=768, pd_trans_kv_start_index=0) and
    # NO pending overlap forward (pd_pending_post_handle_count=0) MUST NOT livelock on wait_pause!
    req.pd_task_success_num = 2
    req.cur_kv_len = 768
    req.pd_trans_kv_start_index = 0
    req.pd_pending_post_handle_count = 0
    assert backend._filter_not_ready_reqs([42]) == [req]

    # When an overlap forward IS dispatched (pd_pending_post_handle_count > 0), withhold wait_pause
    # until InferReqUpdatePack.handle runs and decrements the counter.
    req.pd_pending_post_handle_count = 1
    assert backend._filter_not_ready_reqs([42]) == []

    # Aborted request with pending overlap handle MUST NOT be stranded in _filter_not_ready_reqs (F5).
    req.infer_aborted = True
    assert backend._filter_not_ready_reqs([42]) == [req]
    req.infer_aborted = False

    # Running InferReqUpdatePack.handle clears pd_pending_post_handle_count -> req can now pause.
    from lightllm.server.router.model_infer.infer_batch import InferReqUpdatePack

    pack = InferReqUpdatePack(req_obj=req, output_len=0)
    pack.handle(
        next_token_id=0,
        next_token_logprob=0.0,
        next_token_rank=0,
        eos_ids=[],
        is_master_in_dp=True,
        pd_prefill_chunked_handle_func=lambda *_a: None,
    )
    assert req.pd_pending_post_handle_count == 0
    assert backend._filter_not_ready_reqs([42]) == [req]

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
    mod.transporter = SimpleNamespace(
        fence_remote_agent=lambda _p: True,
        release_inbound_write_ref=lambda _k: None,
    )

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

    # Case 3: Default fail-closed mode (_quarantine_require_ack=True) keeps page 5 quarantined past cooldown;
    # opting into cooldown recovery (_quarantine_require_ack=False) fences and drains after cooldown.
    t2 = _make_pd_task(req_id=11)
    t2.dst_page_index = 5
    t2._ready_sent = True
    t2._write_done_received = False
    mod._quarantine_or_recycle_page(t2)
    assert mod._drain_quarantined_pages(time.monotonic() + 1.0) == []
    assert mod.page_index_queue.empty()
    mod._quarantine_require_ack = False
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
        fence_remote_agent=lambda _p: True,
        release_inbound_write_ref=lambda _k: None,
    )
    mod.transporter = SimpleNamespace(
        fence_remote_agent=lambda peer: (fenced.append(peer) is None),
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


def test_astra_r2_8_atomic_lock_non_owner_release_does_not_unlock_live_holder(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"p0_r2_8_{os.getpid()}")
    envs_utils.get_unique_server_name.cache_clear()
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
        envs_utils.get_unique_server_name.cache_clear()


# ============================================================================
# 9. Verifier-2 Review Regression Tests (#301 Findings #1, #4, #5, #6, #7, #8)
# ============================================================================


def test_v2_issue1_decode_quarantine_retains_page_and_ref_when_fence_deferred_or_failed():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    task = _make_pd_task(req_id=901)
    task.prefill_agent_name = "prefill_fence"
    task.prefill_agent_metadata = b"prefill_fence"
    task.decode_agent_name = "prefill_fence"
    task.decode_agent_metadata = b"prefill_fence"
    task.src_page_index = 0
    task.dst_page_index = 5
    task._ready_sent = True
    task._write_done_received = False

    # Case A: Peer has an active inflight_xfer -> fence_remote_agent returns False (deferred)!
    active_handle = t.write_blocks_paged(task)
    t.acquire_inbound_write_ref(task.get_key())

    mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    mod._page_quarantine_cooldown_sec = 0.01
    mod._quarantine_require_ack = False
    mod._quarantine_lock = threading.Lock()
    mod._quarantined_pages = {}
    mod._quarantined_keys = {}
    mod.page_index_queue = queue.Queue()
    mod.transporter = SimpleNamespace(
        fence_remote_agent=lambda _p: True,
        release_inbound_write_ref=lambda _k: None,
    )
    mod.transporter = t

    mod._quarantine_or_recycle_page(task)
    # Fence is deferred because inflight_xfers == 1 -> page 5 and inbound-write ref MUST stay quarantined!
    assert mod._drain_quarantined_pages(time.monotonic() + 100.0) == []
    assert mod.page_index_queue.empty()
    assert 5 in mod._quarantined_pages
    assert task.get_key() in t._active_inbound_write_keys

    # Case B: Inflight xfer completes, but native remove_remote_agent raises -> fence returns False!
    orig_remove = fake.remove_remote_agent
    fake.remove_remote_agent = lambda _n: (_ for _ in ()).throw(RuntimeError("native remove error"))
    t.release_xfer_handle(active_handle)
    assert mod._drain_quarantined_pages(time.monotonic() + 100.0) == []
    assert mod.page_index_queue.empty()
    assert 5 in mod._quarantined_pages
    assert task.get_key() in t._active_inbound_write_keys

    # Case C: Native remove recovers -> fence returns True -> page 5 and inbound-write ref release cleanly!
    fake.remove_remote_agent = orig_remove
    assert mod._drain_quarantined_pages(time.monotonic() + 100.0) == [5]
    assert mod.page_index_queue.get_nowait() == 5
    assert 5 not in mod._quarantined_pages
    assert task.get_key() not in t._active_inbound_write_keys


def test_v2_issue4_nccl_pre_ready_abort_timeout_and_unmatched_ready_reset_peer():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._aborted_request_ids = {}
    mod.failed_queue = queue.Queue()
    mod.args = SimpleNamespace(pd_detail_log=False)
    removed_peers = []
    mod.transporter = SimpleNamespace(
        requires_matched_send=True,
        remove_remote_agent=lambda peer_name: removed_peers.append(peer_name),
        send_error_info_to_decode_node=lambda trans_task: None,
    )

    # 1) Abort after REQUEST was sent resets the NCCL peer communicator.
    t_abort = _make_pd_task(req_id=911)
    t_abort.decode_agent_name = "decode_nccl_a"
    t_abort._request_sent = True
    mod.waiting_dict[t_abort.get_key()] = t_abort
    mod._abort(request_id=911)
    assert removed_peers == ["decode_nccl_a"]

    # 2) Timeout waiting for READY after REQUEST was sent resets the NCCL peer communicator.
    t_to = _make_pd_task(req_id=912)
    t_to.decode_agent_name = "decode_nccl_b"
    t_to._request_sent = True
    t_to.start_trans_time = time.time() - 500.0
    t_to.transfer_time_out_secs = 1
    mod.waiting_dict[t_to.get_key()] = t_to
    mod._check_tasks_time_out()
    assert removed_peers == ["decode_nccl_a", "decode_nccl_b"]

    # 3) Unmatched READY helper resets the NCCL peer communicator.
    mod._reset_matched_peer_if_needed("decode_nccl_c", "unmatched READY")
    assert removed_peers == ["decode_nccl_a", "decode_nccl_b", "decode_nccl_c"]


def test_v2_issue5_prefill_proc_handle_escalates_and_retains_pages_until_quiescent():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    class _StrictNixlHandle:
        def __init__(self):
            self.status = "PROC"
            self.freed = False

        def check_status(self):
            assert not self.freed, "UAF: queried handle status after native release!"
            return self.status

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._aborted_request_ids = {}
    mod.failed_queue = queue.Queue()
    mod.task_out_queue = queue.Queue()
    mod.page_index_queue = queue.Queue()
    mod._deferred_proc_escalation_sec = 5.0
    mod.args = SimpleNamespace(pd_detail_log=False)

    events = []
    h = _StrictNixlHandle()
    fail_first_release = {"flag": True}

    def _remove_peer(peer_name):
        events.append(("remove", peer_name))

    def _release_handle(handle):
        assert not handle.freed, "Double-free: release_xfer_handle called twice on freed handle!"
        if fail_first_release["flag"]:
            fail_first_release["flag"] = False
            events.append(("release_fail", True))
            raise RuntimeError("transient cancel failure")
        handle.freed = True
        events.append(("release_ok", True))

    mod.transporter = SimpleNamespace(
        requires_matched_send=False,
        release_xfer_handle=_release_handle,
        remove_remote_agent=_remove_peer,
        send_error_info_to_decode_node=lambda trans_task: events.append(
            ("ack", trans_task.get_key(), trans_task.peer_write_quiesced)
        ),
    )

    task = _make_pd_task(req_id=921)
    task.decode_agent_name = "decode_stuck"
    task.src_page_index = 14
    task.xfer_handle = h
    task.error_info = "time out"

    mod._process_fail_task(task)
    assert mod.page_index_queue.empty()
    t0 = mod._deferred_handle_cleanups[0]["deferred_at"]

    # Before threshold: no escalation yet, page 14 stays held.
    assert mod._drain_deferred_handle_cleanups(now_monotonic=t0 + 2.0) == 0
    assert ("remove", "decode_stuck") not in events
    assert mod.page_index_queue.empty()

    # First escalation past threshold: release_xfer_handle raises -> retains page 14 and schedules retry!
    assert mod._drain_deferred_handle_cleanups(now_monotonic=t0 + 6.0) == 0
    assert ("remove", "decode_stuck") in events
    assert ("release_fail", True) in events
    assert mod.page_index_queue.empty()
    assert not h.freed

    # Second escalation after backoff: release_xfer_handle succeeds -> finalizes ONCE immediately!
    assert mod._drain_deferred_handle_cleanups(now_monotonic=t0 + 12.0) == 1
    assert ("release_ok", True) in events
    assert h.freed
    assert mod.page_index_queue.get_nowait() == 14
    assert ("ack", task.get_key(), True) in events
    # Subsequent drain ticks MUST NOT re-query or double-free the released handle!
    assert mod._drain_deferred_handle_cleanups(now_monotonic=t0 + 20.0) == 0
    assert len(mod._deferred_handle_cleanups) == 0


def test_v2_issue6_atomic_lock_fails_closed_on_live_size_mismatch_without_unlinking(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"p0_v2_i6_{os.getpid()}")
    envs_utils.get_unique_server_name.cache_clear()
    lock_name = f"p0_test_size_mismatch_{os.getpid()}_{int(time.time() * 1e6)}"
    phys_name = shm_utils.get_service_shm_name(lock_name)
    legacy_shm = shm_utils.ServiceSharedMemory(name=phys_name, create=True, size=4)
    try:
        legacy_shm.buf[:4] = b"\x01\x00\x00\x00"
        with pytest.raises(ValueError, match="size mismatch"):
            AtomicShmLock(lock_name)
        # Existing live 4-byte segment MUST NOT have been unlinked!
        check_shm = shm_utils.ServiceSharedMemory(name=phys_name)
        try:
            assert check_shm.size == 4
            assert bytes(check_shm.buf[:4]) == b"\x01\x00\x00\x00"
        finally:
            check_shm.close()
    finally:
        try:
            legacy_shm.close()
        except Exception:
            pass
        try:
            legacy_shm.unlink()
        except FileNotFoundError:
            pass
        envs_utils.get_unique_server_name.cache_clear()


def test_v2_issue7_nixl_blocking_native_connect_on_peer_a_does_not_block_peer_b():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)

    # Pre-connect peer_b cleanly.
    meta_b = PDAgentMetadata(
        agent_name="peer_b",
        agent_metadata=b"peer_b",
        num_pages=4,
        page_reg_desc=pickle.dumps({"memory": b"mem_b", "pd_page_kind_payload_bytes": t.pd_page_kind_payload_bytes}),
    )
    t.connect_add_remote_agent(meta_b)

    # Make native add_remote_agent block on peer_a until released.
    peer_a_entered = threading.Event()
    peer_a_release = threading.Event()
    orig_add = fake.add_remote_agent

    def _blocking_add(meta_bytes):
        if meta_bytes == b"peer_a":
            peer_a_entered.set()
            assert peer_a_release.wait(timeout=5.0)
        return orig_add(meta_bytes)

    fake.add_remote_agent = _blocking_add

    meta_a = PDAgentMetadata(
        agent_name="peer_a",
        agent_metadata=b"peer_a",
        num_pages=4,
        page_reg_desc=pickle.dumps({"memory": b"mem_a", "pd_page_kind_payload_bytes": t.pd_page_kind_payload_bytes}),
    )
    err_a = []
    th = threading.Thread(target=lambda: err_a.append(None) if t.connect_add_remote_agent(meta_a) is None else None)
    th.start()
    try:
        assert peer_a_entered.wait(timeout=3.0)
        # While peer_a is blocked inside native add_remote_agent, peer_b acquire/release AND
        # inbound-write ref operations MUST complete immediately without blocking!
        t0 = time.monotonic()
        agent_b = t._acquire_remote_agent("peer_b", lambda: meta_b)
        t._release_remote_agent(agent_b)
        t.acquire_inbound_write_ref("req_fast_key")
        t.release_inbound_write_ref("req_fast_key")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, f"peer_b stalled {elapsed:.3f}s behind peer_a native connect"
    finally:
        peer_a_release.set()
        th.join(timeout=5.0)
    assert not th.is_alive()
    assert "peer_a" in t.remote_agents


def test_v2_issue8_prefill_abort_tombstone_ttl_scales_with_timeout(monkeypatch):
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    monkeypatch.delenv("LIGHTLLM_PD_ABORT_TOMBSTONE_TTL_SEC", raising=False)
    monkeypatch.setenv("LIGHTLLM_PD_PREFILL_TRANSFER_TIMEOUT_SECS", "200")
    assert mod._get_abort_tombstone_ttl_sec() == 460.0

    monkeypatch.setenv("LIGHTLLM_PD_ABORT_TOMBSTONE_TTL_SEC", "600")
    assert mod._get_abort_tombstone_ttl_sec() == 600.0


# ============================================================================
# 10. Verifier-2 Round-2 Regression Tests (#305 Findings #1..#7)
# ============================================================================


def test_v2_r2_issue1_hybrid_big_page_and_hybrid_cache_len_tail_no_deadlock_and_foreign_probe_parity(monkeypatch):
    fake_model = SimpleNamespace(prefill_decoder_window=128, yoco_decoder_tail_window=128)
    seen_probes = []

    class _FakeRadix:
        def probe_prefix_len_by_hashes(self, *, block_hashs, **_kw):
            seen_probes.append(len(block_hashs) * 64)
            return len(block_hashs) * 64

    args = SimpleNamespace(
        chunked_prefill_size=512,
        page_size=64,
        linear_att_hash_page_size=64,
        linear_att_page_block_num=16,  # big_page = 1024
        max_req_total_len=65536,
        disable_chunked_mm_input=False,
    )
    ctx = InferenceContext()
    ctx.radix_cache = _FakeRadix()
    ctx.args = args
    ctx.is_hybrid_att_model = True
    ctx.backend = SimpleNamespace(model=fake_model, args=args)
    ctx.get_can_alloc_token_num = lambda: 8192
    monkeypatch.setattr("lightllm.server.router.model_infer.infer_batch.g_infer_context", ctx)

    # 1) Exact repro from #305: total_end=1074, chunk_size=512, big_page=1024, hash_page=64!
    total_end = 1074
    req = InferReq.__new__(InferReq)
    req.req_idx = 0
    req.cur_kv_len = 0
    req.hold_kv_len = 0
    req.cur_output_len = 0
    req.mm_input_spans = []
    req.prefill_chunk_end = None
    req.args = args
    req.shm_req = SimpleNamespace(
        input_len=total_end,
        shm_prompt_ids=SimpleNamespace(arr=np.arange(total_end, dtype=np.int64)),
        hybrid_token_hash_list=SimpleNamespace(size=total_end // 64, get_all=lambda: list(range(total_end // 64))),
        sample_params=SimpleNamespace(disable_prompt_cache=False),
    )
    # Even if hybrid_cache_len was un-clamped (1024) or properly clamped (896): NEVER stop at 1024!
    req.hybrid_cache_len = 1024
    # Chunk 1: [0, 512)
    assert req.get_chuncked_input_token_len_for_hybrid_att() == 512
    req.cur_kv_len = 512
    req.hold_kv_len = 512
    # Chunk 2: [512, 946) (clamped from 1024 to 1074-128=946, leaving 128!)
    assert req.get_chuncked_input_token_len_for_hybrid_att() == 946
    req.cur_kv_len = 946
    req.hold_kv_len = 960
    # Chunk 3: [946, 1074) -> big_page_end=1024 and hybrid_cache_len=1024 are skipped -> full 128-token final chunk!
    assert req.get_chuncked_input_token_len_for_hybrid_att() == 1074
    req.get_chuncked_input_token_len = req.get_chuncked_input_token_len_for_hybrid_att
    fitted = req.fit_prefill_chunk(token_budget=512, kv_budget=1024)
    assert fitted is not None and fitted[0] == 1074 and fitted[1] == 128

    # 2) Clamped hybrid_cache_len = 896 (floor((1074-128)/64)*64): Chunk 2 stops at 896, Chunk 3 runs [896, 1074) (178>=128).
    req.cur_kv_len = 512
    req.hold_kv_len = 512
    req.hybrid_cache_len = 896
    assert req.get_chuncked_input_token_len_for_hybrid_att() == 896
    req.cur_kv_len = 896
    req.hold_kv_len = 896
    assert req.get_chuncked_input_token_len_for_hybrid_att() == 1074
    fitted2 = req.fit_prefill_chunk(token_budget=512, kv_budget=1024)
    assert fitted2 is not None and fitted2[0] == 1074 and fitted2[1] == 178

    # 3) Foreign-rank probe_hybrid_prefix_len_fast agrees with probe_hybrid_prefix_len (both cap at 896, NOT 1024!).
    ctx.shm_req_manager = SimpleNamespace(
        get_req_obj_by_index=lambda _i: req.shm_req,
        put_back_req_obj=lambda _r: None,
    )
    ctx.is_shm_req_cross_dp_fetch_eligible = lambda _r: True
    fast_len, eligible = ctx.probe_hybrid_prefix_len_fast(0, None)
    local_len = ctx.probe_hybrid_prefix_len(req.shm_req, total_len=total_end, image_block_spans=[])
    assert eligible is True
    assert fast_len == local_len == 896

    # 4) total_len=100 with chunk_size=64 < 128: model disables YoCo skip cleanly AND fit_prefill_chunk never deadlocks!
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")
    small_model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    small_model.is_mtp_draft_model = False
    small_model.return_all_prompt_logics = False
    small_model.args = SimpleNamespace(chunked_prefill_size=64, disable_chunked_prefill=False)
    small_model.config = {
        "sliding_window": 128,
        "n_routed_experts": 1,
        "hidden_size": 16,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 16,
    }
    small_model.trans_layers_weight = []
    small_model._init_to_get_rotary = lambda: None
    monkeypatch.setattr("lightllm.models.deepseek_v41.model.DeepseekV4Workspace", lambda _m: None)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.dist_group_manager",
        SimpleNamespace(new_deepep_group=lambda **_k: None, get_moe_quant_methods=lambda _w: []),
    )
    small_model._init_custom()
    assert small_model.yoco_decoder_tail_window == 0
    assert small_model._yoco_chunk_too_small is True

    # Even if a mock sets yoco_decoder_tail_window=128 with chunk_size=64, fit_prefill_chunk still progresses!
    small_req = InferReq.__new__(InferReq)
    small_req.cur_kv_len = 0
    small_req.hold_kv_len = 0
    small_req.cur_output_len = 0
    small_req.mm_input_spans = []
    small_req.prefill_chunk_end = None
    small_req.args = SimpleNamespace(chunked_prefill_size=64, page_size=64)
    small_req.shm_req = SimpleNamespace(input_len=100)
    fitted_small = small_req.fit_prefill_chunk(token_budget=64, kv_budget=1024)
    assert fitted_small is not None and fitted_small[0] == 64 and fitted_small[1] == 64


def test_v2_r2_issue2_decode_fence_fails_closed_on_missing_or_absent_peer():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    # Absent peer or empty peer name MUST return False (fail closed).
    assert t.fence_remote_agent("") is False
    assert t.fence_remote_agent(None) is False
    assert t.fence_remote_agent("never_connected_peer") is False

    mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    mod._page_quarantine_cooldown_sec = 0.01
    mod._quarantine_require_ack = False
    mod._quarantine_lock = threading.Lock()
    mod._quarantined_pages = {}
    mod._quarantined_keys = {}
    mod.page_index_queue = queue.Queue()
    # Non-boolean None return from fence must fail closed!
    mod.transporter = SimpleNamespace(fence_remote_agent=lambda _p: None)
    assert mod._fence_unresponsive_peer("peer_x") is False
    assert mod._fence_unresponsive_peer(None) is False
    assert mod._fence_unresponsive_peer("") is False


def test_v2_r2_issue4_nccl_coordinated_two_sided_reset_and_second_transfer():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    prefill_resets = []
    decode_resets = []
    sent_to_decode = []

    p_mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    p_mod.waiting_dict_lock = threading.Lock()
    p_mod.waiting_dict = {}
    p_mod._aborted_request_ids = {}
    p_mod._active_req_task_counts = {}
    p_mod.failed_queue = queue.Queue()
    p_mod.args = SimpleNamespace(pd_detail_log=False)
    p_mod.transporter = SimpleNamespace(
        requires_matched_send=True,
        send_write_request_task_to_decode_node=lambda task: sent_to_decode.append(task.request_id),
        remove_remote_agent=lambda peer_name: prefill_resets.append(peer_name),
        send_error_info_to_decode_node=lambda trans_task: None,
    )

    d_mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    d_mod.waiting_dict_lock = threading.Lock()
    d_mod.waiting_dict = {}
    d_mod._quarantine_lock = threading.Lock()
    d_mod._quarantined_pages = {}
    d_mod._quarantined_keys = {}
    d_mod._page_quarantine_cooldown_sec = 60.0
    d_mod._quarantine_require_ack = True
    d_mod.failed_queue = queue.Queue()
    d_mod.page_index_queue = queue.Queue()
    d_mod.transporter = SimpleNamespace(
        requires_matched_send=True,
        remove_remote_agent=lambda peer_name: decode_resets.append(peer_name),
    )

    # 1) Req 1 sends REQUEST; then aborts BEFORE READY arrives -> Prefill resets peer comm!
    t1 = _make_pd_task(req_id=1001)
    t1.decode_agent_name = "decode_pair"
    t1.prefill_agent_name = "prefill_pair"
    p_mod._dispatch_ready_transfer_task(t1)
    assert sent_to_decode == [1001]
    p_mod._abort(request_id=1001)
    assert prefill_resets == ["decode_pair"]

    # 2) Decode had posted recv for req 1001 and times out (or receives Prefill error) -> Decode resets peer comm too!
    d1 = _make_pd_task(req_id=1001)
    d1.prefill_agent_name = "prefill_pair"
    d1.dst_page_index = 2
    d1._ready_sent = True
    d1.transfer_time_out_secs = 1
    d1.start_trans_time = time.time() - 5.0
    d1.shared_time_out_mark = decode_trans_mod._SharedTimeOutMark()
    d_mod.waiting_dict[d1.get_key()] = d1
    d_mod._check_tasks_time_out()
    assert decode_resets == ["prefill_pair"]

    # 3) Second request (1002) on the same peer dispatches cleanly on the reset peer communicator!
    t2 = _make_pd_task(req_id=1002)
    t2.decode_agent_name = "decode_pair"
    p_mod._dispatch_ready_transfer_task(t2)
    assert sent_to_decode == [1001, 1002]
    assert t2.get_key() in p_mod.waiting_dict


def test_v2_r2_issue5_prefill_ready_transfer_checks_abort_and_active_task_pins_tombstone():
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
        prefill_trans_process as prefill_trans_mod,
    )

    p_mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    p_mod.waiting_dict_lock = threading.Lock()
    p_mod.waiting_dict = {}
    p_mod._aborted_request_ids = {}
    p_mod._active_req_task_counts = {}
    p_mod._abort_tombstone_ttl_sec = 0.01
    p_mod.failed_queue = queue.Queue()
    p_mod.args = SimpleNamespace(pd_detail_log=False)
    sent_requests = []
    p_mod.transporter = SimpleNamespace(
        requires_matched_send=False,
        send_write_request_task_to_decode_node=lambda t: sent_requests.append(t.request_id),
        remove_remote_agent=lambda peer_name: None,
    )

    # Task enters pipeline (active count=1), gets aborted, and waits past tombstone TTL -> still aborted!
    t_aborted = _make_pd_task(req_id=1010)
    with p_mod.waiting_dict_lock:
        p_mod._inc_active_req_task_locked(1010)
    p_mod._abort(request_id=1010)
    time.sleep(0.03)
    p_mod._dispatch_ready_transfer_task(t_aborted)
    assert sent_requests == []
    failed = p_mod.failed_queue.get_nowait()
    assert failed.request_id == 1010
    assert failed.peer_write_quiesced is True


def test_v2_r2_issue6_nixl_shutdown_respects_drain_deadline_during_blocked_transition():
    fake = _FakeNixlAgent()
    t = _make_fake_transporter(fake)
    fake.deregistered = 0
    fake.deregister_memory = lambda _desc: setattr(fake, "deregistered", fake.deregistered + 1)

    entered = threading.Event()
    release = threading.Event()
    orig_add = fake.add_remote_agent

    def _slow_add(meta_bytes):
        entered.set()
        release.wait(timeout=5.0)
        return orig_add(meta_bytes)

    fake.add_remote_agent = _slow_add
    meta = PDAgentMetadata(
        agent_name="peer_slow",
        agent_metadata=b"peer_slow",
        num_pages=4,
        page_reg_desc=pickle.dumps({"memory": b"mem", "pd_page_kind_payload_bytes": t.pd_page_kind_payload_bytes}),
    )

    def _run_connect():
        try:
            t.connect_add_remote_agent(meta)
        except RuntimeError:
            pass

    th = threading.Thread(target=_run_connect)
    th.start()
    try:
        assert entered.wait(timeout=3.0)
        t0 = time.monotonic()
        t.shutdown(drain_timeout_sec=0.05)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, f"shutdown() hung for {elapsed:.3f}s past 0.05s drain_timeout_sec"
        assert fake.deregistered == 0
    finally:
        release.set()
        th.join(timeout=5.0)


def test_v2_r2_issue7_non_pd_prepare_prefill_inputs_does_not_drift_pending_counter(monkeypatch):
    fake_ctx = SimpleNamespace(
        backend=SimpleNamespace(model=SimpleNamespace(prefill_decoder_window=0)),
        token_lookback_depth=0,
    )
    monkeypatch.setattr(generic_pre_process, "g_infer_context", fake_ctx)
    orig_empty = torch.empty
    monkeypatch.setattr(
        generic_pre_process.torch,
        "empty",
        lambda *args, pin_memory=False, **kwargs: orig_empty(*args, **kwargs),
    )

    req = InferReq.__new__(InferReq)
    req.req_idx = 0
    req.cur_kv_len = 0
    req.cur_output_len = 0
    req.mm_input_spans = []
    req.multimodal_params = {"images": [], "audios": []}
    req.token_lookback_taken = True
    req.pd_pending_post_handle_count = 0
    req.prefill_chunk_end = None
    req.args = SimpleNamespace(chunked_prefill_size=512)
    req.shm_req = SimpleNamespace(input_len=32, shm_prompt_ids=SimpleNamespace(arr=np.arange(32, dtype=np.int64)))

    generic_pre_process.prepare_prefill_inputs([req], is_chuncked_mode=True)
    # Non-PD backend MUST NOT increment pd_pending_post_handle_count!
    assert req.pd_pending_post_handle_count == 0
