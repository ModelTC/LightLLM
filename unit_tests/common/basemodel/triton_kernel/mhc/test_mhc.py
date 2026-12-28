# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F
import triton

from lightllm.common.basemodel.triton_kernel.mhc import (
    hc_combine,
    hc_contract,
    hc_expand,
    hc_head,
    hc_post,
    hc_post_pre_norm,
    hc_pre_norm,
)
from lightllm.common.basemodel.triton_kernel.mhc import pre_norm
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("tokens,hidden", [(1, 128), (24, 5120), (384, 5120), (768, 5120)])
def test_hc_combine_matches_fp32_reduction_in_graph(tokens, hidden):
    residual = torch.randn(tokens, hidden * 4, device="cuda", dtype=torch.bfloat16)
    gate_storage = torch.rand(tokens, 8, device="cuda")
    gates = gate_storage[:, ::2]

    def check(output):
        expected = (residual.view(tokens, 4, hidden).float() * gates[..., None]).sum(1).to(residual.dtype)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)

    check(hc_combine(residual, gates))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = hc_combine(residual, gates)
    residual.normal_()
    gate_storage.uniform_()
    graph.replay()
    check(captured)


def test_hc_combine_rounds_fp32_product_before_sum():
    values = torch.tensor([-0.376953125, -0.453125, 0.734375, -0.1513671875], device="cuda", dtype=torch.bfloat16)
    gates = torch.tensor(
        [[0.6933943033218384, 0.21298180520534515, 0.1639794409275055, 0.5925081372261047]],
        device="cuda",
        dtype=torch.float32,
    )
    residual = values[:, None].expand(4, 5120).reshape(1, -1)
    expected = (residual.view(1, 4, 5120).float() * gates[..., None]).sum(1).to(residual.dtype)
    torch.testing.assert_close(hc_combine(residual, gates), expected, atol=0, rtol=0)


def test_hc_combine_selects_ragged_prefill_last_rows():
    residual = torch.randn(129, 4 * 5120, device="cuda", dtype=torch.bfloat16)
    gates = torch.rand(129, 4, device="cuda")
    offsets = torch.tensor([0, 0, 2, 12, 127, 129], device="cuda", dtype=torch.int32)
    expected = hc_combine(residual, gates)[offsets[1:] - 1]
    actual = hc_combine(residual, gates, cu_q_lens=offsets)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _hc_pre_reference(x, fn, scale, base, streams, rms_eps, hc_eps, sinkhorn_iters, post_multiplier=2.0):
    """Unfused FP32 reference; returns the merged input before sublayer RMSNorm."""
    assert x.ndim == 2 and x.shape[-1] % streams == 0
    tokens, flattened_hidden = x.shape
    hidden = flattened_hidden // streams
    residual = x.view(tokens, streams, hidden)

    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = F.linear(x_fp32, fn) * inv_rms

    pre_raw = mixes[:, :streams]
    post_raw = mixes[:, streams : 2 * streams]
    residual_raw = mixes[:, 2 * streams :].view(tokens, streams, streams)

    pre = torch.sigmoid(pre_raw * scale[0] + base[:streams]) + hc_eps
    post = post_multiplier * torch.sigmoid(post_raw * scale[1] + base[streams : 2 * streams])
    residual_mix = (residual_raw * scale[2] + base[2 * streams :].view(streams, streams)).softmax(dim=-1)
    residual_mix = residual_mix + hc_eps
    residual_mix = residual_mix / (residual_mix.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        residual_mix = residual_mix / (residual_mix.sum(dim=-1, keepdim=True) + hc_eps)
        residual_mix = residual_mix / (residual_mix.sum(dim=-2, keepdim=True) + hc_eps)

    layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1).to(x.dtype)
    return layer_input, residual_mix, post


def _hc_post_reference(layer_output, residual, residual_mix, post_mix, streams):
    """Unfused FP32 reference; residual_mix maps input streams to output streams."""
    tokens, hidden = layer_output.shape
    residual_3d = residual.view(tokens, streams, hidden)
    mixed_residual = (residual_mix.unsqueeze(-1) * residual_3d.float().unsqueeze(2)).sum(dim=1)
    out = post_mix.unsqueeze(-1) * layer_output.float().unsqueeze(1) + mixed_residual
    return out.to(layer_output.dtype).reshape(tokens, streams * hidden)


@pytest.fixture(autouse=True)
def setup():
    torch.manual_seed(1525)
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8))


@pytest.mark.parametrize("tokens", [3, 19, 3073])
@pytest.mark.parametrize("disable_deepgemm", [False, True], ids=["deepgemm", "torch"])
def test_mhc_matches_reference(tokens, disable_deepgemm, monkeypatch):
    monkeypatch.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", disable_deepgemm)
    if disable_deepgemm:
        monkeypatch.setitem(sys.modules, "deep_gemm", None)
    streams, hidden = 4, 4096
    x = torch.randn(tokens, streams * hidden, device="cuda", dtype=torch.bfloat16)
    fn = torch.randn(24, streams * hidden, device="cuda") * 0.005
    scale = torch.randn(3, device="cuda")
    base = torch.randn(24, device="cuda")
    norm = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    expected = _hc_pre_reference(x, fn, scale, base, streams, 1e-5, 1e-6, 20)
    actual = hc_pre_norm(x, fn, scale, base, norm, streams, 1e-5, 1e-5, 1e-6, 20)
    torch.testing.assert_close(actual[0], rmsnorm_forward(expected[0], norm, 1e-5), atol=0.04, rtol=0.03)
    for a, b in zip(actual[1:], expected[1:]):
        # DeepGEMM's mHC projection uses TF32 inputs and FP32 accumulation.
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-3)
    layer_out = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        hc_post(layer_out, x, *actual[1:], streams),
        _hc_post_reference(layer_out, x, *actual[1:], streams),
        atol=0.04,
        rtol=0.02,
    )


def test_empty_stream_expansion_and_contraction():
    embeddings = torch.empty(0, 4096, device="cuda", dtype=torch.bfloat16)
    expanded = hc_expand(embeddings, 4)
    assert expanded.shape == (0, 16384)
    torch.testing.assert_close(hc_contract(expanded, 4), embeddings)


@pytest.mark.parametrize("missing", ["module", "kernel"])
def test_mhc_reports_missing_deepgemm(monkeypatch, missing):
    monkeypatch.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", False)
    monkeypatch.setitem(sys.modules, "deep_gemm", None if missing == "module" else ModuleType("deep_gemm"))
    x = torch.empty(1, 16, dtype=torch.bfloat16)
    fn = torch.empty(24, 16)
    scale = torch.empty(3)
    base = torch.empty(24)
    norm = torch.empty(4, dtype=torch.bfloat16)

    with pytest.raises(ImportError, match="deep_gemm"):
        hc_pre_norm(x, fn, scale, base, norm, 4, 1e-5, 1e-5, 1e-6, 20)


@pytest.mark.parametrize("tokens,hidden", [(1, 4096), (8, 4096), (16, 6144), (17, 4096), (129, 4096), (3073, 4096)])
@pytest.mark.parametrize("disable_deepgemm", [False, True], ids=["fused", "torch"])
def test_hc_post_pre_norm_matches_reference(tokens, hidden, disable_deepgemm, monkeypatch):
    monkeypatch.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", disable_deepgemm)
    streams = 4
    residual = torch.randn(tokens, streams * hidden, device="cuda", dtype=torch.bfloat16)
    layer_output = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    # Deliberately asymmetric mixing checks input/output stream orientation.
    residual_mix = torch.randn(tokens, streams, streams, device="cuda").softmax(-1)
    post_mix = torch.rand(tokens, streams, device="cuda") * 2
    fn = torch.randn(24, streams * hidden, device="cuda") * 0.005
    scale = torch.randn(3, device="cuda")
    base = torch.randn(24, device="cuda")
    norm = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    residual_before = residual.clone()
    expected_residual = _hc_post_reference(layer_output, residual, residual_mix, post_mix, streams)
    expected_pre = _hc_pre_reference(expected_residual, fn, scale, base, streams, 1e-6, 1e-6, 20)
    actual = hc_post_pre_norm(
        layer_output, residual, residual_mix, post_mix, fn, scale, base, norm, streams, 1e-6, 1e-5, 1e-6, 20
    )
    torch.testing.assert_close(residual, residual_before, atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected_residual, atol=0.04, rtol=0.02)
    torch.testing.assert_close(actual[0], rmsnorm_forward(expected_pre[0], norm, 1e-5), atol=0.04, rtol=0.03)
    for a, b in zip(actual[2:], expected_pre[1:]):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-3)


@pytest.mark.parametrize("tokens,hidden", [(1, 4096), (9, 6144), (129, 4096), (3073, 4096)])
@pytest.mark.parametrize("zeros", [False, True])
def test_hc_head_learned_gates_and_preallocated_output(tokens, hidden, zeros):
    streams = 4
    residual = torch.randn(tokens, streams * hidden, device="cuda", dtype=torch.bfloat16)
    if zeros:
        residual.zero_()
    fn = torch.randn(streams, streams * hidden, device="cuda") * 0.005
    scale = torch.randn(1, device="cuda")
    base = torch.randn(streams, device="cuda")
    inv_rms = torch.rsqrt(residual.float().square().mean(-1, keepdim=True) + 1e-5)
    gates = torch.sigmoid(F.linear(residual.float(), fn) * inv_rms * scale + base) + 1e-6
    expected = (residual.view(tokens, streams, hidden).float() * gates.unsqueeze(-1)).sum(1).bfloat16()
    output = torch.full((tokens, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
    actual = hc_head(residual, fn, scale, base, streams, 1e-5, 1e-6, out=output)
    assert actual is output
    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.02)


@pytest.mark.parametrize("tokens", [1, 16, 17, 129])
def test_shared_mhc_cuda_graph_replay(tokens):
    streams, hidden = 4, 4096
    residual = torch.randn(tokens, streams * hidden, device="cuda", dtype=torch.bfloat16)
    fn = torch.randn(24, streams * hidden, device="cuda") * 0.005
    scale = torch.randn(3, device="cuda")
    base = torch.randn(24, device="cuda")
    norm = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    layer_output = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    head_fn, head_scale, head_base = fn[:streams].contiguous(), scale[:1].contiguous(), base[:streams].contiguous()
    output = torch.empty(tokens, hidden, device="cuda", dtype=torch.bfloat16)

    def run():
        x, mix, post = hc_pre_norm(residual, fn, scale, base, norm, streams, 1e-6, 1e-5, 1e-6, 20)
        assert x.shape == (tokens, hidden) and post.shape == (tokens, streams)
        x, updated, mix, post = hc_post_pre_norm(
            layer_output, residual, mix, post, fn, scale, base, norm, streams, 1e-6, 1e-5, 1e-6, 20
        )
        final = hc_post(x, updated, mix, post, streams)
        return hc_head(final, head_fn, head_scale, head_base, streams, 1e-6, 1e-6, out=output)

    def reference():
        _, mix, post = _hc_pre_reference(residual, fn, scale, base, streams, 1e-6, 1e-6, 20)
        updated = _hc_post_reference(layer_output, residual, mix, post, streams)
        x, mix, post = _hc_pre_reference(updated, fn, scale, base, streams, 1e-6, 1e-6, 20)
        x = rmsnorm_forward(x, norm, 1e-5)
        final = _hc_post_reference(x, updated, mix, post, streams)
        inv_rms = torch.rsqrt(final.float().square().mean(-1, keepdim=True) + 1e-6)
        gates = torch.sigmoid(F.linear(final.float(), head_fn) * inv_rms * head_scale + head_base) + 1e-6
        return (final.view(tokens, streams, hidden).float() * gates.unsqueeze(-1)).sum(1).bfloat16()

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for _ in range(2):
        residual.normal_()
        layer_output.normal_()
        graph.replay()
        torch.testing.assert_close(actual, reference(), atol=0.06, rtol=0.04)


def test_mhc_reduction_reuses_compilation_within_split_buckets():
    hashes = {}
    for tokens, splits in [
        (1, 1),
        (16, 1),
        (2, 3),
        (16, 3),
        (16, 8),
        (3, 3),
        (17, 7),
        (31, 14),
        (129, 26),
        (257, 33),
        (513, 64),
    ]:
        partial = torch.randn((splits, tokens, 24), device="cuda") * 0.05
        squares = torch.rand((splits, tokens), device="cuda") * (16384 / splits) + 1
        scale = torch.randn(3, device="cuda")
        base = torch.randn(24, device="cuda")
        x = torch.randn((tokens, 16384), device="cuda", dtype=torch.bfloat16)
        norm = torch.randn(4096, device="cuda", dtype=torch.bfloat16)

        def run(gemm, sqrsum):
            post = torch.empty((tokens, 4), device="cuda")
            mix = torch.empty((tokens, 4, 4), device="cuda")
            output = torch.empty((tokens, 4096), device="cuda", dtype=torch.bfloat16)
            block_splits = triton.next_power_of_2(gemm.shape[0])
            compiled = pre_norm._hc_pre_norm_kernel[(tokens,)](
                x,
                gemm,
                sqrsum,
                scale,
                base,
                post,
                mix,
                norm,
                output,
                hidden=4096,
                x_stride_m=x.stride(0),
                gemm_stride_s=gemm.stride(0),
                gemm_stride_m=gemm.stride(1),
                sqrsum_stride_s=sqrsum.stride(0),
                sqrsum_stride_m=sqrsum.stride(1),
                out_stride_m=output.stride(0),
                RMS_EPS=1e-5,
                NORM_EPS=1e-5,
                STREAMS=4,
                HC_EPS=1e-6,
                POST_MULTIPLIER=2.0,
                SINKHORN_ITERS=20,
                N_SPLITS=gemm.shape[0],
                BLOCK_SPLITS=block_splits,
                BLOCK_H=4096,
                num_warps=4,
            )
            hashes.setdefault(block_splits, set()).add(compiled.hash)
            return output, mix, post

        # The fused kernel reduces splits in parallel, so compare to sequential
        # FP32 accumulation with tolerance for the different reduction order.
        total = torch.zeros_like(partial[:1])
        total_squares = torch.zeros_like(squares[:1])
        for index in range(splits):
            total.add_(partial[index : index + 1])
            total_squares.add_(squares[index : index + 1])
        actual, expected = run(partial, squares), run(total, total_squares)
        torch.testing.assert_close(actual[0], expected[0], atol=0.04, rtol=0.03)
        for output, reference in zip(actual[1:], expected[1:]):
            torch.testing.assert_close(output, reference, atol=1e-6, rtol=1e-5)
    assert all(len(bucket_hashes) == 1 for bucket_hashes in hashes.values())


@pytest.mark.parametrize("tokens", [1, 6, 16, 17, 64, 128])
@pytest.mark.parametrize("hidden", [128, 5120])
@pytest.mark.parametrize("disable_deepgemm", [False, True])
def test_shifted_post_pre_norm_preserves_rounding_and_graph_inputs(monkeypatch, tokens, hidden, disable_deepgemm):
    monkeypatch.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", disable_deepgemm)
    residual = torch.randn(tokens, hidden * 4, dtype=torch.bfloat16, device="cuda")
    y = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    mix = torch.randn(tokens, 4, 4, device="cuda").softmax(-1)
    post = torch.rand(tokens, 4, device="cuda")
    previous = torch.rand(tokens, 4, device="cuda")
    fn = torch.randn(24, hidden * 4, device="cuda") * 0.005
    scale, base = torch.randn(3, device="cuda"), torch.randn(24, device="cuda")
    norm = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")
    before = residual.clone()

    def reference():
        updated = hc_post(y, residual, mix, post, 4)
        result = pre_norm.shifted_hc_pre_norm(
            updated, fn, scale, base, norm, 4, 1e-6, 1e-6, 1e-6, 20, previous_pre=previous
        )
        return result[0], updated, *result[1:]

    def run():
        return hc_post_pre_norm(
            y, residual, mix, post, fn, scale, base, norm, 4, 1e-6, 1e-6, 1e-6, 20, previous_pre=previous
        )

    def check(actual):
        expected = reference()
        for i, (a, b) in enumerate(zip(actual, expected)):
            torch.testing.assert_close(a, b, atol=0.04 if i < 2 else 2e-4, rtol=0.03 if i < 2 else 2e-3)
        torch.testing.assert_close(residual, before, atol=0, rtol=0)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    previous.uniform_()
    y.normal_()
    graph.replay()
    check(captured)


@pytest.mark.parametrize("tokens", [32, 64, 128, 160, 256])
def test_shifted_mhc_async_proj_cuda_graph_matches_sync(tokens, monkeypatch):
    from lightllm.common.basemodel.triton_kernel.mhc import (
        hc_combine,
        hc_post,
        hc_post_pre_norm,
        shifted_hc_pre_norm,
    )
    from lightllm.utils import envs_utils

    hidden = 5120
    streams = 4
    device = torch.device("cuda")
    torch.manual_seed(17 + tokens)
    residual = torch.randn((tokens, streams * hidden), dtype=torch.bfloat16, device=device) * 0.2
    attn_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    ffn_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    prev_pre = torch.full((tokens, streams), 0.25, dtype=torch.float32, device=device)
    fn_attn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    fn_ffn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.zeros((24,), dtype=torch.float32, device=device)
    norm_w = torch.ones((hidden,), dtype=torch.float32, device=device)

    def _run_two_boundaries(res_in):
        x0, rm0, pm0, p0 = shifted_hc_pre_norm(
            res_in, fn_attn, scale, base, norm_w, streams, 1e-6, 1e-6, 1e-6, 20, previous_pre=prev_pre
        )
        x1, res1, rm1, pm1, p1 = hc_post_pre_norm(
            attn_out, res_in, rm0, pm0, fn_ffn, scale, base, norm_w, streams, 1e-6, 1e-6, 1e-6, 20, previous_pre=p0
        )
        res2 = hc_post(ffn_out, res1, rm1, pm1, streams=streams)
        out = hc_combine(res2, p1)
        return x0, x1, res2, out

    monkeypatch.setenv("LIGHTLLM_MHC_ASYNC_PROJ", "0")
    envs_utils.enable_env_vars.cache_clear()
    try:
        ref_x0, ref_x1, ref_res2, ref_out = _run_two_boundaries(residual)

        monkeypatch.setenv("LIGHTLLM_MHC_ASYNC_PROJ", "1")
        envs_utils.enable_env_vars.cache_clear()
        # Eager warmup before CUDA Graph capture.
        _run_two_boundaries(residual)
        torch.cuda.synchronize()

        res_buf = residual.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_x0, g_x1, g_res2, g_out = _run_two_boundaries(res_buf)
        g.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(g_x0, ref_x0, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_x1, ref_x1, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_res2, ref_res2, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_out, ref_out, atol=2e-2, rtol=2e-2)
    finally:
        envs_utils.enable_env_vars.cache_clear()


def test_shifted_mhc_async_proj_disabled_inside_breakable_prefill_graph_and_stale_recovery(monkeypatch):
    """P0/P1 regression: Prefill BreakableCudaGraph must never fork unjoined side stream; stale events recover safely."""
    from lightllm.common.basemodel.prefill_cuda_graph import BreakableCudaGraph
    from lightllm.common.basemodel.triton_kernel.mhc import (
        hc_post,
        hc_post_pre_norm,
        shifted_hc_pre_norm,
    )
    from lightllm.common.basemodel.triton_kernel.mhc.configs import (
        is_mhc_async_armed,
        set_mhc_pending_event,
        sync_mhc_async_proj,
    )
    from lightllm.utils import envs_utils

    tokens, hidden, streams = 64, 5120, 4
    device = torch.device("cuda")
    residual = torch.randn((tokens, streams * hidden), dtype=torch.bfloat16, device=device) * 0.2
    attn_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    ffn_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
    prev_pre = torch.full((tokens, streams), 0.25, dtype=torch.float32, device=device)
    fn_attn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    fn_ffn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.zeros((24,), dtype=torch.float32, device=device)
    norm_w = torch.ones((hidden,), dtype=torch.float32, device=device)

    monkeypatch.setenv("LIGHTLLM_MHC_ASYNC_PROJ", "1")
    envs_utils.enable_env_vars.cache_clear()
    try:
        # Warm up kernels eagerly first.
        _, rm0, pm0, p0 = shifted_hc_pre_norm(
            residual, fn_attn, scale, base, norm_w, streams, 1e-6, 1e-6, 1e-6, 20, previous_pre=prev_pre
        )
        _, res1, rm1, pm1, _ = hc_post_pre_norm(
            attn_out, residual, rm0, pm0, fn_ffn, scale, base, norm_w, streams, 1e-6, 1e-6, 1e-6, 20, previous_pre=p0
        )
        hc_post(ffn_out, res1, rm1, pm1, streams=streams)
        torch.cuda.synchronize()

        # Inside BreakableCudaGraph, breaking between hc_post_pre_norm and hc_post must NOT crash.
        mem_pool = torch.cuda.graph_pool_handle()
        with BreakableCudaGraph(mem_pool=mem_pool) as graph:
            _, rm0, pm0, p0 = shifted_hc_pre_norm(
                residual, fn_attn, scale, base, norm_w, streams, 1e-6, 1e-6, 1e-6, 20, previous_pre=prev_pre
            )
            assert is_mhc_async_armed(device) is False
            _, res1, rm1, pm1, _ = hc_post_pre_norm(
                attn_out,
                residual,
                rm0,
                pm0,
                fn_ffn,
                scale,
                base,
                norm_w,
                streams,
                1e-6,
                1e-6,
                1e-6,
                20,
                previous_pre=p0,
            )
            graph.break_for_eager(lambda _infer_state: None)
            hc_post(ffn_out, res1, rm1, pm1, streams=streams)

        # P1 recovery: stale unrecorded event left when not capturing must be discarded cleanly.
        stale_ev = torch.cuda.Event()
        set_mhc_pending_event(device, stale_ev)
        sync_mhc_async_proj(device, disarm=True)
        assert is_mhc_async_armed(device) is False
    finally:
        envs_utils.enable_env_vars.cache_clear()
