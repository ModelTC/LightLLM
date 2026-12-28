import collections
import functools
import importlib
import inspect
import json
from itertools import accumulate

import pytest
import torch
import triton

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops import kda
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from lightllm.common.kernel_config import KernelConfigs
from lightllm.common.triton_utils import autotuner as autotuner_module
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneLevel


KERNELS = [
    ("_chunk_kda_scaled_dot_kkt_sub_inter", "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter"),
    ("_chunk_kda_scaled_dot_kkt_sub_intra", "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra"),
    ("recompute_w_u_fwd", "recompute_w_u_fwd_kernel"),
    ("chunk_gla_fwd_o_gk", "chunk_gla_fwd_kernel_o"),
]


@pytest.fixture(autouse=True)
def autotune_environment(monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setattr(Autotuner, "_autotune_warmup_kernel_type", None)
    monkeypatch.setattr(autotuner_module, "get_triton_autotune_level", lambda: AutotuneLevel.CLOSE_AUTOTUNE)


def wrapper_inputs(kernel, tokens=65):
    q = torch.empty(1, tokens, 2, 128, dtype=torch.bfloat16)
    v = torch.empty(1, tokens, 2, 80, dtype=q.dtype)
    g = torch.empty_like(q, dtype=torch.float32)
    chunk_indices = torch.tensor([[0, 0], *[[1, i] for i in range(triton.cdiv(tokens - 3, 64))]])
    values = dict(
        q=q,
        k=q,
        v=v,
        g=g,
        gk=g,
        beta=torch.empty(1, tokens, 2),
        Akk=torch.empty(1, tokens, 2, 64),
        Aqk=torch.empty(1, tokens, 2, 64),
        R=torch.empty(1, tokens, 2, 64, dtype=q.dtype),
        h=torch.empty(1, len(chunk_indices), 2, 128, 80, dtype=q.dtype),
        o=torch.empty_like(v),
        scale=128 ** -0.5,
        cu_seqlens=torch.tensor([0, 3, tokens]),
        chunk_indices=chunk_indices,
    )
    return {name: values[name] for name in inspect.signature(kernel.fn).parameters if name in values}


@pytest.mark.parametrize("wrapper_name,jit_name", KERNELS)
def test_lightllm_tuning_selects_persists_and_reuses_launch_config(monkeypatch, tmp_path, wrapper_name, jit_name):
    kernel = getattr(kda, wrapper_name)
    assert isinstance(kernel, Autotuner)
    inputs = wrapper_inputs(kernel)
    candidates = [kernel.configs_gen_func()[0], kernel.configs_gen_func()[-1]]
    launches, benchmarks = [], []

    class LaunchRecorder:
        def __getitem__(self, grid):
            def launch(**kwargs):
                launches.append((grid, kwargs))

            return launch

    def bench(*args, run_config, **kwargs):
        benchmarks.append(run_config)
        return 1.0 if run_config == candidates[-1] else 2.0

    monkeypatch.setattr(kda, jit_name, LaunchRecorder())
    monkeypatch.setattr(autotuner_module, "get_triton_autotune_level", lambda: AutotuneLevel.ADAPTIVE_AUTOTUNE)
    monkeypatch.setattr(autotuner_module.dist, "is_initialized", lambda: False)
    monkeypatch.setattr("lightllm.common.kernel_config.get_current_device_name", lambda: "test-device")
    monkeypatch.setattr(kernel, "_cache_dir", str(tmp_path), raising=False)
    monkeypatch.setattr(kernel, "cached_configs", {})
    monkeypatch.setattr(kernel, "fast_match_configs", collections.defaultdict(dict))
    monkeypatch.setattr(kernel, "warmuped_configs_set", set())
    monkeypatch.setattr(kernel, "configs_gen_func", lambda: candidates)
    monkeypatch.setattr(kernel, "_bench", bench)

    with Autotuner.autotune_warmup():
        kernel(**inputs)
    assert benchmarks == candidates
    for name, value in candidates[-1].items():
        assert launches[-1][1][name] == value

    cache_file = tmp_path / KernelConfigs.get_config_file_name(kernel._static_key(**inputs))
    assert json.loads(cache_file.read_text()) == {"65": candidates[-1]}

    # A new wrapper invocation must reload the same selected config from disk.
    kernel.cached_configs.clear()
    kernel.fast_match_configs.clear()
    kernel.warmuped_configs_set.clear()
    benchmarks.clear()
    kernel(**inputs)
    assert benchmarks == []
    for name, value in candidates[-1].items():
        assert launches[-1][1][name] == value

    # Packed B=1 still needs different run keys as the token count grows.
    assert kernel._run_key(**inputs) == 65
    assert kernel._run_key(**wrapper_inputs(kernel, tokens=129)) == 129
    assert kernel._static_key(**inputs) == kernel._static_key(**wrapper_inputs(kernel, tokens=129))
    # Request boundaries are runtime data; all calls use the packed path.
    single_request = dict(inputs, cu_seqlens=torch.tensor([0, 65]))
    assert kernel._static_key(**inputs) == kernel._static_key(**single_request)


def recurrent_reference(q, k, v, g, beta, initial_state, sequences):
    q, k, v, g, beta = [x.float().cpu() for x in (q, k, v, g, beta)]
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / q.shape[-1] ** 0.5
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    output = torch.empty_like(v)
    final = initial_state.float().cpu().clone()
    for n, (batch, start, end) in enumerate(sequences):
        state = final[n]
        for t in range(start, end):
            kt = k[batch, t]
            state = state * g[batch, t].exp()[..., None]
            delta = beta[batch, t, :, None] * (v[batch, t] - torch.einsum("hk,hkv->hv", kt, state))
            state = state + kt[..., None] * delta[:, None, :]
            output[batch, t] = torch.einsum("hk,hkv->hv", q[batch, t], state)
        final[n] = state
    return output, final


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("packed", [False, True], ids=["single-sequence", "packed-sequences"])
def test_kda_state_offsets_above_int32_range(packed):
    if torch.cuda.mem_get_info()[0] < 32 * 1024 ** 3:
        pytest.skip("Large-state regression requires 32 GiB of available GPU memory")
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8))
    heads, dim, chunk_size = 64, 128, 64
    boundary_chunks = 2 ** 31 // (heads * dim * dim)
    boundary_tokens = boundary_chunks * chunk_size
    tokens = boundary_tokens + 128
    boundaries = [0, boundary_tokens, tokens] if packed else [0, tokens]
    cu_seqlens = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    zeros = torch.zeros(1, tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    ones = torch.ones_like(zeros)
    initial = torch.ones(len(boundaries) - 1, heads, dim, dim, device="cuda")
    if packed:
        initial[1].mul_(2)
    state, residuals, final = chunk_gated_delta_rule_fwd_h(
        k=zeros, w=zeros, u=ones, initial_state=initial, output_final_state=True, cu_seqlens=cu_seqlens
    )
    chunk_rows = [0, boundary_chunks - 1, boundary_chunks, boundary_chunks + 1]
    expected_values = torch.tensor([1, 1, 2, 2] if packed else [1, 1, 1, 1], device="cuda")
    expected_state = expected_values[:, None, None, None].expand(4, heads, dim, dim).to(state.dtype)
    torch.testing.assert_close(state[0, chunk_rows], expected_state, atol=0, rtol=0)
    torch.testing.assert_close(final, initial, atol=0, rtol=0)
    rows = [0, boundary_tokens - 1, boundary_tokens, tokens - 1]
    torch.testing.assert_close(residuals[0, rows], ones[0, rows], atol=0, rtol=0)

    output = torch.empty_like(ones)
    gates = torch.zeros_like(zeros, dtype=torch.float32)
    local_weights = torch.zeros(1, tokens, heads, chunk_size, device="cuda", dtype=ones.dtype)
    kda.chunk_gla_fwd_o_gk(
        q=ones,
        v=residuals,
        g=gates,
        Aqk=local_weights,
        h=state,
        o=output,
        scale=1 / dim,
        cu_seqlens=cu_seqlens,
    )
    expected_output = expected_values[:, None, None].expand(4, heads, dim).to(output.dtype)
    torch.testing.assert_close(output[0, rows], expected_output, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda_packed_initial_and_final_state_offsets():
    if torch.cuda.mem_get_info()[0] < 15 * 1024 ** 3:
        pytest.skip("Packed state regression requires 15 GiB of available GPU memory")
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8))
    heads, dim = 64, 256
    boundary = 2 ** 31 // (heads * dim * dim)
    # One active request, then cached requests with no new tokens. Their
    # final states should retain the initial values on both sides of 2**31.
    cu_seqlens = torch.ones(boundary + 2, device="cuda", dtype=torch.int32)
    cu_seqlens[0] = 0
    zeros = torch.zeros(1, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    initial = zeros.new_zeros(boundary + 1, heads, dim, dim)
    initial[boundary - 1].fill_(1)
    initial[boundary].fill_(2)
    _, _, final = chunk_gated_delta_rule_fwd_h(
        k=zeros, w=zeros, u=zeros, initial_state=initial, output_final_state=True, cu_seqlens=cu_seqlens
    )
    for row, head in [(0, 0), (boundary - 1, -1), (boundary, 0), (boundary, -1)]:
        torch.testing.assert_close(final[row, head], initial[row, head].float(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda_prefill_token_offsets_above_int32_range():
    if torch.cuda.mem_get_info()[0] < 64 * 1024 ** 3:
        pytest.skip("Packed long-context regression requires 64 GiB of available GPU memory")
    heads, dim, chunk_size = 128, 64, 64
    boundary = 2 ** 31 // (heads * dim)
    second_start = boundary + chunk_size
    tokens = second_start + chunk_size
    cu_seqlens = torch.tensor([0, second_start, tokens], device="cuda", dtype=torch.int32)
    shape = (1, tokens, heads, dim)
    q = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 1
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    gates = torch.zeros_like(q)
    beta = torch.ones(shape[:-1], device="cuda", dtype=torch.bfloat16)
    initial = torch.ones(2, heads, dim, dim, device="cuda", dtype=torch.float32)
    initial[1].mul_(2)
    output, final = kda.chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=gates,
        beta=beta,
        A_log=torch.zeros(heads, device="cuda"),
        g_bias=None,
        cu_seqlens=cu_seqlens,
        scale=1.0,
        initial_state=initial,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        safe_gate=True,
        lower_bound=0.0,
    )
    rows = [0, boundary - 1, boundary, second_start, tokens - 1]
    expected = torch.tensor([1, 1, 1, 2, 2], device="cuda", dtype=output.dtype)[:, None, None].expand(5, heads, dim)
    torch.testing.assert_close(output[0, rows], expected, atol=0, rtol=0)
    torch.testing.assert_close(final, initial, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("config_index", [None, 0, -1], ids=["default", "first-candidate", "last-candidate"])
@pytest.mark.parametrize(
    "seq_lens,key_dim,value_dim",
    [((65, 65), 64, 96), ((3, 65, 129), 128, 80)],
    ids=["equal-length-packed", "ragged-packed"],
)
def test_kda_configs_match_token_recurrence(monkeypatch, config_index, seq_lens, key_dim, value_dim):
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8))
    if config_index is not None:
        for wrapper_name, _ in KERNELS:
            kernel = getattr(kda, wrapper_name)
            config = kernel.configs_gen_func()[config_index]
            monkeypatch.setattr(kda, wrapper_name, functools.partial(kernel, run_config=config))

    # Include partial final chunks, distinct K/V sizes, and V tiles with masked columns.
    batch, tokens, heads = 1, sum(seq_lens), 2
    boundaries = [0, *accumulate(seq_lens)]
    sequences = [(0, start, end) for start, end in zip(boundaries, boundaries[1:])]
    cu_seqlens = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    q, k = [torch.randn(batch, tokens, heads, key_dim, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    v = torch.randn(batch, tokens, heads, value_dim, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(batch, tokens, heads, key_dim, device="cuda") * 0.1
    beta = torch.rand(batch, tokens, heads, device="cuda")
    initial = torch.randn(len(sequences), heads, key_dim, value_dim, device="cuda") * 0.1
    initial_before = initial.clone()
    expected, expected_final = recurrent_reference(q, k, v, g, beta, initial, sequences)

    actual, final = kda.chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )
    torch.testing.assert_close(actual.float().cpu(), expected, atol=4e-3, rtol=3e-2)
    torch.testing.assert_close(final.cpu(), expected_final, atol=8e-3, rtol=3e-2)
    torch.testing.assert_close(initial, initial_before, atol=0, rtol=0)


@pytest.mark.parametrize("fused_gate", [False, True])
@pytest.mark.parametrize("invalid_input", ["batch-dimension", "missing-boundaries"])
def test_kda_requires_packed_inputs(fused_gate, invalid_input):
    batch = 2 if invalid_input == "batch-dimension" else 1
    q = torch.empty(batch, 3, 2, 128)
    inputs = dict(
        q=q,
        k=q,
        v=q,
        beta=torch.empty(batch, 3, 2),
        cu_seqlens=None if invalid_input == "missing-boundaries" else torch.tensor([0, 3, 6]),
    )
    if fused_gate:
        kernel = kda.chunk_kda_with_fused_gate
        inputs.update(raw_g=q, A_log=torch.empty(2), g_bias=None)
    else:
        kernel = kda.chunk_kda
        inputs.update(g=q)
    expected_message = "packed q" if invalid_input == "batch-dimension" else "cu_seqlens is required"
    with pytest.raises(AssertionError, match=expected_message):
        kernel(**inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "heads,input_dtype,output_dtype,precision",
    [
        (2, torch.float32, torch.bfloat16, "ieee"),
        (32, torch.bfloat16, torch.bfloat16, "ieee"),
        (64, torch.float16, torch.float16, "ieee"),
        (64, torch.float32, torch.float32, "ieee"),
        (64, torch.float32, torch.bfloat16, "tf32"),
        (64, torch.float32, torch.bfloat16, "tf32x3"),
    ],
)
def test_split_diagonal_matches_unsplit(monkeypatch, heads, input_dtype, output_dtype, precision):
    if precision != "ieee" and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("TF32 requires SM80+")
    solver = importlib.import_module("lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.solve_tril")
    monkeypatch.setattr(solver, "FLA_TRIL_PRECISION", precision)
    lengths = (1, 16, 1519)
    cu_seqlens = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)
    rows = torch.cat([torch.arange(length, device="cuda") % 64 for length in lengths])
    matrix = torch.randn(1, sum(lengths), heads, 64, device="cuda", dtype=input_dtype) * 0.025
    matrix.mul_((rows[:, None] > torch.arange(64, device="cuda"))[None, :, None, :])
    expected = solver.solve_tril(matrix, cu_seqlens, output_dtype)
    launches = []
    original = solver._invert_64_diagonal_tiles.run

    def observe(*args, **kwargs):
        launches.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver._invert_64_diagonal_tiles, "run", observe)
    actual = solver.solve_tril(matrix, cu_seqlens, output_dtype, split_diagonal=True)
    assert len(launches) == 1
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch,tokens,heads", [(1, 64, 2), (2, 65, 3), (3, 129, 2)])
def test_split_diagonal_matches_unsplit_dense(monkeypatch, batch, tokens, heads):
    solver = importlib.import_module("lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.solve_tril")
    rows = torch.arange(tokens, device="cuda") % 64
    matrix = torch.randn(batch, tokens, heads, 64, device="cuda") * 0.025
    matrix.mul_((rows[:, None] > torch.arange(64, device="cuda"))[None, :, None, :])
    expected = solver.solve_tril(matrix, output_dtype=torch.bfloat16)
    launches = []
    original = solver._invert_64_diagonal_tiles.run

    def observe(*args, **kwargs):
        launches.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver._invert_64_diagonal_tiles, "run", observe)
    actual = solver.solve_tril(matrix, output_dtype=torch.bfloat16, split_diagonal=True)
    assert len(launches) == 1
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "lengths,expect_split",
    [
        ((512,) * 16, True),
        ((64,) * 128, True),
        ((16,) * 16, True),
        ((128,) * 128, True),
        ((1,) * 256, False),
        ((32,), False),
    ],
    ids=["16-requests", "128-requests", "quarter-full-chunks", "16k-tokens", "mostly-empty-chunks", "tiny-batch"],
)
def test_split_diagonal_uses_chunk_occupancy(monkeypatch, lengths, expect_split):
    solver = importlib.import_module("lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.solve_tril")
    cu_seqlens = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)
    rows = torch.cat([torch.arange(length, device="cuda") % 64 for length in lengths])
    matrix = torch.randn(1, sum(lengths), 2, 64, device="cuda") * 0.025
    matrix.mul_((rows[:, None] > torch.arange(64, device="cuda"))[None, :, None, :])
    expected = solver.solve_tril(matrix, cu_seqlens, torch.bfloat16)
    launches = []
    original = solver._invert_64_diagonal_tiles.run

    def observe(*args, **kwargs):
        launches.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver._invert_64_diagonal_tiles, "run", observe)
    actual = solver.solve_tril(matrix, cu_seqlens, torch.bfloat16, split_diagonal=True)
    assert len(launches) == int(expect_split)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
