"""Numerical and storage-contract tests for the Qwen3 norm/RoPE fusion."""

import importlib.util
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_kernel(name, relative_path):
    # Keep these kernel tests usable with just torch/triton, without importing
    # the serving stack via lightllm.common.basemodel.__init__.
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


qk_rmsnorm_rope_forward = _load_kernel(
    "_test_qk_norm_rope", "lightllm/common/basemodel/triton_kernel/norm/qk_norm_rope.py"
).qk_rmsnorm_rope_forward
qk_rmsnorm_fused_forward = _load_kernel(
    "_test_qk_norm", "lightllm/common/basemodel/triton_kernel/norm/qk_norm.py"
).qk_rmsnorm_fused_forward
rotary_emb_fwd = _load_kernel("_test_qk_rope", "lightllm/models/llama/triton_kernel/rotary_emb.py").rotary_emb_fwd


def _torch_reference(x, weight, cos, sin, eps):
    values = x.float().reshape(x.shape[0], -1, weight.numel())
    normalized = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)).to(x.dtype)
    normalized = (normalized * weight).to(x.dtype)
    first, second = normalized.chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    # Keep the low-precision intermediates of the two-kernel implementation:
    # neither RMSNorm's weight multiply nor RoPE may stay in FP32 throughout.
    first_cos = (first * cos).to(x.dtype)
    second_sin = (second * sin).to(x.dtype)
    first_sin = (first * sin).to(x.dtype)
    second_cos = (second * cos).to(x.dtype)
    return torch.cat((first_cos - second_sin, first_sin + second_cos), dim=-1).reshape_as(x)


def _legacy_reference(q, k, w_q, w_k, cos, sin, eps):
    q, k = q.contiguous().clone(), k.contiguous().clone()
    qk_rmsnorm_fused_forward(q, k, w_q, w_k, eps=eps, fp32_multiply=False)
    head_dim = w_q.numel()
    # The old RoPE kernel addresses both tables with cos's strides. Supply
    # value-equivalent contiguous tables so it remains a valid reference when
    # the fused kernel is being tested with independently strided cos and sin.
    rotary_emb_fwd(
        q.view(q.shape[0], -1, head_dim),
        k.view(k.shape[0], -1, head_dim),
        cos.contiguous(),
        sin.contiguous(),
    )
    return q, k


def _assert_close(actual, expected):
    # FP32 reduction order can move a normalized value across a rounding
    # boundary. A separate exact test below isolates intermediate rounding.
    tolerance = 2e-2 if actual.dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def _make_inputs(tokens, q_heads, k_heads, head_dim, dtype, layout):
    q_width, k_width = q_heads * head_dim, k_heads * head_dim
    unwritten = []
    if layout == "strided":
        q_storage = torch.randn(2 * tokens + 2, 2 * q_width + 3, device="cuda", dtype=dtype)
        kv_storage = torch.randn(2 * tokens + 2, 6 * k_width + 3, device="cuda", dtype=dtype)
        q = q_storage[1 : 1 + 2 * tokens : 2, 1 : 1 + 2 * q_width : 2]
        k = kv_storage[1 : 1 + 2 * tokens : 2, 1 : 1 + 3 * k_width : 3]
        for storage, column_stop, column_step in (
            (q_storage, 1 + 2 * q_width, 2),
            (kv_storage, 1 + 3 * k_width, 3),
        ):
            written = torch.zeros_like(storage, dtype=torch.bool)
            written[1 : 1 + 2 * tokens : 2, 1:column_stop:column_step] = True
            unwritten.append((storage, storage.clone(), ~written))
    else:
        q = torch.randn(tokens, q_width, device="cuda", dtype=dtype)
        if layout == "kv_slice":
            kv = torch.randn(tokens, 2 * k_width, device="cuda", dtype=dtype)
            k = kv[:, :k_width]
            unwritten.append((kv[:, k_width:], kv[:, k_width:].clone(), None))
        else:
            k = torch.randn(tokens, k_width, device="cuda", dtype=dtype)
    return q, k, unwritten


def _check_case(q, k, w_q, w_k, cos, sin, unwritten, eps=1e-6):
    q_expected = _torch_reference(q, w_q, cos, sin, eps)
    k_expected = _torch_reference(k, w_k, cos, sin, eps)
    q_legacy, k_legacy = _legacy_reference(q, k, w_q, w_k, cos, sin, eps)
    immutable = [(value, value.clone()) for value in (w_q, w_k, cos, sin)]
    q_out, k_out = qk_rmsnorm_rope_forward(q, k, w_q, w_k, cos, sin, eps=eps)
    assert q_out is q and k_out is k
    for actual, expected, legacy in ((q, q_expected, q_legacy), (k, k_expected, k_legacy)):
        _assert_close(actual, expected)
        _assert_close(actual, legacy)
    for actual, before, mask in unwritten:
        if mask is not None:
            actual, before = actual[mask], before[mask]
        torch.testing.assert_close(actual, before, rtol=0, atol=0)
    for actual, before in immutable:
        torch.testing.assert_close(actual, before, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "tokens,q_heads,k_heads,head_dim,layout",
    [
        (1, 8, 2, 64, "contiguous"),
        (7, 12, 3, 128, "kv_slice"),
        (33, 8, 8, 256, "strided"),
        (257, 16, 4, 128, "kv_slice"),
        (1024, 8, 2, 64, "contiguous"),
    ],
)
def test_qk_norm_rope_matches_references(tokens, q_heads, k_heads, head_dim, layout, dtype):
    torch.manual_seed(17)
    q, k, unwritten = _make_inputs(tokens, q_heads, k_heads, head_dim, dtype, layout)
    # Zero and small heads exercise epsilon handling without overflowing norm.
    q[0, :head_dim].zero_()
    k[0, :head_dim].mul_(1e-4)
    w_q = torch.randn(head_dim, device="cuda", dtype=dtype)
    w_k = torch.randn(head_dim, device="cuda", dtype=dtype)
    angles = torch.randn(tokens, head_dim // 2, device="cuda")
    _check_case(q, k, w_q, w_k, angles.cos().to(dtype), angles.sin().to(dtype), unwritten)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qk_norm_rope_independent_table_strides(dtype):
    torch.manual_seed(23)
    tokens, head_dim = 17, 128
    q, k, unwritten = _make_inputs(tokens, 8, 2, head_dim, dtype, "strided")
    cos_storage = torch.full((2 * tokens + 2, head_dim + 3), 7, device="cuda", dtype=dtype)
    sin_storage = torch.full((3 * tokens + 2, 3 * head_dim // 2 + 5), -7, device="cuda", dtype=dtype)
    cos = cos_storage[1 : 1 + 2 * tokens : 2, 1 : 1 + head_dim : 2]
    sin = sin_storage[1 : 1 + 3 * tokens : 3, 2 : 2 + 3 * head_dim // 2 : 3]
    angles = torch.randn(tokens, head_dim // 2, device="cuda")
    cos.copy_(angles.cos())
    sin.copy_(angles.sin())
    assert cos.stride(0) != sin.stride(0) and cos.stride(1) != sin.stride(1)
    unwritten.extend([(table, table.clone(), None) for table in (cos_storage, sin_storage)])
    weights = [torch.randn(head_dim, device="cuda", dtype=dtype) for _ in range(2)]
    _check_case(q, k, *weights, cos, sin, unwritten)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qk_norm_rope_preserves_intermediate_rounding(dtype):
    head_dim = 64
    # The sum of squares is exactly representable, isolating cast placement
    # from different FP32 reduction trees in torch and Triton.
    q = torch.tensor([0.5, 1.5], device="cuda", dtype=dtype).repeat(head_dim).reshape(1, -1)
    k = torch.tensor([-0.5, 1.5], device="cuda", dtype=dtype).repeat(head_dim // 2).reshape(1, -1)
    w_q = torch.linspace(0.3, 1.7, head_dim, device="cuda", dtype=dtype)
    w_k = w_q.flip(0).contiguous()
    # Binary scaling is exact here, so compiler FMA decisions in RoPE cannot
    # introduce a separate product-rounding difference from the torch oracle.
    cos = torch.full((1, head_dim // 2), 0.5, device="cuda", dtype=dtype)
    sin = torch.full_like(cos, 0.25)
    q_expected = _torch_reference(q, w_q, cos, sin, 1e-6)
    k_expected = _torch_reference(k, w_k, cos, sin, 1e-6)
    q_legacy, k_legacy = _legacy_reference(q, k, w_q, w_k, cos, sin, 1e-6)
    qk_rmsnorm_rope_forward(q, k, w_q, w_k, cos, sin)
    for actual, expected, legacy in ((q, q_expected, q_legacy), (k, k_expected, k_legacy)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, legacy, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qk_norm_rope_empty_tokens(dtype):
    q = torch.empty(0, 8 * 128, device="cuda", dtype=dtype)
    k = torch.empty(0, 2 * 128, device="cuda", dtype=dtype)
    weight = torch.ones(128, device="cuda", dtype=dtype)
    table = torch.empty(0, 64, device="cuda", dtype=dtype)
    q_out, k_out = qk_rmsnorm_rope_forward(q, k, weight, weight, table, table)
    assert q_out is q and k_out is k
    assert q.numel() == 0 and k.numel() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qk_norm_rope_cuda_graph_replay_with_changed_inputs(dtype):
    torch.manual_seed(31)
    tokens, head_dim = 7, 128
    q = torch.randn(tokens, 8 * head_dim, device="cuda", dtype=dtype)
    kv = torch.randn(tokens, 4 * head_dim, device="cuda", dtype=dtype)
    k = kv[:, : 2 * head_dim]
    w_q, w_k = [torch.randn(head_dim, device="cuda", dtype=dtype) for _ in range(2)]
    angles = torch.randn(tokens, head_dim // 2, device="cuda")
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)

    def run():
        qk_rmsnorm_rope_forward(q, k, w_q, w_k, cos, sin)

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        run()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(2):
        q.normal_()
        kv.normal_()
        w_q.normal_()
        w_k.normal_()
        angles.normal_()
        cos.copy_(angles.cos())
        sin.copy_(angles.sin())
        q_expected = _torch_reference(q, w_q, cos, sin, 1e-6)
        k_expected = _torch_reference(k, w_k, cos, sin, 1e-6)
        q_legacy, k_legacy = _legacy_reference(q, k, w_q, w_k, cos, sin, 1e-6)
        v_before = kv[:, 2 * head_dim :].clone()
        graph.replay()
        for actual, expected, legacy in ((q, q_expected, q_legacy), (k, k_expected, k_legacy)):
            _assert_close(actual, expected)
            _assert_close(actual, legacy)
        torch.testing.assert_close(kv[:, 2 * head_dim :], v_before, rtol=0, atol=0)
