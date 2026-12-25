import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.fused_gdn_gating import fused_gdn_gating
from lightllm.models.deepseek3_2.triton_kernel.topk_index_to_mem_index import trans_topk_index_to_mem_index
from lightllm.models.glm5_next_mtp.triton_kernel.fused_eh_norm import fused_mtp_norm
from lightllm.models.qwen3next.triton_kernel.shared_expert_gate import sigmoid_mul_
from lightllm.models.vit.triton_kernel.rms_norm_vit import qk_rms_norm, rms_norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _to_column_major(t: torch.Tensor) -> torch.Tensor:
    """Create a column-major (Fortran-ordered) view with identical logical shape and values."""
    if t.ndim == 2:
        m, n = t.shape
        buf = torch.empty((n, m), dtype=t.dtype, device=t.device)
        view = buf.t()
        view.copy_(t)
        assert view.shape == (m, n) and view.stride() == (1, m)
        return view
    if t.ndim == 3:
        b, s, d = t.shape
        buf = torch.empty((d, s, b), dtype=t.dtype, device=t.device)
        view = buf.permute(2, 1, 0)
        view.copy_(t)
        assert view.shape == (b, s, d) and view.stride() == (1, b, b * s)
        return view
    if t.ndim == 4:
        d0, d1, d2, d3 = t.shape
        buf = torch.empty((d3, d2, d1, d0), dtype=t.dtype, device=t.device)
        view = buf.permute(3, 2, 1, 0)
        view.copy_(t)
        assert view.shape == (d0, d1, d2, d3) and view.stride() == (1, d0, d0 * d1, d0 * d1 * d2)
        return view
    raise ValueError(f"Unsupported rank {t.ndim}")


def _to_strided_1d(t: torch.Tensor, step: int = 3) -> torch.Tensor:
    assert t.ndim == 1
    buf = torch.full((t.shape[0] * step,), -777.0 if t.is_floating_point() else -777, dtype=t.dtype, device=t.device)
    view = buf[::step]
    view.copy_(t)
    assert view.shape == t.shape and view.stride() == (step,)
    return view


def test_fused_gdn_gating_column_major_and_strided_vectors():
    torch.manual_seed(2026)
    batch, heads = 13, 24
    a = torch.randn((batch, heads), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((batch, heads), device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn((heads,), device="cuda", dtype=torch.float32)
    dt_bias = torch.randn((heads,), device="cuda", dtype=torch.float32)

    g_ref, beta_ref = fused_gdn_gating(a_log, a, b, dt_bias)
    g_cm, beta_cm = fused_gdn_gating(
        _to_strided_1d(a_log),
        _to_column_major(a),
        _to_column_major(b),
        _to_strided_1d(dt_bias),
    )
    torch.testing.assert_close(g_cm, g_ref, rtol=0, atol=0)
    torch.testing.assert_close(beta_cm, beta_ref, rtol=0, atol=0)

    g_empty, beta_empty = fused_gdn_gating(a_log, a[:0], b[:0], dt_bias)
    assert g_empty.shape == (0, heads) and beta_empty.shape == (0, heads)


@pytest.mark.parametrize(
    "x_shape,gate_shape",
    [
        ((11, 96), (11, 96)),
        ((11, 96), (11, 1)),
        ((3, 5, 96), (3, 5, 96)),
        ((3, 5, 96), (3, 5, 1)),
        ((2, 3, 4, 64), (2, 3, 4, 64)),
    ],
)
def test_sigmoid_mul_column_major_views(x_shape, gate_shape):
    torch.manual_seed(2027)
    x = torch.randn(x_shape, device="cuda", dtype=torch.bfloat16) * 2
    gate = torch.randn(gate_shape, device="cuda", dtype=torch.bfloat16) * 3

    expected = x.clone()
    sigmoid_mul_(expected, gate)

    x_cm = _to_column_major(x)
    gate_cm = _to_column_major(gate)
    out = sigmoid_mul_(x_cm, gate_cm)
    assert out is x_cm
    torch.testing.assert_close(x_cm, expected, rtol=0, atol=0)

    empty = torch.empty((0, x_shape[-1]), device="cuda", dtype=torch.bfloat16)
    empty_gate = torch.empty((0, gate_shape[-1]), device="cuda", dtype=torch.bfloat16)
    assert sigmoid_mul_(empty, empty_gate).shape == (0, x_shape[-1])


@pytest.mark.parametrize("shape", [(9, 192), (3, 5, 192), (2, 3, 4, 64)])
@pytest.mark.parametrize("round_before_weight", [False, True])
def test_vit_rms_norm_and_qk_rms_norm_column_major(shape, round_before_weight):
    torch.manual_seed(2028)
    x = torch.randn(shape, device="cuda", dtype=torch.float16)
    w = torch.randn((shape[-1],), device="cuda", dtype=torch.float16)

    ref = rms_norm(x, w, eps=1e-5, round_norm_before_weight=round_before_weight)
    cm = rms_norm(
        _to_column_major(x),
        _to_strided_1d(w),
        eps=1e-5,
        round_norm_before_weight=round_before_weight,
    )
    assert cm.is_contiguous()
    torch.testing.assert_close(cm, ref, rtol=0, atol=0)

    qkv = torch.randn((5, 3, 4, 64), device="cuda", dtype=torch.bfloat16)
    qw = torch.randn((64,), device="cuda", dtype=torch.bfloat16)
    kw = torch.randn((64,), device="cuda", dtype=torch.bfloat16)
    q_ref, k_ref = qk_rms_norm(qkv, qw, kw, 1e-5)
    q_cm, k_cm = qk_rms_norm(_to_column_major(qkv), _to_strided_1d(qw), _to_strided_1d(kw), 1e-5)
    assert q_cm.is_contiguous() and k_cm.is_contiguous()
    torch.testing.assert_close(q_cm, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(k_cm, k_ref, rtol=0, atol=0)


@pytest.mark.parametrize("hidden_size", [64, 96, 384, 1024])
def test_fused_mtp_norm_column_major_non_pow2_and_strided_weights(hidden_size):
    torch.manual_seed(2029)
    rows = 11
    e = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16)
    p = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16)
    weights = tuple(torch.randn((hidden_size,), device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0 for _ in range(3))

    e_ref, p_ref = e.clone(), p.clone()
    out_ref = fused_mtp_norm(e_ref, p_ref, weights[0], weights[1], weights[2], eps=1e-5)

    e_cm, p_cm = _to_column_major(e), _to_column_major(p)
    w_strided = tuple(_to_strided_1d(w) for w in weights)
    out_cm = fused_mtp_norm(e_cm, p_cm, w_strided[0], w_strided[1], w_strided[2], eps=1e-5)

    assert out_cm.is_contiguous()
    torch.testing.assert_close(out_cm, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(e_cm, e_ref, rtol=0, atol=0)
    torch.testing.assert_close(p_cm, p_ref, rtol=0, atol=0)

    out_empty = fused_mtp_norm(e[:0], p[:0], weights[0], weights[1], weights[2], eps=1e-5)
    assert out_empty.shape == (0, 2 * hidden_size)


def test_trans_topk_index_to_mem_index_column_major_strided_and_oob():
    torch.manual_seed(2030)
    batch_size = 7
    topk = 2048
    ragged_size = 128
    topk_index = torch.randint(-1, ragged_size, (batch_size, topk), device="cuda", dtype=torch.int32)
    topk_index[0, 0] = -5
    topk_index[0, 1] = ragged_size + 10
    ragged_mem_index = torch.arange(0, ragged_size, device="cuda", dtype=torch.int32) + 100

    ref = trans_topk_index_to_mem_index(topk_index, ragged_mem_index)
    assert ref[0, 0].item() == -1 and ref[0, 1].item() == -1

    cm = trans_topk_index_to_mem_index(_to_column_major(topk_index), _to_strided_1d(ragged_mem_index, step=2))
    assert cm.is_contiguous()
    assert torch.equal(cm, ref)

    empty = trans_topk_index_to_mem_index(topk_index[:0], ragged_mem_index)
    assert empty.shape == (0, topk) and empty.is_contiguous()
