from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lightllm.platform import ops as ops_mod
from lightllm.platform.ops import OpDispatcher
from lightllm.platform.ops.norm import (
    fused_qk_rms_norm,
    gated_rms_norm,
    grouped_gemma_rms_norm,
    layer_norm,
    qk_rms_norm,
    rms_norm,
)


def test_norm_ops_are_registered_as_all_dispatchers(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_START_ARGS", raising=False)
    for op in (rms_norm, grouped_gemma_rms_norm, gated_rms_norm, layer_norm, qk_rms_norm, fused_qk_rms_norm):
        assert isinstance(op, OpDispatcher)
        assert OpDispatcher.ALL_PLATFORMS in op._overrides


def test_rms_norm_base_impl_variants():
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    weight = torch.randn(16, dtype=torch.bfloat16)
    eps = 1e-6

    # 1. 标准带权重 2D
    out = rms_norm(x=x, weight=weight, eps=eps)
    x_f32 = x.to(torch.float32)
    ref = (x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.to(torch.float32)).to(
        torch.bfloat16
    )
    assert torch.equal(out, ref)

    # 2. 无权重（Gemma4 V-norm / router）+ 3D + 显式 out
    x3d = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    out3d = torch.empty_like(x3d)
    ret3d = rms_norm(x=x3d, weight=None, eps=eps, out=out3d)
    assert ret3d is out3d
    x3d_f32 = x3d.to(torch.float32)
    ref3d = (x3d_f32 * torch.rsqrt(x3d_f32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
    assert torch.equal(ret3d, ref3d)

    # 3. 非连续切片原位 out is x（DeepSeek MLA kv_a_layernorm 场景）
    buf = torch.randn(3, 2, 24, dtype=torch.bfloat16)
    expected_slice = rms_norm(x=buf[:, :, :16].clone(), weight=weight, eps=eps)
    tail_before = buf[:, :, 16:].clone()
    view = buf[:, :, :16]
    ret_view = rms_norm(x=view, weight=weight, eps=eps, out=view)
    assert ret_view is view
    assert torch.equal(buf[:, :, :16], expected_slice)
    assert torch.equal(buf[:, :, 16:], tail_before)

    # 4. 空批次安全返回（含显式 out）
    empty_x = torch.empty((0, 16), dtype=torch.bfloat16)
    empty_out = rms_norm(x=empty_x, weight=weight, eps=eps)
    assert empty_out.shape == (0, 16)
    assert empty_out.dtype == torch.bfloat16
    empty_buf = torch.empty((0, 16), dtype=torch.float32)
    assert rms_norm(x=empty_x, weight=weight, eps=eps, out=empty_buf) is empty_buf


def test_grouped_gemma_rms_norm_base_impl():
    torch.manual_seed(1)
    branches = 4
    dim = 8
    x = torch.randn(3, branches * dim, dtype=torch.bfloat16)
    weight = torch.randn(branches * dim, dtype=torch.bfloat16)
    eps = 1e-6

    out = grouped_gemma_rms_norm(x=x, weight=weight, branches=branches, eps=eps)
    x_g = x.to(torch.float32).reshape(3, branches, dim)
    w_g = weight.to(torch.float32).reshape(1, branches, dim)
    ref = ((x_g * torch.rsqrt(x_g.pow(2).mean(dim=-1, keepdim=True) + eps)) * (1.0 + w_g)).to(torch.bfloat16)
    assert torch.equal(out, ref.reshape(3, branches * dim))

    empty_out = grouped_gemma_rms_norm(
        x=torch.empty((0, branches * dim), dtype=torch.bfloat16),
        weight=weight,
        branches=branches,
        eps=eps,
    )
    assert empty_out.shape == (0, branches * dim)


@pytest.mark.parametrize("gate_type", ["silu", "sigmoid"])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("round_before_gate", [True, False])
@pytest.mark.parametrize("with_bias", [True, False])
def test_gated_rms_norm_base_impl(gate_type, norm_before_gate, round_before_gate, with_bias):
    torch.manual_seed(2)
    tokens, heads, n = 3, 2, 16
    x = torch.randn(tokens * heads, n, dtype=torch.bfloat16)
    weight = torch.randn(n, dtype=torch.bfloat16)
    bias = torch.randn(n, dtype=torch.bfloat16) if with_bias else None
    # 模拟 GDN 的非连续 3D 门控切片
    packed = torch.randn(tokens, heads, n * 2, dtype=torch.bfloat16)
    z_slice = packed[:, :, :n]
    out_buf = torch.empty_like(x)

    ret = gated_rms_norm(
        x=x,
        weight=weight,
        bias=bias,
        eps=1e-6,
        z=z_slice,
        out=out_buf,
        group_size=8,
        norm_before_gate=norm_before_gate,
        gate_type=gate_type,
        round_before_gate=round_before_gate,
    )
    assert ret is out_buf

    # 与连续 2D z 结果完全一致
    ref = gated_rms_norm(
        x=x,
        weight=weight,
        bias=bias,
        eps=1e-6,
        z=z_slice.contiguous().reshape(tokens * heads, n),
        group_size=8,
        norm_before_gate=norm_before_gate,
        gate_type=gate_type,
        round_before_gate=round_before_gate,
    )
    assert torch.equal(ret, ref)


def test_layer_norm_base_impl():
    torch.manual_seed(3)
    x = torch.randn(5, 32, dtype=torch.bfloat16)
    weight = torch.randn(32, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.bfloat16)
    eps = 1e-5

    out = layer_norm(x=x, weight=weight, bias=bias, eps=eps)
    ref = F.layer_norm(x, (32,), weight=weight, bias=bias, eps=eps)
    assert torch.equal(out, ref)

    buf = torch.empty_like(x)
    ret = layer_norm(x=x, weight=weight, bias=None, eps=eps, out=buf)
    assert ret is buf
    assert torch.equal(ret, F.layer_norm(x, (32,), weight=weight, bias=None, eps=eps))

    empty_x = torch.empty((0, 32), dtype=torch.bfloat16)
    empty_buf = torch.empty((0, 32), dtype=torch.bfloat16)
    assert layer_norm(x=empty_x, weight=weight, bias=bias, eps=eps).shape == (0, 32)
    assert layer_norm(x=empty_x, weight=weight, bias=bias, eps=eps, out=empty_buf) is empty_buf


def test_qk_and_fused_qk_rms_norm_base_impl():
    torch.manual_seed(4)
    tokens, q_heads, k_heads, head_dim = 3, 4, 2, 16
    eps = 1e-6

    # 1. qk_rms_norm 原位 + 非连续切片
    packed_kv = torch.randn(tokens, (k_heads + 2) * head_dim, dtype=torch.bfloat16)
    w_k = torch.randn(head_dim, dtype=torch.bfloat16)
    v_before = packed_kv[:, k_heads * head_dim :].clone()
    k_view = packed_kv[:, : k_heads * head_dim]
    k_ref = rms_norm(x=k_view.clone().reshape(tokens, k_heads, head_dim), weight=w_k, eps=eps).reshape_as(k_view)
    ret_k = qk_rms_norm(x=k_view, weight=w_k, eps=eps)
    assert ret_k is k_view
    assert torch.equal(k_view, k_ref)
    assert torch.equal(packed_kv[:, k_heads * head_dim :], v_before)

    # 2. fused_qk_rms_norm（fp32_multiply=True 与 False）
    w_q = torch.randn(head_dim, dtype=torch.bfloat16)
    q_in = torch.randn(tokens, q_heads * head_dim, dtype=torch.bfloat16)
    k_in = torch.randn(tokens, k_heads * head_dim, dtype=torch.bfloat16)

    q_fp32 = q_in.clone()
    k_fp32 = k_in.clone()
    rq, rk = fused_qk_rms_norm(q=q_fp32, k=k_fp32, w_q=w_q, w_k=w_k, eps=eps, fp32_multiply=True)
    assert rq is q_fp32 and rk is k_fp32
    assert torch.equal(
        q_fp32,
        rms_norm(x=q_in.reshape(tokens, q_heads, head_dim), weight=w_q, eps=eps).reshape_as(q_in),
    )
    assert torch.equal(
        k_fp32,
        rms_norm(x=k_in.reshape(tokens, k_heads, head_dim), weight=w_k, eps=eps).reshape_as(k_in),
    )

    q_lowp = q_in.clone()
    k_lowp = k_in.clone()
    rq2, rk2 = fused_qk_rms_norm(q=q_lowp, k=k_lowp, w_q=w_q, w_k=w_k, eps=eps, fp32_multiply=False)
    assert rq2 is q_lowp and rk2 is k_lowp
    q_normed_lowp = rms_norm(x=q_in.reshape(tokens, q_heads, head_dim), weight=None, eps=eps)
    assert torch.equal(q_lowp, (q_normed_lowp * w_q).to(torch.bfloat16).reshape_as(q_in))

    # 3. 校验失败具备原子性：k 不合法时不得先原地修改 q；head_dim=0 报 AssertionError
    q_snapshot = q_in.clone()
    bad_k = torch.randn(tokens, head_dim + 1, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="must be divisible by head_dim"):
        fused_qk_rms_norm(q=q_snapshot, k=bad_k, w_q=w_q, w_k=w_k, eps=eps)
    assert torch.equal(q_snapshot, q_in)

    with pytest.raises(AssertionError, match="same number of tokens"):
        fused_qk_rms_norm(
            q=torch.empty((3, 0), dtype=torch.bfloat16),
            k=torch.empty((0, head_dim), dtype=torch.bfloat16),
            w_q=w_q,
            w_k=w_k,
            eps=eps,
        )

    empty_w = torch.empty((0,), dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="head_dim must be positive"):
        qk_rms_norm(x=q_in.clone(), weight=empty_w, eps=eps)
    with pytest.raises(AssertionError, match="head_dim must be positive"):
        fused_qk_rms_norm(q=q_in.clone(), k=k_in.clone(), w_q=empty_w, w_k=empty_w, eps=eps)


def test_norm_op_can_be_overridden_per_platform(monkeypatch):
    # 验证硬件后端注册定制实现时可无侵入覆写 "all" 基础实现（测试结束后还原）
    saved_overrides = dict(rms_norm._overrides)
    saved_active = rms_norm._active
    try:
        monkeypatch.setattr(
            target=ops_mod,
            name="get_env_start_args",
            value=lambda: SimpleNamespace(hardware_platform="fake_accel"),
        )
        called = 0

        @rms_norm.register(platforms=("fake_accel",))
        def _custom_rms_norm(x, weight, eps, out=None):
            nonlocal called
            called += 1
            return x + 1

        x = torch.zeros(2, 4, dtype=torch.float32)
        res = rms_norm(x=x, weight=None, eps=1e-6)
        assert called == 1
        assert torch.equal(res, torch.ones_like(x))
    finally:
        rms_norm._overrides.clear()
        rms_norm._overrides.update(saved_overrides)
        rms_norm._active = saved_active


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required to cross-check Triton norm kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_norm_base_impls_match_triton_kernels_on_cuda(dtype):
    from lightllm.common.basemodel.triton_kernel.norm.gated_rmsnorm import gated_rmsnorm_forward
    from lightllm.common.basemodel.triton_kernel.norm.layernorm import layernorm_forward
    from lightllm.common.basemodel.triton_kernel.norm.qk_norm import qk_rmsnorm_forward, qk_rmsnorm_fused_forward
    from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm, rmsnorm_forward

    torch.manual_seed(42)
    device = torch.device("cuda")
    eps = 1e-6
    atol = 1e-2 if dtype == torch.bfloat16 else 2e-3

    # 1. rms_norm (带权重 & 无权重)
    x = torch.randn(8, 256, dtype=dtype, device=device)
    w = torch.randn(256, dtype=dtype, device=device)
    assert torch.allclose(
        rms_norm(x=x, weight=w, eps=eps),
        rmsnorm_forward(x=x, weight=w, eps=eps),
        atol=atol,
        rtol=1e-2,
    )
    assert torch.allclose(
        rms_norm(x=x, weight=None, eps=eps),
        rmsnorm_forward(x=x, weight=None, eps=eps),
        atol=atol,
        rtol=1e-2,
    )

    # 2. grouped_gemma_rms_norm
    branches = 4
    w_g = torch.randn(256, dtype=dtype, device=device)
    assert torch.allclose(
        grouped_gemma_rms_norm(x=x, weight=w_g, branches=branches, eps=eps),
        grouped_gemma_rmsnorm(x=x, weight=w_g, branches=branches, eps=eps),
        atol=atol,
        rtol=1e-2,
    )

    # 3. gated_rms_norm
    z = torch.randn(8, 256, dtype=dtype, device=device)
    b = torch.randn(256, dtype=dtype, device=device)
    for gate_type in ("silu", "sigmoid"):
        for norm_before_gate in (True, False):
            for round_before_gate in (True, False):
                base_out = gated_rms_norm(
                    x=x,
                    weight=w,
                    bias=b,
                    eps=eps,
                    z=z,
                    group_size=128,
                    norm_before_gate=norm_before_gate,
                    gate_type=gate_type,
                    round_before_gate=round_before_gate,
                )
                tri_out = gated_rmsnorm_forward(
                    x=x,
                    weight=w,
                    bias=b,
                    eps=eps,
                    z=z,
                    group_size=128,
                    norm_before_gate=norm_before_gate,
                    gate_type=gate_type,
                    round_before_gate=round_before_gate,
                )
                assert torch.allclose(base_out, tri_out, atol=atol, rtol=1e-2)

    # 4. layer_norm
    assert torch.allclose(
        layer_norm(x=x, weight=w, bias=b, eps=eps),
        layernorm_forward(x=x, weight=w, bias=b, eps=eps),
        atol=atol,
        rtol=1e-2,
    )

    # 5. qk_rms_norm
    head_dim = 64
    w_q = torch.randn(head_dim, dtype=dtype, device=device)
    w_k = torch.randn(head_dim, dtype=dtype, device=device)
    q_base = torch.randn(8, 4 * head_dim, dtype=dtype, device=device)
    q_tri = q_base.clone()
    qk_rms_norm(x=q_base, weight=w_q, eps=eps)
    qk_rmsnorm_forward(x=q_tri, weight=w_q, eps=eps)
    assert torch.allclose(q_base, q_tri, atol=atol, rtol=1e-2)

    # 6. fused_qk_rms_norm (fp32_multiply=False & True)
    for fp32_multiply in (False, True):
        q1 = torch.randn(8, 4 * head_dim, dtype=dtype, device=device)
        k1 = torch.randn(8, 2 * head_dim, dtype=dtype, device=device)
        q2, k2 = q1.clone(), k1.clone()
        fused_qk_rms_norm(q=q1, k=k1, w_q=w_q, w_k=w_k, eps=eps, fp32_multiply=fp32_multiply)
        qk_rmsnorm_fused_forward(q=q2, k=k2, w_q=w_q, w_k=w_k, eps=eps, fp32_multiply=fp32_multiply)
        assert torch.allclose(q1, q2, atol=atol, rtol=1e-2)
        assert torch.allclose(k1, k2, atol=atol, rtol=1e-2)
