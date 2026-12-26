import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.mtp_fused_recurrent import (
    mtp_fused_recurrent_gated_delta_rule,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops import l2norm as l2norm_module
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_o import (
    chunk_fwd_o,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.cumsum import (
    chunk_local_cumsum_scalar,
    chunk_local_cumsum_vector,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.solve_tril import (
    solve_tril,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.wy_fast import (
    recompute_w_u_fwd,
)
from lightllm.common.attention.backend.kernels.sparse_mla.prefill_nsa_params import (
    prefill_nsa_params,
)


def _make_strided_with_sentinel(t: torch.Tensor, axis: int = -1, sentinel: float = -77.0):
    axis = axis if axis >= 0 else t.ndim + axis
    wide_shape = list(t.shape)
    wide_shape[axis] = t.shape[axis] * 2
    fill_val = int(sentinel) if not t.is_floating_point() else sentinel
    wide = torch.full(wide_shape, fill_val, dtype=t.dtype, device=t.device)
    slicer = [slice(None)] * t.ndim
    slicer[axis] = slice(0, None, 2)
    wide[tuple(slicer)] = t
    gap_slicer = [slice(None)] * t.ndim
    gap_slicer[axis] = slice(1, None, 2)
    return wide[tuple(slicer)], wide, tuple(gap_slicer), fill_val


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefill_nsa_params_strided_views_and_empty():
    torch.manual_seed(0)
    dev = "cuda"
    lengths = [13, 260, 0, 19]
    total = sum(lengths)
    cu_q = torch.tensor([0, 13, 273, 273, total], dtype=torch.int32, device=dev)
    cu_kv = torch.tensor([100, 200, 500, 500, 600], dtype=torch.int32, device=dev)
    b_req = torch.tensor([7, 3, 11, 5], dtype=torch.int32, device=dev)
    pos = torch.arange(total, dtype=torch.int32, device=dev) + 10

    ref_seq, ref_req, ref_start = prefill_nsa_params(pos, b_req, cu_q, cu_kv)

    for idx in range(4):
        args = [pos, b_req, cu_q, cu_kv]
        view, wide, gap_slicer, fill_val = _make_strided_with_sentinel(args[idx], axis=0, sentinel=9999)
        args[idx] = view
        got_seq, got_req, got_start = prefill_nsa_params(*args)
        assert got_seq.is_contiguous() and got_req.is_contiguous() and got_start.is_contiguous()
        assert torch.equal(got_seq, ref_seq)
        assert torch.equal(got_req, ref_req)
        assert torch.equal(got_start, ref_start)
        assert (wide[gap_slicer] == fill_val).all()

    # All four strided simultaneously + empty guard
    pos_s, _, _, _ = _make_strided_with_sentinel(pos, axis=0)
    req_s, _, _, _ = _make_strided_with_sentinel(b_req, axis=0)
    cuq_s, _, _, _ = _make_strided_with_sentinel(cu_q, axis=0)
    cukv_s, _, _, _ = _make_strided_with_sentinel(cu_kv, axis=0)
    s1, s2, s3 = prefill_nsa_params(pos_s, req_s, cuq_s, cukv_s)
    assert torch.equal(s1, ref_seq) and torch.equal(s2, ref_req) and torch.equal(s3, ref_start)

    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    zero_cu = torch.zeros((1,), dtype=torch.int32, device=dev)
    e1, e2, e3 = prefill_nsa_params(empty_i32, empty_i32, zero_cu, zero_cu)
    assert e1.numel() == 0 and e2.numel() == 0 and e3.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mtp_fused_recurrent_strided_inputs_and_state_views():
    torch.manual_seed(0)
    dev = "cuda"
    T, H, HV, K, V = 6, 2, 4, 64, 64
    num_slots = 16

    base = dict(
        q=torch.randn(1, T, H, K, dtype=torch.bfloat16, device=dev),
        k=torch.randn(1, T, H, K, dtype=torch.bfloat16, device=dev),
        v=torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=dev),
        initial_state=torch.randn(num_slots, HV, K, V, dtype=torch.float32, device=dev) * 0.2,
        cu_seqlens=torch.tensor([0, 3, 5, 6], dtype=torch.int64, device=dev),
        ssm_state_indices=torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int32, device=dev),
        ssm_state_write_indices=torch.tensor([[10, 11, 12], [13, 14, 0], [15, 0, 0]], dtype=torch.int32, device=dev),
        num_accepted_tokens=torch.tensor([2, 1, 3], dtype=torch.int32, device=dev),
        A_log=torch.randn(HV, dtype=torch.float32, device=dev) * 0.1,
        dt_bias=torch.randn(HV, dtype=torch.float32, device=dev) * 0.1,
        a_raw=torch.randn(T, HV, dtype=torch.bfloat16, device=dev),
        b_raw=torch.randn(T, HV, dtype=torch.bfloat16, device=dev),
    )

    ref_args = {k: v.clone() for k, v in base.items()}
    o_ref, st_ref = mtp_fused_recurrent_gated_delta_rule(**ref_args)

    # Probe [::2] strided views along the innermost dimension of each parameter one at a time,
    # including in-place updates on a strided initial_state view without touching sentinel gaps.
    for param_name in list(base.keys()):
        args = {k: v.clone() for k, v in base.items()}
        view, wide, gap_slicer, fill_val = _make_strided_with_sentinel(args[param_name], axis=-1, sentinel=-55.0)
        args[param_name] = view
        o_got, st_got = mtp_fused_recurrent_gated_delta_rule(**args)
        assert st_got is view if param_name == "initial_state" else True
        tol = 1e-6 if param_name == "initial_state" else 0
        torch.testing.assert_close(o_got, o_ref, atol=tol, rtol=tol)
        torch.testing.assert_close(st_got, st_ref, atol=tol, rtol=tol)
        assert torch.equal(wide[gap_slicer], torch.full_like(wide[gap_slicer], fill_val))

    # Also test slot-strided initial_state (axis=0) and row-strided indices (axis=0) together
    args_all = {k: _make_strided_with_sentinel(v.clone(), axis=0, sentinel=-33.0)[0] for k, v in base.items()}
    # Restore batch=1 for 4D q/k/v while striding token axis=1
    for qkv_name in ("q", "k", "v"):
        args_all[qkv_name] = _make_strided_with_sentinel(base[qkv_name].clone(), axis=1, sentinel=-33.0)[0]
    st_view, st_wide, st_gap, st_fill = _make_strided_with_sentinel(
        base["initial_state"].clone(), axis=0, sentinel=-33.0
    )
    args_all["initial_state"] = st_view
    o_all, st_all = mtp_fused_recurrent_gated_delta_rule(**args_all)
    torch.testing.assert_close(o_all, o_ref, atol=0, rtol=0)
    torch.testing.assert_close(st_all, st_ref, atol=0, rtol=0)
    assert torch.equal(st_wide[st_gap], torch.full_like(st_wide[st_gap], st_fill))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_default_fla_norm", [0, 1])
@pytest.mark.parametrize("D", [96, 128, 640])
def test_l2norm_fwd_strided_views(monkeypatch, use_default_fla_norm, D):
    monkeypatch.setattr(l2norm_module, "USE_DEFAULT_FLA_NORM", use_default_fla_norm)
    torch.manual_seed(0)
    dev = "cuda"

    # 2D column-strided [::2], Fortran-contiguous transpose, and 4D non-contiguous transpose
    x2 = torch.randn(17, D, device=dev, dtype=torch.bfloat16)
    y_ref = l2norm_module.l2norm_fwd(x2.clone())
    x2_strided, _, _, _ = _make_strided_with_sentinel(x2, axis=-1)
    y_strided = l2norm_module.l2norm_fwd(x2_strided)
    torch.testing.assert_close(y_strided, y_ref, atol=1e-3, rtol=1e-3)

    x2_fortran = x2.t().contiguous().t()
    assert not x2_fortran.is_contiguous()
    torch.testing.assert_close(l2norm_module.l2norm_fwd(x2_fortran), y_ref, atol=1e-3, rtol=1e-3)

    x4 = torch.randn(2, 4, 3, D, device=dev, dtype=torch.float16).transpose(1, 2)
    assert not x4.is_contiguous()
    y4_got = l2norm_module.l2norm_fwd(x4)
    y4_ref = l2norm_module.l2norm_fwd(x4.contiguous())
    torch.testing.assert_close(y4_got, y4_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vendored_fla_chunk_kernels_strided_inputs_and_cu_seqlens_validation():
    torch.manual_seed(0)
    dev = "cuda"
    B, T, Hg, H, K, V, BT = 2, 64, 4, 4, 64, 64, 64

    q = torch.nn.functional.normalize(torch.randn(B, T, Hg, K, dtype=torch.float32, device=dev), dim=-1).to(
        torch.float16
    )
    k = torch.nn.functional.normalize(torch.randn(B, T, Hg, K, dtype=torch.float32, device=dev), dim=-1).to(
        torch.float16
    )
    v = torch.randn(B, T, H, V, dtype=torch.float16, device=dev)
    w = torch.randn(B, T, H, K, dtype=torch.float16, device=dev)
    h = torch.randn(B, 1, H, K, V, dtype=torch.float16, device=dev)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32, device=dev)
    g = -torch.rand(B, T, H, dtype=torch.float32, device=dev) * 0.3
    g_vec = -torch.rand(B, T, H, K, dtype=torch.float32, device=dev) * 0.3
    beta = torch.rand(B, T, H, dtype=torch.float32, device=dev) * 0.5 + 0.25

    # 1. Non-contiguous [..., ::2] views across chunk_local_cumsum, chunk_scaled_dot_kkt,
    #    recompute_w_u, chunk_gated_delta_rule_fwd_h, and chunk_fwd_o (#1930).
    cs_ref = chunk_local_cumsum_scalar(g, chunk_size=BT)
    cs_got = chunk_local_cumsum_scalar(_make_strided_with_sentinel(g)[0], chunk_size=BT)
    assert torch.equal(cs_got, cs_ref)

    cv_ref = chunk_local_cumsum_vector(g_vec, chunk_size=BT)
    cv_got = chunk_local_cumsum_vector(_make_strided_with_sentinel(g_vec)[0], chunk_size=BT)
    assert torch.equal(cv_got, cv_ref)

    kk_ref = chunk_scaled_dot_kkt_fwd(k=k, g=g, beta=beta, chunk_size=BT)
    for kw in (
        dict(k=_make_strided_with_sentinel(k)[0], g=g, beta=beta),
        dict(k=k, g=_make_strided_with_sentinel(g)[0], beta=beta),
        dict(k=k, g=g, beta=_make_strided_with_sentinel(beta)[0]),
    ):
        assert torch.equal(chunk_scaled_dot_kkt_fwd(**kw, chunk_size=BT), kk_ref)

    A_inv = solve_tril(kk_ref, output_dtype=k.dtype)
    wu_w_ref, wu_u_ref = recompute_w_u_fwd(k=k, v=v, beta=beta, g_cumsum=cs_ref, A=A_inv, cu_seqlens=None)
    wu_w_got, wu_u_got = recompute_w_u_fwd(
        k=_make_strided_with_sentinel(k)[0],
        v=_make_strided_with_sentinel(v)[0],
        beta=_make_strided_with_sentinel(beta)[0],
        g_cumsum=_make_strided_with_sentinel(cs_ref)[0],
        A=_make_strided_with_sentinel(A_inv)[0],
        cu_seqlens=None,
    )
    assert torch.equal(wu_w_got, wu_w_ref) and torch.equal(wu_u_got, wu_u_ref)

    h_ref, vnew_ref, fs_ref = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=v, g=cs_ref, initial_state=h0, output_final_state=True, chunk_size=BT
    )
    for field, tensor in (("k", k), ("w", w), ("u", v), ("g", cs_ref), ("initial_state", h0)):
        kw = dict(k=k, w=w, u=v, g=cs_ref, initial_state=h0, output_final_state=True, chunk_size=BT)
        kw[field] = _make_strided_with_sentinel(tensor)[0]
        h_got, vnew_got, fs_got = chunk_gated_delta_rule_fwd_h(**kw)
        assert torch.equal(h_got, h_ref)
        assert torch.equal(vnew_got, vnew_ref)
        assert torch.equal(fs_got, fs_ref)

    o_ref = chunk_fwd_o(q=q, k=k, v=v, h=h, g=cs_ref, scale=0.125, chunk_size=BT)
    for field, tensor in (("q", q), ("k", k), ("v", v), ("h", h), ("g", cs_ref)):
        kw = dict(q=q, k=k, v=v, h=h, g=cs_ref, scale=0.125, chunk_size=BT)
        kw[field] = _make_strided_with_sentinel(tensor)[0]
        assert torch.equal(chunk_fwd_o(**kw), o_ref)

    # 2. Varlen cu_seqlens validation & strided cu_seqlens view (#1924).
    g1 = torch.rand(1, 128, 4, device=dev, dtype=torch.float16)
    q1 = torch.randn(1, 128, 4, 64, device=dev, dtype=torch.float16)
    k1 = torch.randn(1, 128, 4, 64, device=dev, dtype=torch.float16)
    v1 = torch.randn(1, 128, 4, 64, device=dev, dtype=torch.float16)

    cu_contig = torch.tensor([0, 48, 128], dtype=torch.int32, device=dev)
    cu_base = torch.tensor([0, 8, 48, 99, 128, 999], dtype=torch.int32, device=dev)
    cu_strided = cu_base[::2]
    assert not cu_strided.is_contiguous()

    cs_var_ref = chunk_local_cumsum_scalar(g1, 16, False, cu_contig)
    cs_var_strided = chunk_local_cumsum_scalar(g1, 16, False, cu_strided)
    assert torch.equal(cs_var_strided, cs_var_ref)

    h1, _, _ = chunk_gated_delta_rule_fwd_h(k=k1, w=k1, u=v1, g=cs_var_ref, cu_seqlens=cu_contig, chunk_size=64)
    o_var_ref = chunk_fwd_o(q=q1, k=k1, v=v1, h=h1, g=cs_var_ref, cu_seqlens=cu_contig, chunk_size=64)
    o_var_strided = chunk_fwd_o(q=q1, k=k1, v=v1, h=h1, g=cs_var_ref, cu_seqlens=cu_strided, chunk_size=64)
    assert torch.equal(o_var_strided, o_var_ref)

    # Coverage mismatch, empty cu_seqlens, nonzero start, and non-monotonic cu_seqlens must raise ValueError.
    for bad_cu in (
        torch.tensor([0, 64], dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.tensor([4, 128], dtype=torch.int32, device=dev),
        torch.tensor([0, 96, 64, 128], dtype=torch.int32, device=dev),
    ):
        with pytest.raises(ValueError):
            chunk_local_cumsum_scalar(g1, 16, False, bad_cu)
        with pytest.raises(ValueError):
            chunk_fwd_o(q=q1, k=k1, v=v1, h=h1, g=cs_var_ref, cu_seqlens=bad_cu, chunk_size=64)
        with pytest.raises(ValueError):
            chunk_gated_delta_rule_fwd_h(k=k1, w=k1, u=v1, g=cs_var_ref, cu_seqlens=bad_cu, chunk_size=64)
