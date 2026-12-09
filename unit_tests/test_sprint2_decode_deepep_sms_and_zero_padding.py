from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_reduce_decode_output,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    deepgemm as dg_mod,
    prefill_decode_sync as pds_mod,
)
from lightllm.distributed import communication_op
from lightllm.distributed.communication_op import (
    DistributeGroupManager,
    _resolve_deepep_combine_num_sms,
    _should_scope_deepgemm_overlap_sms,
)


def test_should_scope_deepgemm_overlap_sms_covers_both_decode_and_prefill(monkeypatch):
    decode_args = SimpleNamespace(
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    prefill_args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    normal_args = SimpleNamespace(
        run_mode="normal",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    tbo_prefill = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_microbatch_overlap=True,
        enable_decode_microbatch_overlap=False,
    )
    tbo_decode = SimpleNamespace(
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=True,
    )

    monkeypatch.delenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", raising=False)
    assert _should_scope_deepgemm_overlap_sms(decode_args) is True
    assert _should_scope_deepgemm_overlap_sms(prefill_args) is True
    assert _should_scope_deepgemm_overlap_sms(normal_args) is False
    assert _should_scope_deepgemm_overlap_sms(tbo_prefill) is False
    assert _should_scope_deepgemm_overlap_sms(tbo_decode) is False

    monkeypatch.setenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", "0")
    assert _should_scope_deepgemm_overlap_sms(decode_args) is False
    assert _should_scope_deepgemm_overlap_sms(prefill_args) is False

    monkeypatch.setenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", "1")
    assert _should_scope_deepgemm_overlap_sms(normal_args) is True
    assert _should_scope_deepgemm_overlap_sms(tbo_prefill) is False
    assert _should_scope_deepgemm_overlap_sms(tbo_decode) is False


def test_resolve_deepep_combine_num_sms_defaults_and_sweeps(monkeypatch):
    decode_args = SimpleNamespace(
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    prefill_args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    tbo_args = SimpleNamespace(
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=True,
    )

    monkeypatch.delenv("LIGHTLLM_DEEPEP_DECODE_COMBINE_NUM_SMS", raising=False)
    monkeypatch.delenv("LIGHTLLM_DEEPEP_PREFILL_COMBINE_NUM_SMS", raising=False)

    assert _resolve_deepep_combine_num_sms(14, 132, decode_args) == 48
    assert _resolve_deepep_combine_num_sms(64, 132, prefill_args) == 24
    assert _resolve_deepep_combine_num_sms(14, 132, tbo_args) == 14
    assert _resolve_deepep_combine_num_sms(0, 132, decode_args) == 0
    assert _resolve_deepep_combine_num_sms(0, 132, prefill_args) == 0

    for sweep in (14, 24, 32, 48, 64, 80):
        monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_COMBINE_NUM_SMS", str(sweep))
        assert _resolve_deepep_combine_num_sms(14, 132, decode_args) == sweep

    # Odd values round down to even; oversized values clamp to device_sms - 2.
    monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_COMBINE_NUM_SMS", "49")
    assert _resolve_deepep_combine_num_sms(14, 132, decode_args) == 48
    monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_COMBINE_NUM_SMS", "200")
    assert _resolve_deepep_combine_num_sms(14, 132, decode_args) == 130
    monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_COMBINE_NUM_SMS", "0")
    with pytest.raises(ValueError):
        _resolve_deepep_combine_num_sms(14, 132, decode_args)

    monkeypatch.setenv("LIGHTLLM_DEEPEP_PREFILL_COMBINE_NUM_SMS", "16")
    assert _resolve_deepep_combine_num_sms(64, 132, prefill_args) == 16
    monkeypatch.setenv("LIGHTLLM_DEEPEP_PREFILL_COMBINE_NUM_SMS", "-4")
    with pytest.raises(ValueError):
        _resolve_deepep_combine_num_sms(64, 132, prefill_args)


@pytest.mark.parametrize("combine_sms,expected_shared_sms", [(48, 84), (24, 108), (64, 68)])
def test_combine_with_optional_shared_expert_uses_ep_combine_num_sms(monkeypatch, combine_sms, expected_shared_sms):
    state = {"sms": 132}
    observed = {}
    fake_dg = SimpleNamespace(
        get_num_sms=lambda: state["sms"],
        set_num_sms=lambda n: state.__setitem__("sms", n),
    )
    monkeypatch.setattr(dg_mod, "deep_gemm", fake_dg)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=132)
    )
    monkeypatch.setattr(pds_mod, "dist_group_manager", SimpleNamespace(ep_combine_num_sms=combine_sms))
    monkeypatch.setattr(pds_mod, "get_ep_num_sms", lambda overlap_with_compute=True: 14 if overlap_with_compute else 78)

    class _FakeEvent:
        def current_stream_wait(self):
            observed["at_wait"] = state["sms"]

    class _FakeBuffer:
        def combine(self, expert_output, handle, **kwargs):
            observed["combine_num_sms"] = kwargs["num_sms"]
            observed["at_combine"] = state["sms"]
            return expert_output.clone(), None, _FakeEvent()

    fake_deep_ep = SimpleNamespace(ElasticBuffer=SimpleNamespace(capture=lambda: "ev"))
    x = torch.ones((4, 16), dtype=torch.bfloat16)

    def shared_expert_func():
        observed["in_shared_expert"] = state["sms"]
        return torch.ones_like(x)

    with patch.dict("sys.modules", {"deep_ep": fake_deep_ep}):
        out = pds_mod._combine_with_optional_shared_expert(
            buffer=_FakeBuffer(),
            expert_output=x,
            handle=None,
            previous_event=None,
            allocate_on_comm_stream=False,
            shared_expert_func=shared_expert_func,
        )

    assert torch.allclose(out, torch.full_like(x, 2.0))
    assert observed["combine_num_sms"] == combine_sms
    assert observed["at_combine"] == 132
    assert observed["in_shared_expert"] == expected_shared_sms
    assert observed["at_wait"] == 132
    assert state["sms"] == 132


def test_decode_zero_padding_env_flag_and_dispatch_wiring(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING", raising=False)
    assert pds_mod._decode_deepep_zero_padding() is False

    monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING", "1")
    assert pds_mod._decode_deepep_zero_padding() is True

    monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING", "0")
    assert pds_mod._decode_deepep_zero_padding() is False

    monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING", "invalid")
    with pytest.raises(ValueError):
        pds_mod._decode_deepep_zero_padding()

    # Verify fused_experts_impl decode forwards do_zero_padding to buffer.dispatch.
    observed_zero_padding = []

    class _FakeBuffer:
        num_ranks = 1

        def dispatch(self, *args, **kwargs):
            observed_zero_padding.append(kwargs["do_zero_padding"])
            recv_x = (torch.zeros((128, 128), dtype=torch.float8_e4m3fn), torch.ones((128, 1), dtype=torch.float32))
            handle = SimpleNamespace(
                psum_num_recv_tokens_per_expert=torch.tensor([2], dtype=torch.int32),
                expert_alignment=128,
                recv_src_metadata=torch.zeros((2, 3), dtype=torch.int32),
                psum_num_recv_tokens_per_scaleup_rank=torch.tensor([2], dtype=torch.int32),
            )
            return recv_x, None, torch.ones((128,), dtype=torch.float32), handle, None

        def combine(self, dense_output, handle, **kwargs):
            return dense_output, None, None

    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    w1 = torch.zeros((1, 256, 128), dtype=torch.float8_e4m3fn)
    w2 = torch.zeros((1, 128, 128), dtype=torch.float8_e4m3fn)
    topk_w = torch.ones((2, 1), dtype=torch.float32)
    topk_idx = torch.zeros((2, 1), dtype=torch.int64)
    fake_args = SimpleNamespace(enable_prefill_microbatch_overlap=False, enable_decode_microbatch_overlap=False)

    for env_val, expected in (("0", False), ("1", True)):
        monkeypatch.setenv("LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING", env_val)
        with patch.object(pds_mod, "get_env_start_args", return_value=fake_args), patch.object(
            pds_mod, "get_env_use_ue8m0_scales", return_value=False
        ), patch.object(pds_mod, "get_mk_alignment_for_contiguous_layout", return_value=128), patch.object(
            pds_mod,
            "per_token_group_quant_fp8",
            return_value=(torch.zeros((2, 128), dtype=torch.float8_e4m3fn), torch.ones((2, 1), dtype=torch.float32)),
        ), patch.object(
            pds_mod, "get_deepep_num_max_dispatch_tokens_per_rank_decode", return_value=256
        ), patch.object(
            pds_mod, "get_ep_num_sms", return_value=48
        ), patch.object(
            torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=132)
        ), patch.object(
            pds_mod, "decode_masked_group_gemm", return_value=torch.zeros((128, 128), dtype=torch.bfloat16)
        ), patch.object(
            pds_mod,
            "ep_reduce_decode_output",
            return_value=(torch.zeros((2, 128), dtype=torch.bfloat16), torch.zeros((2, 3), dtype=torch.int32)),
        ):
            pds_mod.fused_experts_impl(
                hidden_states=x,
                w1=w1,
                w2=w2,
                topk_weights=topk_w,
                topk_idx=topk_idx,
                num_experts=1,
                buffer=_FakeBuffer(),
                is_prefill=False,
                use_fp8_w8a8=True,
                use_fp8_all2all=True,
            )
        assert observed_zero_padding[-1] is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA H200 for DeepGEMM NaN-poison test")
def test_decode_moe_nan_poison_padding_rows_bit_exact():
    """Prove all downstream decode MoE kernels are strictly bounded by expert_token_psum & recv_src_metadata."""
    import deep_gemm
    from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul_mix_quant_ep import (
        silu_and_mul_psum_post_quant_fwd,
    )

    device = "cuda"
    torch.manual_seed(42)
    alignment = 128
    hidden_size = 256
    inter_size = 256
    num_experts = 6
    # Include empty expert (0), small (1), boundary-1 (127), exact boundary (128), boundary+1 (129), and 0 again.
    counts = [0, 1, 127, 128, 129, 0]

    # Build aligned psum layout matching DeepEP ElasticBuffer do_expand=True.
    psum = []
    valid_row_indices = []
    m_indices_list = []
    cursor = 0
    for exp_id, c in enumerate(counts):
        start = cursor
        end = start + c
        psum.append(end)
        valid_row_indices.extend(range(start, end))
        aligned_end = ((end + alignment - 1) // alignment) * alignment
        m_indices_list.extend([exp_id] * (aligned_end - start))
        cursor = aligned_end
    # Add extra trailing capacity rows (as in static CUDA graph buffers).
    max_rows = cursor + 2 * alignment
    m_indices_list.extend([-1] * (max_rows - cursor))
    expert_token_psum = torch.tensor(psum, dtype=torch.int32, device=device)
    m_indices = torch.tensor(m_indices_list, dtype=torch.int32, device=device)

    # Create clean zero-padded recv_x and poisoned (NaN bytes 0x7F in FP8 + NaN in FP32 scales) recv_x.
    clean_x = torch.zeros((max_rows, hidden_size), dtype=torch.float8_e4m3fn, device=device)
    clean_s = torch.zeros((hidden_size // 128, max_rows), dtype=torch.float32, device=device).T
    poison_x = torch.empty((max_rows, hidden_size), dtype=torch.float8_e4m3fn, device=device)
    poison_x.view(torch.uint8).fill_(0x7F)
    poison_s = torch.full((hidden_size // 128, max_rows), float("nan"), dtype=torch.float32, device=device).T

    valid_idx_t = torch.tensor(valid_row_indices, dtype=torch.long, device=device)
    vals = (torch.randn((len(valid_row_indices), hidden_size), device=device, dtype=torch.bfloat16) * 0.5).to(
        torch.float8_e4m3fn
    )
    scales = torch.rand((len(valid_row_indices), hidden_size // 128), device=device, dtype=torch.float32) * 0.5 + 0.25

    clean_x[valid_idx_t] = vals
    clean_s[valid_idx_t] = scales
    poison_x[valid_idx_t] = vals
    poison_s[valid_idx_t] = scales

    w1 = (torch.randn((num_experts, inter_size * 2, hidden_size), device=device, dtype=torch.bfloat16) * 0.2).to(
        torch.float8_e4m3fn
    )
    w1_scale = torch.ones((num_experts, (inter_size * 2) // 128, hidden_size // 128), device=device, dtype=torch.float32)
    w2 = (torch.randn((num_experts, hidden_size, inter_size), device=device, dtype=torch.bfloat16) * 0.2).to(
        torch.float8_e4m3fn
    )
    w2_scale = torch.ones((num_experts, hidden_size // 128, inter_size // 128), device=device, dtype=torch.float32)

    def _run_pipeline(rx, rs, poison_intermediates: bool):
        gemm_a = torch.full(
            (max_rows, inter_size * 2),
            float("nan") if poison_intermediates else 0.0,
            device=device,
            dtype=torch.bfloat16,
        )
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous((rx, rs), (w1, w1_scale), gemm_a, m_indices)
        qsilu = torch.empty((max_rows, inter_size), dtype=torch.float8_e4m3fn, device=device)
        if poison_intermediates:
            qsilu.view(torch.uint8).fill_(0x7F)
        else:
            qsilu.zero_()
        qsilu_s = torch.full(
            (inter_size // 128, max_rows),
            float("nan") if poison_intermediates else 0.0,
            dtype=torch.float32,
            device=device,
        ).T
        silu_and_mul_psum_post_quant_fwd(
            input=gemm_a,
            output=qsilu,
            output_scale=qsilu_s,
            expert_token_psum=expert_token_psum,
            expert_alignment=alignment,
            quant_group_size=128,
            use_ue8m0_scales=True,
        )
        gemm_b = torch.full(
            (max_rows, hidden_size),
            float("nan") if poison_intermediates else 0.0,
            device=device,
            dtype=torch.bfloat16,
        )
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous((qsilu, qsilu_s), (w2, w2_scale), gemm_b, m_indices)
        return gemm_b

    out_clean = _run_pipeline(clean_x, clean_s, poison_intermediates=False)
    out_poison = _run_pipeline(poison_x, poison_s, poison_intermediates=True)

    assert torch.isfinite(out_poison[valid_idx_t]).all()
    torch.testing.assert_close(out_poison[valid_idx_t], out_clean[valid_idx_t], rtol=0, atol=0)

    # Feed through ep_reduce_decode_output with poisoned route_weights in padding slots!
    num_valid_tokens = len(valid_row_indices) // 2
    topk = 2
    recv_src_metadata = torch.full((num_valid_tokens + 16, topk + 2), -1, dtype=torch.int32, device=device)
    for t in range(num_valid_tokens):
        recv_src_metadata[t, 0] = 0
        recv_src_metadata[t, 1] = t
        recv_src_metadata[t, 2] = valid_row_indices[2 * t]
        recv_src_metadata[t, 3] = valid_row_indices[2 * t + 1]
    route_weights_clean = torch.zeros((max_rows,), dtype=torch.float32, device=device)
    route_weights_poison = torch.full((max_rows,), float("nan"), dtype=torch.float32, device=device)
    rw_vals = torch.rand((len(valid_row_indices),), dtype=torch.float32, device=device)
    route_weights_clean[valid_idx_t] = rw_vals
    route_weights_poison[valid_idx_t] = rw_vals
    num_valid_t = torch.tensor([num_valid_tokens], dtype=torch.int32, device=device)

    dense_clean, meta_clean = ep_reduce_decode_output(out_clean, route_weights_clean, recv_src_metadata, num_valid_t)
    dense_poison, meta_poison = ep_reduce_decode_output(
        out_poison, route_weights_poison, recv_src_metadata, num_valid_t
    )
    assert torch.isfinite(dense_poison[:num_valid_tokens]).all()
    torch.testing.assert_close(dense_poison[:num_valid_tokens], dense_clean[:num_valid_tokens], rtol=0, atol=0)
    torch.testing.assert_close(meta_poison[:num_valid_tokens], meta_clean[:num_valid_tokens], rtol=0, atol=0)
