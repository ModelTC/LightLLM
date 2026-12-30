from collections.abc import Callable

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_fused_moe_ep as ep
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import deepgemm as ep_deepgemm
from lightllm.common.quantization import Quantcfg


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not ep.HAS_DEEPGEMM or torch.cuda.get_device_capability()[0] < 9,
    reason="SM90+, DeepEP and DeepGEMM required",
)


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("use_ue8m0_scales", [False, True])
@pytest.mark.parametrize(
    "alpha,limit,add_one", [(None, None, True), (1.0, 10.0, False), (1.702, 7.0, False), (1.702, 7.0, True)]
)
def test_grouped_gemm_activation_matches_reference(monkeypatch, is_prefill, use_ue8m0_scales, alpha, limit, add_one):
    monkeypatch.setenv("LIGHTLLM_USE_UE8M0_SCALES", "0")
    monkeypatch.delenv("LIGHTLLM_USE_UE8M0_SCALES")
    config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    if use_ue8m0_scales:
        config["scale_fmt"] = "ue8m0"
    Quantcfg({"n_layer": 1, "quantization_config": config})
    # Identity projections isolate activation/FP8 behavior from GEMM rounding.
    dim, padded = 128, 128
    x = torch.linspace(-24, 24, 5 * dim, device="cuda").view(5, dim).to(torch.float8_e4m3fn)
    eye = torch.eye(dim, device="cuda", dtype=torch.bfloat16)
    w1 = torch.cat([2 * eye, 3 * eye]).unsqueeze(0).repeat(2, 1, 1).to(torch.float8_e4m3fn)
    w2 = eye.unsqueeze(0).repeat(2, 1, 1).to(torch.float8_e4m3fn)
    w1_scale = torch.ones(2, 2, 1, device="cuda")
    w2_scale = torch.ones(2, 1, 1, device="cuda")
    counts = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    activation_args = dict(alpha=alpha, limit=limit, clamp_up_add_one=add_one)

    launches = []
    launch = ep_deepgemm.try_silu_and_mul_quant_fp8_float_scale

    def capture(
        input: torch.Tensor,
        group_size: int,
        dtype: torch.dtype,
        *,
        limit: float | None,
        alpha: float | None,
        alloc_func: Callable = torch.empty,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        fused = launch(
            input=input,
            group_size=group_size,
            dtype=dtype,
            limit=limit,
            alpha=alpha,
            alloc_func=alloc_func,
        )
        if fused is not None:
            launches.append(True)
        return fused

    monkeypatch.setattr(target=ep_deepgemm, name="try_silu_and_mul_quant_fp8_float_scale", value=capture)
    if is_prefill:
        recv = torch.zeros(2, padded, dim, device="cuda", dtype=torch.float8_e4m3fn)
        recv[0, :3] = x[:3]
        recv[1, :2] = x[3:]
        metadata = torch.zeros(5, 3, device="cuda", dtype=torch.int32)
        metadata[:, 2] = torch.tensor([0, 1, 2, padded, padded + 1], device="cuda")
        actual = ep.chunked_expanded_moe_forward(
            num_recv_tokens_per_expert_list=[padded, padded],
            num_unaligned_recv_tokens_per_expert=counts,
            recv_x=(recv.view(2 * padded, dim), torch.ones(1, 2 * padded, device="cuda").T),
            recv_topk_weights=torch.ones(2 * padded, device="cuda"),
            recv_src_metadata=metadata,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            block_size_k=128,
            hidden_dtype=torch.bfloat16,
            **activation_args,
        )
    else:
        alignment = ep.get_mk_alignment_for_contiguous_layout()
        starts = []
        psum_values = []
        cursor = 0
        for count in counts.tolist():
            if starts:
                cursor = (cursor + alignment - 1) // alignment * alignment
            starts.append(cursor)
            cursor += count
            psum_values.append(cursor)
        psum = torch.tensor(psum_values, device="cuda", dtype=torch.int32)
        max_rows = (int(psum[-1]) + alignment - 1) // alignment * alignment
        recv = torch.zeros(max_rows, dim, device="cuda", dtype=torch.float8_e4m3fn)
        recv[starts[0] : starts[0] + 3] = x[:3]
        recv[starts[1] : starts[1] + 2] = x[3:]
        output = ep.decode_masked_group_gemm(
            (recv, torch.ones(max_rows, 1, device="cuda")),
            psum,
            alignment,
            torch.bfloat16,
            w1,
            w1_scale,
            w2,
            w2_scale,
            expected_m=3,
            **activation_args,
        )
        actual = torch.cat([output[starts[0] : starts[0] + 3], output[starts[1] : starts[1] + 2]])

    should_fuse_float_scale = (
        is_prefill
        and not use_ue8m0_scales
        and torch.cuda.get_device_capability()[0] == 9
        and limit is not None
        and not add_one
    )
    assert launches == ([True] if should_fuse_float_scale else [])
    gate = (x.float() * 2).bfloat16().float()
    up = (x.float() * 3).bfloat16().float()
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit) + int(add_one)
    gate = (gate * torch.sigmoid(gate * (alpha or 1.0))).bfloat16().float()
    activation = (gate * up).bfloat16().float()
    scales = activation.abs().amax(-1, keepdim=True).clamp(min=1e-10) / 448
    if use_ue8m0_scales:
        scales = torch.exp2(torch.ceil(torch.log2(scales)))
    expected = ((activation / scales).to(torch.float8_e4m3fn).float() * scales).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)
