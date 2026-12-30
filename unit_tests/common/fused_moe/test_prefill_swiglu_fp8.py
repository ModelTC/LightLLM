import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import per_token_group_quant_fp8


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("rows", [1, 7, 896, 4096, 8192, 23168, 32768])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("row_gap", [0, 16])
def test_explicit_alpha_preserves_activation_rounding_and_ue8m0(rows: int, dtype: torch.dtype, row_gap: int) -> None:
    torch.manual_seed(358)
    intermediate = 2048
    x = (torch.randn(rows, 2 * intermediate + row_gap, device="cuda", dtype=dtype) * 6)[:, : 2 * intermediate]
    # Zero and tiny groups exercise the scale floor as well as clamped values.
    x[0, :128] = 0
    x[0, 128:256] = 1e-6
    activated = torch.empty(rows, intermediate, device="cuda", dtype=dtype)
    silu_and_mul_fwd(x, activated, alpha=1.0, limit=10.0, clamp_up_add_one=False)
    expected_q, expected_scale = per_token_group_quant_fp8(
        activated, 128, column_major_scales=True, scale_tma_aligned=True, use_ue8m0_scales=True
    )
    actual_q, actual_scale = silu_and_mul_quant_fp8(
        x, 128, torch.float8_e4m3fn, limit=10.0, alpha=1.0, run_config={"GROUPS_PER_CTA": 4, "num_warps": 1}
    )
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_scale, expected_scale)
    assert actual_scale.stride() == expected_scale.stride()
    assert torch.equal(torch.log2(actual_scale), torch.log2(actual_scale).round())


@pytest.mark.parametrize("rows, width, alpha", [(1, 2048, 1.0), (19, 128, 1.702), (4096, 2048, 1.0)])
@pytest.mark.parametrize("use_sgl", [True, False])
def test_float_scale_clamped_swiglu_matches_two_step_quantization(
    rows: int, width: int, alpha: float, use_sgl: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul as activation
    import lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel as quantization

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Floating-scale fusion requires Hopper")
    if use_sgl and not quantization.HAS_SGL_KERNEL:
        pytest.skip("SGL quantizer unavailable")
    monkeypatch.setattr(target=activation, name="HAS_SGL_KERNEL", value=use_sgl)
    monkeypatch.setattr(target=quantization, name="HAS_SGL_KERNEL", value=use_sgl)
    torch.manual_seed(5243)
    x = (6 * torch.randn(rows, 2 * width + 16, device="cuda", dtype=torch.bfloat16))[:, : 2 * width]
    x[0, :128] = 0
    x[0, 128:256] = 1e-8
    activated = torch.empty(rows, width, device="cuda", dtype=x.dtype)
    silu_and_mul_fwd(input=x, output=activated, alpha=alpha, limit=10.0, clamp_up_add_one=False)
    expected, scale = per_token_group_quant_fp8(
        x=activated, group_size=128, column_major_scales=True, scale_tma_aligned=True, use_ue8m0_scales=False
    )
    actual, actual_scale = activation.try_silu_and_mul_quant_fp8_float_scale(
        input=x,
        group_size=128,
        dtype=torch.float8_e4m3fn,
        limit=10.0,
        alpha=alpha,
    )
    assert actual_scale.stride() == scale.stride()
    assert torch.equal(actual_scale, scale)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("rows", [1, 128, 2048])
def test_default_activation_path_still_matches_unfused(rows: int) -> None:
    torch.manual_seed(1679)
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    activated = torch.empty(rows, 2048, device="cuda", dtype=x.dtype)
    silu_and_mul_fwd(x, activated)
    expected_q, expected_scale = per_token_group_quant_fp8(
        activated, 128, column_major_scales=True, scale_tma_aligned=True, use_ue8m0_scales=True
    )
    actual_q, actual_scale = silu_and_mul_quant_fp8(x, 128, torch.float8_e4m3fn)
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.parametrize(
    "change",
    [
        {"limit": None, "alpha": None},
        {"limit": None},
        {"alpha": None},
        {"group_size": 32},
        {"dtype": torch.float16},
        {"input_dtype": torch.float16},
        {"input_ndim": 3},
        {"non_contig": True},
    ],
)
def test_swiglu_float_scale_fusion_preserves_two_step_paths(change: dict) -> None:
    from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
        try_silu_and_mul_quant_fp8_float_scale,
    )

    input_dtype = change.get("input_dtype", torch.bfloat16)
    if change.get("input_ndim") == 3:
        x = torch.zeros((2, 4, 4096), device="cuda", dtype=input_dtype)
    elif change.get("non_contig"):
        x = torch.zeros((8, 8192), device="cuda", dtype=input_dtype)[:, ::2]
    else:
        x = torch.zeros((8, 4096), device="cuda", dtype=input_dtype)
    assert (
        try_silu_and_mul_quant_fp8_float_scale(
            input=x,
            group_size=change.get("group_size", 128),
            dtype=change.get("dtype", torch.float8_e4m3fn),
            limit=change["limit"] if "limit" in change else 10.0,
            alpha=change["alpha"] if "alpha" in change else 1.0,
        )
        is None
    )
