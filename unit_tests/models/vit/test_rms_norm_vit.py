import pytest
import torch

from lightllm.models.vit.triton_kernel.rms_norm_vit import qk_rms_norm, rms_norm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rounded", [False, True])
def test_short_vision_rows_with_partial_tile(dtype, rounded):
    torch.manual_seed(42)
    x = torch.randn(3, 683, 80, device="cuda", dtype=dtype)
    w = torch.randn(80, device="cuda", dtype=dtype)
    norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
    expected = norm.to(dtype) * w if rounded else (norm * w.float()).to(dtype)
    out = rms_norm(x, w, round_norm_before_weight=rounded)
    torch.testing.assert_close(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens, heads, dim", [(7, 16, 64), (257, 13, 80), (512, 16, 128)])
def test_packed_qk_heads(tokens, heads, dim, dtype):
    torch.manual_seed(53)
    qkv = torch.randn(tokens, 3, heads, dim, dtype=dtype, device="cuda")
    weights = torch.randn(2, dim, dtype=dtype, device="cuda")
    q, k = qk_rms_norm(qkv, weights[0], weights[1], 1e-5)
    for i, actual in enumerate((q, k)):
        x = qkv[:, i].float()
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        # Rounding both before and after weighting can move the result by two ULPs.
        torch.testing.assert_close(
            actual, normalized.to(dtype) * weights[i], rtol=2 * torch.finfo(dtype).eps, atol=1e-5
        )
