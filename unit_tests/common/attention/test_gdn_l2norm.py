import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops import l2norm


def _l2norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


@pytest.mark.parametrize("D", [48, 96, 128, 192, 600])
@pytest.mark.parametrize("use_default_fla", [0, 1])
def test_l2norm_fwd_non_pow2_and_standard_dims(monkeypatch, D, use_default_fla):
    monkeypatch.setattr(l2norm, "USE_DEFAULT_FLA_NORM", use_default_fla)
    torch.manual_seed(0)
    x = torch.randn((37, D), dtype=torch.bfloat16, device="cuda")
    out = l2norm.l2norm_fwd(x, eps=1e-6)
    ref = _l2norm_ref(x, eps=1e-6)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("M", "D", "use_default_fla"),
    [
        (16777217, 128, 0),  # l2norm_fwd_kernel2: (M - 1) * D == 2^31
        (524289, 4096, 1),  # l2norm_fwd_kernel1: (M - 1) * D == 2^31
        (16777217, 128, 1),  # l2norm_fwd_kernel (block_ptr): (M - 1) * D == 2^31
    ],
)
def test_l2norm_fwd_int64_pointer_offsets(monkeypatch, M, D, use_default_fla):
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 10 * 1024 ** 3:
        pytest.skip("requires at least 10 GiB free GPU memory")

    monkeypatch.setattr(l2norm, "USE_DEFAULT_FLA_NORM", use_default_fla)
    x = torch.ones((M, D), dtype=torch.bfloat16, device="cuda")
    x[-1] = -2.0
    out = l2norm.l2norm_fwd(x, eps=1e-6)
    torch.cuda.synchronize()

    exp_pos = torch.full((D,), 1.0 / (D ** 0.5), dtype=torch.bfloat16, device="cuda")
    exp_neg = -exp_pos
    torch.testing.assert_close(out[0], exp_pos, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[-2], exp_pos, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[-1], exp_neg, atol=1e-2, rtol=1e-2)
