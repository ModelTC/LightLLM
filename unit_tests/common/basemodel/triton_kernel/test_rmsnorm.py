import pytest
import torch

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward, torch_rms_norm

# fp16/bf16 outputs are rounded to the storage dtype, so compare in fp32 with a
# tolerance that reflects that rounding instead of the kernel's accumulation.
_TOLERANCES = {
    torch.float32: (1e-4, 1e-4),
    torch.float16: (5e-3, 1e-2),
    torch.bfloat16: (3e-2, 2e-2),
}


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for rmsnorm tests")


def _reference(x, weight, eps):
    weight = weight if weight is not None else 1.0
    return torch_rms_norm(x.to(torch.float32), weight.to(torch.float32) if torch.is_tensor(weight) else weight, eps)


def _assert_close(out, ref, dtype, message):
    atol, rtol = _TOLERANCES[dtype]
    torch.testing.assert_close(out.to(torch.float32), ref, atol=atol, rtol=rtol, msg=message)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M,N", [(64, 256), (17, 1024), (128, 128)])
@pytest.mark.parametrize("has_weight", [True, False])
def test_rmsnorm_contiguous(dtype, M, N, has_weight):
    """Baseline: the contiguous 2-D layout used by the current model paths."""
    _require_cuda()
    torch.manual_seed(0)

    x = torch.randn((M, N), device="cuda", dtype=dtype)
    weight = torch.rand((N,), device="cuda", dtype=dtype) if has_weight else None

    out = rmsnorm_forward(x, weight, eps=1e-6)
    assert out.shape == x.shape and out.dtype == x.dtype
    _assert_close(out, _reference(x, weight, 1e-6), dtype, "contiguous input")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M,N", [(64, 256), (17, 1024), (128, 128)])
@pytest.mark.parametrize("has_weight", [True, False])
def test_rmsnorm_last_dim_stride(dtype, M, N, has_weight):
    """The kernel takes x_stride1, so a non-unit last-dim stride must be honored.

    `rmsnorm_forward` reaches the kernel with such a tensor without complaint:
    `x.view(-1, x.shape[-1])` is shape-preserving for a 2-D input whatever its
    strides are, and `torch.empty_like(x)` gives the output matching strides.
    """
    _require_cuda()
    torch.manual_seed(0)

    x = torch.randn((N, M), device="cuda", dtype=dtype).t()
    assert x.shape == (M, N) and x.stride(1) != 1
    weight = torch.rand((N,), device="cuda", dtype=dtype) if has_weight else None

    out = rmsnorm_forward(x, weight, eps=1e-6)
    _assert_close(out, _reference(x, weight, 1e-6), dtype, "last-dim-strided input")

    # The same values laid out contiguously must produce the same result.
    contiguous_out = rmsnorm_forward(x.contiguous(), weight, eps=1e-6)
    _assert_close(out, contiguous_out.to(torch.float32), dtype, "strided vs contiguous input")


def test_rmsnorm_writes_into_out_view():
    """`out=` may be a strided view; the kernel must honor y_stride1 and stay in bounds."""
    _require_cuda()
    torch.manual_seed(0)

    M, N, pad = 64, 256, 8
    x = torch.randn((M, N), device="cuda", dtype=torch.float32)
    weight = torch.rand((N,), device="cuda", dtype=torch.float32)

    buf = torch.full((N, M + pad), 7.0, device="cuda", dtype=torch.float32)
    out = buf[:, :M].t()
    assert out.shape == (M, N) and out.stride(1) != 1

    returned = rmsnorm_forward(x, weight, eps=1e-6, out=out)

    assert returned is out
    _assert_close(out, _reference(x, weight, 1e-6), torch.float32, "out= view")
    # The padding columns are outside the output view and must not be written.
    assert torch.equal(buf[:, M:], torch.full_like(buf[:, M:], 7.0))
