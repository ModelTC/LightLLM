import pytest
import torch

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape,weighted,output",
    [
        ((257, 8, 128), False, "provided"),
        ((2049, 127), True, "pitched"),
        ((2048, 32), False, "inplace"),
        ((2051, 256), True, "inplace"),
        ((4097, 512), True, "allocate"),
        ((2047, 128), True, "allocate"),
        ((2048, 513), False, "allocate"),
    ],
)
def test_rmsnorm_forward(dtype, shape, weighted, output):
    width = shape[-1]
    eps = 1e-6
    x = torch.randn(shape, device="cuda", dtype=dtype)
    weight = torch.randn(width, device=x.device, dtype=dtype) if weighted else None
    out = None
    if output == "provided":
        out = torch.empty_like(x)
    elif output == "inplace":
        out = x
    elif output == "pitched":
        x = torch.randn(shape[0], width + 17, device=x.device, dtype=dtype)[:, :width]
        storage = torch.zeros(shape[0], width + 33, device=x.device, dtype=dtype)
        out = storage[:, :width]

    expected = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    if weighted:
        expected *= weight.float()
    actual = rmsnorm_forward(x=x, weight=weight, eps=eps, out=out)
    torch.testing.assert_close(actual, expected.to(dtype))
    if out is not None:
        assert actual is out
    if output == "pitched":
        assert torch.count_nonzero(storage[:, width:]) == 0
