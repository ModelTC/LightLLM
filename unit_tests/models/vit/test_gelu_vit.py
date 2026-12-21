import pytest
import torch
import torch.nn.functional as F

from lightllm.models.vit.triton_kernel.gelu_vit import gelu_fwd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n_elements", [1025, 4099])
def test_gelu_fwd_matches_torch_gelu(dtype, n_elements):
    torch.manual_seed(0)
    x = torch.randn((n_elements,), dtype=dtype, device="cuda")
    out = gelu_fwd(x)
    ref = F.gelu(x.float()).to(dtype)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gelu_fwd_int64_offsets():
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 10 * 1024 ** 3:
        pytest.skip("requires at least 10 GiB free GPU memory")

    n = 2 ** 31 + 1024
    x = torch.ones((n,), dtype=torch.bfloat16, device="cuda")
    x[0] = -1.0
    x[2 ** 31 - 1] = 0.0
    x[2 ** 31] = 2.0
    x[-1] = -2.0

    out = gelu_fwd(x)
    torch.cuda.synchronize()

    probes = torch.tensor([-1.0, 0.0, 2.0, -2.0], dtype=torch.bfloat16, device="cuda")
    expected = F.gelu(probes.float()).to(torch.bfloat16)
    actual = torch.stack([out[0], out[2 ** 31 - 1], out[2 ** 31], out[-1]])
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
