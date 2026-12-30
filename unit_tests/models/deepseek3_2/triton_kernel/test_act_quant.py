import pytest
import torch

from lightllm.models.deepseek3_2.triton_kernel.act_quant import act_quant


@pytest.mark.parametrize("shape", [(1, 128), (17, 128), (17, 64, 128), (4096, 128), (4097, 128), (127, 256)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_fmt", [None, "ue8m0"])
def test_act_quant(shape, dtype, scale_fmt):
    # Use small integer values and include an all-zero group.
    x = torch.randint(-7, 8, shape, device="cuda").to(dtype)
    x.reshape(-1, 128)[0].zero_()
    y, scale = act_quant(x, 128, scale_fmt)
    groups = x.float().reshape(-1, 128)
    ref_scale = groups.abs().amax(dim=-1).clamp_min(1e-4) / 448.0
    if scale_fmt is not None:
        ref_scale = ref_scale.log2().ceil().exp2()
    ref = (groups / ref_scale[:, None]).clamp(-448.0, 448.0).to(y.dtype)
    torch.testing.assert_close(scale.reshape(-1), ref_scale)
    torch.testing.assert_close(y.float(), ref.reshape_as(x).float(), rtol=0, atol=0)
