import pytest
import torch

from lightllm.common.basemodel.triton_kernel.quantization import fp8w8a8_block_quant_kernel as block
from lightllm.common.basemodel.triton_kernel.quantization import fp8w8a8_perchannel_quant_kernel as channel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9), reason="FP8 required"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 128, 256), (3, 131, 259), (5, 65, 512)])
@pytest.mark.parametrize("mode", ["channel", "block", "ue8m0"])
def test_batched_weight_quant(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, shape: tuple[int, int, int], mode: str
) -> None:
    """每个专家使用不同量级，检查行尾分块没有跨专家混合，输出与逐矩阵量化逐位一致。"""
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    x = torch.randn(shape, device="cuda", dtype=dtype)
    x[0].zero_()
    x[-1].mul_(32)
    if mode == "channel":
        quant, scales = channel.weight_quant(x=x)
    else:
        quant, scales = block.weight_quant(x=x, block_size=64, use_ue8m0_scales=mode == "ue8m0")

    assert quant.shape == x.shape
    assert quant.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float32
    assert scales.shape[0] == x.shape[0]
    for i, matrix in enumerate(x):
        if mode == "channel":
            expected, expected_scales = channel.mm_weight_quant(x=matrix)
        else:
            expected, expected_scales = block.mm_weight_quant(x=matrix, block_size=64, use_ue8m0_scales=mode == "ue8m0")
        assert torch.equal(quant[i].view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales[i], expected_scales)
