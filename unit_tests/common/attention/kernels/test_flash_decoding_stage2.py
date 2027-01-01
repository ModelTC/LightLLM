import os

import pytest
import torch

from lightllm.common.attention.backend.kernels.gqa.bf16.decode import flash_decoding_stage2, gqa_flash_decoding_stage2
from lightllm.common.attention.backend.kernels.gqa.int8kv import int8kv_flash_decoding_stage2
from lightllm.common.attention.backend.kernels.mla.decode import gqa_flash_decoding_stage2 as mla_stage2


@pytest.mark.parametrize(
    "stage2", [flash_decoding_stage2, gqa_flash_decoding_stage2, int8kv_flash_decoding_stage2, mla_stage2]
)
@pytest.mark.parametrize("stride", [1, 2])
def test_flash_decode_stage2(stage2, stride):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")

    heads, blocks, dim = 2, 3, 16
    lengths = torch.tensor([45, 17, 0], dtype=torch.int32, device=device)
    batch = lengths.numel()
    values = torch.zeros(heads, batch * blocks, dim * stride, device=device)[..., ::stride]
    values.copy_(torch.arange(values.numel(), device=device).view_as(values))
    lse = torch.zeros(heads, batch * blocks * stride, device=device)[..., ::stride]
    lse[:, :3] = torch.tensor([0.0, -2.0, 2.0], device=device)
    lse[0, 3] = -torch.inf
    lse[1, 3:5] = -torch.inf
    values[lse == -torch.inf] = torch.nan
    storage = torch.full((batch, heads, dim * stride), -1.0, device=device)
    out = storage[..., ::stride]

    if stage2 is mla_stage2:
        starts = torch.arange(batch, device=device, dtype=torch.int32) * blocks
        block_seq = torch.tensor([16], dtype=torch.int32, device=device)
        stage2.flash_decode_stage2(block_seq, starts, values, lse, lengths, out)
    else:
        mid = values.view(heads, batch, blocks, dim).transpose(0, 1)
        scores = lse.view(heads, batch, blocks).transpose(0, 1)
        stage2.flash_decode_stage2(mid, scores, lengths, out, block_seq=16)

    expected = torch.zeros_like(out)
    expected[0] = (lse[:, :3].softmax(-1).unsqueeze(-1) * values[:, :3]).sum(1)
    expected[1, 0] = values[0, 4]
    torch.testing.assert_close(out, expected)
    if stride == 2:
        assert (storage[..., 1::2] == -1).all()
