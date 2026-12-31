import math
from typing import Optional

import pytest
import torch

from lightllm.common.attention.backend.kernels.gqa.bf16.decode.flash_decoding import (
    token_decode_attention_flash_decoding,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BATCH = 2
HEADS = 4  # MHA: as many KV heads as query heads.


def make_inputs(dtype: torch.dtype, head_dim: int, kv_len: int, scale: float = 1.0, fill: Optional[float] = None):
    # Each request's tokens are scattered over the shared KV storage.
    generator = torch.Generator().manual_seed(0)
    token_count = BATCH * kv_len
    if fill is None:
        q = torch.randn(BATCH, HEADS, head_dim, generator=generator) * scale
        k = torch.randn(token_count, HEADS, head_dim, generator=generator) * scale
    else:
        q = torch.full((BATCH, HEADS, head_dim), fill)
        k = torch.full((token_count, HEADS, head_dim), fill)
    v = torch.randn(token_count, HEADS, head_dim, generator=generator)
    req_to_token_indexs = torch.randperm(token_count, generator=generator).to(torch.int32).view(BATCH, kv_len)
    return dict(
        q=q.to(dtype).cuda(),
        cache_k=k.to(dtype).cuda(),
        cache_v=v.to(dtype).cuda(),
        req_to_token_indexs=req_to_token_indexs.cuda(),
        b_req_idx=torch.arange(BATCH, dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([kv_len, kv_len - 1], dtype=torch.int32, device="cuda"),
        max_kv_seq_len=kv_len,
    )


def decode(inputs: dict) -> torch.Tensor:
    return token_decode_attention_flash_decoding(
        q=inputs["q"],
        cache_k=inputs["cache_k"],
        cache_v=inputs["cache_v"],
        req_to_token_indexs=inputs["req_to_token_indexs"],
        b_req_idx=inputs["b_req_idx"],
        b_seq_len=inputs["b_seq_len"],
        max_kv_seq_len=inputs["max_kv_seq_len"],
    )


def reference_attention(inputs: dict) -> torch.Tensor:
    # float64 attention over the same 16-bit inputs, so only the kernel's own arithmetic is compared.
    outputs = []
    for i, length in enumerate(inputs["b_seq_len"].tolist()):
        indices = inputs["req_to_token_indexs"][inputs["b_req_idx"][i], :length].long()
        logits = torch.einsum("hd,nhd->hn", inputs["q"][i].double(), inputs["cache_k"][indices].double())
        probs = torch.softmax(logits / math.sqrt(inputs["q"].shape[-1]), dim=-1)
        outputs.append(torch.einsum("hn,nhd->hd", probs, inputs["cache_v"][indices].double()))
    return torch.stack(outputs)


def relative_error(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value.double() - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize("head_dim, fill", [(64, 33.0), (128, 23.0), (256, 17.0)])
def test_fp16_dot_product_above_fp16_max_stays_finite(head_dim: int, fill: float):
    # head_dim * fill^2 is above the float16 maximum (65504), while the scaled logit is finite.
    inputs = make_inputs(dtype=torch.float16, head_dim=head_dim, kv_len=300, fill=fill)
    output = decode(inputs=inputs)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.double(), reference_attention(inputs=inputs), atol=5e-4, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("kv_len", [300, 4096])
def test_output_error_stays_at_the_rounding_of_the_output_dtype(dtype: torch.dtype, head_dim: int, kv_len: int):
    # scale 3 gives the logits a standard deviation of 9: a peaked attention, where an error in a logit shows.
    inputs = make_inputs(dtype=dtype, head_dim=head_dim, kv_len=kv_len, scale=3.0)
    output = decode(inputs=inputs)
    reference = reference_attention(inputs=inputs)
    # The output is stored in the input dtype, so the best possible error is that of rounding the exact answer to it.
    rounding = relative_error(value=reference.to(dtype), reference=reference)
    assert relative_error(value=output, reference=reference) < 2 * rounding
