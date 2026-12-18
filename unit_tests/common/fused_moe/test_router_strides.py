import os

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_topk import triton_grouped_topk
from lightllm.common.basemodel.triton_kernel.fused_moe.softmax_topk import softmax_topk


@pytest.mark.parametrize("num_experts", [8, 10])
@pytest.mark.parametrize("grouped", [False, True])
def test_transposed_router_logits(num_experts, grouped):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")

    scores = torch.arange(num_experts, device=device, dtype=torch.float32)
    logits = torch.stack([scores, -scores], dim=1).t()
    if grouped:
        weights, ids = triton_grouped_topk(None, logits, None, 2, False, num_expert_group=2, topk_group=1)
    else:
        weights, ids = softmax_topk(logits, 2)

    # Both best experts for each token belong to the same group.
    expected_weights, expected_ids = logits.softmax(-1).topk(2)
    torch.testing.assert_close(ids.long(), expected_ids)
    torch.testing.assert_close(weights, expected_weights)
