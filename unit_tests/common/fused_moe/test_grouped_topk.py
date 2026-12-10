import torch
import time
import pytest
import numpy as np
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_topk import triton_grouped_topk
from lightllm.common.basemodel.triton_kernel.fused_moe.topk_select import biased_grouped_topk as grouped_topk
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

seed = 42
torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@pytest.mark.parametrize(
    "expert_num, topk_group, group_num, topk_num, scoring_func, token_num",
    [
        (*a, b, c)
        for a in [(256, 4, 8, 8), (160, 3, 8, 6)]
        for b in [
            "sigmoid",
        ]
        for c in [1, 8, 256, 1024, 2048, 4096, 8192]
    ],
)
def test_grouped_topk(expert_num, topk_group, group_num, topk_num, scoring_func, token_num):
    print("test", expert_num, topk_group, group_num, topk_num, scoring_func, token_num)
    dtype = torch.float32
    hidden_state = torch.randn((token_num, 1), dtype=dtype, device="cuda")
    gating_output = torch.randn((token_num, expert_num), dtype=dtype, device="cuda") * 10
    correction_bias = torch.randn((expert_num,), dtype=dtype, device="cuda")
    correction_bias[correction_bias <= 0.0] = 0.0

    old_topk_weights, old_topk_ids = grouped_topk(
        hidden_state,
        gating_output=gating_output,
        correction_bias=correction_bias,
        topk=topk_num,
        renormalize=True,
        num_expert_group=group_num,
        topk_group=topk_group,
        scoring_func=scoring_func,
    )

    new_topk_weights, new_topk_ids = triton_grouped_topk(
        None,
        gating_output=gating_output,
        correction_bias=correction_bias,
        topk=topk_num,
        renormalize=True,
        num_expert_group=group_num,
        topk_group=topk_group,
        scoring_func=scoring_func,
    )

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(60):
        old_topk_weights, old_topk_ids = grouped_topk(
            hidden_state,
            gating_output=gating_output,
            correction_bias=correction_bias,
            topk=topk_num,
            renormalize=True,
            num_expert_group=group_num,
            topk_group=topk_group,
            scoring_func=scoring_func,
        )
    torch.cuda.synchronize()
    print(f"old cost time {time.time() - start} s")

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(60):
        new_topk_weights, new_topk_ids = triton_grouped_topk(
            None,
            gating_output=gating_output,
            correction_bias=correction_bias,
            topk=topk_num,
            renormalize=True,
            num_expert_group=group_num,
            topk_group=topk_group,
            scoring_func=scoring_func,
        )
    torch.cuda.synchronize()
    print(f"new cost time {time.time() - start} s")

    assert torch.equal(torch.sort(old_topk_ids, dim=1)[0], torch.sort(new_topk_ids, dim=1)[0])
    assert torch.allclose(
        torch.sort(old_topk_weights, dim=1)[0], torch.sort(new_topk_weights, dim=1)[0], atol=1e-3, rtol=1e-1
    ), f"max delta {torch.max(torch.sort(old_topk_weights, dim=1)[0] - torch.sort(new_topk_weights, dim=1)[0])}"
    return


@pytest.mark.parametrize("token_count", [7, 512])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.float64])
def test_single_group_matches_selection_with_all_groups_active(token_count, bias_dtype):
    # Include a non-power-of-two expert count, negative corrected scores, and exact ties.
    logits = torch.randint(-3, 4, (token_count, 288), device="cuda").float()
    bias = torch.randint(-4, 2, (288,), device="cuda").to(bias_dtype)

    def route(groups):
        return triton_grouped_topk(None, logits, bias, 8, True, groups, groups, "sigmoid")

    weights, ids = route(1)
    expected_weights, expected_ids = route(2)
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(weights, expected_weights, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("rows", [8, 16, 32, 33])
def test_single_group_top8_preserves_sort_and_scaled_weights(monkeypatch, rows, renormalize):
    from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_topk as routing

    logits = torch.randn((rows, 288), device="cuda", dtype=torch.float32)
    bias = torch.randn(288, device="cuda", dtype=torch.bfloat16) * 0.025
    bias[:9] = 0
    # Ties at the maximum and at the eighth slot must use the original
    # ordering. Other rows in this launch still take the partial selection.
    logits[0, :2] = 100
    logits[1, :9] = 100
    logits[2, :7] = torch.arange(7, device="cuda") + 5
    logits[2, 7:9] = 4
    logits[3, 0] = float("nan")
    logits[:3, 9:] = -10

    def route(scale):
        return triton_grouped_topk(None, logits, bias, 8, renormalize, 1, 1, "sigmoid", routed_scaling_factor=scale)

    monkeypatch.setattr(routing, "is_hopper", lambda: False)
    ref_weights, ref_ids = route(1.0)
    monkeypatch.setattr(routing, "is_hopper", lambda: True)
    weights, ids = route(2.5)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights * 2.5, rtol=0, atol=0, equal_nan=True)


if __name__ == "__main__":
    pytest.main()
