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
def test_single_group_top8_preserves_sort_and_weights(rows, renormalize):
    from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_topk import grouped_topk_kernel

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
    logits[4].zero_()
    logits[5, :3] = float("inf")
    logits[:3, 9:] = -10

    scores_buffer = torch.empty((rows, 288), dtype=torch.float32, device="cuda")
    ref_weights = torch.empty((rows, 8), dtype=torch.float32, device="cuda")
    ref_ids = torch.empty((rows, 8), dtype=torch.long, device="cuda")
    grouped_topk_kernel[(rows,)](
        logits,
        *logits.stride(),
        bias,
        scores_buffer,
        *scores_buffer.stride(),
        *scores_buffer.view(rows, 1, -1).stride(),
        ref_weights,
        *ref_weights.stride(),
        ref_ids,
        *ref_ids.stride(),
        group_num=1,
        group_expert_num=288,
        total_expert_num=288,
        topk_num=8,
        group_topk_num=1,
        IS_SIGMOID=True,
        HAS_CORRECTION_BIAS=True,
        EXPERT_BLOCK_SIZE=512,
        EXPERT_GROUP_NUM=1,
        EXPERT_GROUP_SIZE=512,
        RENORMALIZE=renormalize,
        GROUP_SCORE_USED_TOPK_NUM=2,
        num_warps=4,
        num_stages=1,
    )
    weights, ids = triton_grouped_topk(None, logits, bias, 8, renormalize, 1, 1, "sigmoid")
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("rows", [17, 513])
def test_single_group_padding_cannot_outrank_negative_bias(rows):
    logits = torch.zeros((rows, 63), device="cuda")
    bias = torch.full((63,), -2e7, device="cuda")
    bias[0], bias[1] = 0, -1.5e7
    weights, ids = triton_grouped_topk(None, logits, bias, 2, True, 1, 1, "sigmoid")
    assert torch.equal(ids, torch.arange(2, device="cuda").expand(rows, 2))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))



@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "expert_num, group_num, topk_group, topk_num, g_topk",
    [(256, 8, 4, 8, 2), (160, 8, 3, 6, 1)],
)
def test_multi_group_register_matches_legacy_kernel(
    expert_num, group_num, topk_group, topk_num, g_topk, scoring_func, renormalize, dtype
):
    import triton
    from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_topk import grouped_topk_kernel

    rows = 32
    logits = torch.randn((rows, expert_num), device="cuda", dtype=dtype)
    bias = torch.randn(expert_num, device="cuda", dtype=torch.float32) * 0.05
    # Exercise exact ties, zeros, NaN, and +inf alongside ordinary rows.
    logits[0, :4] = 10.0
    bias[:4] = 0.0
    logits[1, 0] = float("nan")
    logits[2].zero_()
    logits[3, :3] = float("inf")

    scores_buffer = torch.empty((rows, expert_num), dtype=torch.float32, device="cuda")
    ref_weights = torch.empty((rows, topk_num), dtype=torch.float32, device="cuda")
    ref_ids = torch.empty((rows, topk_num), dtype=torch.long, device="cuda")
    grouped_topk_kernel[(rows,)](
        logits,
        *logits.stride(),
        bias,
        scores_buffer,
        *scores_buffer.stride(),
        *scores_buffer.view(rows, group_num, -1).stride(),
        ref_weights,
        *ref_weights.stride(),
        ref_ids,
        *ref_ids.stride(),
        group_num=group_num,
        group_expert_num=expert_num // group_num,
        total_expert_num=expert_num,
        topk_num=topk_num,
        group_topk_num=topk_group,
        IS_SIGMOID=scoring_func == "sigmoid",
        HAS_CORRECTION_BIAS=True,
        EXPERT_BLOCK_SIZE=triton.next_power_of_2(expert_num),
        EXPERT_GROUP_NUM=triton.next_power_of_2(group_num),
        EXPERT_GROUP_SIZE=triton.next_power_of_2(expert_num // group_num),
        RENORMALIZE=renormalize,
        GROUP_SCORE_USED_TOPK_NUM=g_topk,
        num_warps=1,
        num_stages=1,
    )
    weights, ids = triton_grouped_topk(
        None, logits, bias, topk_num, renormalize, group_num, topk_group, scoring_func, g_topk
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-5, atol=1e-5, equal_nan=True)

if __name__ == "__main__":
    pytest.main()
