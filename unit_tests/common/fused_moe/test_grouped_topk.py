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
    logits[4].zero_()
    logits[5, :3] = float("inf")
    logits[:3, 9:] = -10

    def route(scale):
        return triton_grouped_topk(None, logits, bias, 8, renormalize, 1, 1, "sigmoid", routed_scaling_factor=scale)

    def expert_device_is_hopper(device):
        assert device == logits.device
        return True

    monkeypatch.setattr(routing, "is_hopper", lambda device: False)
    ref_weights, ref_ids = route(1.0)
    monkeypatch.setattr(routing, "is_hopper", expert_device_is_hopper)
    weights, ids = route(2.5)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights * 2.5, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("experts,k", [(48, 3), (96, 6), (160, 4), (257, 7), (512, 8), (128, 12)])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("has_bias", [True, False])
def test_single_group_strided_matches_full_sort(monkeypatch, experts, k, scoring_func, has_bias):
    from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_topk as routing

    torch.manual_seed(871)
    logits = torch.randn((65, 2 * experts), device="cuda")[:, ::2]
    bias = torch.randn(2 * experts, device="cuda")[::2] if has_bias else None
    logits[0] = 0
    logits[1, : k + 1] = 10
    if has_bias:
        bias[: k + 1] = 2

    def route(x, b):
        return triton_grouped_topk(None, x, b, k, True, 1, 1, scoring_func, routed_scaling_factor=1.75)

    monkeypatch.setattr(routing, "is_hopper", lambda device: False)
    contiguous, contiguous_ids = route(logits.contiguous(), bias.contiguous() if has_bias else None)
    expected, ids = route(logits, bias)
    # Coalescing the loads can change FP32 reduction order. With identical
    # strides, partial selection must match the full sort bit for bit.
    assert torch.equal(ids, contiguous_ids)
    torch.testing.assert_close(expected, contiguous, rtol=1e-6, atol=1e-7)
    monkeypatch.setattr(routing, "is_hopper", lambda device: True)
    actual, selected = route(logits, bias[None] if has_bias else None)
    assert torch.equal(selected, ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [17, 513])
@pytest.mark.parametrize("partial", [False, True])
def test_single_group_padding_cannot_outrank_negative_bias(monkeypatch, rows, partial):
    from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_topk as routing

    monkeypatch.setattr(routing, "is_hopper", lambda device: partial)
    logits = torch.zeros((rows, 63), device="cuda")
    bias = torch.full((63,), -2e7, device="cuda")
    bias[0], bias[1] = 0, -1.5e7
    weights, ids = triton_grouped_topk(None, logits, bias, 2, True, 1, 1, "sigmoid")
    assert torch.equal(ids, torch.arange(2, device="cuda").expand(rows, 2))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))


@pytest.mark.parametrize("experts", [3, 63])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("negative_inf", [False, True])
def test_single_group_padding_is_strictly_last(experts, dtype, negative_inf):
    logits = torch.zeros((5, experts), device="cuda", dtype=dtype)
    floor = -float("inf") if negative_inf else torch.finfo(dtype).min
    bias = torch.full((experts,), floor, device="cuda", dtype=dtype)
    bias[0] = 0
    weights, ids = triton_grouped_topk(None, logits, bias, 2, True, 1, 1, "sigmoid")
    assert torch.all(ids[:, 0] == 0)
    assert torch.all((ids[:, 1] > 0) & (ids[:, 1] < experts))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))


def test_hopper_detection_uses_the_requested_device(monkeypatch):
    from lightllm.utils.device_utils import is_hopper

    second_gpu = torch.device("cuda:1")
    names = {0: "NVIDIA H200", second_gpu: "NVIDIA A100"}
    monkeypatch.setattr(torch.cuda, "get_device_name", names.__getitem__)
    is_hopper.cache_clear()
    try:
        assert is_hopper()
        assert not is_hopper(second_gpu)
    finally:
        is_hopper.cache_clear()


if __name__ == "__main__":
    pytest.main()


@pytest.mark.parametrize("renormalize", [True, False])
def test_softmax_excludes_padding_before_normalization(renormalize):
    logits = torch.full((5, 3), -2e7, device="cuda")
    weights, ids = triton_grouped_topk(None, logits, None, 2, renormalize, 1, 1, "softmax")
    assert (ids < logits.size(1)).all()
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5 if renormalize else 1 / 3))
