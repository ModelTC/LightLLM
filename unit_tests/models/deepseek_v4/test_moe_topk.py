import pytest
import torch
import torch.nn.functional as F

from lightllm.models.deepseek_v4.triton_kernel.moe_topk import deepseek_v4_eplb_topk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("is_hash", [False, True])
@pytest.mark.parametrize("record_load", [False, True])
@pytest.mark.parametrize("token_num", [1, 4])
@pytest.mark.parametrize("return_logical_ids", [False, True])
def test_deepseek_v4_eplb_topk_matches_reference(is_hash, record_load, token_num, return_logical_ids):
    torch.manual_seed(0)
    device = "cuda"
    num_experts, topk = 256, 6
    logits = torch.randn((token_num, num_experts), device=device, dtype=torch.float32)
    bias = None if is_hash else torch.randn((num_experts,), device=device, dtype=torch.float32)
    input_tokens = torch.arange(token_num, device=device, dtype=torch.long)
    hash_indices = torch.randint(num_experts, (token_num + 4, topk), device=device) if is_hash else None
    logical_to_physical = torch.arange(num_experts * 2, device=device, dtype=torch.int32).view(num_experts, 2)
    replica_count = torch.full((num_experts,), 2, device=device, dtype=torch.int32)
    counter = torch.zeros((3, num_experts), device=device, dtype=torch.int64)

    weights, physical_ids, logical_ids = deepseek_v4_eplb_topk(
        logits=logits,
        bias=bias,
        input_tokens=input_tokens if is_hash else None,
        hash_indices_table=hash_indices,
        topk=topk,
        routed_scaling_factor=1.7,
        logical_to_physical_map=logical_to_physical,
        logical_replica_count=replica_count,
        expert_counter=counter,
        sample_index=1,
        record_load=record_load,
        return_logical_ids=return_logical_ids,
    )
    scores = F.softplus(logits).sqrt()
    expected_logical_ids = hash_indices[input_tokens] if is_hash else (scores + bias).topk(topk, dim=-1).indices
    expected_weights = scores.gather(1, expected_logical_ids)
    expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True) * 1.7
    token_indices = torch.arange(token_num, device=device, dtype=torch.int64).view(-1, 1)
    if token_num == 1:
        replica_indices = torch.zeros_like(expected_logical_ids)
    else:
        token_phase = (token_indices * 2654435769) & 0xFFFFFFFF
        expert_phase = (expected_logical_ids * 2246822519) & 0xFFFFFFFF
        replica_indices = ((token_phase + expert_phase) & 0xFFFFFFFF) % 2
    expected_physical_ids = logical_to_physical[expected_logical_ids, replica_indices].to(torch.long)
    torch.cuda.synchronize()

    torch.testing.assert_close(weights, expected_weights)
    if return_logical_ids:
        torch.testing.assert_close(logical_ids, expected_logical_ids)
    else:
        assert logical_ids is None
    torch.testing.assert_close(physical_ids, expected_physical_ids)
    expected_counter = torch.zeros_like(counter)
    if record_load:
        expected_counter[1].scatter_add_(
            0,
            expected_logical_ids.reshape(-1),
            torch.ones_like(expected_logical_ids.reshape(-1), dtype=torch.int64),
        )
    torch.testing.assert_close(counter, expected_counter)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_deepseek_v4_eplb_topk_empty_input():
    empty_logits = torch.empty((0, 256), device="cuda", dtype=torch.float32)
    map_ = torch.arange(256, device="cuda", dtype=torch.int32).view(256, 1)
    counter = torch.zeros((1, 256), device="cuda", dtype=torch.int64)
    weights, physical_ids, logical_ids = deepseek_v4_eplb_topk(
        logits=empty_logits,
        bias=torch.zeros((256,), device="cuda"),
        input_tokens=None,
        hash_indices_table=None,
        topk=6,
        routed_scaling_factor=1.0,
        logical_to_physical_map=map_,
        logical_replica_count=torch.ones((256,), device="cuda", dtype=torch.int32),
        expert_counter=counter,
        sample_index=0,
        record_load=True,
        return_logical_ids=True,
    )
    assert weights.shape == (0, 6) and weights.dtype == torch.float32
    assert physical_ids.shape == (0, 6) and physical_ids.dtype == torch.long
    assert logical_ids.shape == (0, 6) and logical_ids.dtype == torch.long
    assert counter.sum().item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_experts,topk", [(256, 8), (384, 6), (512, 6)])
@pytest.mark.parametrize("is_hash", [False, True])
@pytest.mark.parametrize("use_valid_rows", [False, True])
def test_deepseek_v4_eplb_topk_matches_topk_softplus_sqrt_with_vision_and_valid_rows(
    num_experts, topk, is_hash, use_valid_rows
):
    from lightllm.models.deepseek_v4.triton_kernel.topk_softplus_sqrt import topk_softplus_sqrt

    torch.manual_seed(7)
    device = "cuda"
    vocab_size = 64
    token_num = 16
    logits = torch.randn((token_num, num_experts), device=device, dtype=torch.float32)
    # Include NaN and large negative logits to exercise NaN guard and divisor handling.
    logits[3, 5] = float("nan")
    logits[4].fill_(-100.0)
    bias = None if is_hash else torch.randn((num_experts,), device=device, dtype=torch.float32)
    bias_vl = torch.randn((num_experts,), device=device, dtype=torch.float32)
    # Mix text tokens (< vocab_size) and vision tokens (>= vocab_size), using int32 to test dtype coercion.
    input_tokens = torch.tensor(
        [0, 10, vocab_size, vocab_size + 5, 3, 7, vocab_size + 1, 12] * 2,
        device=device,
        dtype=torch.int32,
    )
    hash_indices = torch.randint(num_experts, (vocab_size, topk), device=device, dtype=torch.long) if is_hash else None
    valid_rows = (
        torch.tensor([True, False, True, True, True, False, False, True] * 2, device=device, dtype=torch.bool)
        if use_valid_rows
        else None
    )

    logical_to_physical = torch.arange(num_experts * 4, device=device, dtype=torch.int32).view(num_experts, 4)
    replica_count = torch.tensor([(e % 4) + 1 for e in range(num_experts)], device=device, dtype=torch.int32)
    counter = torch.zeros((2, num_experts), device=device, dtype=torch.int64)

    weights, physical_ids, logical_ids = deepseek_v4_eplb_topk(
        logits=logits,
        bias=bias,
        input_tokens=input_tokens,
        hash_indices_table=hash_indices,
        topk=topk,
        routed_scaling_factor=2.5,
        logical_to_physical_map=logical_to_physical,
        logical_replica_count=replica_count,
        expert_counter=counter,
        sample_index=1,
        record_load=True,
        return_logical_ids=True,
        bias_vl=bias_vl,
        image_token_start=vocab_size,
        valid_rows=valid_rows,
    )

    ref_weights = torch.empty((token_num, topk), device=device, dtype=torch.float32)
    ref_indices = torch.empty((token_num, topk), device=device, dtype=torch.long)
    topk_softplus_sqrt(
        topk_weights=ref_weights,
        topk_indices=ref_indices,
        logits=logits,
        routed_scaling_factor=2.5,
        correction_bias=bias,
        input_ids=input_tokens.to(torch.long),
        tid2eid=hash_indices,
        bias_vl=bias_vl,
        image_token_start=vocab_size,
        valid_rows=valid_rows,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(weights, ref_weights, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(logical_ids, ref_indices)

    active = valid_rows if valid_rows is not None else torch.ones(token_num, device=device, dtype=torch.bool)
    expected_counter = torch.zeros_like(counter)
    active_logical = ref_indices[active].reshape(-1)
    expected_counter[1].scatter_add_(0, active_logical, torch.ones_like(active_logical, dtype=torch.int64))
    torch.testing.assert_close(counter, expected_counter)
    if use_valid_rows:
        assert torch.all(physical_ids[~active] == -1)
        assert torch.all(logical_ids[~active] == -1)
        assert torch.all(weights[~active] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_deepseek_v4_eplb_topk_splits_load_across_replicas():
    device = "cuda"
    token_num, num_experts, topk = 1024, 256, 4
    logits = torch.zeros((token_num, num_experts), device=device, dtype=torch.float32)
    bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
    bias[:topk] = 10.0
    logical_to_physical = torch.arange(num_experts * 4, device=device, dtype=torch.int32).view(num_experts, 4)
    replica_count = torch.full((num_experts,), 4, device=device, dtype=torch.int32)
    counter = torch.zeros((1, num_experts), device=device, dtype=torch.int64)

    _, physical_ids, _ = deepseek_v4_eplb_topk(
        logits=logits,
        bias=bias,
        input_tokens=None,
        hash_indices_table=None,
        topk=topk,
        routed_scaling_factor=1.0,
        logical_to_physical_map=logical_to_physical,
        logical_replica_count=replica_count,
        expert_counter=counter,
        sample_index=0,
        record_load=True,
    )
    torch.cuda.synchronize()
    # Expert 0 has 4 physical replicas [0, 1, 2, 3]; load should split evenly across all 4.
    counts = [(physical_ids[:, 0] == r).sum().item() for r in range(4)]
    assert sum(counts) == token_num
    assert min(counts) >= token_num // 4 - 32
    assert max(counts) <= token_num // 4 + 32
    assert counter[0, 0].item() == token_num
