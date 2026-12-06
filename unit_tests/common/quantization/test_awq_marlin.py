import pytest
import torch
import triton

import lightllm.common.basemodel
from lightllm.common.quantization.awq_marlin import (
    _encode_expert_sort_keys,
    _sorted_expert_offsets,
    can_prepare_awq,
    dense_awq_marlin,
    moe_awq_marlin,
    prepare_awq,
)
from lightllm.common.quantization.quantize_method import WeightPack


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("experts,block,routes,compact", [(128, 64, 16392, True), (33, 48, 8192, False)])
def test_sorted_expert_offsets_include_empty_experts(experts, block, routes, compact):
    assignments = torch.arange(routes, device="cuda", dtype=torch.int32) % experts
    assignments[assignments == 1] = torch.iinfo(torch.int32).min
    assignments[assignments == 2] = torch.iinfo(torch.int32).max
    if compact:
        keys = torch.empty_like(assignments, dtype=torch.int8)
        _encode_expert_sort_keys[(triton.cdiv(routes, 256),)](assignments, keys, routes, 256)
        valid = (assignments >= 0) & (assignments < experts)
        expected_keys = assignments.masked_fill(~valid, -1)
        torch.testing.assert_close(keys.to(torch.int32), expected_keys)
        assignments, order = keys.sort(stable=True)
        expected_order = expected_keys.sort(stable=True).indices
        torch.testing.assert_close(order, expected_order)
        expected_assignments = expected_keys.sort().values
    else:
        assignments = assignments.sort().values
        expected_assignments = assignments
    offsets = torch.empty(experts + 1, device="cuda", dtype=torch.int32)
    block_ends = torch.empty(experts, device="cuda", dtype=torch.int32)
    _sorted_expert_offsets[(1,)](
        assignments,
        offsets,
        block_ends,
        routes,
        experts,
        triton.next_power_of_2(experts + 1),
        routes.bit_length(),
        block,
    )

    boundaries = torch.arange(experts + 1, device="cuda", dtype=torch.int32)
    expected_offsets = torch.searchsorted(expected_assignments, boundaries, out_int32=True)
    expected_ends = ((expected_offsets.diff() + block - 1) // block).cumsum(0, dtype=torch.int32)
    torch.testing.assert_close(offsets, expected_offsets, rtol=0, atol=0)
    torch.testing.assert_close(block_ends, expected_ends, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "height,widths,tokens",
    [
        (256, (192, 64, 64), 17),
        (256, (512, 256, 256), 128),
        (256, (512, 256, 256), 129),
        (896, (1024, 256, 256), 16),
        (896, (1024, 256, 256), 128),
        (896, (1024, 256, 256), 129),
    ],
)
def test_marlin_repacking_merged_awq_projection(dtype, height, widths, tokens):
    torch.manual_seed(12)
    width = sum(widths)
    packed = torch.randint(-(2 ** 31), 2 ** 31 - 1, (height, width // 8), dtype=torch.int32, device="cuda")
    zeros = torch.randint_like(packed[: height // 128], -(2 ** 31), 2 ** 31 - 1)
    scales = torch.rand(height // 128, width, dtype=dtype, device="cuda") / 64
    pack = WeightPack(packed, scales, zeros)
    if not can_prepare_awq(pack, "dense"):
        pytest.skip("Standalone Marlin modules for Hopper required")
    shifts = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device="cuda", dtype=torch.int32) * 4
    values = ((packed[..., None] >> shifts) & 15).view(height // 128, 128, width)
    decoded_zeros = ((zeros[..., None] >> shifts) & 15).view(height // 128, width)
    reference_weight = ((values - decoded_zeros[:, None]).float() * scales.float()[:, None]).view(height, width)
    activations = torch.randn(tokens, height, device="cuda", dtype=dtype)
    expected = activations.float() @ reference_weight
    original_ptr = packed.data_ptr()
    prepare_awq(pack)
    assert pack.weight.data_ptr() == original_ptr
    out = torch.empty(tokens, width, dtype=dtype, device="cuda")
    assert dense_awq_marlin(activations, pack, out) is out
    relative_error = (out.float() - expected).norm() / expected.norm()
    assert relative_error < 0.008


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "tokens,experts,topk",
    [
        (1, 8, 2),
        (16, 8, 2),
        (31, 8, 2),
        (32, 8, 2),
        (8, 32, 2),
        (9, 32, 2),
        (48, 8, 2),
        (64, 8, 2),
        (65, 8, 2),
        (48, 32, 2),
        (64, 32, 2),
        (95, 8, 2),
        (96, 8, 2),
        (96, 32, 2),
        (112, 32, 2),
        (113, 32, 2),
        (144, 32, 2),
        (145, 32, 2),
        (159, 32, 2),
        (160, 32, 2),
        (192, 32, 2),
        (193, 32, 2),
        (128, 8, 2),
        (128, 32, 2),
        (512, 8, 2),
        (513, 8, 2),
        (16, 128, 2),
        (512, 128, 2),
        (16, 128, 8),
        (192, 128, 8),
        (193, 128, 8),
        (257, 128, 8),
        (512, 128, 8),
        (1024, 128, 8),
        (1025, 128, 8),
        (2048, 128, 8),
        (2049, 128, 8),
    ],
)
def test_moe_marlin_awq_reduction(dtype, tokens, experts, topk, monkeypatch):
    torch.manual_seed(12)
    hidden, intermediate = 2048, 768
    shifts = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device="cuda", dtype=torch.int32) * 4

    def make_weights(height, width):
        groups = height // 128
        packed = torch.randint(-(2 ** 31), 2 ** 31 - 1, (experts, height, width // 8), dtype=torch.int32, device="cuda")
        zeros = torch.randint_like(packed[:, :groups], -(2 ** 31), 2 ** 31 - 1)
        scales = torch.rand(experts, groups, width, dtype=dtype, device="cuda") / 64
        pack = WeightPack(packed, scales, zeros)
        if not can_prepare_awq(pack, "moe"):
            pytest.skip("Standalone Marlin modules for Hopper required")
        values = ((packed[..., None] >> shifts) & 15).view(experts, groups, 128, width)
        decoded_zeros = ((zeros[..., None] >> shifts) & 15).view(experts, groups, 1, width)
        dense = ((values - decoded_zeros).float() * scales.float().unsqueeze(2)).view(experts, height, width)
        prepare_awq(pack)
        return pack, dense

    gate, dense_gate = make_weights(hidden, 2 * intermediate)
    down, dense_down = make_weights(intermediate, hidden)
    inputs = torch.randn(tokens, hidden, device="cuda", dtype=dtype)
    logits = torch.randn(tokens, experts, device="cuda")
    logits[:, 0] += 6
    scores, ids = logits.softmax(dim=-1).topk(topk)
    ids = ids.to(torch.int32)

    def reference(activation=torch.nn.functional.silu):
        expected = torch.empty(tokens, topk, hidden, device="cuda", dtype=dtype)
        for expert in range(experts):
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            projected = (inputs[rows].float() @ dense_gate[expert]).to(dtype)
            gated, values = projected.chunk(2, dim=-1)
            activated = (activation(gated.float()) * values.float()).to(dtype)
            expected[rows, slots] = ((activated.float() @ dense_down[expert]) * scores[rows, slots, None]).to(dtype)
        return expected.float().sum(dim=1).to(dtype).float()

    expected = reference()
    actual = moe_awq_marlin(inputs.clone(), gate, down, scores, ids, None, None, False)
    assert (actual.float() - expected).norm() / expected.norm() < 0.012

    if experts == 32:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = moe_awq_marlin(inputs.clone(), gate, down, scores, ids, None, None, False)
        for _ in range(100):
            graph.replay()
            assert torch.equal(replayed, actual)

    if tokens not in (95, 128):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = moe_awq_marlin(inputs.clone(), gate, down, scores, ids, None, None, False)
        for replay in range(24):
            inputs.normal_()
            logits.normal_()
            logits[:, replay % experts] += 6
            next_scores, next_ids = logits.softmax(dim=-1).topk(topk)
            scores.copy_(next_scores)
            ids.copy_(next_ids)
            graph.replay()
            expected = reference()
            tolerance = 0.002 if dtype == torch.float16 else 0.01
            assert (replayed.float() - expected).norm() / expected.norm() < tolerance

    if (tokens, experts, topk) == (32, 8, 2):
        monkeypatch.setattr(
            "lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul.ffn_use_tanh_approximate_gelu",
            lambda: True,
        )
        expected = reference(lambda value: torch.nn.functional.gelu(value, approximate="tanh"))
        actual = moe_awq_marlin(inputs.clone(), gate, down, scores, ids, None, None, False)
        assert (actual.float() - expected).norm() / expected.norm() < 0.012
