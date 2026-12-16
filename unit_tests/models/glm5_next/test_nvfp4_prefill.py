"""Native sparse MLA staging must match independent decoded-KV attention."""

import pytest
import torch
import triton

from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla
from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4_attention import (
    nvfp4_cached_prefill,
    nvfp4_sparse_prefill,
)
from unit_tests.common.att_resources.test_nvfp4_mla import dequantize, reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 Triton staging requires NVIDIA SM89 or newer",
)
requires_hopper = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="GLM native FA3 and FlashMLA attention require Hopper",
)


@pytest.mark.parametrize("lengths", [(257,), (0, 257, 3, 512, 0, 129), (0, 1, 257) * 49])
def test_prefill_slots_maps_request_boundaries_and_replays_changed_pages(lengths):
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import prefill_slots

    torch.manual_seed(53)
    requests = torch.randperm(len(lengths), device="cuda", dtype=torch.int32)
    table = torch.randint(0, 4096, (len(lengths), 2 * max(lengths)), device="cuda", dtype=torch.int32)[:, ::2]
    bounds = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    total = sum(lengths)
    prefill_slots(table, requests, bounds, total)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = prefill_slots(table, requests, bounds, total)
    table.add_(17)
    graph.replay()
    expected = torch.cat([table[requests[row], :length] for row, length in enumerate(lengths)])
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("row_bytes", [288, 432])
def test_paired_decode_all_fp4_codes_and_positive_fp8_scales(row_bytes):
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import GATHER_ROWS
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import _gather_selected

    # All 256 packed bytes cover every pair of FP4 codes. Positive finite
    # E4M3 encodings are 0..126, including zero and subnormal scales.
    packed = torch.empty((127, 1, row_bytes), dtype=torch.uint8, device="cuda")[..., :288]
    packed[..., :256] = torch.arange(256, device="cuda").to(torch.uint8)
    packed[..., 256:] = torch.arange(127, device="cuda").to(torch.uint8).view(-1, 1, 1)
    indices = torch.arange(128, dtype=torch.int32, device="cuda").view(1, -1)
    lengths = torch.tensor([127], dtype=torch.int32, device="cuda")
    output = torch.empty((128, 1, 512), dtype=torch.bfloat16, device="cuda")
    _gather_selected[(1, 128 // GATHER_ROWS)](
        packed, indices, lengths, None, None, output, packed.stride(0), (0, 0, 0), 128, False, GATHER_ROWS, num_warps=1
    )
    assert torch.equal(output[:127].view(torch.int16), dequantize(packed).view(torch.int16))


def test_nonselected_gather_bf16x2_is_byte_exact_for_cached_and_current_rows():
    """The long-prefill staging path must preserve BF16 bits under graph replay."""
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import GATHER_ROWS, _gather

    physical, tokens = 127, 113
    packed = torch.empty((physical, 1, 288), dtype=torch.uint8, device="cuda")
    packed[..., :256] = torch.arange(256, device="cuda", dtype=torch.uint8)
    packed[..., 256:] = torch.arange(127, device="cuda", dtype=torch.uint8).view(-1, 1, 1)
    slots = torch.randperm(physical, device="cuda", dtype=torch.int32)[:tokens]
    row_table = torch.full((physical,), -1, dtype=torch.int32, device="cuda")
    current_slots = slots[torch.tensor([3, 57, 112], device="cuda")].long()
    current = torch.randn(3, 1, 512, dtype=torch.bfloat16, device="cuda")
    row_table[current_slots] = torch.arange(3, dtype=torch.int32, device="cuda")
    output = torch.empty((tokens, 1, 512), dtype=torch.bfloat16, device="cuda")

    def run():
        _gather[(triton.cdiv(tokens, GATHER_ROWS),)](
            packed,
            slots,
            row_table,
            current,
            output,
            tokens,
            packed.stride(0),
            slots.stride(0),
            current.stride(),
            True,
            GATHER_ROWS,
            num_warps=1,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for shift in (0, 7):
        slots.copy_(slots.roll(shift))
        graph.replay()
        expected = dequantize(packed)[slots.long()]
        selected_current = row_table[slots.long()]
        current_mask = selected_current >= 0
        expected[current_mask] = current[selected_current[current_mask].long()]
        assert torch.equal(output.view(torch.uint16), expected.view(torch.uint16))


def test_gather_prefill_kv_implicit_current_slots_handles_scale_range_stride_and_tail():
    """Exercise the RowTable=None `~current_row` staging contract directly."""
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import gather_prefill_kv

    physical, tokens = 127, 113  # tail is not divisible by the four-row block.
    packed = torch.empty((physical, 1, 288), dtype=torch.uint8, device="cuda")
    packed[..., :256] = torch.arange(256, device="cuda", dtype=torch.uint8)
    # Every finite positive E4M3 encoding, including zero/subnormals.
    packed[..., 256:] = torch.arange(127, device="cuda", dtype=torch.uint8).view(-1, 1, 1)
    backing = torch.randn(4, 2, 512, dtype=torch.bfloat16, device="cuda")
    current = backing[:, 1:2]  # non-contiguous token stride
    cached = torch.randperm(physical, device="cuda", dtype=torch.int32)[:tokens]
    slots = cached.clone()
    slots[torch.tensor([0, 4, 112], device="cuda")] = torch.tensor([-1, -2, -4], device="cuda", dtype=torch.int32)
    workspace = torch.empty((tokens, 1, 512), dtype=torch.bfloat16, device="cuda")

    def run():
        return gather_prefill_kv(packed, slots, current, workspace)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for shift in (0, 9):
        slots.copy_(slots.roll(shift))
        graph.replay()
        expected = dequantize(packed)[slots.clamp_min(0).long()]
        current_rows = ~slots
        current_mask = slots < 0
        expected[current_mask] = current[current_rows[current_mask].long()]
        assert torch.equal(output.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize("workspace_tokens", [64, 1024])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("reserved", [False, True])
@requires_hopper
def test_sparse_staging_matches_decoded_reference_with_current_override_and_empty_chunks(
    heads, workspace_tokens, graph, reserved, monkeypatch
):
    torch.manual_seed(748)
    rows, tokens = 17, 769
    raw = torch.randn(1024, 1, 512, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(1024, 1, 288, dtype=torch.uint8, device="cuda")
    quantize_nvfp4_mla(raw, torch.arange(1024, device="cuda", dtype=torch.int32), packed)
    ragged = torch.randperm(1024, device="cuda", dtype=torch.int32)[:tokens]
    current_slots = ragged[-7:].long()
    current = raw[current_slots].clone().add_(0.125)
    row_table = torch.full((1024,), -1, device="cuda", dtype=torch.int32)
    row_table[current_slots] = torch.arange(7, device="cuda", dtype=torch.int32)
    q = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    relative = torch.randint(0, tokens, (rows, 2176), device="cuda", dtype=torch.int32)
    relative[0] = -1
    relative[1] %= 3
    relative[2] = tokens - 1
    relative[3, ::3] = -1
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    workspace = None
    if reserved:
        workspace = dict(
            gathered_kv=torch.empty((workspace_tokens, 1, 512), dtype=q.dtype, device="cuda"),
            chunk_topk_indices=torch.empty_like(relative),
            chunk_cache_seqlens=torch.empty((rows,), dtype=torch.int32, device="cuda"),
            cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
        )

    def run():
        if workspace_tokens == 1024:
            physical = ragged[relative.clamp_min(0).long()].masked_fill(relative < 0, -1)
            return nvfp4_cached_prefill(
                q, packed, ragged, starts, relative, physical, 0.0625, current, row_table, workspace=workspace
            )
        return nvfp4_sparse_prefill(
            q,
            packed,
            ragged,
            starts,
            relative,
            0.0625,
            current,
            row_table,
            workspace_bytes=workspace_tokens * 1024,
            workspace=workspace,
        )

    if reserved:
        empty = torch.empty

        def no_new_staging(size, *args, **kwargs):
            assert not (
                isinstance(size, tuple) and len(size) == 3 and size[1:] == (1, 512)
            ), "Cached attention must reuse the preallocated staging buffer"
            return empty(size, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", no_new_staging)
            out = run()
    else:
        out = run()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            out = run()
        relative[4, :] = tokens - 2
        captured.replay()
    physical = ragged[relative.clamp_min(0).long()].masked_fill(relative < 0, -1)
    decoded = dequantize(packed)
    decoded[current_slots] = current
    expected = reference(q, decoded, physical, 0.0625)
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.016)
    assert torch.isfinite(out).all() and not out[0].any()


@pytest.mark.parametrize("rows", [17, 65, 513])
@pytest.mark.parametrize("current", [False, True])
@pytest.mark.parametrize("reserved", [False, True])
@requires_hopper
def test_selected_staging_is_context_independent_and_graph_safe(rows, current, reserved):
    from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4_attention import nvfp4_selected_attention

    torch.manual_seed(741)
    raw = torch.randn(4096, 1, 512, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(4096, 1, 288, dtype=torch.uint8, device="cuda")
    quantize_nvfp4_mla(raw, torch.arange(4096, device="cuda", dtype=torch.int32), packed)
    q = torch.randn(rows, 16, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, 4096, (rows, 2176), device="cuda", dtype=torch.int32)
    indices[0] = -1
    indices[1, ::3] = -1
    row_table = torch.full((4096,), -1, device="cuda", dtype=torch.int32)
    slots = torch.tensor([3, 100, 3998, 1729, 72, 91, 2941], device="cuda", dtype=torch.int32)
    row_table[slots.long()] = torch.arange(7, device="cuda", dtype=torch.int32)
    raw_current = raw[slots.long()].clone().add_(0.125) if current else None
    staging = torch.empty((16 * 2176, 1, 512), dtype=q.dtype, device="cuda") if reserved else None

    def run():
        return nvfp4_selected_attention(
            q, packed, indices, 0.0625, raw_current, row_table if current else None, staging_buffer=staging
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    indices[-1] = 3
    graph.replay()
    decoded = dequantize(packed)
    if current:
        decoded[slots.long()] = raw_current
    expected = reference(q, decoded, indices, 0.0625)
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.016)
    assert torch.isfinite(out).all() and not out[0].any()


@requires_hopper
def test_multirequest_staging_graph_spans_disjoint_workspace_chunks():
    torch.manual_seed(744)
    raw = torch.randn(1024, 1, 512, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(1024, 1, 288, dtype=torch.uint8, device="cuda")
    quantize_nvfp4_mla(raw, torch.arange(1024, device="cuda", dtype=torch.int32), packed)
    ragged = torch.randperm(1024, device="cuda", dtype=torch.int32)[:513]
    q = torch.randn(17, 16, 512, device="cuda", dtype=torch.bfloat16)
    starts = torch.tensor([0] * 8 + [256] * 9, device="cuda", dtype=torch.int32)
    relative = torch.randint(0, 256, (17, 2176), device="cuda", dtype=torch.int32)
    relative[0] = -1
    slots = ragged[torch.tensor([1, 255, 257, 400], device="cuda")].long()
    current = raw[slots].clone().add_(0.125)
    row_table = torch.full((1024,), -1, device="cuda", dtype=torch.int32)
    row_table[slots] = torch.arange(4, device="cuda", dtype=torch.int32)

    def run():
        return nvfp4_sparse_prefill(
            q, packed, ragged, starts, relative, 0.0625, current, row_table, workspace_bytes=128 * 1024
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    relative[-1] = 1
    graph.replay()
    physical = ragged[(relative.clamp_min(0) + starts[:, None]).long()].masked_fill(relative < 0, -1)
    decoded = dequantize(packed)
    decoded[slots] = current
    torch.testing.assert_close(out, reference(q, decoded, physical, 0.0625), rtol=0.02, atol=0.016)


@pytest.mark.parametrize("rows", [1, 8, 16, 65, 129, 513])
@requires_hopper
def test_decode_reuses_causal_lengths_and_readonly_metadata(rows):
    from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4_attention import (
        nvfp4_selected_attention,
        prepare_selected_metadata,
    )

    torch.manual_seed(7481)
    raw = torch.randn(4096, 1, 512, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(4096, 1, 288, dtype=torch.uint8, device="cuda")
    quantize_nvfp4_mla(raw, torch.arange(4096, device="cuda", dtype=torch.int32), packed)
    q = torch.randn(rows, 16, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, 4096, (rows, 2176), device="cuda", dtype=torch.int32)
    lengths = (torch.arange(rows, device="cuda", dtype=torch.int32) * 127) % 2052
    indices.masked_fill_(torch.arange(2176, device="cuda")[None, :] >= lengths[:, None], -1)
    table = torch.arange(512 * 2176, device="cuda", dtype=torch.int32).view(512, 2176)
    cu_q = torch.arange(513, device="cuda", dtype=torch.int32)

    def run():
        metadata, offsets = prepare_selected_metadata(lengths, q.shape[1], indices.shape[1], cu_q)
        kwargs = dict(
            cache_lengths=lengths,
            page_table=table,
            cu_q=cu_q,
            scheduler_metadata=metadata,
            scheduler_offsets=offsets,
        )
        first = nvfp4_selected_attention(q, packed, indices, 0.0625, **kwargs)
        second = nvfp4_selected_attention(q, packed, indices, 0.0625, **kwargs)
        return first, second

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, reused = run()
    lengths.fill_(2049)
    indices.random_(0, 4096)
    indices[:, 2049:] = -1
    graph.replay()
    expected = nvfp4_selected_attention(q, packed, indices, 0.0625)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(reused, expected, rtol=0, atol=0)
    assert torch.equal(table.flatten(), torch.arange(table.numel(), device="cuda", dtype=torch.int32))
    assert torch.equal(cu_q, torch.arange(513, device="cuda", dtype=torch.int32))
