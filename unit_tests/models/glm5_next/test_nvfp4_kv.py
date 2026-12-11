"""Packed latent storage and FA3 sparse attention against a PyTorch reference."""

from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.backends.sparse_mla.nope import (
    NopeSparseMLAAttConfig,
    NopeSparseMLAPrefillAttInputs,
)
from lightllm.common.attention.backend.backends.sparse_mla.nope.fa3_prefill import NopeFA3SparseMLAPrefillBackend
from lightllm.common.attention.state.full_att import PackedMLALogicalConfig, create_packed_mla_state
from lightllm.common.attention.state.full_att.packed_mla.nvfp4_packed_mla_write import write_nvfp4_packed_kv
from unit_tests.common.attention.build_info import build_info

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def decode_reference(packed):
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), -1).long()
    return values[codes].flatten(-2)


def encode_reference(values):
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=values.device)
    distances = (values.float().abs()[..., None] - levels).abs()
    nearest = distances == distances.amin(-1, keepdim=True)
    indices = torch.arange(8, device=values.device).expand_as(distances)
    even = torch.where(nearest & (indices % 2 == 0), indices, 8).amin(-1)
    any_nearest = torch.where(nearest, indices, 8).amin(-1)
    codes = torch.where(even < 8, even, any_nearest).to(torch.uint8) | (torch.signbit(values).to(torch.uint8) << 3)
    return codes[..., ::2] | (codes[..., 1::2] << 4)


def dequantize(packed, dim=512, dtype=torch.bfloat16):
    values = decode_reference(packed[..., : dim // 2])
    scales = packed[..., dim // 2 : dim // 2 + dim // 16].contiguous().view(torch.float8_e4m3fn).float()
    return (values * scales.repeat_interleave(16, -1)).to(dtype)


def reference(q, kv, indices, scale):
    output = torch.zeros_like(q)
    for row in range(len(q)):
        ids = indices[row][(indices[row] >= 0) & (indices[row] < kv.shape[0])].long()
        if not ids.numel():
            continue
        values = kv[ids, 0].float()
        score = q[row].float() @ values.T
        output[row] = (score * scale).softmax(-1) @ values
    return output


@pytest.mark.parametrize("lengths", [(257,), (0, 257, 3, 512, 0, 129), (0, 1, 257) * 49])
def test_prefill_slots_maps_request_boundaries_and_replays_changed_pages(lengths):
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import prefill_slots

    torch.manual_seed(53)
    requests = torch.randperm(len(lengths), device="cuda", dtype=torch.int32)
    table = torch.randint(0, 4096, (len(lengths), 2 * max(lengths)), device="cuda", dtype=torch.int32)[:, ::2]
    bounds = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    total = sum(lengths)
    empty = torch.zeros_like(bounds)
    prefill_slots(table, requests, bounds, total, empty)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = prefill_slots(table, requests, bounds, total, empty)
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


@pytest.mark.parametrize("rows", [17, 65, 513])
@pytest.mark.parametrize("current", [False, True])
@pytest.mark.parametrize("reserved", [False, True])
def test_selected_staging_is_context_independent_and_graph_safe(rows, current, reserved):
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import nvfp4_selected_attention

    torch.manual_seed(741)
    raw = torch.randn(4096, 1, 512, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(4096, 1, 288, dtype=torch.uint8, device="cuda")
    write_nvfp4_packed_kv(raw, torch.arange(4096, device="cuda", dtype=torch.int32), packed)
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


@pytest.mark.parametrize("rows", [1, 8, 16, 65, 129, 513])
def test_decode_reuses_causal_lengths_and_readonly_metadata(rows):
    from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import (
        nvfp4_selected_attention,
        prepare_selected_metadata,
    )

    torch.manual_seed(7481)
    raw = torch.randn(4096, 1, 512, dtype=torch.bfloat16, device="cuda")
    packed = torch.empty(4096, 1, 288, dtype=torch.uint8, device="cuda")
    write_nvfp4_packed_kv(raw, torch.arange(4096, device="cuda", dtype=torch.int32), packed)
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


@pytest.mark.parametrize("page_size", [1, 16])
def test_interleaved_rows_and_round_to_even(page_size):
    state = create_packed_mla_state(
        PackedMLALogicalConfig(((0, 4), (8,)), 512, "packed_nvfp4", rope_dim=0), page_size=page_size
    )
    assert state.get_state_type() == "mla_packed_nvfp4" and state.get_token_bytes() == 864
    state.allocate_storage(19)
    state.storage.fill_(173)
    slots = torch.tensor([3, 10, 0], dtype=torch.int64, device="cuda")
    values = torch.randn(3, 1, 1024, dtype=torch.bfloat16, device="cuda")[..., ::2]
    levels = torch.tensor([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], device="cuda")
    values[0, 0, :9] = levels
    values[1] = -values[0]
    values[2].zero_()
    state.write_full_att_kv(4, slots, values)
    groups = values.float().view(3, 1, 32, 16)
    scales = (groups.abs().amax(-1) / 6.0).to(torch.float8_e4m3fn)
    inverse = torch.where(scales.float() != 0, scales.float().reciprocal(), 0)
    codes = encode_reference((groups * inverse.unsqueeze(-1)).flatten(-2))
    payload = torch.cat((codes, scales.view(torch.uint8)), dim=-1)
    expected = torch.full_like(state.storage, 173)
    expected[0, slots, :, :288] = payload
    torch.testing.assert_close(state.storage, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "prefixes,capacity,selected",
    [((0, 0), 16, False), ((13, 9), 64, False), ((22, 7), 5, False), ((900, 41), 128, True)],
)
@pytest.mark.parametrize("heads", [16, 64])
def test_packed_mixed_prefill_and_current_override(prefixes, capacity, selected, heads):
    torch.manual_seed(398217)
    counts = (4, 3)
    lengths = [p + n for p, n in zip(prefixes, counts)]
    total, rows = sum(lengths), sum(counts)
    tensor = lambda values: torch.tensor(values, dtype=torch.int32, device="cuda")
    table = torch.full((2, max(lengths)), -1, device="cuda", dtype=torch.int32)
    slots = torch.randperm(total, dtype=torch.int32, device="cuda")
    table[0, : lengths[0]] = slots[: lengths[0]]
    table[1, : lengths[1]] = slots[lengths[0] :]
    positions = torch.cat([torch.arange(p, p + n, device="cuda") for p, n in zip(prefixes, counts)])
    current_slots = torch.cat([table[i, p : p + n] for i, (p, n) in enumerate(zip(prefixes, counts))])
    infer = SimpleNamespace(
        is_prefill=True,
        b_req_idx=tensor([0, 1]),
        req_manager=SimpleNamespace(req_to_token_indexs=table),
        b1_cu_kv_seq_len=tensor([0, lengths[0], total]),
        b1_cu_q_seq_len=tensor([0, counts[0], rows]),
        max_cache_len=max(prefixes),
        total_token_num=total,
        position_ids=positions,
        mem_index=current_slots,
    )
    config = NopeSparseMLAAttConfig(heads, 512, 0.0625, torch.bfloat16, "nvfp4", 16, 4)
    backend = NopeFA3SparseMLAPrefillBackend("main", 0, config, build_info())
    metadata = backend.create_att_metadata(infer)
    assert metadata.stage_selected == selected
    width = 128
    relative = torch.full((rows, width), -1, dtype=torch.int32, device="cuda")
    physical = torch.full_like(relative, -1)
    # Non-monotonic positions and holes exercise the generic compact path.
    for row, end in enumerate(positions.tolist()):
        idx = tensor([end, -1, 0 if end else -1, end // 2 if end >= 3 else -1])
        relative[row, :4] = idx
        physical[row, :4] = torch.where(idx >= 0, table[int(row >= counts[0]), idx.long()], -1)
    raw = torch.randn(total, 1, 512, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(total, 1, 432, device="cuda", dtype=torch.uint8)[..., :288]
    write_nvfp4_packed_kv(raw, torch.arange(total, device="cuda"), packed)
    current = torch.randn(rows, 1, 1024, device="cuda", dtype=torch.bfloat16)[..., ::2]
    q = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    workspace = dict(
        gathered_kv=torch.empty(capacity, 1, 512, dtype=q.dtype, device=q.device),
        chunk_topk_indices=torch.empty_like(relative),
        chunk_cache_seqlens=torch.empty(rows, device=q.device, dtype=torch.int32),
        cu_seqlens_q=torch.arange(rows + 1, device=q.device, dtype=torch.int32),
    )
    inputs = NopeSparseMLAPrefillAttInputs(q, packed, physical, relative, current, workspace)
    out = torch.empty_like(q)
    assert backend.forward(infer, metadata, inputs, out) is out
    decoded = dequantize(packed)
    decoded[current_slots.long()] = current
    torch.testing.assert_close(out, reference(q, decoded, physical, 0.0625), rtol=0.02, atol=0.016)


def test_backend_graph_refreshes_plans_and_compacts_untrusted_slots(monkeypatch):
    from lightllm.common.basemodel import cuda_graph
    from lightllm.server.core.objs.start_args_type import StartArgs

    args = StartArgs()
    args.enable_decode_microbatch_overlap = args.enable_torch_memory_saver = False
    monkeypatch.setattr(cuda_graph, "get_env_start_args", lambda: args)
    from lightllm.common.attention.backend.backends.sparse_mla.nope import NopeSparseMLADecodeAttInputs
    from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4_decode import NopeNVFP4SparseMLADecodeBackend
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    torch.manual_seed(4572)
    rows, width = 65, 2176
    spec = NopeSparseMLAAttConfig(16, 512, 0.0625, torch.bfloat16, "nvfp4", 2048, 4)
    backend = NopeNVFP4SparseMLADecodeBackend("main", 0, spec, build_info(max_decode_rows=rows))
    q = torch.randn(rows, 16, 512, dtype=torch.bfloat16, device="cuda")
    cache = torch.empty(3072, 1, 432, dtype=torch.uint8, device="cuda")[..., :288]
    write_nvfp4_packed_kv(
        torch.randn(3072, 1, 512, dtype=q.dtype, device="cuda"), torch.arange(3072, device="cuda"), cache
    )

    def make_step(lengths):
        state = InferStateInfo()
        state.input_ids = torch.zeros(rows, dtype=torch.int64, device="cuda")
        state.b_seq_len = lengths
        state.att_metadata = {spec: backend.create_att_metadata(state)}
        count = state.att_metadata[spec].cache_lengths
        state.slots = torch.randint(0, cache.shape[0], (rows, width), device="cuda", dtype=torch.int32)
        state.slots.masked_fill_(torch.arange(width, device="cuda")[None, :] >= count[:, None], -1)
        return state

    def forward(state):
        inputs = NopeSparseMLADecodeAttInputs(q, cache, state.slots, compact_prefix=True)
        out = torch.empty_like(q)
        assert backend.forward(state, state.att_metadata[spec], inputs, out) is out
        return out

    captured = make_step(torch.ones(rows, dtype=torch.int32, device="cuda"))
    graph = cuda_graph.CudaGraph(rows, rows, rows, max_batch_size=rows, max_len_in_batch=cache.shape[0])
    graph.capture_decode(forward, captured)
    for lengths in (
        torch.arange(rows, device="cuda", dtype=torch.int32) * 45,
        torch.arange(rows, device="cuda", dtype=torch.int32) % 5,
    ):
        updated = make_step(lengths)
        output = graph.replay(updated)
        expected = reference(q, dequantize(cache), updated.slots, spec.softmax_scale)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.016)
    holes = captured.slots.roll(3, dims=1)
    untrusted = NopeSparseMLADecodeAttInputs(q, cache, holes)
    backend.forward(captured, captured.att_metadata[spec], untrusted, output)
    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.016)
