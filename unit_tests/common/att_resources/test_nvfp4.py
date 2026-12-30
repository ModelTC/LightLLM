"""Check dynamic FP4 against independent encoders and dequantized attention."""

import inspect
import math
import os
from types import SimpleNamespace

import pytest
import torch
import triton
from dataclasses import replace

from lightllm.common.attention.state.full_att import GQAAttentionConfig, create_gqa_state
from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4 import quantize_nvfp4_kv
from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import context_attention_nvfp4, plan_nvfp4_prefill
from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import decode_attention_nvfp4, plan_nvfp4_decode


requires_nvfp4_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA tests require NVIDIA compute capability 8.9 or newer",
)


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


def reference_attention(q, kd, vd, table, req, visible, positions, sliding_window=(-1, -1)):
    outputs = []
    for row, query in enumerate(q.float()):
        slots = table[int(req[row]), : int(visible[row])].long()
        keys, values = kd[slots], vd[slots]
        repeat = query.shape[0] // keys.shape[1]
        keys, values = keys.repeat_interleave(repeat, 1), values.repeat_interleave(repeat, 1)
        scores = torch.einsum("hd,thd->ht", query, keys) / math.sqrt(query.shape[-1])
        token_positions = torch.arange(len(slots), device=q.device)
        left, right = sliding_window
        mask = torch.ones(len(slots), dtype=torch.bool, device=q.device)
        if left >= 0:
            mask &= token_positions >= positions[row] - left
        if right >= 0:
            mask &= token_positions <= positions[row] + right
        probabilities = scores.masked_fill(~mask, -float("inf")).softmax(-1)
        outputs.append(torch.einsum("ht,thd->hd", probabilities, values))
    return torch.stack(outputs)


def state(dim=128, device="cpu"):
    return create_gqa_state(
        GQAAttentionConfig(((3, 7),), 2, dim, torch.bfloat16),
        kv_type="nvfp4kv",
        page_size=4,
        device=device,
    )


def dequantize(rows, dim, dtype):
    values = decode_reference(rows[..., : dim // 2])
    encoded = rows[..., dim // 2 :].contiguous()
    sf = encoded.view(torch.float8_e4m3fn).float()
    return (values * sf.repeat_interleave(16, -1)).to(dtype).float()


def test_layout_accounts_for_scales_and_transfer_bytes():
    s = state()
    s.allocate_storage(20)
    assert s.k_storage.shape == (1, 24, 2, 72)
    assert s.get_token_bytes() == 2 * 2 * 72
    regions = s._get_transfer_regions(4)
    assert sum(r.byte_end - r.byte_start for r in regions) == 4 * s.get_token_bytes()
    assert regions[0].shape[-1] == regions[1].shape[-1] == 72
    assert s.get_storage_layer_index(3) == s.get_storage_layer_index(7)


def test_hybrid_full_layers_accept_nvfp4():
    from lightllm.models.qwen3next.model import Qwen3NextTpPartModel
    from lightllm.server.core.objs.start_args_type import StartArgs

    config = dict(
        num_hidden_layers=4,
        hidden_size=128,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        layer_types=("linear_attention",) * 3 + ("full_attention",),
    )
    args = StartArgs(llm_kv_type="nvfp4kv", data_type="bfloat16")
    (s,) = Qwen3NextTpPartModel.create_full_att_states(config, args, model_logical_layer_ids=(0, 1, 2, 3))
    assert s.config.logical_layer_groups == ((3,),)


@requires_nvfp4_cuda
def test_midpoint_ties_and_negative_zero_follow_nvfp4():
    values = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5, -0.0, 6],
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = values.repeat(2).reshape(1, 2, 16)
    k = torch.empty(1, 1, 9, dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    quantize_nvfp4_kv(x, torch.zeros(1, dtype=torch.int64, device="cuda"), k, v)
    codes = [0, 2, 2, 4, 4, 6, 6, 8, 10, 10, 12, 12, 14, 14, 8, 7]
    expected = torch.tensor([codes[i] | (codes[i + 1] << 4) for i in range(0, 16, 2)], device="cuda")
    assert torch.equal(k[0, 0, :8], expected) and torch.equal(v, k)
    assert int(k[0, 0, 8]) == 56


@requires_nvfp4_cuda
@pytest.mark.parametrize("dim", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_packing_sparse_slots_strides_zero_and_extreme_blocks(dim, dtype):
    torch.manual_seed(11)
    # Vary block amplitudes, including FP8 scale underflow and saturation.
    x = torch.randn(19, dim, 4, device="cuda", dtype=dtype).transpose(1, 2)
    x[0] = 0
    x[1] = -0.0
    x[2] *= 1e-5
    x[3] *= 2048
    k = torch.full((45, 2, dim // 2 + dim // 16), 0xAA, device="cuda", dtype=torch.uint8)
    v = torch.full_like(k, 0x55)
    indices = torch.randperm(45, device="cuda")[::2][:19]
    assert not indices.is_contiguous()
    quantize_nvfp4_kv(x, indices, k, v)
    groups = x.float().reshape(19, 4, dim // 16, 16)
    sf = (groups.abs().amax(-1) * (1 / 6)).clamp(max=448).to(torch.float8_e4m3fn)
    encoded = sf.view(torch.uint8)
    inverse = sf.float().reciprocal().clamp(max=torch.finfo(torch.float32).max)
    inverse = torch.where(groups.abs().amax(-1) > 0, inverse, 0)
    codes = encode_reference((groups * inverse[..., None]).clamp(-6, 6).flatten(-2))
    actual = torch.cat((k[indices], v[indices]), 1)
    assert torch.equal(actual[..., : dim // 2], codes)
    assert torch.equal(actual[..., dim // 2 :], encoded)
    untouched = torch.ones(45, device="cuda", dtype=torch.bool)
    untouched[indices] = False
    assert (k[untouched] == 0xAA).all() and (v[untouched] == 0x55).all()


@requires_nvfp4_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_matches_flashinfer_upstream_encoder(dtype):
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("installed FlashInfer FP4 CUDA encoder requires SM100+")
    flashinfer = pytest.importorskip("flashinfer")
    torch.manual_seed(5)
    x = torch.randn(37, 4, 128, device="cuda", dtype=dtype)
    k = torch.empty(37, 2, 72, device="cuda", dtype=torch.uint8)
    v = torch.empty_like(k)
    quantize_nvfp4_kv(x, torch.arange(37, device="cuda"), k, v)
    options = {"nvfp4_4over6": None} if "nvfp4_4over6" in inspect.signature(flashinfer.fp4_quantize).parameters else {}
    packed, sf = flashinfer.fp4_quantize(
        x.reshape(-1, 128),
        torch.ones(1, device="cuda"),
        is_sf_swizzled_layout=False,
        **options,
    )
    actual = torch.cat((k, v), 1)
    assert torch.equal(actual[..., :64], packed.view(torch.uint8).reshape(37, 4, 64))
    assert torch.equal(actual[..., 64:], sf.view(torch.uint8).reshape(37, 4, 8))


@requires_nvfp4_cuda
@pytest.mark.parametrize("dim", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (True, (31, 0)), (False, (-1, -1))])
def test_prefill_and_split_decode_match_dequantized_reference(dim, dtype, causal, window):
    torch.manual_seed(17)
    x = torch.randn(600, 4, dim, device="cuda", dtype=dtype)
    k = torch.empty(600, 2, dim // 2 + dim // 16, device="cuda", dtype=torch.uint8)
    v = torch.empty_like(k)
    quantize_nvfp4_kv(x, torch.arange(600, device="cuda"), k, v)
    kd, vd = dequantize(k, dim, dtype), dequantize(v, dim, dtype)
    table = torch.randperm(600, device="cuda")[None, :]
    req = torch.zeros(1, device="cuda", dtype=torch.int32)
    ready = torch.tensor([13], device="cuda", dtype=torch.int32)
    length = torch.tensor([272], device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(req)
    q = torch.randn(259, 8, dim, device="cuda", dtype=dtype)
    out = torch.empty_like(q)
    context_attention_nvfp4(
        q,
        k,
        v,
        out,
        req,
        starts,
        length,
        ready,
        table,
        plan_nvfp4_prefill(1, 8, dim, 259, 272, window),
        causal=causal,
        sliding_window=window,
    )
    positions = torch.arange(13, 272, device="cuda")
    visible = positions + 1 if causal else length.expand(259)
    expected = reference_attention(q, kd, vd, table, req.expand(259), visible, positions, window)
    # Compare against the decoded bytes, isolating dot/softmax rounding from FP4 quantization.
    # Absolute floors cover cancellation near zero (under two BF16 or four FP16 unit-scale ULPs).
    tol = 0.014 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)
    req = torch.zeros(3, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([255, 257, 513], device="cuda", dtype=torch.int32)
    q = torch.randn(3, 8, dim, device="cuda", dtype=dtype)
    out = decode_attention_nvfp4(
        q,
        k,
        v,
        table,
        req,
        lengths,
        lengths,
        plan_nvfp4_decode(batch=3, group=4, max_kv_len=513, sliding_window=window),
        sliding_window=window,
    )
    expected = reference_attention(q, kd, vd, table, req, lengths, lengths - 1, window)
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)


@requires_nvfp4_cuda
def test_copy_and_cuda_graph_replay_preserve_and_update_block_scales():
    s = state(device="cuda")
    s.allocate_storage(32)
    idx = torch.tensor([1, 3, 7], device="cuda")
    x = torch.randn(3, 4, 128, device="cuda", dtype=torch.bfloat16)
    s.write_full_att_kv(3, idx, x)
    s.copy_full_att_tokens(idx, idx + 16)
    assert torch.equal(s.k_storage[:, idx], s.k_storage[:, idx + 16])
    assert torch.equal(s.v_storage[:, idx], s.v_storage[:, idx + 16])
    old = s.k_storage[:, idx].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        s.write_full_att_kv(7, idx, x)
    x.mul_(8)
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(old[..., 64:], s.k_storage[:, idx, :, 64:])


@requires_nvfp4_cuda
@pytest.mark.parametrize("dim", [16, 128])
@pytest.mark.parametrize("transport", ["cpu", "pd", "dp"])
def test_transfers_preserve_packed_data_and_scale_bytes(dim, transport):
    from lightllm.common.attention.state.types import StateTransferLayout

    source = state(dim=dim, device="cuda")
    config = source.config if transport == "dp" else replace(source.config, tp_world_size=2, tp_rank=1)
    target = type(source)(config, page_size=4, device="cuda")
    for s in (source, target):
        s.allocate_storage(8)
    for t in (source.k_storage, source.v_storage):
        t.random_(0, 256)
    for t in (target.k_storage, target.v_storage):
        t.fill_(173)
    src_ids = torch.tensor([6, 1, 7], device="cuda", dtype=torch.int32)
    dst_ids = torch.tensor([2, 4, 5], device="cuda", dtype=torch.int64)
    expected = []
    for src, dst in ((source.k_storage, target.k_storage), (source.v_storage, target.v_storage)):
        snapshot = dst.clone()
        snapshot[:, dst_ids] = src[:, src_ids] if transport == "dp" else src[:, src_ids, 1:]
        expected.append(snapshot)
    if transport == "dp":
        target.copy_tokens_from_dp(src_ids, dst_ids, source)
    else:

        def layout(s):
            regions = s._get_transfer_regions(4)
            return StateTransferLayout(
                state_name=s.state_name,
                tokens_per_page=4,
                byte_start=0,
                byte_end=max(r.byte_end for r in regions),
                regions=regions,
            )

        source_layout, target_layout = layout(source), layout(target)
        pages = torch.full(
            (2, source_layout.byte_end),
            91,
            dtype=torch.uint8,
            device="cpu" if transport == "cpu" else "cuda",
            pin_memory=transport == "cpu",
        )
        if transport == "cpu":
            source.write_to_cpu(src_ids, pages, [1], source_layout)
            target.read_from_cpu(pages, [1], dst_ids, target_layout)
        else:
            source.write_to_pd_page(src_ids, pages, 1, source_layout)
            target.read_from_pd_page(pages, dst_ids, 1, target_layout)
        torch.cuda.synchronize()
        assert (pages[0] == 91).all()
    for actual, reference in zip((target.k_storage, target.v_storage), expected):
        assert torch.equal(actual, reference)


@requires_nvfp4_cuda
def test_gqa5_mtp_graph_replay_updates_queries_lengths_and_request_slots():
    from lightllm.common.basemodel.triton_kernel.mtp_utils import build_mtp_shared_group_markers

    torch.manual_seed(31)
    dim = 128
    k = torch.empty(600, 2, 72, device="cuda", dtype=torch.uint8)
    v = torch.empty_like(k)
    x = torch.randn(600, 4, dim, device="cuda", dtype=torch.bfloat16)
    quantize_nvfp4_kv(x, torch.arange(600, device="cuda"), k, v)
    kd, vd = dequantize(k, dim, x.dtype), dequantize(v, dim, x.dtype)
    table = torch.randperm(600, device="cuda").expand(3, -1).contiguous()
    req = torch.tensor([0] * 3 + [1] * 3 + [2] * 3, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([1, 2, 3] * 2 + [1] * 3, device="cuda", dtype=torch.int32)
    markers = build_mtp_shared_group_markers(req, hold_req_id=2)
    q = torch.randn(9, 10, dim, device="cuda", dtype=torch.bfloat16)

    def attention():
        return decode_attention_nvfp4(
            q,
            k,
            v,
            table,
            req,
            lengths,
            lengths,
            plan_nvfp4_decode(batch=9, group=5, max_kv_len=256, max_group_size=3),
            markers=markers,
        )

    attention()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = attention()
    lengths.copy_(torch.tensor([511, 512, 513] + [1] * 6, device="cuda"))
    req.copy_(torch.tensor([0] * 3 + [2] * 6, device="cuda"))
    markers.copy_(build_mtp_shared_group_markers(req, hold_req_id=2))
    q.mul_(0.5)
    table.copy_(table.roll(17, 1))
    graph.replay()
    expected = reference_attention(q, kd, vd, table, req, lengths, lengths - 1)
    torch.testing.assert_close(output.float(), expected, atol=0.014, rtol=0.014)


def test_nvfp4_selects_registered_gqa_backends():
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4 import NVFP4AttConfig
    from lightllm.common.attention.backend.selector import get_platform_registry

    config = gqa_att_config(8, 2, 128, torch.bfloat16, "nvfp4kv")
    assert isinstance(config, NVFP4AttConfig)
    family = get_platform_registry()[type(config)]
    assert family.name == "gqa"
    assert "triton" in family.backend_paths["prefill"]
    assert "triton" in family.backend_paths["decode"]


@requires_nvfp4_cuda
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("page_size", [1, 16])
def test_real_nvfp4_attention_backend_output(dim: int, page_size: int):
    check_gqa_backend(("triton", "triton"), dim, page_size)


def check_gqa_backend(backend_names: tuple[str, str], dim: int, page_size: int):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from unit_tests.common.attention.backends.attention_runner import shared_workspace
    from unit_tests.common.attention.backends.test_gqa_flashinfer import make_batch, paged_token_map, reference
    from unit_tests.common.attention.backends.step_fixture import configure_infer_state
    from unit_tests.common.attention.build_info import build_info, select_backend

    torch.manual_seed(613)
    dtype = torch.bfloat16
    capacity = 3 * 512
    raw = torch.randn(capacity, 4, dim, dtype=dtype, device="cuda")
    k = torch.empty((capacity, 2, dim * 9 // 16), dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    quantize_nvfp4_kv(raw, torch.arange(capacity, device="cuda"), k, v)
    kd, vd = dequantize(k, dim, dtype), dequantize(v, dim, dtype)
    table = paged_token_map(3, page_size, seed=1)
    lengths, req_ids = [259, 33, 17], [2, 0, 1]
    config = gqa_att_config(8, 2, dim, dtype, "nvfp4kv")
    for phase, name, counts in zip(("prefill", "decode"), backend_names, ([17, 7, 3], [1, 1, 1])):
        ready = [length - count for length, count in zip(lengths, counts)]
        batch = configure_infer_state(
            make_batch(table, req_ids, lengths, counts),
            attention_backend_manager=AttentionBackendManager(),
        )
        batch.b_ready_cache_len = torch.tensor(ready, dtype=torch.int32, device="cuda")
        batch.b_q_start_loc = batch.b1_cu_q_seq_len[:-1]
        batch.b1_cu_kv_seq_len = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(
            0, dtype=torch.int32
        )
        backend = select_backend(config, phase, name, build_info=build_info(page_size=page_size))
        shared_workspace(backend, batch)
        metadata = backend.create_att_metadata(batch)
        q = torch.randn(sum(counts), config.num_heads, dim, dtype=dtype, device="cuda")
        out = torch.empty_like(q)
        assert backend.forward(batch, metadata, GQAAttInputs(q, k, v), out) is out
        expected = reference(q, kd, vd, table, req_ids, lengths, ready)
        torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)


@requires_nvfp4_cuda
@pytest.mark.parametrize("causal", [True, False])
def test_nvfp4_mtp_decode_graph_copies_current_metadata(causal):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from unit_tests.common.attention.backends.step_fixture import make_infer_state
    from unit_tests.common.attention.build_info import build_info, select_backend

    torch.manual_seed(631)
    dim, dtype, capacity = 128, torch.bfloat16, 600
    raw = torch.randn(capacity, 4, dim, dtype=dtype, device="cuda")
    k = torch.empty((capacity, 2, 72), dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    quantize_nvfp4_kv(raw, torch.arange(capacity, device="cuda"), k, v)
    kd, vd = dequantize(k, dim, dtype), dequantize(v, dim, dtype)
    table = torch.stack([torch.randperm(capacity, device="cuda") for _ in range(3)])
    config = gqa_att_config(8, 2, dim, dtype, "nvfp4kv", causal=causal)
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.triton_decode import NVFP4TritonDecodeBackend

    info = build_info(max_seq_len=600, graph_max_kv_seq_len=600, max_decode_rows_per_request=3)
    backend = select_backend(config, "decode", "auto", build_info=info, mtp_step=2)
    assert isinstance(backend, NVFP4TritonDecodeBackend)

    def make_step(requests, lengths):
        state = make_infer_state(
            req_to_token_indexs=table,
            pad_req_idx=2,
            cuda_graph_max_kv_seq_len=600,
            input_ids=torch.zeros(9, dtype=torch.int64, device="cuda"),
            batch_size=9,
            max_kv_seq_len=max(lengths),
            total_token_num=sum(lengths),
            b_req_idx=torch.tensor(requests, dtype=torch.int32, device="cuda"),
            b_seq_len=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        )
        state.att_metadata = {config: backend.create_att_metadata(state)}
        return state

    captured = make_step([0] * 3 + [1] * 3 + [2] * 3, [1, 2, 3] * 2 + [1] * 3)
    q = torch.randn(9, config.num_heads, dim, dtype=dtype, device="cuda")
    out = torch.empty_like(q)
    att_inputs = GQAAttInputs(q, k, v)
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    graph = CudaGraph(
        batch_step_size_before_split=9,
        split_batch_size=9,
        batch_step_size_after_split=9,
        max_batch_size=9,
        max_len_in_batch=600,
    )

    def run(step):
        return backend.forward(infer_state=step, att_metadata=step.att_metadata[config], att_inputs=att_inputs, out=out)

    graph.capture_decode(decode_func=run, infer_state=captured)
    replay = make_step([2] * 3 + [0] * 3 + [1] * 3, [1] * 3 + [513, 514, 515, 241, 242, 243])
    assert (captured.att_metadata[config].visible_lengths is None) is causal
    q.mul_(0.5)
    graph.replay(infer_state=replay)
    assert torch.equal(
        captured.att_metadata[config].b_mark_shared_group, replay.att_metadata[config].b_mark_shared_group
    )
    visible = replay.b_seq_len if causal else replay.b_seq_len.view(-1, 3).amax(1).repeat_interleave(3)
    expected = reference_attention(q, kd, vd, table, replay.b_req_idx, visible, replay.b_seq_len - 1)
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("phase,name", [("prefill", "auto"), ("decode", "auto"), ("decode", "triton")])
def test_nvfp4_rejects_devices_without_e4m3(monkeypatch, phase, name):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from unit_tests.common.attention.build_info import build_info, select_backend

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    config = gqa_att_config(8, 2, 128, torch.bfloat16, "nvfp4kv")
    with pytest.raises(ValueError, match="compute capability 8.9"):
        select_backend(config, phase, name, build_info=build_info())


def test_dflash2_attention_passes_packed_nvfp4_cache_to_backend():
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.models.qwen3_dflash2.layer_infer.transformer_layer_infer import Qwen3DFlash2TransformerLayerInfer

    config = gqa_att_config(8, 2, 128, torch.bfloat16, "nvfp4kv", causal=False)
    cache = state()
    cache.allocate_storage(20)
    k, v = cache.get_layer_view(3)

    def forward(*, infer_state, att_metadata, att_inputs, out, alloc_func):
        assert att_inputs.k_cache.data_ptr() == k.data_ptr()
        assert att_inputs.v_cache.data_ptr() == v.data_ptr()
        assert att_inputs.k_cache.size(-1) == 72
        assert att_inputs.v_cache.dtype == torch.uint8
        return out.zero_()

    backend = SimpleNamespace(att_config=config, forward=forward)
    infer_state = SimpleNamespace(
        attention_backend_manager=SimpleNamespace(get_backend=lambda **_: backend),
        att_state_manager=SimpleNamespace(get_state=lambda **_: cache),
        att_state_role="draft0",
        microbatch_index=0,
        att_metadata={config: object()},
    )
    layer = Qwen3DFlash2TransformerLayerInfer.__new__(Qwen3DFlash2TransformerLayerInfer)
    layer.layer_num_, layer.tp_q_head_num_, layer.tp_k_head_num_, layer.head_dim_ = 3, 8, 2, 128
    layer.alloc_tensor = lambda shape, **kwargs: torch.empty(shape, **kwargs)
    result = layer._token_attention_kernel(torch.ones(2, 1024, dtype=torch.bfloat16), infer_state, None)
    assert result.shape == (2, 1024)


def test_validate_nvfp4_cache_config_after_dtype_resolution():
    from lightllm.utils.config_utils import validate_kv_cache_config

    args = SimpleNamespace(llm_kv_type="nvfp4kv", data_type="bf16", kv_quant_calibration_config_path=None)
    validate_kv_cache_config(args)
    args.kv_quant_calibration_config_path = "scales.json"
    with pytest.raises(ValueError, match="calibration"):
        validate_kv_cache_config(args)
    args.kv_quant_calibration_config_path = None
    args.data_type = "float32"
    with pytest.raises(ValueError, match="float16"):
        validate_kv_cache_config(args)
    args.llm_kv_type = "None"
    validate_kv_cache_config(args)


@requires_nvfp4_cuda
@pytest.mark.parametrize("rows,heads,kv_heads", [(1024, 64, 8), (65536, 1, 1)])
def test_prefill_large_request_grid(rows, heads, kv_heads):
    dim = 64
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    raw = torch.randn(rows, 2 * kv_heads, dim, device="cuda", dtype=q.dtype)
    k = torch.empty(rows, kv_heads, 36, dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    ids = torch.arange(rows, device="cuda", dtype=torch.int32)
    quantize_nvfp4_kv(raw, ids, k, v)
    out = torch.empty_like(q)
    plan = plan_nvfp4_prefill(rows, heads, dim, 1, 1, (-1, -1))
    context_attention_nvfp4(q, k, v, out, ids, ids, torch.ones_like(ids), torch.zeros_like(ids), ids[:, None], plan)
    # Each request has just one visible value for each KV head.
    expected = dequantize(v, dim, q.dtype).repeat_interleave(heads // kv_heads, dim=1)
    torch.testing.assert_close(out.float(), expected, atol=0, rtol=0)


@requires_nvfp4_cuda
def test_eager_decode_reuses_split_bucket_across_context_lengths(monkeypatch):
    dim = 128
    q = torch.randn(3, 8, dim, dtype=torch.bfloat16, device="cuda")
    raw = torch.randn(2048, 4, dim, device="cuda", dtype=q.dtype)
    k = torch.empty(2048, 2, 72, dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    table = torch.arange(2048, device="cuda", dtype=torch.int32)[None, :]
    quantize_nvfp4_kv(raw, table[0], k, v)
    req = torch.zeros(3, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([1100, 37, 509], device="cuda", dtype=torch.int32)
    kd, vd = dequantize(k, dim, q.dtype), dequantize(v, dim, q.dtype)

    def run(bound):
        lengths[0] = bound
        return decode_attention_nvfp4(
            q,
            k,
            v,
            table,
            req,
            lengths,
            lengths,
            plan_nvfp4_decode(batch=len(q), group=q.shape[1] // k.shape[1], max_kv_len=bound),
        )

    run(1100)
    misses = []

    def on_miss(*args, **kwargs):
        misses.append(kwargs.get("repr"))
        return False

    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", on_miss)
    for bound in (1301, 1607, 2011, 1100):
        out = run(bound)
        expected = reference_attention(q, kd, vd, table, req, lengths, lengths - 1)
        torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)
    assert not misses


@requires_nvfp4_cuda
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim,queries", [(16, 1), (64, 17), (128, 9), (256, 65)])
def test_long_prefix_prefill_handles_ragged_empty_splits(dim, queries, dtype, causal):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.triton_prefill import NVFP4TritonPrefillBackend
    from unit_tests.common.attention.build_info import build_info

    torch.manual_seed(117)
    q_counts = [1, queries, 1]
    lengths = [3, 8193, 61]
    req = torch.tensor([1, 0, 2], dtype=torch.int32, device="cuda")
    counts = torch.tensor(q_counts, dtype=torch.int32, device="cuda")
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    table = torch.stack([torch.randperm(max(lengths), device="cuda", dtype=torch.int32) for _ in lengths])
    state = SimpleNamespace(
        b_req_idx=req,
        b_seq_len=seq,
        b_ready_cache_len=seq - counts,
        b_q_start_loc=counts.cumsum(0, dtype=torch.int32) - counts,
        max_kv_seq_len=max(lengths),
        max_q_seq_len=queries,
        req_manager=SimpleNamespace(req_to_token_indexs=table),
    )
    raw = torch.randn(max(lengths), 2, dim, dtype=dtype, device="cuda")
    cache = torch.empty(max(lengths), 2, dim * 9 // 16, dtype=torch.uint8, device="cuda")
    k, v = cache.split(1, dim=1)
    quantize_nvfp4_kv(raw, table[0], k, v)
    q = torch.randn(sum(q_counts), 4, dim, dtype=dtype, device="cuda")
    out = torch.empty_like(q)
    config = gqa_att_config(4, 1, dim, dtype, "nvfp4kv", causal=causal)
    backend = NVFP4TritonPrefillBackend("main", 0, config, build_info(max_seq_len=max(lengths)))
    metadata = backend.create_att_metadata(state)
    allocations = []

    def allocate(shape, dtype, device):
        allocations.append(shape)
        return torch.full(shape, float("nan"), dtype=dtype, device=device)

    assert backend.forward(state, metadata, GQAAttInputs(q, k, v), out, alloc_func=allocate) is out
    assert len(allocations) == 2 and allocations[0][2] > 1
    positions = torch.cat([torch.arange(n - m, n, device="cuda") for n, m in zip(lengths, q_counts)])
    visible = positions + 1 if causal else seq.repeat_interleave(counts)
    expected = reference_attention(
        q,
        dequantize(k, dim, dtype),
        dequantize(v, dim, dtype),
        table,
        req.repeat_interleave(counts),
        visible,
        positions,
        (-1, -1),
    )
    # Compare against the decoded bytes, isolating dot/softmax rounding from FP4 quantization.
    # Absolute floors cover cancellation near zero (under two BF16 or four FP16 unit-scale ULPs).
    tol = 0.014 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)


@requires_nvfp4_cuda
def test_split_prefill_reuses_kernels_and_returns_to_direct_scan(monkeypatch):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.triton_prefill import NVFP4TritonPrefillBackend
    from unit_tests.common.attention.build_info import build_info

    config = gqa_att_config(8, 1, 128, torch.bfloat16, "nvfp4kv")
    backend = NVFP4TritonPrefillBackend("main", 0, config, build_info(max_seq_len=65537))
    kv = torch.full((65537, 1, 72), 0x22, dtype=torch.uint8, device="cuda")
    kv[..., 64:] = 0x30
    table = torch.arange(65537, device="cuda", dtype=torch.int32).expand(9, -1)

    def run(batch, length, split):
        ids = torch.arange(batch, device="cuda", dtype=torch.int32)
        seq = torch.full_like(ids, length)
        state = SimpleNamespace(
            b_req_idx=ids,
            b_q_start_loc=ids,
            b_seq_len=seq,
            b_ready_cache_len=seq - 1,
            max_q_seq_len=1,
            max_kv_seq_len=length,
            req_manager=SimpleNamespace(req_to_token_indexs=table),
        )
        q = torch.zeros(batch, 8, 128, dtype=config.dtype, device="cuda")
        allocations = []

        def allocate(shape, dtype, device):
            allocations.append(shape)
            return torch.empty(shape, dtype=dtype, device=device)

        meta = backend.create_att_metadata(state)
        assert (meta.plan.splits > 1) is split
        # Two layers share the same plan and need no further access to infer_state.
        for _ in range(2):
            allocations.clear()
            out = backend.forward(None, meta, GQAAttInputs(q, kv, kv), torch.empty_like(q), alloc_func=allocate)
            assert bool(allocations) is split
            torch.testing.assert_close(out, torch.full_like(q, 0.5), atol=0.004, rtol=0)

    run(1, 4095, False)
    run(1, 4096, True)
    misses = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda *args, **kwargs: misses.append(kwargs["repr"]))
    for args in ((1, 65537, True), (8, 8193, True), (9, 8193, False), (1, 1024, False), (1, 16384, True)):
        run(*args)
    assert not misses


@requires_nvfp4_cuda
def test_single_split_decode_writes_strided_output_without_scratch():
    raw = torch.randn(300, 2, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.empty((300, 1, 36), device="cuda", dtype=torch.uint8)
    v = torch.empty_like(k)
    slots = torch.arange(300, device="cuda", dtype=torch.int32)
    quantize_nvfp4_kv(kv=raw, token_indices=slots, k_out=k, v_out=v)
    q = torch.randn(1, 4, 64, device="cuda", dtype=raw.dtype)
    dst = torch.zeros(1, 4, 128, device=q.device, dtype=q.dtype)
    kd, vd = (dequantize(rows=x, dim=64, dtype=q.dtype) for x in (k, v))
    for n, bound in ((1, 1), (256, 256), (257, 257), (32, 32768)):
        allocated = []

        def allocate(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
            allocated.append(shape)
            return torch.full(shape, float("nan"), dtype=dtype, device=device)

        lengths = torch.full_like(slots[:1], n)
        out = decode_attention_nvfp4(
            q=q,
            k=k,
            v=v,
            table=slots[None],
            req=slots[:1],
            visible=lengths,
            original_lengths=lengths,
            plan=plan_nvfp4_decode(batch=1, group=4, max_kv_len=bound),
            out=dst[..., ::2],
            alloc_func=allocate,
        )
        assert len(allocated) == (2 if bound > 256 else 0)
        assert not dst[..., 1::2].any()
        expected = reference_attention(
            q=q, kd=kd, vd=vd, table=slots[None], req=slots[:1], visible=lengths, positions=lengths - 1
        )
        torch.testing.assert_close(out.float(), expected, atol=0.014, rtol=0.014)
