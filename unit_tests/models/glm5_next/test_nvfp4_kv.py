"""GLM NVFP4 backend keeps fresh/current KV precision and logical sparse positions."""

from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.backends.sparse_mla.nope import (
    NopeSparseMLAAttConfig,
    NopeSparseMLAPrefillAttInputs,
)
from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4 import NVFP4NopePrefillBackend
from unit_tests.common.attention.build_info import build_info
from unit_tests.common.attention.backends.attention_runner import shared_workspace
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla
from lightllm.models.glm5_next.triton_kernel.kpool import expand_topk
from unit_tests.common.att_resources.test_nvfp4_mla import dequantize, reference


requires_hopper = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="GLM NVFP4 sparse attention requires Hopper",
)


@requires_hopper
@pytest.mark.parametrize("rows,topk", [(7, 2048), (19, 8)])
def test_single_fresh_prefill_reuses_logical_indices(rows: int, topk: int, monkeypatch: pytest.MonkeyPatch):
    from lightllm.common.attention.backend.backends.sparse_mla.nope import nvfp4

    q = torch.randn(rows, 16, 512, device="cuda", dtype=torch.bfloat16)
    current = torch.randn(rows, 1, 512, device="cuda", dtype=q.dtype)
    state = InferStateInfo()
    state.is_prefill = True
    state.total_token_num = rows
    state.position_ids = torch.arange(rows, dtype=torch.int32, device="cuda")
    state.b_req_idx = torch.tensor([0], dtype=torch.int32, device="cuda")
    state.b1_cu_q_seq_len = state.b1_cu_kv_seq_len = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    config = NopeSparseMLAAttConfig(16, 512, 0.0625, q.dtype, "nvfp4_block16", topk, 4)
    backend = NVFP4NopePrefillBackend("main", 0, config, build_info(page_size=4))
    metadata = backend.create_att_metadata(state)
    queries = metadata.query_rows
    pools = torch.arange(topk // 4, device="cuda", dtype=torch.int32).expand(rows, -1).contiguous()
    _, indices = expand_topk(
        pools, queries.q_kv_seq_len, queries.q_req_idx, state.position_ids[None], topk, dense=rows <= topk
    )
    inputs = NopeSparseMLAPrefillAttInputs(q, None, None, indices, current)
    flashmla = nvfp4.flashmla_prefill

    def check_indices(**kwargs):
        assert kwargs["indices"] is indices
        return flashmla(**kwargs)

    monkeypatch.setattr(nvfp4, "flashmla_prefill", check_indices)
    output = backend.forward(state, metadata, inputs, torch.empty_like(q))
    torch.testing.assert_close(output, reference(q, current, indices, 0.0625), atol=0.016, rtol=0.02)


@requires_hopper
@pytest.mark.parametrize("prefix", [0, 7, 635, 636])
@pytest.mark.parametrize("rows", [5, 13, 15, 17])
@pytest.mark.parametrize("heads,topk", [(64, 2048), (64, 8), (16, 2048), (16, 8)])
def test_fresh_and_cached_prefill_use_logical_positions_and_current_bf16(prefix, rows, heads, topk):
    torch.manual_seed(53)
    q_counts = [rows // 2, rows - rows // 2]
    # With five queries and width 128 these straddle the ragged/selected boundary.
    prefixes = [0, prefix]
    kv_counts = [count + prefix for count, prefix in zip(q_counts, prefixes)]
    total = sum(kv_counts)
    q = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    raw = torch.randn(total, 1, 512, device="cuda", dtype=q.dtype)
    capacity = max(64, total + 1)
    packed = torch.zeros(capacity, 1, 432, device="cuda", dtype=torch.uint8)
    mem = torch.randperm(capacity, device="cuda", dtype=torch.int32)[:total]
    quantize_nvfp4_mla(raw, mem, packed[..., :288])
    packed_view = packed[..., :288]
    table = torch.zeros(5, capacity, device="cuda", dtype=torch.int32)
    table[3, : kv_counts[0]] = mem[: kv_counts[0]]
    table[1, : kv_counts[1]] = mem[kv_counts[0] :]
    state = InferStateInfo()
    state.max_cache_len = max(prefixes)
    state.max_q_seq_len = max(q_counts)
    state.max_kv_seq_len = max(kv_counts)
    state.total_token_num = total
    state.position_ids = torch.cat(
        [torch.arange(prefix, count, device="cuda", dtype=torch.int32) for prefix, count in zip(prefixes, kv_counts)]
    )
    state.b_req_idx = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    state.b1_cu_q_seq_len = torch.tensor([0, q_counts[0], rows], device="cuda", dtype=torch.int32)
    state.b1_cu_kv_seq_len = torch.tensor([0, kv_counts[0], total], device="cuda", dtype=torch.int32)
    state.req_manager = SimpleNamespace(req_to_token_indexs=table)
    raw_rows = torch.cat(
        [
            torch.arange(prefixes[0], kv_counts[0], device="cuda"),
            torch.arange(kv_counts[0] + prefixes[1], total, device="cuda"),
        ]
    )
    state.mem_index = mem[raw_rows]
    state.is_prefill = True
    from lightllm.common.attention.backend.manager import AttentionBackendManager

    state.attention_backend_manager = AttentionBackendManager()
    config = NopeSparseMLAAttConfig(heads, 512, 0.0625, q.dtype, "nvfp4_block16", topk, 4)
    backend = NVFP4NopePrefillBackend("main", 0, config, build_info(page_size=4))
    state.prefill_kv_only = True
    cache_only = backend.create_att_metadata(state)
    assert set(vars(cache_only)) == {"query_rows"}
    assert cache_only.query_rows.q_req_idx.numel() == rows
    state.prefill_kv_only = False
    shared_workspace(backend, state)
    metadata = backend.create_att_metadata(state)
    if rows == 5 and topk == 8 and prefix >= 635:
        assert (metadata.ragged_slots is None) == (prefix == 636)
    if metadata.ragged_slots is not None and total <= backend.staged_tokens:
        assert set(metadata.staging_metadata) == {"chunk_topk_indices", "gathered_kv"}
    query_rows = metadata.query_rows
    dense = max(kv_counts) <= topk
    pools = torch.zeros((rows, topk // 4), device="cuda", dtype=torch.int32)
    if not dense:
        pools[:, :2] = torch.where(
            query_rows.q_kv_seq_len[:, None] >= 8,
            torch.tensor([1, 0], dtype=pools.dtype, device="cuda"),
            torch.tensor([0, -1], dtype=pools.dtype, device="cuda"),
        )
    physical, _ = expand_topk(
        pools, query_rows.q_kv_seq_len, query_rows.q_req_idx, table, topk, dense=dense, return_logical=False
    )
    unused, relative = expand_topk(
        pools, query_rows.q_kv_seq_len, query_rows.q_req_idx, table, topk, dense=dense, return_logical=True
    )
    assert unused is None
    current = raw[raw_rows].clone().add_(0.25) if prefix else raw[raw_rows]
    inputs = NopeSparseMLAPrefillAttInputs(q, packed_view, None, relative, current)

    def run():
        return backend.forward(state, metadata, inputs, torch.empty_like(q))

    values = dequantize(packed)
    values[state.mem_index.long()] = current
    initial = reference(q, values, physical, 0.0625)
    torch.testing.assert_close(run(), initial, atol=0.016, rtol=0.02)
    if metadata.selected is not None:
        scheduler = metadata.selected.scheduler
        torch.testing.assert_close(run(), initial, atol=0.016, rtol=0.02)
        assert metadata.selected.scheduler is scheduler
    current.add_(0.375)
    values[state.mem_index.long()] = current
    expected = reference(q, values, physical, 0.0625)
    torch.testing.assert_close(run(), expected, atol=0.016, rtol=0.02)
    if prefix:
        torch.cuda.synchronize()
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            run()
        torch.testing.assert_close(run(), expected, atol=0.016, rtol=0.02)


@pytest.mark.parametrize("kv_type", ["nvfp4kv", "fp8kv_dsa"])
@pytest.mark.parametrize("dtype,latent", [(torch.float16, 512), (torch.bfloat16, 256)])
def test_quantized_glm_rejects_incompatible_compute_or_latent(kv_type, dtype, latent):
    from lightllm.models.glm5_next.model import Glm5NextTpPartModel
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    model = object.__new__(Glm5NextTpPartModel)
    model.config = dict(qk_rope_head_dim=0, kv_lora_rank=latent)
    model.data_type = dtype
    model.args = SimpleNamespace(llm_kv_type=kv_type, enable_tpsp_mix_mode=False)
    # The base validation is unrelated to this format; exercise the model's
    # additional constraints without constructing GPU weights or a service.
    from unittest.mock import patch

    with patch.object(TpPartBaseModel, "_verify_params", return_value=None):
        with pytest.raises(ValueError, match="BF16 computation and kv_lora_rank=512"):
            Glm5NextTpPartModel._verify_params(model)


@requires_hopper
def test_sparse_model_decode_uses_nvfp4_scheduler_and_updates_graph(monkeypatch):
    from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4 import NVFP4NopeDecodeBackend
    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from lightllm.models.glm5_next.indexer import Glm5NextNsaInfer
    from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import Glm5NextTransformerLayerInfer

    device, dtype = "cuda", torch.bfloat16
    config = NopeSparseMLAAttConfig(2, 512, 0.0625, dtype, "nvfp4_block16", 8, 4)
    backend = NVFP4NopeDecodeBackend("main", 0, config, build_info(page_size=4))
    manager = AttentionBackendManager()
    step = InferStateInfo()
    step.attention_backend_manager = manager
    shared_workspace(backend, step)
    monkeypatch.setattr(manager, "get_backend", lambda **kwargs: backend)
    raw = torch.randn(32, 1, 512, device=device, dtype=dtype)
    packed = torch.empty(32, 1, 288, device=device, dtype=torch.uint8)
    quantize_nvfp4_mla(raw, torch.arange(32, device=device), packed)
    cache = SimpleNamespace(get_layer_view=lambda **kwargs: SimpleNamespace(kv=packed))
    layer = Glm5NextTransformerLayerInfer.__new__(Glm5NextTransformerLayerInfer)
    layer.is_linear_attention_layer = False
    layer.layer_num_ = 0
    layer.indexer = Glm5NextNsaInfer(
        0, dict(index_topk=8, index_n_heads=2, index_head_dim=128, rms_norm_eps=1e-6, index_kpool=4), 1
    )
    monkeypatch.setattr(layer.indexer, "write_k_pools", lambda **kwargs: SimpleNamespace())
    weight = SimpleNamespace(k_b_proj_=SimpleNamespace(bmm=lambda value: value))
    step.is_prefill, step.att_state_role, step.microbatch_index = False, "main", 0
    step.att_state_manager = SimpleNamespace(get_state=lambda **kwargs: cache)
    step.b_req_idx = torch.arange(2, device=device, dtype=torch.int32)
    table = torch.arange(32, device=device, dtype=torch.int32).view(2, 16)
    step.req_manager = SimpleNamespace(req_to_token_indexs=table)
    step.b_seq_len = torch.tensor([2, 7], device=device, dtype=torch.int32)
    step.max_kv_seq_len = 7
    step.att_metadata = {config: backend.create_att_metadata(step)}
    q = torch.randn(2, 2, 512, device=device, dtype=dtype)

    def run():
        step.get_topk_indices_params = dict(hidden_states=q, q_lora=q)
        return layer._token_attention_kernel(q, step, weight)

    def check(out):
        indices = table.clone()
        indices.masked_fill_(torch.arange(table.shape[1], device=device)[None, :] >= step.b_seq_len[:, None], -1)
        torch.testing.assert_close(out, reference(q, dequantize(packed), indices, 0.0625), atol=0.016, rtol=0.02)

    check(run())
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    step.input_ids = torch.zeros(2, device=device, dtype=torch.int64)
    graph = CudaGraph(2, 2, 2, max_batch_size=2, max_len_in_batch=8)

    def decode(infer):
        infer.get_topk_indices_params = dict(hidden_states=q, q_lora=q)
        return layer._token_attention_kernel(q, infer, weight)

    graph.capture_decode(decode_func=decode, infer_state=step)
    for lengths in ([8, 1], [3, 7], [1, 2]):
        fresh = InferStateInfo()
        fresh.attention_backend_manager = manager
        fresh.input_ids = torch.zeros_like(step.input_ids)
        fresh.b_seq_len = torch.tensor(lengths, device=device, dtype=torch.int32)
        fresh.att_metadata = {config: backend.create_att_metadata(fresh)}
        check(graph.replay(infer_state=fresh))


@requires_hopper
def test_nvfp4_runtime_probe_checks_selected_fa3_output(monkeypatch):
    from sgl_kernel import flash_attn
    from lightllm.common.attention.backend.backends.sparse_mla.nope.nvfp4 import NVFP4NopeDecodeBackend

    config = NopeSparseMLAAttConfig(16, 512, 0.0625, torch.bfloat16, "nvfp4_block16", 2048, 4)
    info = build_info(page_size=4)
    NVFP4NopeDecodeBackend.check_runtime_available("main", config, info)

    def wrong_output(**kwargs):
        assert kwargs["only_qv"] and kwargs["scheduler_metadata"] is not None
        assert kwargs["q"].data_ptr() == kwargs["qv"].data_ptr()
        assert kwargs["k_cache"].data_ptr() == kwargs["v_cache"].data_ptr()
        return kwargs["out"].zero_()

    monkeypatch.setattr(flash_attn, "flash_attn_with_kvcache", wrong_output)
    for backend in (NVFP4NopeDecodeBackend, NVFP4NopePrefillBackend):
        with pytest.raises(RuntimeError, match="GLM NVFP4 FA3 runtime check"):
            backend.check_runtime_available("main", config, info)


@pytest.mark.parametrize("draft", [False, True])
def test_glm_main_and_mtp_select_nvfp4(draft):
    from lightllm.models.glm5_next.model import Glm5NextTpPartModel
    from lightllm.models.glm5_next_mtp.model import Glm5NextMTPModel
    from lightllm.common.attention.state.full_att.packed_mla.pooled_mla_state import PooledMLAState

    config = dict(
        num_hidden_layers=4,
        num_attention_heads=4,
        hidden_size=2048,
        kv_lora_rank=512,
        index_kpool=4,
        index_head_dim=128,
        layer_types=["linear_attention"] * 3 + ["deepseek_sparse_attention"],
        linear_attn_config=dict(num_heads=4, head_dim=128, short_conv_kernel_size=4),
    )
    args = SimpleNamespace(
        tp=2, dp=1, llm_kv_type="nvfp4kv", page_size=4, data_type="bfloat16", linear_att_ssm_data_type="float32"
    )
    cls = Glm5NextMTPModel if draft else Glm5NextTpPartModel
    ids = (14,) if draft else (10, 11, 12, 13)
    (state,) = cls.create_full_att_states(config, args, ids, tp_rank=1, tp_world_size=2)
    assert type(state) is PooledMLAState and state.config.logical_layer_groups == ((ids[-1],),)
    assert state.config.kv_bytes == 288
    assert state.config.token_bytes == 324

    with pytest.raises(ValueError, match="index_head_dim=128"):
        cls.create_full_att_states(dict(config, index_head_dim=64), args, ids, tp_rank=1, tp_world_size=2)


@requires_hopper
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_sparse_backend_selection_rejects_incompatible_config(phase, monkeypatch):
    from lightllm.common.attention.backend import selector
    from unit_tests.common.attention.build_info import select_backend
    from dataclasses import replace

    monkeypatch.setattr(selector, "runtime_is_available", lambda **kwargs: True)
    config = NopeSparseMLAAttConfig(16, 512, 0.0625, torch.bfloat16, "nvfp4_block16", 2048, 4)
    info = build_info(page_size=4)
    for name in ("auto", "fa3"):
        backend = select_backend(config, phase, name, build_info=info)
        assert type(backend).__name__ == f"NVFP4Nope{phase.capitalize()}Backend"
    with pytest.raises(ValueError, match="four-token"):
        select_backend(replace(config, kpool=2), phase, "fa3", build_info=info)


@pytest.mark.parametrize(
    "mode,steps,cache_only",
    [("eagle_with_att", 3, True), ("vanilla_with_att", 1, True), ("vanilla_with_att", 2, False)],
)
@pytest.mark.parametrize("kv_type", ["nvfp4kv", "fp8kv_dsa", "None"])
def test_mtp_graph_does_not_replay_captured_pool_boundaries(monkeypatch, mode, steps, cache_only, kv_type):
    from lightllm.common.basemodel import TpPartBaseModel
    from lightllm.models.glm5_next_mtp.model import Glm5NextMTPModel

    model = Glm5NextMTPModel.__new__(Glm5NextMTPModel)
    model.args = SimpleNamespace(llm_kv_type=kv_type, mtp_mode=mode, mtp_step=steps)
    decode, prefill = object(), object()
    model.graph = decode
    monkeypatch.setattr(
        TpPartBaseModel, "_init_prefill_cuda_graph", lambda self: setattr(self, "prefill_graph", prefill)
    )
    model._init_prefill_cuda_graph()
    assert model.graph is decode
    assert model.prefill_graph is (None if kv_type == "nvfp4kv" and cache_only else prefill)
