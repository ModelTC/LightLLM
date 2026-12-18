"""GLM NVFP4 backend keeps fresh/current KV precision and physical sparse indices."""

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
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("rows", [5, 13, 15, 17])
@pytest.mark.parametrize("heads,topk", [(64, 2048), (64, 8), (16, 2048), (16, 8)])
def test_fresh_and_cached_prefill_use_physical_indices_and_current_bf16(cached, rows, heads, topk):
    torch.manual_seed(53)
    q_counts = [rows // 2, rows - rows // 2]
    prefixes = [0, 7 if cached else 0]
    kv_counts = [count + prefix for count, prefix in zip(q_counts, prefixes)]
    total = sum(kv_counts)
    q = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    raw = torch.randn(total, 1, 512, device="cuda", dtype=q.dtype)
    packed = torch.zeros(64, 1, 432, device="cuda", dtype=torch.uint8)
    mem = torch.randperm(64, device="cuda", dtype=torch.int32)[:total]
    quantize_nvfp4_mla(raw, mem, packed[..., :288])
    packed_view = packed[..., :288]
    table = torch.zeros(5, 64, device="cuda", dtype=torch.int32)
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
    shared_workspace(backend, state)
    metadata = backend.create_att_metadata(state)
    query_rows = metadata.query_rows
    dense = max(kv_counts) <= topk
    pools = torch.zeros((rows, topk // 4), device="cuda", dtype=torch.int32)
    if not dense:
        pools[:, :2] = torch.where(
            query_rows.q_kv_seq_len[:, None] >= 8,
            torch.tensor([1, 0], dtype=pools.dtype, device="cuda"),
            torch.tensor([0, -1], dtype=pools.dtype, device="cuda"),
        )
    physical, relative = expand_topk(pools, query_rows.q_kv_seq_len, query_rows.q_req_idx, table, topk, dense=dense)
    current = raw[raw_rows].clone().add_(0.25) if cached else raw[raw_rows]
    inputs = NopeSparseMLAPrefillAttInputs(q, packed_view, physical, relative, current)

    def run():
        return backend.forward(state, metadata, inputs, torch.empty_like(q))

    values = dequantize(packed)
    values[state.mem_index.long()] = current
    torch.testing.assert_close(run(), reference(q, values, physical, 0.0625), atol=0.016, rtol=0.02)
    current.add_(0.375)
    values[state.mem_index.long()] = current
    expected = reference(q, values, physical, 0.0625)
    torch.testing.assert_close(run(), expected, atol=0.016, rtol=0.02)
    if cached:
        metadata.current_rows.clear()
        torch.cuda.synchronize()
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            run()
        assert not metadata.current_rows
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
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    fresh = InferStateInfo()
    fresh.b_seq_len = torch.tensor([8, 1], device=device, dtype=torch.int32)
    fresh.att_metadata = {config: backend.create_att_metadata(fresh)}
    step.copy_for_cuda_graph(fresh)
    graph.replay()
    check(out)
