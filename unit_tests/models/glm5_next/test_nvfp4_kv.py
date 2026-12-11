"""GLM NVFP4 backend keeps fresh/current KV precision and physical sparse indices."""

from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.attention.base_att import AttControl
from lightllm.common.basemodel.attention.nsa.nvfp4_glm5_next import NVFP4Glm5NextSparseAttBackend
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla
from lightllm.models.glm5_next.triton_kernel.kpool import expand_topk
from unit_tests.common.att_resources.test_nvfp4_mla import dequantize, reference


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("rows", [5, 13, 15, 17])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("heads,topk", [(64, 2048), (64, 8), (16, 2048), (16, 8)])
def test_fresh_and_cached_prefill_use_physical_indices_and_current_bf16(cached, rows, heads, topk, fp8):
    from lightllm.common.basemodel.attention.nsa.fp8_glm5_next import Fp8Glm5NextSparseAttBackend
    from unit_tests.models.glm5_next.test_fp8_kv import _dequantize_kv_cache, write_fp8_e8m0_packed_kv

    torch.manual_seed(53)
    q_counts = [rows // 2, rows - rows // 2]
    prefixes = [0, 7 if cached else 0]
    kv_counts = [count + prefix for count, prefix in zip(q_counts, prefixes)]
    total = sum(kv_counts)
    q = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    raw = torch.randn(total, 1, 512, device="cuda", dtype=q.dtype)
    packed = torch.zeros(64, 1, 720 if fp8 else 432, device="cuda", dtype=torch.uint8)
    mem = torch.randperm(64, device="cuda", dtype=torch.int32)[:total]
    if fp8:
        write_fp8_e8m0_packed_kv(raw, mem, packed)
    else:
        quantize_nvfp4_mla(raw, mem, packed[..., :288])
    packed_view = packed[..., : 584 if fp8 else 288]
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
    model = type(
        "Model",
        (),
        {
            "config": {"index_topk": topk, "index_kpool": 4, "num_attention_heads": 64},
            "tp_world_size_": 64 // heads,
            "args": SimpleNamespace(enable_prefill_microbatch_overlap=False, run_mode="normal"),
            "batch_max_tokens": rows,
            "max_req_num": 2,
            "max_seq_length": 64,
            "att_state_role": "main",
        },
    )()
    backend = (Fp8Glm5NextSparseAttBackend if fp8 else NVFP4Glm5NextSparseAttBackend)(model)
    backend_state = backend.create_att_prefill_state(state)
    backend_state.init_state()
    dense = max(kv_counts) <= topk
    # Include early causal rows, selected four-token groups, and a partial tail.
    pools = torch.zeros((rows, topk // 4), device="cuda", dtype=torch.int32)
    if not dense:
        pools[:, :2] = torch.where(
            backend_state.q_kv_seq_len[:, None] >= 8,
            torch.tensor([1, 0], dtype=pools.dtype, device="cuda"),
            torch.tensor([0, -1], dtype=pools.dtype, device="cuda"),
        )
    physical, relative = expand_topk(
        pools, backend_state.q_kv_seq_len, backend_state.q_req_idx, table, topk, dense=dense
    )
    memory_indices = physical
    if backend_state.topk_kv_starts is not None:
        if dense:
            memory_indices, relative = None, None
        else:
            memory_indices, relative = expand_topk(
                pools,
                backend_state.q_kv_seq_len,
                backend_state.q_req_idx,
                table,
                topk,
                kv_starts=backend_state.topk_kv_starts,
            )
            row = 0
            for start, prefix, count in zip((0, kv_counts[0]), prefixes, q_counts):
                for length in range(prefix + 1, prefix + count + 1):
                    selected = list(range(length))
                    if length >= 8:
                        selected = [4, 5, 6, 7, 0, 1, 2, 3] + list(range(length // 4 * 4, length))
                    expected_ids = [start + pos for pos in selected]
                    assert relative[row, : len(selected)].tolist() == expected_ids
                    assert (relative[row, len(selected) :] == -1).all()
                    row += 1
    current = raw[raw_rows].clone().add_(0.25) if cached else raw[raw_rows]
    control = AttControl(
        nsa_prefill=True,
        nsa_prefill_dict=dict(
            topk_mem_indices=memory_indices,
            topk_indices=relative,
            prefill_cache_kv=current,
            softmax_scale=0.0625,
            kv_lora_rank=512,
        ),
    )
    out = backend_state.prefill_att(q, packed_view, None, control)
    values = _dequantize_kv_cache(packed) if fp8 else dequantize(packed)
    values[state.mem_index.long()] = current
    expected = reference(q, values, physical, 0.0625)
    torch.testing.assert_close(out, expected, atol=0.016, rtol=0.02)
    # A later layer reuses the same state and scratch but supplies different current KV.
    current.add_(0.375)
    values[state.mem_index.long()] = current
    expected = reference(q, values, physical, 0.0625)
    out = backend_state.prefill_att(q, packed_view, None, control)
    torch.testing.assert_close(out, expected, atol=0.016, rtol=0.02)
    if cached and not fp8:
        backend_state.current_row_table = None
        torch.cuda.synchronize()
        # Match the layer template's shape-only graph, which is never replayed.
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            backend_state.prefill_att(q, packed[..., :288], None, control)
        assert backend_state.current_row_table is None
        out = backend_state.prefill_att(q, packed_view, None, control)
        torch.testing.assert_close(out, expected, atol=0.016, rtol=0.02)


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
