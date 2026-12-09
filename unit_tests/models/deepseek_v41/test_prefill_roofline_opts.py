import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton

from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.mhc import (
    pre_norm,
    shifted_hc_pre_norm,
)
from lightllm.models.deepseek_v4.triton_kernel.swa_cache import (
    _prepare_swa_prefill_workspace_kernel,
)
from lightllm.models.deepseek_v41 import engram as engram_module
from lightllm.models.deepseek_v41.engram import EngramEmbeddingWeight
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.server.router.model_infer.mode_backend.generic_pre_process import (
    prepare_prefill_inputs,
)


def _reference_engram_gather(row_ids, host_fp8, host_e8m0_u8, shard_start, shard_end):
    flat = row_ids.reshape(-1).cpu().to(torch.int64)
    emb_dim = host_fp8.shape[1]
    out = torch.zeros((flat.numel(), emb_dim), dtype=torch.bfloat16)
    in_shard = (flat >= shard_start) & (flat < shard_end)
    if in_shard.any():
        local_idx = flat[in_shard] - shard_start
        # Index via uint8 view so reference works on PyTorch versions lacking fp8 advanced indexing.
        vals = host_fp8.view(torch.uint8)[local_idx].view(torch.float8_e4m3fn).to(torch.float32)
        exp_u32 = host_e8m0_u8[local_idx].to(torch.int32) << 23
        scales = exp_u32.view(torch.float32).repeat_interleave(32, dim=-1)
        out[in_shard] = (vals * scales).to(torch.bfloat16)
    return out.view(*row_ids.shape, emb_dim)


def _make_engram_weight(num_local_rows, emb_dim, shard_start, tp_world_size=1):
    w = EngramEmbeddingWeight.__new__(EngramEmbeddingWeight)
    w.embedding_dim = emb_dim
    w.tp_world_size_ = tp_world_size
    w.tp_rank_ = 0
    w._shard_row_start = shard_start
    w._shard_row_end = shard_start + num_local_rows
    raw_u8 = torch.randint(0, 127, (num_local_rows, emb_dim), dtype=torch.uint8, pin_memory=True)
    w._host_fp8_weights = raw_u8.view(torch.float8_e4m3fn)
    # Valid non-NaN E8M0 exponents in [120, 134]
    w._host_e8m0_scales = torch.randint(120, 134, (num_local_rows, emb_dim // 32), dtype=torch.uint8, pin_memory=True)
    return w


def test_engram_gather_sort_env_validation(monkeypatch):
    monkeypatch.delenv(engram_module.ENGRAM_GATHER_SORT_ENV, raising=False)
    assert engram_module._is_engram_gather_sort_enabled() is True

    monkeypatch.setenv(engram_module.ENGRAM_GATHER_SORT_ENV, "0")
    assert engram_module._is_engram_gather_sort_enabled() is False

    monkeypatch.setenv(engram_module.ENGRAM_GATHER_SORT_ENV, "true")
    assert engram_module._is_engram_gather_sort_enabled() is True

    monkeypatch.setenv(engram_module.ENGRAM_GATHER_SORT_ENV, "maybe")
    with pytest.raises(ValueError, match="must be boolean"):
        engram_module._is_engram_gather_sort_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("total_rows", [0, 1, 7, 8, 9, 127, 4095, 4096, 4097, 8192])
@pytest.mark.parametrize("sort_rows", [False, True])
@pytest.mark.parametrize("tp_world_size", [1, 2])
def test_engram_batched_and_sorted_gather_exact_parity(total_rows, sort_rows, tp_world_size):
    emb_dim = 256
    shard_start = 0 if tp_world_size == 1 else 500
    num_local_rows = 1000
    weight = _make_engram_weight(num_local_rows, emb_dim, shard_start, tp_world_size=tp_world_size)

    if total_rows == 0:
        row_ids = torch.empty((0, 1), dtype=torch.int64, device="cuda")
    else:
        # Mix in-shard, below-shard, above-shard, negative, boundary, and duplicate IDs.
        ids = torch.randint(shard_start - 100, shard_start + num_local_rows + 100, (total_rows,), dtype=torch.int64)
        special = [
            -100,
            -1,
            shard_start - 1,
            shard_start,
            shard_start + num_local_rows - 1,
            shard_start + num_local_rows,
            shard_start + 7,
            shard_start + 7,
        ]
        for idx, val in enumerate(special[:total_rows]):
            ids[idx] = val
        row_ids = ids.view(total_rows, 1).cuda()

    actual = weight.gather_local(row_ids, sort_rows=sort_rows)
    expected = _reference_engram_gather(
        row_ids, weight._host_fp8_weights, weight._host_e8m0_scales, shard_start, shard_start + num_local_rows
    ).cuda()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sort_rows", [False, True])
def test_engram_gather_int64_high_shard_offset(sort_rows):
    # Verify int64 shard_row subtraction and stride arithmetic for high global row IDs (shard_start * 256 > 2^31 - 1).
    emb_dim = 256
    shard_start = 10_000_000
    num_local_rows = 64
    # Use tp_world_size=1 so sort_rows=True exercises the sorted kernel as well.
    weight = _make_engram_weight(num_local_rows, emb_dim, shard_start, tp_world_size=1)
    ids = torch.randint(shard_start, shard_start + num_local_rows, (4096,), dtype=torch.int64)
    ids[0] = shard_start - 1
    ids[1] = shard_start + num_local_rows
    ids[2] = -5
    row_ids = ids.view(512, 8).cuda()

    actual = weight.gather_local(row_ids, sort_rows=sort_rows)
    expected = _reference_engram_gather(
        row_ids, weight._host_fp8_weights, weight._host_e8m0_scales, shard_start, shard_start + num_local_rows
    ).cuda()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_gather_sort_dispatch_gates(monkeypatch):
    weight = _make_engram_weight(64, 256, 0, tp_world_size=1)
    row_ids = torch.randint(0, 64, (4096,), dtype=torch.int64, device="cuda")
    sort_calls = []
    orig_sort = torch.sort

    def spy_sort(t, *a, **kw):
        sort_calls.append(t.numel())
        return orig_sort(t, *a, **kw)

    monkeypatch.setattr(torch, "sort", spy_sort)

    # Default (env unset) + sort_rows=True + tp_world_size=1 + >=4096 rows -> sorts.
    monkeypatch.delenv(engram_module.ENGRAM_GATHER_SORT_ENV, raising=False)
    weight.gather_local(row_ids, sort_rows=True)
    assert sort_calls == [4096]

    # Env=0 disables sorting.
    sort_calls.clear()
    monkeypatch.setenv(engram_module.ENGRAM_GATHER_SORT_ENV, "0")
    weight.gather_local(row_ids, sort_rows=True)
    assert sort_calls == []

    # Sharded TP (tp_world_size=2) skips sorting to keep all CTAs balanced on local shard rows.
    monkeypatch.setenv(engram_module.ENGRAM_GATHER_SORT_ENV, "1")
    weight.tp_world_size_ = 2
    weight.gather_local(row_ids, sort_rows=True)
    assert sort_calls == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sort_rows", [False, True])
@pytest.mark.parametrize("tp_world_size", [1, 2])
def test_engram_gather_cuda_graph_capture_and_replay(sort_rows, tp_world_size):
    emb_dim = 256
    shard_start = 0 if tp_world_size == 1 else 100
    num_local_rows = 256
    weight = _make_engram_weight(num_local_rows, emb_dim, shard_start, tp_world_size=tp_world_size)

    # 256 * 24 = 6144 rows (> ENGRAM_GATHER_SORT_MIN_ROWS); capture must stay graph-safe even if sort_rows=True
    # and tp_world_size=1 (directly exercising the is_current_stream_capturing() guard).
    static_ids = torch.randint(shard_start - 10, shard_start + num_local_rows + 10, (256, 24), dtype=torch.int64, device="cuda")
    # Warmup outside capture
    _ = weight.gather_local(static_ids, sort_rows=False)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = weight.gather_local(static_ids, sort_rows=sort_rows)

    for _ in range(2):
        new_ids = torch.randint(shard_start - 20, shard_start + num_local_rows + 20, (256, 24), dtype=torch.int64, device="cuda")
        new_ids[0, 0] = -1
        static_ids.copy_(new_ids)
        graph.replay()
        expected = _reference_engram_gather(
            static_ids, weight._host_fp8_weights, weight._host_e8m0_scales, shard_start, shard_start + num_local_rows
        ).cuda()
        assert torch.equal(captured, expected)


def test_h200_silu_and_mul_quant_fp8_shipped_json_schema():
    cfg_dir = (
        Path(__file__).resolve().parents[3]
        / "lightllm"
        / "common"
        / "triton_utils"
        / "autotune_kernel_configs"
        / "triton_3.6.0"
        / "NVIDIA_H200"
        / "silu_and_mul_quant_fp8:v1"
    )
    for fname in (
        "{N=2304,alpha=1.0,clamp=true,gelu=false,group_size=128,input_dtype=torch.bfloat16,output_dtype=torch.float8_e4m3fn,ue8m0=true}_NVIDIA_H200.json",
        "{N=2304,clamp=true,gelu=false,group_size=128,input_dtype=torch.bfloat16,output_dtype=torch.float8_e4m3fn,ue8m0=true}_NVIDIA_H200.json",
    ):
        path = cfg_dir / fname
        assert path.is_file(), f"missing shipped config {path}"
        data = json.loads(path.read_text())
        assert data["49152"] == {"GROUPS_PER_CTA": 16, "num_warps": 4}
        assert data["65536"] == {"GROUPS_PER_CTA": 16, "num_warps": 4}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h200_silu_and_mul_quant_fp8_shipped_configs_load_and_match_reference():
    if "H200" not in torch.cuda.get_device_name(0):
        pytest.skip("H200-specific shipped autotune config check")
    from lightllm.common.basemodel.triton_kernel.fused_moe import moe_silu_and_mul as silu_mod

    for alpha in (1.0, None):
        x = torch.randn((49152, 4608), dtype=torch.bfloat16, device="cuda")
        q_dummy = torch.empty((49152, 2304), dtype=torch.float8_e4m3fn, device="cuda")
        if triton.__version__ == "3.6.0":
            resolved = silu_mod.silu_and_mul_quant_fp8_out.get_cached_config(
                input=x,
                group_size=128,
                quant=q_dummy,
                limit=10.0,
                use_ue8m0_scales=True,
                use_packed_ue8m0=False,
                alpha=alpha,
            )
            assert resolved == {"GROUPS_PER_CTA": 16, "num_warps": 4}, f"alpha={alpha} resolved={resolved}"

        q_auto, s_auto = silu_and_mul_quant_fp8(
            x, 128, torch.float8_e4m3fn, limit=10.0, alpha=alpha, use_ue8m0_scales=True
        )
        q_ref, s_ref = silu_and_mul_quant_fp8(
            x,
            128,
            torch.float8_e4m3fn,
            limit=10.0,
            alpha=alpha,
            use_ue8m0_scales=True,
            run_config={"GROUPS_PER_CTA": 4, "num_warps": 4},
        )
        assert torch.equal(q_auto.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_auto, s_ref)


def test_prepare_prefill_inputs_computes_active_kv_stats(monkeypatch):
    if not torch.cuda.is_available():
        orig_empty = torch.empty
        monkeypatch.setattr(
            torch, "empty", lambda *a, **kw: orig_empty(*a, **{**kw, "pin_memory": False})
        )

    class _FakeReq:
        def __init__(self, req_idx, cur_kv_len, chunk_len, total_len):
            self.req_idx = req_idx
            self.cur_kv_len = cur_kv_len
            self._chunk_len = chunk_len
            self._total_len = total_len
            self.multimodal_params = {"images": [], "audios": []}

        def take_token_lookback(self):
            return []

        def get_chuncked_input_token_ids(self):
            return np.arange(self._chunk_len, dtype=np.int64)

        def get_cur_total_len(self):
            return self._total_len

    # Mixed batch: req 0 intermediate (seq=50000, not finishing), req 1 & 2 finishing (seq=1000, 4096)
    reqs = [
        _FakeReq(0, 40000, 48192, 100000),
        _FakeReq(1, 500, 1000, 1000),
        _FakeReq(2, 2000, 4096, 4096),
    ]
    model_input, _ = prepare_prefill_inputs(reqs, is_chuncked_mode=True)
    assert model_input.b_prefill_has_output_cpu == [False, True, True]
    assert model_input.prefill_active_max_kv_seq_len == 4096
    assert model_input.prefill_active_total_token_num == 5096

    # All-intermediate batch: no finishing requests -> None
    enc_only, _ = prepare_prefill_inputs([reqs[0]], is_chuncked_mode=True)
    assert enc_only.b_prefill_has_output_cpu == [False]
    assert enc_only.prefill_active_max_kv_seq_len is None
    assert enc_only.prefill_active_total_token_num is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_init_decoder_state_uses_cpu_active_stats_without_gpu_sync(monkeypatch):
    from lightllm.models.deepseek_v41 import infer_struct as infer_struct_mod

    monkeypatch.setattr(infer_struct_mod, "bound_swa_replay", lambda *a, **kw: None)
    state = DeepseekV41InferStateInfo()
    state.is_prefill = True
    state.batch_size = 2
    state.max_q_seq_len = 8
    state.max_kv_seq_len = 50000
    state.total_token_num = 51000
    state.b_req_idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    state.b_seq_len = torch.tensor([50000, 1000], dtype=torch.int32, device="cuda")
    state.b_ready_cache_len = torch.tensor([49992, 992], dtype=torch.int32, device="cuda")
    state.b_q_seq_len = torch.tensor([8, 8], dtype=torch.int32, device="cuda")
    state.b_q_start_loc = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    state.b1_cu_q_seq_len = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
    state.b_prefill_has_output_cpu = [False, True]
    state.prefill_tail_token_num = 8
    state.prefill_active_max_kv_seq_len = 1000
    state.prefill_active_total_token_num = 1000
    state.prefill_decoder_window = 128
    state.yoco_decoder_tail_slice = True
    state.att_state_role = "main"
    state.first_logical_layer_id = 0
    state.att_state_manager = SimpleNamespace(
        get_state=lambda **kw: SimpleNamespace(config=SimpleNamespace(window_size=128))
    )
    state.prefill_att_state = SimpleNamespace(init_state=lambda: None)
    state.v41_sparse_selection = None
    state.candidate_block_indices = None
    state.dsv4_swa_runtime_write_slots = None
    state.dsv4_image_left = None
    state.dsv4_image_right = None
    for name in (
        "input_ids",
        "mem_index",
        "position_ids",
        "position_cos_sliding",
        "position_sin_sliding",
        "position_cos_compress",
        "position_sin_compress",
        "dsv4_sparse_req_idx",
        "dsv4_swa_write_slots",
    ):
        setattr(state, name, torch.zeros((16,), dtype=torch.int64, device="cuda"))
    state._dsv4_token_to_batch_idx = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int32, device="cuda")

    tolist_calls = []
    orig_tolist = torch.Tensor.tolist

    def spy_tolist(self):
        tolist_calls.append(tuple(self.shape))
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)

    torch.cuda.synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        state.init_decoder_state()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    assert tolist_calls == []
    assert state.decoder_state.max_kv_seq_len == 1000
    assert state.decoder_state.total_token_num == 1000


def test_triton_do_not_specialize_annotations_from_upstream_support():
    assert "TOKENS" in pre_norm._hc_post_prenorm_kernel.do_not_specialize
    assert "batch_size" in _prepare_swa_prefill_workspace_kernel.do_not_specialize
