import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import Glm5NextTransformerLayerInfer
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.envs_utils import get_env_start_args
from unit_tests.models.glm5_next.test_fp8_kv import (
    _PrefillCase,
    _capture_cuda_graph,
    _fp8_prefill_workspaces,
    _make_workspace_backend,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _layer_config(layer_type):
    return {
        "hidden_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "rms_norm_eps": 1e-5,
        "q_lora_rank": 128,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
        "index_n_heads": 4,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_kpool": 4,
        "linear_attn_config": {"num_heads": 4, "head_dim": 128},
        "layer_types": [layer_type],
        "mhc": False,
        "swiglu_limit": 10.0,
        "n_routed_experts": None,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
    }


def _use_start_args(monkeypatch, **overrides):
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(StartArgs(**overrides))))
    get_env_start_args.cache_clear()


def _clear_fp8_workspace():
    if hasattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces"):
        delattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces")


@pytest.fixture
def clear_class_workspace():
    _clear_fp8_workspace()
    yield
    _clear_fp8_workspace()


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("run_mode", ["normal", "decode"])
def test_prefill_workspace_uses_the_startup_capacity(overlap, run_mode):
    reserved = _fp8_prefill_workspaces(
        SimpleNamespace(
            batch_max_tokens=8,
            max_req_num=2,
            max_seq_length=13,
            config={"index_topk": 2048},
            args=SimpleNamespace(enable_prefill_microbatch_overlap=overlap, run_mode=run_mode),
        )
    )
    assert len(reserved) == 1 + int(overlap)
    capacity = 8 if run_mode == "decode" else 34
    assert reserved[0]["gathered_kv"].shape == (capacity, 1, 512)
    assert reserved[0]["chunk_topk_indices"].shape == (8, 2176)
    for views in reserved:
        torch.testing.assert_close(views["cu_seqlens_q"], torch.arange(9, dtype=torch.int32, device="cuda"))
    if overlap:
        assert reserved[0]["gathered_kv"].data_ptr() != reserved[1]["gathered_kv"].data_ptr()
        assert reserved[0]["cu_seqlens_q"].data_ptr() == reserved[1]["cu_seqlens_q"].data_ptr()


def test_sparse_layers_share_one_fp8_workspace(monkeypatch, clear_class_workspace):
    _use_start_args(
        monkeypatch,
        llm_kv_type="fp8kv_dsa",
        batch_max_tokens=8,
        running_max_req_size=2,
        max_req_total_len=4,
        enable_prefill_microbatch_overlap=True,
    )
    first = Glm5NextTransformerLayerInfer(0, _layer_config("deepseek_sparse_attention"))
    second = Glm5NextTransformerLayerInfer(0, _layer_config("deepseek_sparse_attention"))
    first_region = first.get_fp8_sparse_prefill_workspace(microbatch_index=0)
    second_region = second.get_fp8_sparse_prefill_workspace(microbatch_index=0)
    assert first_region is not None
    assert first_region is second_region
    assert first.get_fp8_sparse_prefill_workspace(microbatch_index=1) is not first_region
    assert first_region["gathered_kv"].shape[0] == 2 * (4 + 16) + 8


def test_bf16_and_linear_layers_leave_the_workspace_empty(monkeypatch, clear_class_workspace):
    _use_start_args(monkeypatch, llm_kv_type="None", batch_max_tokens=8, max_req_total_len=4)
    layer = Glm5NextTransformerLayerInfer(0, _layer_config("deepseek_sparse_attention"))
    assert layer.get_fp8_sparse_prefill_workspace(microbatch_index=0) is None

    _use_start_args(
        monkeypatch,
        llm_kv_type="fp8kv_dsa",
        batch_max_tokens=8,
        running_max_req_size=2,
        max_req_total_len=4,
    )
    layer = Glm5NextTransformerLayerInfer(0, _layer_config("linear_attention"))
    assert layer.get_fp8_sparse_prefill_workspace(microbatch_index=0) is None


def test_prefill_microbatches_use_independent_scratch_during_graph_replay(monkeypatch):
    monkeypatch.setattr("unit_tests.models.glm5_next.test_fp8_kv._KV_GATHER_CHUNK_TOKENS", 7)
    backend = _make_workspace_backend(8, overlap=True)
    first = _PrefillCase([15], [3], 8, backend=backend)
    second = _PrefillCase([17], [3], 8, backend=backend)
    second.infer_state.microbatch_index = 1
    _, second.att_metadata = second.new_state()
    first.check(first.run())
    second.check(second.run())
    pointers = [{key: value.data_ptr() for key, value in buffers.items()} for buffers in backend._prefill_workspaces]
    assert all(pointers[0][key] != pointers[1][key] for key in pointers[0] if key != "cu_seqlens_q")
    assert pointers[0]["cu_seqlens_q"] == pointers[1]["cu_seqlens_q"]

    first_graph, first_output = _capture_cuda_graph(first.run)
    second_graph, second_output = _capture_cuda_graph(second.run)
    first_stream, second_stream = torch.cuda.Stream(), torch.cuda.Stream()
    first.mutate()
    second.mutate()
    for _ in range(3):
        first_stream.wait_stream(torch.cuda.current_stream())
        second_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(first_stream):
            first_graph.replay()
        with torch.cuda.stream(second_stream):
            second_graph.replay()
        torch.cuda.current_stream().wait_stream(first_stream)
        torch.cuda.current_stream().wait_stream(second_stream)
        first.check(first_output)
        second.check(second_output)
    assert [
        {key: value.data_ptr() for key, value in buffers.items()} for buffers in backend._prefill_workspaces
    ] == pointers


def test_sparse_layer_passes_each_microbatch_its_reserved_workspace():
    class CapturePrefill:
        att_config = object()

        def forward(self, infer_state, att_metadata, inputs, *, out):
            return inputs.fp8_workspace

    backend = CapturePrefill()
    regions = [{"gathered_kv": torch.empty(1)} for _ in range(2)]
    layer = object.__new__(Glm5NextTransformerLayerInfer)
    layer.is_linear_attention_layer = False
    layer.tp_q_head_num_ = layer.kv_lora_rank = 1
    layer.softmax_scale = 1.0
    layer.network_config_ = {"index_topk": 1, "index_kpool": 1}
    layer.layer_num_ = 0
    had_workspace = hasattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces")
    previous = getattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces", None)
    Glm5NextTransformerLayerInfer.fp8_sparse_prefill_workspaces = regions
    query = torch.zeros(1, 1, 1)
    layer.alloc_tensor = torch.empty
    layer.indexer = SimpleNamespace(_get_indices=lambda **kwargs: (None, None))
    weights = SimpleNamespace(k_b_proj_=SimpleNamespace(bmm=lambda query, out: out))
    kv_state = SimpleNamespace(get_layer_view=lambda logical_layer_id: SimpleNamespace(kv=query))
    try:
        for slot in (0, 1, 0):
            state = SimpleNamespace(
                microbatch_index=slot,
                att_state_role="main",
                att_state_manager=SimpleNamespace(get_state=lambda **kwargs: kv_state),
                attention_backend_manager=SimpleNamespace(get_backend=lambda *args, **kwargs: backend),
                att_metadata={backend.att_config: SimpleNamespace(query_rows=None)},
                get_topk_indices_params={"hidden_states": query, "q_lora": query},
            )
            assert layer._context_attention_kernel(query, query, state, weights) is regions[slot]
    finally:
        if had_workspace:
            Glm5NextTransformerLayerInfer.fp8_sparse_prefill_workspaces = previous
        else:
            delattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces")


@pytest.mark.parametrize(
    "rows,visible,batch,expected",
    [(0, 0, 1, False), (128, 128, 16, False), (128, 512, 1, False), (1024, 1024, 2, True), (1024, 1536, 1, True)],
)
def test_dense_projection_requires_sufficient_work_and_scratch(rows, visible, batch, expected):
    from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import _prefer_projected_kv

    config = dict(qk_nope_head_dim=256, v_head_dim=256, kv_lora_rank=512)
    heads = 16
    required = visible * (2 * heads * 256 + 512 * int(visible > rows))
    assert _prefer_projected_kv(rows, visible, batch, heads, config, required) == expected
    assert not _prefer_projected_kv(rows, visible, batch, heads, config, required - 1)
    config["v_head_dim"] = 128
    assert not _prefer_projected_kv(rows, visible, batch, heads, config, required)
