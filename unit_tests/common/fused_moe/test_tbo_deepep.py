"""Check real split DeepEP operations against serial FP8 MoE on two NVLink GPUs."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.batch_objs import PostLayerOutput
from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import FusedMoeWeight
from lightllm.common.quantization.deepgemm import DeepGEMMFP8w8a8B128QuantizationMethod
from lightllm.distributed import dist_group_manager
from lightllm.models.qwen3_moe.layer_infer.transformer_layer_infer import Qwen3MOETransformerLayerInfer
from lightllm.utils.dist_utils import set_current_device_id, set_global_rank, set_global_world_size
from lightllm.utils.envs_utils import get_env_start_args


def _moe_model():
    dim, experts, top_k = 2048, 8, 2
    method = DeepGEMMFP8w8a8B128QuantizationMethod()
    dist_group_manager.new_deepep_group(experts, dim, {method.method_name}, top_k)
    weight = FusedMoeWeight(
        gate_proj_name="gate",
        up_proj_name="up",
        down_proj_name="down",
        e_score_correction_bias_name="",
        weight_prefix="experts",
        n_routed_experts=experts,
        hidden_size=dim,
        moe_intermediate_size=512,
        data_type=torch.bfloat16,
        quant_method=method,
        network_config={"num_experts_per_tok": top_k, "norm_topk_prob": True},
    )
    for pack in (weight.w13, weight.w2):
        pack.weight.copy_(torch.randn_like(pack.weight, dtype=torch.float32))
        pack.weight_scale.fill_(pack.weight.shape[-1] ** -0.5)

    # Keep the real layer, router, residual, collectives and graph outputs. Only
    # embeddings and attention are replaced so the test needs no checkpoint or KV cache.
    layer = Qwen3MOETransformerLayerInfer.__new__(Qwen3MOETransformerLayerInfer)
    layer.embed_dim_, layer.num_experts_per_tok, layer.norm_topk_prob = dim, top_k, True
    layer.is_moe = True
    layer._bind_ffn()
    layer._att_norm = layer._ffn_norm = lambda hidden, *_: hidden
    layer.context_attention_forward = layer.token_attention_forward = lambda hidden, *_: hidden * 0.125
    gate = SimpleNamespace(mm=lambda x: x[:, :experts].float().contiguous())
    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.pre_post_weight = model.prefill_graph = None
    model.pre_infer = SimpleNamespace(
        context_forward=lambda x, *_: x.clone(),
        token_forward=lambda x, *_: x.clone(),
        _tpsp_sp_split=lambda input, infer_state: input,
    )
    model.layers_num = 2
    model.layers_infer = [layer] * 2
    model.trans_layers_weight = [SimpleNamespace(moe_gate=gate, experts=weight)] * 2
    model.post_infer = SimpleNamespace(
        _tpsp_allgather=lambda input, infer_state: input,
        token_forward=lambda x, *_: PostLayerOutput(x.float()),
    )
    return model, dim


def _check_two_ranks(rank, rendezvous):
    torch.cuda.set_device(rank)
    set_current_device_id(rank)
    set_global_rank(rank)
    set_global_world_size(2)
    torch.manual_seed(3571 + rank)
    args = get_env_start_args()
    args.enable_ep_moe = True
    dist.init_process_group(
        "nccl", init_method="file://" + rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        model, dim = _moe_model()
        for prefill, rows in [(True, (37 + rank, 19 - rank)), (False, (8, 8))]:
            states = [InferStateInfo(), InferStateInfo()]
            for index, state in enumerate(states):
                state.microbatch_index = index
                state.is_prefill = prefill
                state.input_ids = torch.randn(rows[index], dim, dtype=torch.bfloat16, device="cuda")
                state.hidden_collector = NoopHiddenCollector()
            forward = model._prefill_forward if prefill else model._decode_forward
            args.enable_prefill_microbatch_overlap = args.enable_decode_microbatch_overlap = False
            expected = [forward((state,))[0].logits for state in states]
            args.enable_prefill_microbatch_overlap = prefill
            args.enable_decode_microbatch_overlap = not prefill
            actual = forward(tuple(states))
            for out, ref in zip(actual, expected):
                torch.testing.assert_close(out.logits, ref, atol=0, rtol=0)

        args.enable_prefill_microbatch_overlap = False
        args.enable_decode_microbatch_overlap = True
        for state in states:
            state.graph_mode = GraphMode.CAPTURE
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model._decode_forward(tuple(states))
        for _ in range(3):
            for state in states:
                state.input_ids.normal_()
                state.graph_mode = GraphMode.EAGER
            args.enable_decode_microbatch_overlap = False
            expected = [model._decode_forward((state,))[0].logits for state in states]
            args.enable_decode_microbatch_overlap = True
            graph.replay()
            for out, ref in zip(captured, expected):
                torch.testing.assert_close(out.logits, ref, atol=0, rtol=0)
        graph.reset()
    finally:
        dist_group_manager.ep_buffer = None
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not dist.is_nccl_available(), reason="Two CUDA GPUs required")
def test_tbo_deepep_matches_serial_prefill_decode_and_graph(tmp_path, monkeypatch):
    deep_ep = pytest.importorskip("deep_ep")
    if not hasattr(deep_ep, "ElasticBuffer"):
        pytest.skip("DeepEP ElasticBuffer is required")
    pytest.importorskip("deep_gemm")
    if any(torch.cuda.get_device_capability(i)[0] != 9 for i in range(2)):
        pytest.skip("This FP8 test uses Hopper weight scales")
    monkeypatch.setenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL", "64")
    monkeypatch.setenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE", "16")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "graph_capture_record_stream_reuse:True")
    try:
        mp.spawn(_check_two_ranks, args=(str(tmp_path / "tbo-rendezvous"),), nprocs=2)
    except mp.ProcessRaisedException as error:
        if "NCCL GIN is unavailable" in str(error):
            pytest.skip("DeepEP ElasticBuffer requires NCCL GIN on this host")
        raise
