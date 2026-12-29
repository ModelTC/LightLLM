from types import SimpleNamespace
import json
from lightllm.common.req_manager import ReqManager
from unit_tests.models.qwen4_moe.helpers import make_state

import pytest
import torch
from torch.nn import functional as F

from lightllm.common.attention.backend.backends.sparse_mla.ling import LingCSAConfig, LingCSAInputs, attend
from lightllm.common.attention.backend.selector import BackendSelector
from lightllm.common.quantization import Quantcfg
from lightllm.models.ling33.model import LingTpPartModel, LingLayer, LingLayerWeight
from lightllm.utils.envs_utils import get_env_start_args
from unit_tests.common.attention.build_info import build_info


def config():
    return LingTpPartModel.normalize_model_config(
        model_config={
            "text_config": dict(
                layer_group_size=[1, 0],
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                hidden_size=128,
                intermediate_size=256,
                no_kda_lora=True,
                kda_safe_gate=True,
                index_weighted_pooling=True,
                rope_interleave=True,
                indexer_rope_interleave=True,
                gated_attention_proj_granularity_type="head_wise",
                expert_swiglu_limit_list=[0, 0],
                share_expert_swiglu_limit_list=[0, 0],
                num_experts=4,
                num_shared_experts=1,
                index_compress_ratio=4,
                index_n_heads=2,
                index_head_dim=128,
                index_topk=8,
                index_k_norm_eps=1e-6,
                rope_theta=20000000,
                mrope_section=[8, 12, 12],
                head_dim=128,
                qk_head_dim=192,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
                q_lora_rank=128,
                kv_lora_rank=512,
                short_conv_kernel_size=4,
                kda_lower_bound=-5.0,
                rms_norm_eps=1e-6,
                first_k_dense_replace=2,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                n_group=1,
                topk_group=1,
                vocab_size=256,
            )
        }
    )


@pytest.mark.parametrize("length", [3, 8, 11, 12, 15, 17, 35])
def test_weighted_block_budget_and_causal_tail(length: int):
    torch.manual_seed(312)
    cfg = LingCSAConfig(ratio=4, topk=8, latent=8, rope=4, scale=0.25, eps=1e-6)

    def random(*shape):
        return torch.randn(*shape)

    cache = random(length, 1, 32)
    phases = random(length, 2)
    cache[:, 0, -4:] = torch.cat([phases.cos(), phases.sin()], dim=-1)
    physical = torch.randperm(length)
    inputs = LingCSAInputs(
        query=random(length, 3, 12),
        cache=cache[physical],
        index_query=random(length, 2, 8),
        head_weights=random(length, 2),
        ape=random(4, 8),
        norm_weight=random(8),
        norm_bias=random(8),
    )
    actual = torch.empty(length, 3, 8)
    attend(config=cfg, pages=[(length, physical.argsort())], inputs=inputs, out=actual)
    reference = []
    for row in range(length):
        scores = []
        for offset in range(0, row - 2, 4):
            block = cache[offset : offset + 4, 0]
            pooled = (block[:, 12:20] * (block[:, 20:28] + inputs.ape).softmax(0)).sum(0)
            key = F.layer_norm(pooled, (8,), inputs.norm_weight, inputs.norm_bias, cfg.eps)
            z = torch.view_as_complex(key[:4].reshape(2, 2)) * torch.polar(torch.ones(2), phases[offset])
            key[:4] = torch.view_as_real(z).flatten()
            scores.append((inputs.index_query[row] @ key).relu() @ inputs.head_weights[row])
        selected = []
        for block in (
            F.pad(torch.stack(scores), (0, length // 4 - len(scores)), value=-torch.inf).topk(2).indices.tolist()
            if len(scores) > 2
            else range(len(scores))
        ):
            selected.extend(range(block * 4, block * 4 + 4))
        selected.extend(range(len(scores) * 4, row + 1))
        key = cache[selected, 0, :12]
        weights = (inputs.query[row] @ key.T * cfg.scale).softmax(-1)
        reference.append(weights @ key[:, :8])
    torch.testing.assert_close(actual, torch.stack(reference))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_csa_layer_chunking_and_decode():
    torch.manual_seed(320)
    c = config()
    layer = LingLayer(1, c)
    weight = LingLayerWeight(1, torch.bfloat16, c, Quantcfg(c))

    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.05

    weights = _csa_weights(random)
    weight.load_hf_weights(weights=weights)
    weight.verify_load()
    args = get_env_start_args()
    args.data_type = "bfloat16"
    args.page_size = 1
    cfg = layer.attention_config(model=SimpleNamespace(args=args, data_type=torch.bfloat16)).prefill
    selector = BackendSelector(args=args, build_info=build_info())
    (state,) = LingTpPartModel.create_full_att_states(model_config=c, args=args, model_logical_layer_ids=(0, 1))
    state.device = torch.device("cuda")
    state.allocate_storage(token_capacity=64)
    order = torch.randperm(64, device="cuda", dtype=torch.int32)[None]
    hidden = random(19, 128)
    trig = random(19, 64)

    def step(start, end, phase):
        backend = selector.select(att_config=cfg, phase=phase, microbatch_index=0)
        infer = SimpleNamespace(
            att_state_role="main",
            microbatch_index=0,
            ling_trig=trig[start:end],
            mem_index=order[0, start:end],
            att_state_manager=SimpleNamespace(get_state=lambda **kwargs: state),
            attention_backend_manager=SimpleNamespace(get_backend=lambda **kwargs: backend),
            is_prefill=phase == "prefill",
            b_seq_len=torch.tensor([end], device="cuda"),
            b_q_seq_len=torch.tensor([end - start], device="cuda"),
            b_req_idx=torch.tensor([0], device="cuda"),
            req_manager=SimpleNamespace(req_to_token_indexs=order),
        )
        infer.att_metadata = {cfg: backend.create_att_metadata(infer_state=infer)}
        fn = layer.context_forward if infer.is_prefill else layer.token_forward
        return fn(input_embeddings=hidden[start:end].clone(), infer_state=infer, layer_weight=weight)

    expected = step(0, 19, "prefill")
    state.storage.zero_()
    actual = torch.cat([step(0, 7, "prefill"), step(7, 17, "prefill"), step(17, 18, "decode"), step(18, 19, "decode")])
    assert torch.isfinite(actual).all() and (actual != hidden).any()
    torch.testing.assert_close(actual, expected, atol=0.0005, rtol=0.02)


def _csa_weights(random):
    weights = {
        f"model.layers.1.attention.{key}": random(*shape)
        for key, shape in {
            "q_a_proj.weight": (128, 128),
            "q_a_layernorm.weight": (128,),
            "q_b_proj.weight": (384, 128),
            "kv_a_proj_with_mqa.weight": (576, 128),
            "kv_a_layernorm.weight": (512,),
            "w_kc": (2, 128, 512),
            "w_vc": (2, 512, 128),
            "dense.weight": (128, 256),
            "g_proj.weight": (2, 128),
            "indexer.k_norm.weight": (128,),
            "indexer.k_norm.bias": (128,),
            "indexer.wq_b.weight": (256, 128),
            "indexer.wk.weight": (128, 128),
            "indexer.wk_gate.weight": (128, 128),
            "indexer.weights_proj.weight": (2, 128),
            "indexer.wk_gate_ape": (4, 128),
        }.items()
    }
    for key, shape in {
        "input_layernorm.weight": (128,),
        "post_attention_layernorm.weight": (128,),
        "mlp.gate_proj.weight": (256, 128),
        "mlp.up_proj.weight": (256, 128),
        "mlp.down_proj.weight": (128, 256),
    }.items():
        weights[f"model.layers.1.{key}"] = random(*shape)
    return weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_cached_logits(runtime_start_args, kv_allocator_environment, monkeypatch, tmp_path):
    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from lightllm.common.attention.state import AttentionStateManager
    from lightllm.models import get_model_class

    torch.manual_seed(42)
    for name in ("LIGHTLLM_DP_SIZE", "LIGHTLLM_GLOBAL_WORLD_SIZE"):
        monkeypatch.setenv(name, "1")
    args = get_env_start_args()
    c = config()
    cfg = {"model_type": "bailing_moe_v3_vl", "text_config": c}
    assert get_model_class(cfg) is LingTpPartModel
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    args.model_dir = str(tmp_path)
    args.data_type = "bfloat16"
    args.disable_cudagraph = True
    args.linear_att_ssm_data_type = "float32"
    args.cpu_cache_token_page_size = args.linear_att_hash_page_size * args.linear_att_page_block_num
    args.att_backend = {"kda.prefill": "triton", "kda.decode": "triton"}

    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.05

    weights = _csa_weights(random)
    weights.update(
        {
            "model.word_embeddings.weight": random(256, 128),
            "lm_head.weight": random(256, 128),
            "model.norm.weight": torch.ones(128),
        }
    )
    for key in "qkvfg":
        weights[f"model.layers.0.attention.{key}_proj.weight"] = random(256, 128)
    for key in "qkv":
        weights[f"model.layers.0.attention.{key}_conv1d.weight"] = random(256, 1, 4)
    for key, shape in {
        "input_layernorm.weight": (128,),
        "post_attention_layernorm.weight": (128,),
        "mlp.gate_proj.weight": (256, 128),
        "mlp.up_proj.weight": (256, 128),
        "mlp.down_proj.weight": (128, 256),
        "attention.b_proj.weight": (2, 128),
        "attention.A_log": (2,),
        "attention.dt_bias": (256,),
        "attention.o_norm.weight": (128,),
        "attention.o_proj.weight": (128, 256),
    }.items():
        weights[f"model.layers.0.{key}"] = random(*shape)
    model = LingTpPartModel(
        kvargs=dict(
            run_mode="normal",
            weight_dir=str(tmp_path),
            max_total_token_num=64,
            batch_max_tokens=32,
            max_req_num=4,
            max_seq_length=64,
            disable_cudagraph=True,
            weight_dict=weights,
        )
    )
    req = ReqManager(4, 16)
    manager = AttentionStateManager(request_capacity=5)
    backends = AttentionBackendManager()
    model.bind_req_manager(req)
    model.bind_att_manager(att_state_manager=manager, attention_backend_manager=backends)
    model.prepare_attention_states()
    manager.finish_state_registration()
    manager.allocate_storage(64, args.page_size, 8, device="cuda")
    req.bind_hold_page(manager.full_att_allocator.hold_token_indices)
    req.req_to_token_indexs[:4, :16] = torch.arange(64, device="cuda", dtype=torch.int32).view(4, 16)
    model.bind_shared_workspace()
    model._init_att_backend()
    backends.finish_backend_registration()
    backends.init_shared_workspace()
    first = list(range(1, 13))
    second = [13, 14, 15, 16, 17]
    model._prefill_forward((make_state(model, [0, 1], [12, 5], first + second, prefix=[0, 0]),))
    decoded = model._decode_forward((make_state(model, [1, 0], [6, 13], [18, 19]),))[0].logits.clone()
    fresh = model._prefill_forward((make_state(model, [2, 3], [13, 6], first + [19] + second + [18], prefix=[0, 0]),))[
        0
    ].logits.clone()
    assert decoded.shape == (2, 256) and torch.isfinite(decoded).all()
    torch.testing.assert_close(decoded, fresh.flip(0), atol=0.015, rtol=0.015)
    manager.get_state.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("limit", [0, 10])
def test_moe_correction_bias_and_layer_limits(limit: int, monkeypatch):
    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_DP_SIZE", "1")
    c = config()
    c.update(
        first_k_dense_replace=1,
        moe_intermediate_size=128,
        scoring_func="sigmoid",
        routed_scaling_factor=2.5,
        expert_swiglu_limit_list=[0, limit],
        share_expert_swiglu_limit_list=[0, limit],
    )
    layer = LingLayer(1, c)
    w = LingLayerWeight(1, torch.bfloat16, c, Quantcfg(c))
    eye = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    tensors = {}
    for suffix, factor in [("shared_experts", 0.5)] + [(f"experts.{i}", i + 1) for i in range(4)]:
        for proj in ("gate", "up", "down"):
            tensors[f"model.layers.1.mlp.{suffix}.{proj}_proj.weight"] = eye * (factor if proj == "gate" else 1.0)
    tensors["model.layers.1.mlp.gate.weight"] = torch.zeros(4, 128, dtype=torch.float32, device="cuda")
    tensors["model.layers.1.mlp.gate.expert_bias"] = torch.tensor([0.0, 1.0, -1.0, 0.5], device="cuda")
    w.load_hf_weights(weights=tensors)
    assert w.experts.verify_load()
    x = torch.ones(3, 128, device="cuda", dtype=torch.bfloat16) * 6
    monkeypatch.setattr(
        "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_moe_capture_callback",
        lambda layer_num, state: None,
    )
    actual = layer._ffn(input=x.clone(), infer_state=SimpleNamespace(is_prefill=True), layer_weight=w)

    def expected(gate):
        a = F.silu(x.float() * gate)
        return (a.clamp_max(limit) if limit else a) * x.float()

    torch.testing.assert_close(
        actual.float(), expected(0.5) + 1.25 * (expected(2.0) + expected(4.0)), atol=1, rtol=0.02
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_local_expert_dispatch(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_DP_SIZE", "1")
    layer = LingLayer(1, config())
    layer.swiglu_limit = 10.0
    x = torch.full((3, 128), 2.0, dtype=torch.bfloat16, device="cuda")
    eye = torch.eye(128, device="cuda", dtype=x.dtype)
    ids = torch.tensor([[0, 1], [0, 3], [2, 3]], device="cuda", dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]], device="cuda")
    monkeypatch.setattr(layer, "_ffn_tp", lambda **kwargs: torch.zeros_like(x))
    output = torch.zeros_like(x)
    for rank in range(3):
        layer.tp_rank_ = rank
        gates = [eye * (rank * 2 + 1), eye * (rank * 2 + 2)]
        experts = SimpleNamespace(
            local_n_routed_experts=2,
            w13=SimpleNamespace(weight=torch.stack([torch.cat([g, eye]) for g in gates]), weight_scale=None),
            w2=SimpleNamespace(weight=torch.stack([eye, eye]), weight_scale=None),
        )
        output += layer._moe_ffn_ep(x, None, SimpleNamespace(experts=experts), weights, ids)
    expected = (F.silu((ids.float() + 1) * 2) * 2 * weights).sum(1, keepdim=True)
    torch.testing.assert_close(output.float(), expected.expand_as(output), atol=0.1, rtol=0.01)
