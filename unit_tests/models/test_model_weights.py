"""Model weights are owned by each concrete target and draft implementation."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest
import torch

from lightllm import models
from lightllm.common.basemodel import PreAndPostLayerWeight, TransformerLayerWeight
from lightllm.common.quantization import Quantcfg


def test_registered_models_own_both_weight_classes():
    owners = {}
    for path in models.MODEL_CLASS_PATHS.values():
        model = models.load_model_class(path)
        package = model.__module__.rsplit(".", 1)[0]
        for binding, base in (
            ("pre_and_post_weight_class", PreAndPostLayerWeight),
            ("transformer_weight_class", TransformerLayerWeight),
        ):
            # getattr would silently accept a binding inherited through the model MRO.
            assert binding in vars(model), f"{model.__name__} must define {binding}"
            weight = vars(model)[binding]
            assert weight.__module__.startswith(f"{package}.layer_weights."), (model, weight)
            assert weight.__bases__ == (base,), (model, weight.__bases__)
            assert weight not in owners, (model, owners.get(weight), weight)
            owners[weight] = model


def test_weight_modules_only_import_local_model_code():
    root = Path(models.__file__).parent
    for file in root.glob("*/layer_weights/**/*.py"):
        model = file.relative_to(root).parts[0]
        package = ".".join(("lightllm", "models", *file.parent.relative_to(root).parts))
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                imports = [f"{module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            else:
                continue
            for name in imports:
                if name.startswith("lightllm.models."):
                    assert name.startswith(f"lightllm.models.{model}."), (file, node.lineno, name)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize(
    "model_name,expand_kv",
    [
        ("Deepseek2TpPartModel", True),
        ("Deepseek3MTPModel", True),
        ("Glm4MoeLiteTpPartModel", True),
        ("Glm4MoeLiteMTPModel", True),
        ("InternVLDeepSeek2TpPartModel", True),
        ("Deepseek3_2TpPartModel", False),
    ],
)
def test_mla_kv_projections(model_name, expand_kv):
    cfg = dict(
        n_layer=1,
        hidden_size=16,
        intermediate_size=32,
        n_routed_experts=None,
        num_attention_heads=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=6,
        index_n_heads=2,
        index_head_dim=4,
    )
    layer = getattr(models, model_name).transformer_weight_class(0, torch.float32, cfg, Quantcfg(cfg))
    kv = torch.arange(160, dtype=torch.float32).view(20, 8)
    layer.load_hf_weights({"model.layers.0.self_attn.kv_b_proj.weight": kv})
    k, v = kv.view(2, 10, 8).split([4, 6], dim=1)
    torch.testing.assert_close(layer.k_b_proj_.weight.cpu(), k)
    torch.testing.assert_close(layer.v_b_proj_.weight.cpu(), v.transpose(1, 2))
    # Sparse MLA uses the split projections in both phases.
    if expand_kv:
        x = torch.eye(8, device="cuda")
        projected = layer.cc_kv_b_proj_.mm(x, use_custom_tensor_mananger=False)
        torch.testing.assert_close(projected.cpu(), kv.T)
    else:
        assert not hasattr(layer, "cc_kv_b_proj_")


@cuda
@pytest.mark.parametrize(
    "model_type,w1,w2",
    [("deepseek_v4", "markov_w1", "markov_w2"), ("deepseek_v41", "embed", "head")],
)
def test_deepseek_dspark_last_stage_heads(model_type, w1, w2):
    cfg = dict(
        model_type=model_type,
        n_layer=3,
        draft_layer_start_id=40,
        dspark_target_layer_ids=[1, 20, 40],
        dspark_markov_rank=4,
        hidden_size=16,
        vocab_size=32,
        hc_mult=2,
    )
    model = models.get_draft_model_class(cfg, "dspark")
    pre = model.pre_and_post_weight_class(torch.float32, cfg, Quantcfg(cfg))
    assert pre.wte_weight_ is None and pre.lm_head_weight_ is None
    embed, head = torch.randn(2, 32, 4)
    weights = {f"mtp.2.markov_head.{w1}.weight": embed, f"mtp.2.markov_head.{w2}.weight": head}
    if model_type == "deepseek_v4":
        weights["mtp.2.hc_head_fn"] = torch.randn(2, 32)
        weights["mtp.2.hc_head_base"] = torch.randn(2)
        weights["mtp.2.hc_head_scale"] = torch.randn(1)
    pre.load_hf_weights(weights)
    torch.testing.assert_close(pre.markov_w1_weight_.weight.cpu(), embed)
    torch.testing.assert_close(pre.markov_w2_weight_.weight.cpu(), head)
    for name in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
        if model_type == "deepseek_v4":
            torch.testing.assert_close(getattr(pre, name + "_").weight.cpu(), weights[f"mtp.2.{name}"])
        else:
            assert not hasattr(pre, name + "_")


@cuda
def test_deepseek_v4_mtp_defers_vocabulary_weights_to_target():
    cfg = dict(model_type="deepseek_v4", n_layer=1, draft_weight_layer_id=40, hidden_size=16, hc_mult=2)
    model = models.get_draft_model_class(cfg, "eagle_with_att")
    pre = model.pre_and_post_weight_class(torch.float32, cfg, Quantcfg(cfg))
    assert pre.wte_weight_ is None and pre.lm_head_weight_ is None


@cuda
@pytest.mark.parametrize("draft_vocab_size", [None, 16])
def test_qwen3_eagle_vocabulary_weights(draft_vocab_size):
    cfg = dict(model_type="qwen3", n_layer=1, hidden_size=8, vocab_size=32)
    if draft_vocab_size is not None:
        cfg.update(draft_vocab_size=draft_vocab_size, target_vocab_size=32, vocab_size=draft_vocab_size)
    model = models.get_draft_model_class(cfg, "eagle3")
    pre = model.pre_and_post_weight_class(torch.float32, cfg, Quantcfg(cfg))
    head = torch.randn(cfg["vocab_size"], 8)
    pre.load_hf_weights({"lm_head.weight": head})
    torch.testing.assert_close(pre.lm_head_weight_.weight.cpu(), head)
    if draft_vocab_size is None:
        embedding = torch.randn(32, 8)
        pre.load_hf_weights({"embed_tokens.weight": embedding})
        torch.testing.assert_close(pre.wte_weight_.weight.cpu(), embedding)
    else:
        assert pre.wte_weight_ is None


@cuda
@pytest.mark.parametrize("rank", [0, 1])
def test_qwen2_and_qwen3_attention_weights(monkeypatch, rank):
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", str(rank))
    cfg = dict(n_layer=1, hidden_size=16, intermediate_size=32, num_attention_heads=4, num_key_value_heads=1)
    quant = Quantcfg(cfg)
    qwen2 = models.Qwen2TpPartModel.transformer_weight_class(0, torch.float32, cfg, quant)
    qwen3 = models.Qwen3TpPartModel.transformer_weight_class(0, torch.float32, cfg, quant)
    prefix = "model.layers.0.self_attn."
    q = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    k, v = q[:4], q[4:8]
    for layer in (qwen2, qwen3):
        layer.load_hf_weights({prefix + "q_proj.weight": q, prefix + "v_proj.weight": v})
        layer.load_hf_weights({prefix + "k_proj.weight": k})
        torch.testing.assert_close(layer.q_proj.mm_param.weight.cpu(), q.chunk(2)[rank])
        # A single KV head is replicated on both TP ranks, including across checkpoint shards.
        torch.testing.assert_close(layer.kv_proj.mm_param.weight.cpu(), torch.cat([k, v]))
    assert qwen2.q_proj.bias_names == [prefix + "q_proj.bias"]
    assert qwen3.q_proj.bias_names is None
    assert qwen3.qk_norm_weight_.q_weight_name == prefix + "q_norm.weight"


@cuda
def test_qwen3_vl_moe_renames_before_splitting_packed_experts(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    model = models.Qwen3VLMOETpPartModel
    cfg = dict(
        n_layer=1,
        hidden_size=16,
        vocab_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=8,
    )
    pre = model.pre_and_post_weight_class(torch.bfloat16, cfg)
    layer = model.transformer_weight_class(0, torch.bfloat16, cfg, Quantcfg(cfg))
    gate_up = torch.arange(2 * 16 * 16, dtype=torch.bfloat16).reshape(2, 16, 16)
    down = torch.arange(2 * 8 * 16, dtype=torch.bfloat16).reshape(2, 8, 16)
    prefix = "model.language_model.layers.0.mlp.experts."
    weights = {prefix + "gate_up_proj": gate_up, prefix + "down_proj": down}
    pre.load_hf_weights(weights)
    layer.load_hf_weights(weights)
    assert layer.experts.verify_load()
    torch.testing.assert_close(layer.experts.w13.weight.cpu(), gate_up.transpose(1, 2))
    torch.testing.assert_close(layer.experts.w2.weight.cpu(), down.transpose(1, 2))


@cuda
@pytest.mark.parametrize("first", ["score.0.weight", "score.0.bias", "score.2.weight"])
def test_qwen2_reward_head_accepts_shards_in_any_order(first):
    cfg = dict(hidden_size=16, vocab_size=32)
    pre = models.Qwen2RewardTpPartModel.pre_and_post_weight_class(torch.float32, cfg)
    weights = {
        "model.embed_tokens.weight": torch.randn(32, 16),
        "model.norm.weight": torch.randn(16),
        "score.0.weight": torch.randn(5, 16),
        "score.0.bias": torch.randn(5),
        "score.2.weight": torch.randn(1, 5),
        "score.2.bias": torch.randn(1),
    }
    pre.load_hf_weights({"score.2.bias": weights["score.2.bias"]})
    with pytest.raises(AssertionError, match="reward head"):
        pre.verify_load()
    pre.load_hf_weights({first: weights[first]})
    pre.load_hf_weights({k: v for k, v in weights.items() if k not in (first, "score.2.bias")})
    pre.verify_load()
    x = torch.randn(2, 16, device="cuda")
    hidden = pre.score_up_weight_.mm(x, use_custom_tensor_mananger=False).relu()
    score = pre.score_down_weight_.mm(hidden, use_custom_tensor_mananger=False)
    expected = torch.nn.functional.linear(x.cpu(), weights["score.0.weight"], weights["score.0.bias"]).relu()
    expected = torch.nn.functional.linear(expected, weights["score.2.weight"], weights["score.2.bias"])
    torch.testing.assert_close(score.cpu(), expected)


@cuda
def test_internlm2_reward_loads_replicated_score_head(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "1")
    cfg = dict(hidden_size=16, vocab_size=32)
    pre = models.Internlm2RewardTpPartModel.pre_and_post_weight_class(torch.float32, cfg)
    weights = {
        "model.tok_embeddings.weight": torch.randn(32, 16),
        "model.norm.weight": torch.randn(16),
        "v_head.weight": torch.randn(1, 16),
    }
    pre.load_hf_weights(weights)
    pre.verify_load()
    torch.testing.assert_close(pre.wte_weight_.weight.cpu(), weights["model.tok_embeddings.weight"][16:])
    torch.testing.assert_close(pre.score_head_.mm_param.weight.cpu(), weights["v_head.weight"])


@cuda
def test_gemma3_tied_head_and_nested_layer_norm():
    model = models.Gemma3TpPartModel
    cfg = dict(
        n_layer=1,
        hidden_size=16,
        vocab_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=12,
        intermediate_size=32,
    )
    pre = model.pre_and_post_weight_class(torch.float32, cfg)
    layer = model.transformer_weight_class(0, torch.float32, cfg, Quantcfg(cfg))
    embedding = torch.randn(32, 16)
    q_norm = torch.randn(12)
    weights = {
        "language_model.model.embed_tokens.weight": embedding,
        "language_model.model.norm.weight": torch.randn(16),
        "language_model.model.layers.0.self_attn.q_norm.weight": q_norm,
    }
    pre.load_hf_weights(weights)
    pre.verify_load()
    layer.load_hf_weights(weights)
    assert pre.wte_weight_.weight.data_ptr() == pre.lm_head_weight_.weight.data_ptr()
    hidden = torch.randn(16, 3, device="cuda")
    torch.testing.assert_close(pre.lm_head_weight_(hidden).cpu(), embedding @ hidden.cpu())
    torch.testing.assert_close(layer.q_norm_weight_.weight.cpu(), q_norm + 1)
