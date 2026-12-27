"""DeepSeek attention, indexer and draft RoPE layouts."""

import math

import pytest
import torch

from lightllm.common.rope.scaling import DefaultRopeConfig, YarnRopeConfig
from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.deepseek3_2.model import Deepseek3_2TpPartModel
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel
from lightllm.models.deepseek_v4_mtp.model import DeepseekV4MTPModel

from .helpers import MLA_CONFIG, make_draft, make_model, same_tables

pytestmark = pytest.mark.usefixtures("cpu_rope")


@pytest.mark.parametrize(
    "rope_scaling", [None, {"type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096}]
)
def test_deepseek2_rotates_its_rope_part_in_gptj_layout(rope_scaling):
    config = {"rope_theta": 10000.0, "max_position_embeddings": 163840, "rope_scaling": rope_scaling}
    model = make_model(Deepseek2TpPartModel, {**MLA_CONFIG, **config}, num_layers=1)

    layer = model.layers_infer[0]
    cfg = layer.rope.config
    assert cfg.head_dim == 64 and cfg.rotary_dim == 64 and not cfg.is_neox_style
    assert isinstance(cfg, YarnRopeConfig if rope_scaling else DefaultRopeConfig)
    assert layer.softmax_scale == pytest.approx(192 ** -0.5)


def test_deepseek3_2_indexer_owns_neox_rope_sharing_main_tables():
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 163840,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 2048,
        "rms_norm_eps": 1e-6,
        "quantization_config": {"weight_block_size": [128, 128], "scale_fmt": "ue8m0"},
    }
    model = make_model(Deepseek3_2TpPartModel, {**MLA_CONFIG, **config}, num_layers=2)

    attn_rope = model.layers_infer[0].rope
    idx_rope = model.layers_infer[0].indexer.rope
    assert not attn_rope.config.is_neox_style and idx_rope.config.is_neox_style
    assert same_tables(idx_rope, model.layers_infer[1].indexer.rope)
    assert same_tables(idx_rope, attn_rope)


def test_deepseek_v4_and_v41_wire_sliding_compress_and_draft_ropes_via_cache():
    yarn = dict(factor=16, original_max_position_embeddings=65536, beta_fast=32, beta_slow=1)
    config = {
        "qk_rope_head_dim": 64,
        "head_dim": 512,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "o_groups": 1,
        "num_hash_layers": 0,
        "vocab_size": 128,
        "num_experts_per_tok": 1,
        "routed_scaling_factor": 1.0,
        "swiglu_limit": 7.0,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_topk": 512,
        "rms_norm_eps": 1e-6,
        "compress_ratios": [0, 4, 128],
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "max_position_embeddings": 256,
        "rope_scaling": dict(yarn, type="yarn"),
    }
    v4 = make_model(DeepseekV4TpPartModel, config, num_layers=3)

    sliding, compress = v4.layers_infer[0].rope, v4.layers_infer[1].rope
    for rope in (sliding, compress):
        assert rope.config.max_position == config["max_position_embeddings"]
        assert rope.config.rotary_dim == config["qk_rope_head_dim"]
        assert rope.cos_cached.dtype == rope.sin_cached.dtype == torch.float32
        assert rope.cos_cached.is_contiguous() and rope.sin_cached.is_contiguous()
    assert isinstance(sliding.config, DefaultRopeConfig)
    assert isinstance(compress.config, YarnRopeConfig)
    assert sliding.config.base == config["rope_theta"]
    assert compress.config.base == config["compress_rope_theta"]
    assert sliding.config.factor == 1.0
    assert compress.config.factor == config["rope_scaling"]["factor"]
    assert compress.config.attention_factor == 1.0
    assert not sliding.config.is_neox_style and not compress.config.is_neox_style
    assert same_tables(v4.layers_infer[2].rope, compress)
    assert v4.layers_infer[1].compressor.rope is compress
    assert v4.layers_infer[1].index_infer.rope is compress
    assert v4.layers_infer[1].index_infer.indexer_compressor.rope is compress
    assert v4.layers_infer[0].compressor.rope is None and v4.layers_infer[0].index_infer.rope is None

    for draft_cls in (DeepseekV4MTPModel, DeepseekV4DSparkModel):
        draft = make_draft(v4, model_class=draft_cls, config=dict(config, draft_layer_start_id=3), start_layer_index=3)
        assert same_tables(draft.layers_infer[0].rope, sliding)

    v41_config = {
        **config,
        "rope_scaling": dict(yarn, rope_type="yarn"),
        "compress_ratios": [0, 2, 1],
        "index_source_layer_ids": [1, 2],
        "kv_source_layer_ids": [1, 2],
        "engram_layer_ids": [],
        "candidate_source_layer_id": 1,
        "candidate_topk_blocks": 64,
    }
    v41 = make_model(DeepseekV41TpPartModel, v41_config, num_layers=3)
    assert same_tables(v41.layers_infer[0].rope, sliding)
    assert v41.layers_infer[0].index_infer.rope is None
    for layer in v41.layers_infer[1:]:
        assert same_tables(layer.rope, compress)
        assert layer.index_infer.rope is layer.rope


@pytest.mark.parametrize("attention_factor", [1.0, 1.5])
def test_deepseek2_yarn_softmax_scale_matches_rope_config(runtime_start_args, attention_factor):
    from lightllm.models.deepseek2.layer_infer.transformer_layer_infer import Deepseek2TransformerLayerInfer

    base_net = dict(
        MLA_CONFIG,
        num_attention_heads=16,
        num_key_value_heads=16,
        hidden_size=1024,
        rms_norm_eps=1e-6,
        max_seq_length=128,
        rope_theta=10000.0,
        max_position_embeddings=2560,
        original_max_position_embeddings=64,
    )
    base_scale = 192 ** -0.5

    # Transformers v5 stores both multipliers in rope_parameters.
    v5_layer = Deepseek2TransformerLayerInfer(
        0,
        {
            **base_net,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 40.0,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
            },
        },
    )
    assert v5_layer.softmax_scale == pytest.approx(base_scale * (1.0 + 0.1 * 0.707 * math.log(40.0)) ** 2)

    # Infer the factor from the two context lengths.
    derived_layer = Deepseek2TransformerLayerInfer(
        0,
        {**base_net, "rope_scaling": {"type": "yarn", "mscale": 1.0, "mscale_all_dim": 1.0}},
    )
    assert derived_layer.softmax_scale == pytest.approx(base_scale * (1.0 + 0.1 * math.log(40.0)) ** 2)

    # An explicit rotary multiplier must preserve the full QK score scale.
    explicit_af_layer = Deepseek2TransformerLayerInfer(
        0,
        {
            **base_net,
            "rope_scaling": {
                "type": "yarn",
                "factor": 40.0,
                "mscale_all_dim": 1.0,
                "mscale": 1.0,
                "attention_factor": attention_factor,
            },
        },
    )
    assert explicit_af_layer.softmax_scale == pytest.approx(derived_layer.softmax_scale)
