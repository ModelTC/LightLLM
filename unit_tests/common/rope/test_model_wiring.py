"""How TransformerLayerInfer subclasses and get_rope wire ``layer.rope`` (CPU-only)."""
import pytest
import torch

from lightllm.common.rope import MRope, MultiAxisRope, Rope, get_rope
from lightllm.models.bloom.model import BloomTpPartModel
from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.deepseek3_2.layer_infer.transformer_layer_infer import NsaInfer
from lightllm.models.deepseek3_2.model import Deepseek3_2TpPartModel
from lightllm.models.deepseek_v4.layer_infer.compressor import CompressorInfer
from lightllm.models.deepseek_v4.layer_infer.indexer import DeepseekV4IndexInfer
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v41.layer_infer.indexer import DeepseekV41IndexInfer
from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel
from lightllm.models.deepseek_v4_mtp.model import DeepseekV4MTPModel
from lightllm.models.gemma3.model import Gemma3TpPartModel
from lightllm.models.gemma4.model import Gemma4TpPartModel
from lightllm.models.glm4_moe_lite.model import Glm4MoeLiteTpPartModel
from lightllm.models.glm5_next.model import Glm5NextTpPartModel
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.mistral.model import MistralTpPartModel
from lightllm.models.mistral_mtp.model import MistralMTPModel
from lightllm.models.neo_chat.model import NeoTpPartModel
from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel
from lightllm.models.qwen3_5_dflash.model import Qwen3_5DFlashModel
from lightllm.models.qwen3_5_dspark.model import Qwen3_5DSparkModel
from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel
from lightllm.models.qwen3_dflash2.model import Qwen3DFlash2Model
from lightllm.models.qwen3_eagle.model import Qwen3EagleModel
from lightllm.models.qwen3_vl.model import Qwen3VLTpPartModel
from lightllm.models.qwen3next.model import Qwen3NextTpPartModel
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe_mtp.model import Qwen4MoeMTPModel


def _layer(layer_cls, layer_num, config, head_dim=64, **fields):
    layer = layer_cls.__new__(layer_cls)
    layer.layer_num_ = layer_num
    layer.network_config_ = config
    layer.head_dim_ = head_dim
    layer.rope = None
    for name, value in fields.items():
        setattr(layer, name, value)
    return layer


def _model(model_class, config, num_layers=3, layer_fields=None, head_dim=64, **attrs):
    model = model_class.__new__(model_class)
    model.config = config
    model.head_dim_ = head_dim
    model.max_seq_length = 128
    model.data_type = torch.float32
    model.is_mtp_draft_model = False
    layer_cls = model_class.transformer_layer_infer_class
    model.layers_infer = [
        _layer(layer_cls, i, config, head_dim=head_dim, **(layer_fields(i) if layer_fields else {}))
        for i in range(num_layers)
    ]
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def _draft(main_model, model_class=LlamaTpPartModel, config=None, num_layers=1, **attrs):
    draft = _model(model_class, main_model.config if config is None else config, num_layers=num_layers, **attrs)
    draft.is_mtp_draft_model = True
    draft.main_model = main_model
    return draft


def _same_tables(a: Rope, b: Rope) -> bool:
    return a.cos_cached is b.cos_cached and a.sin_cached is b.sin_cached


def test_layers_of_one_type_share_one_table():
    model = _model(LlamaTpPartModel, {"rope_theta": 10000.0, "max_position_embeddings": 64})

    model._init_rope(device="cpu")

    rope = model.layers_infer[0].rope
    assert all(_same_tables(layer.rope, rope) for layer in model.layers_infer)
    assert rope.config.max_position == 128 and rope.cos_cached.shape == (128, 32)


def test_layer_types_select_the_rope_of_each_type():
    config = {
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 8.0},
        },
    }
    model = _model(LlamaTpPartModel, config)

    model._init_rope(device="cpu")

    sliding, full = model.layers_infer[0].rope, model.layers_infer[1].rope
    assert sliding.config.base == 10000.0 and full.config.base == 1000000.0 and full.config.scaling_type == "linear"
    assert _same_tables(model.layers_infer[2].rope, sliding)
    assert not _same_tables(sliding, full)


def test_get_rope_shares_tables_across_calls_and_classes():
    cfg = {"rope_theta": 123456.0, "rope_scaling": {"type": "mrope", "mrope_section": [8, 8, 16]}}
    r1 = get_rope(cfg, head_dim=64, max_position=32, dtype=torch.float32, device="cpu")
    r2 = get_rope(cfg, head_dim=64, max_position=32, dtype=torch.float32, device="cpu")
    m1 = get_rope(cfg, head_dim=64, max_position=32, dtype=torch.float32, device="cpu", rope_cls=MRope)
    assert _same_tables(r1, r2) and _same_tables(r1, m1)
    assert type(r1) is Rope and type(m1) is MRope


@pytest.mark.parametrize("model_class", [BloomTpPartModel, Glm5NextTpPartModel])
def test_models_without_rope_bind_none(model_class):
    model = _model(model_class, {"rope_theta": 10000.0})

    model._init_rope()

    assert all(layer.rope is None for layer in model.layers_infer)


@pytest.mark.parametrize(
    "main_class,draft_class",
    [(LlamaTpPartModel, LlamaTpPartModel), (MistralTpPartModel, MistralMTPModel)],
)
def test_draft_model_with_matching_config_shares_target_rope_via_cache(main_class, draft_class):
    main = _model(main_class, {"rope_theta": 10000.0})
    main._init_rope(device="cpu")
    draft = _draft(main, model_class=draft_class)

    draft._init_rope(device="cpu")

    assert _same_tables(draft.layers_infer[0].rope, main.layers_infer[0].rope)


@pytest.mark.parametrize("draft_class", [LlamaTpPartModel, Qwen3EagleModel])
def test_1d_draft_model_reuses_mrope_target_tables_via_cache(draft_class):
    vl_config = {
        "rope_theta": 1000000.0,
        "rope_scaling": {"rope_type": "mrope", "mrope_section": [16, 8, 8]},
    }
    main = _model(Qwen3VLTpPartModel, vl_config)
    main._init_rope(device="cpu")
    draft = _draft(main, model_class=draft_class, config={"rope_theta": 1000000.0})

    draft._init_rope(device="cpu")

    rope, main_rope = draft.layers_infer[0].rope, main.layers_infer[0].rope
    assert type(main_rope) is MRope and type(rope) is Rope
    assert rope.cos_cached is main_rope.cos_cached and rope.sin_cached is main_rope.sin_cached


@pytest.mark.parametrize("draft_class", [Qwen3_5DFlashModel, Qwen3_5DSparkModel, Qwen3DFlash2Model])
def test_draft_model_with_different_config_builds_its_own_rope(draft_class):
    main = _model(LlamaTpPartModel, {"rope_theta": 10000.0})
    main._init_rope(device="cpu")
    draft_config = {
        "rope_theta": 500000.0,
        "partial_rotary_factor": 0.5,
        # Intentionally shorter than draft layer_num_ to verify drafts don't index out of bounds.
        "layer_types": ["linear_attention", "full_attention"],
    }
    draft = _draft(
        main,
        model_class=draft_class,
        config=draft_config,
        layer_fields=lambda i: {"layer_num_": 64 + i},
    )

    draft._init_rope(device="cpu")

    rope = draft.layers_infer[0].rope
    assert not _same_tables(rope, main.layers_infer[0].rope)
    assert type(rope) is Rope and rope.config.base == 500000.0 and rope.config.rotary_dim == 32


def test_qwen3next_linear_attention_layers_have_no_rope():
    config = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
    model = _model(
        Qwen3NextTpPartModel,
        config,
        num_layers=4,
        layer_fields=lambda i: {"is_linear_attention_layer": (i + 1) % 4 != 0},
        head_dim=256,
    )

    model._init_rope(device="cpu")

    assert [layer.rope is None for layer in model.layers_infer] == [True, True, True, False]
    assert model.layers_infer[3].rope.config.rotary_dim == 64


@pytest.mark.parametrize(
    "main_class,mtp_class",
    [(Qwen3_5TpPartModel, Qwen3_5MTPModel), (Qwen4MoeTpPartModel, Qwen4MoeMTPModel)],
)
def test_qwen35_uses_interleaved_mrope_and_mtp_shares_it(main_class, mtp_class):
    config = {
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "layer_types": ["linear_attention", "full_attention"],
    }
    main = _model(
        main_class,
        config,
        num_layers=2,
        layer_fields=lambda i: {"is_linear_attention_layer": i == 0},
        head_dim=256,
    )

    main._init_rope(device="cpu")

    assert main.layers_infer[0].rope is None
    full = main.layers_infer[1].rope
    assert type(full) is MRope
    assert full.config.rotary_dim == 64 and full.config.mrope_section == (11, 11, 10) and full.config.mrope_interleaved

    mtp = _draft(
        main,
        model_class=mtp_class,
        config={**config, "layer_types": ["full_attention"]},
        layer_fields=lambda i: {"is_linear_attention_layer": False},
        head_dim=256,
    )
    mtp._init_rope(device="cpu")
    assert type(mtp.layers_infer[0].rope) is MRope and _same_tables(mtp.layers_infer[0].rope, full)


def test_gemma3_global_layers_use_full_attention_rope():
    config = {
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
    }
    model = _model(
        Gemma3TpPartModel,
        config,
        num_layers=6,
        head_dim=256,
        layer_fields=lambda i: {"sliding_window_pattern": 6},
    )

    model._init_rope(device="cpu")

    sliding, full = model.layers_infer[0].rope, model.layers_infer[5].rope
    assert sliding.config.base == 10000.0 and sliding.config.scaling_type == "default" and sliding.config.head_dim == 256
    assert full.config.base == 1000000.0 and full.config.scaling_type == "linear"
    assert all(_same_tables(layer.rope, sliding) for layer in model.layers_infer[:5])
    assert not _same_tables(sliding, full)


def test_gemma4_uses_per_layer_head_dims_and_capped_max_position():
    config = {
        "head_dim": 256,
        "global_head_dim": 512,
        "max_position_embeddings": 262144,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        },
    }
    model = _model(
        Gemma4TpPartModel,
        config,
        num_layers=2,
        max_seq_length=4096,
        layer_fields=lambda i: {"is_sliding": i == 0, "head_dim_": 256 if i == 0 else 512},
    )

    model._init_rope(device="cpu")

    sliding, full = model.layers_infer[0].rope, model.layers_infer[1].rope
    assert sliding.config.head_dim == 256 and sliding.config.rotary_dim == 256
    assert full.config.head_dim == 512 and full.config.rotary_dim == 512
    assert full.config.scaling_type == "proportional"
    assert sliding.config.max_position == 16384 and full.config.max_position == 16384


@pytest.mark.parametrize(
    "rope_scaling", [None, {"type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096}]
)
def test_deepseek2_rotates_its_rope_part_in_gptj_layout(rope_scaling):
    config = {"rope_theta": 10000.0, "max_position_embeddings": 163840, "rope_scaling": rope_scaling}
    model = _model(
        Deepseek2TpPartModel,
        config,
        num_layers=1,
        head_dim=192,
        layer_fields=lambda i: {"qk_rope_head_dim": 64},
    )

    model._init_rope(device="cpu")

    cfg = model.layers_infer[0].rope.config
    assert cfg.head_dim == 64 and cfg.rotary_dim == 64 and not cfg.is_neox_style
    assert cfg.scaling_type == ("yarn" if rope_scaling else "default")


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
    model = _model(
        Deepseek3_2TpPartModel,
        config,
        num_layers=2,
        head_dim=192,
        layer_fields=lambda i: {
            "qk_rope_head_dim": 64,
            "indexer": NsaInfer(layer_idx=i, network_config=config, tp_world_size=1),
        },
    )

    model._init_rope(device="cpu")

    attn_rope = model.layers_infer[0].rope
    idx_rope = model.layers_infer[0].indexer.rope
    assert not attn_rope.config.is_neox_style and idx_rope.config.is_neox_style
    assert _same_tables(idx_rope, model.layers_infer[1].indexer.rope)
    assert _same_tables(idx_rope, attn_rope)


def test_deepseek_v4_and_v41_wire_sliding_compress_and_draft_ropes_via_cache():
    config = {
        "qk_rope_head_dim": 64,
        "head_dim": 512,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_topk": 512,
        "rms_norm_eps": 1e-6,
        "compress_ratios": [0, 4, 128],
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "max_position_embeddings": 256,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    }
    v4 = _model(
        DeepseekV4TpPartModel,
        config,
        num_layers=3,
        head_dim=512,
        layer_fields=lambda i: {
            "compress_ratio": config["compress_ratios"][i],
            "compressor": CompressorInfer(i, config, tp_world_size=1),
            "index_infer": DeepseekV4IndexInfer(i, config, tp_world_size=1),
        },
    )
    v4._init_rope(device="cpu")

    sliding, compress = v4.layers_infer[0].rope, v4.layers_infer[1].rope
    assert sliding.freqs_cis.dtype == torch.complex64 and compress.freqs_cis.dtype == torch.complex64
    assert sliding.cos_cached.data_ptr() == sliding.freqs_cis.real.data_ptr()
    assert sliding.config.scaling_type == "default" and compress.config.scaling_type == "yarn"
    assert v4.layers_infer[2].rope.freqs_cis is compress.freqs_cis
    assert v4.layers_infer[1].compressor.rope.freqs_cis is compress.freqs_cis
    assert v4.layers_infer[1].index_infer.rope.freqs_cis is compress.freqs_cis
    assert v4.layers_infer[1].index_infer.indexer_compressor.rope.freqs_cis is compress.freqs_cis
    assert v4.layers_infer[0].compressor.rope is None and v4.layers_infer[0].index_infer.rope is None

    for draft_cls in (DeepseekV4MTPModel, DeepseekV4DSparkModel):
        draft = _draft(
            v4,
            model_class=draft_cls,
            config=config,
            num_layers=1,
            head_dim=512,
            layer_fields=lambda i: {"compress_ratio": 0, "compressor": None, "index_infer": None},
        )
        draft._init_rope(device="cpu")
        assert draft.layers_infer[0].rope.freqs_cis is sliding.freqs_cis

    v41_config = {
        **config,
        "compress_ratios": [0, 2],
        "index_source_layer_ids": [1],
        "candidate_source_layer_id": 1,
        "candidate_topk_blocks": 64,
    }
    v41 = _model(
        DeepseekV41TpPartModel,
        v41_config,
        num_layers=2,
        head_dim=512,
        layer_fields=lambda i: {
            "compress_ratio": v41_config["compress_ratios"][i],
            "index_infer": DeepseekV41IndexInfer(i, v41_config),
        },
    )
    v41._init_rope(device="cpu")
    assert v41.layers_infer[0].rope.freqs_cis is sliding.freqs_cis
    assert v41.layers_infer[1].rope.freqs_cis is compress.freqs_cis
    assert v41.layers_infer[1].index_infer.rope.freqs_cis is compress.freqs_cis
    assert v41.layers_infer[0].index_infer.rope is None


@pytest.mark.parametrize(
    "config,expected_base",
    [
        ({}, 1000000.0),
        ({"rope_theta": 500000.0}, 500000.0),
        ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, 10000.0),
    ],
)
def test_glm4_moe_lite_unscaled_rope_defaults_to_theta_1e6(config, expected_base):
    normalized = Glm4MoeLiteTpPartModel.normalize_model_config(
        {"num_hidden_layers": 1, "hidden_size": 1024, "num_attention_heads": 4, **config}
    )
    model = _model(
        Glm4MoeLiteTpPartModel,
        normalized,
        num_layers=1,
        head_dim=256,
        layer_fields=lambda i: {"qk_rope_head_dim": 64},
    )

    model._init_rope(device="cpu")

    cfg = model.layers_infer[0].rope.config
    assert cfg.base == expected_base and cfg.rotary_dim == 64 and not cfg.is_neox_style


def test_neo_chat_builds_multi_axis_rope_with_shared_spatial_table():
    config = {"rope_theta": 1000000.0, "rope_theta_hw": 10000.0}
    model = _model(NeoTpPartModel, config, num_layers=2, head_dim=128)

    model._init_rope(device="cpu")

    rope0, rope1 = model.layers_infer[0].rope, model.layers_infer[1].rope
    assert type(rope0) is MultiAxisRope and rope0.head_dim == 128
    assert len(rope0.axes) == 3
    temporal, h_rope, w_rope = rope0.axes
    assert temporal.config.head_dim == 64 and temporal.config.base == 1000000.0
    assert h_rope is w_rope
    assert h_rope.config.head_dim == 32 and h_rope.config.base == 10000.0
    assert _same_tables(rope1.axes[0], temporal) and _same_tables(rope1.axes[1], h_rope)
