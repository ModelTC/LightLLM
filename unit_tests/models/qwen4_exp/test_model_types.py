import json

import pytest

from lightllm.models.builtin import DraftModelRegistry, ModelRegistry
from lightllm.utils import config_utils


def release_config():
    layers = 40
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": layers,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "full_attention_interval": 4,
            "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(layers)],
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "split_ngram_parts": 128,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        },
        "vision_config": {"model_type": "qwen4_moe_vision", "out_hidden_size": 2048},
    }


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(release_config()))
    for name in ("has_vision_module", "is_linear_att_mixed_model"):
        getattr(config_utils, name).cache_clear()
    yield str(tmp_path)
    for name in ("has_vision_module", "is_linear_att_mixed_model"):
        getattr(config_utils, name).cache_clear()


@pytest.mark.parametrize(
    "released,existing,multimodal",
    [("qwen4_moe", "qwen4_exp", True), ("qwen4_moe_text", "qwen4_exp_text", False)],
)
def test_release_model_types_select_qwen4_exp(released, existing, multimodal):
    selected = ModelRegistry.get_model_config({"model_type": released})
    assert selected.model_class == ModelRegistry.get_model_config({"model_type": existing}).model_class
    assert selected.is_multimodal is multimodal
    assert (
        DraftModelRegistry._registry[(released, "eagle_with_att")]
        == DraftModelRegistry._registry[(existing, "eagle_with_att")]
    )


def test_release_config_server_defaults(model_dir):
    assert config_utils.get_model_type(model_dir) == "qwen4_moe"
    assert config_utils.has_vision_module(model_dir)
    assert config_utils.is_linear_att_mixed_model(model_dir)
    assert config_utils.get_tool_call_parser_for_model(model_dir) == "qwen3_coder"
    assert config_utils.get_reasoning_parser_for_model(model_dir) == "qwen3"


def test_eos_ids_keep_generation_config_when_tokenizer_needs_remote_code(model_dir, tmp_path):
    config = release_config()
    config["text_config"]["eos_token_id"] = 248044
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044]}))
    assert sorted(config_utils.get_eos_token_ids(model_dir)) == [248044, 248046]


def test_release_config_normalizes():
    from lightllm.models.qwen4_exp.model import Qwen4ExpTpPartModel

    checkpoint = release_config()
    config = Qwen4ExpTpPartModel.normalize_model_config(checkpoint)
    assert config["split_ngram_parts"] == 128
    assert config["rope_theta"] == 10000000
    assert config["partial_rotary_factor"] == 0.25
    assert config["image_token_id"] == checkpoint["image_token_id"]
    assert config["layer_types"] == checkpoint["text_config"]["layer_types"]
