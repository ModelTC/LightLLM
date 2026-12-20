from unittest.mock import Mock

import pytest

from lightllm.utils import config_utils


def test_hybrid_attention_is_cached_per_model_path(monkeypatch):
    read_config = Mock(side_effect=[{"model_type": "llama"}, {"model_type": "deepseek_v4"}])
    monkeypatch.setattr(config_utils, "get_config_json", read_config)
    monkeypatch.setattr(config_utils, "is_linear_att_mixed_model", lambda _: False)
    config_utils.is_hybrid_att_model.cache_clear()
    try:
        for _ in range(2):
            assert not config_utils.is_hybrid_att_model("model-a")
            assert config_utils.is_hybrid_att_model("model-b")
        assert read_config.call_count == 2
    finally:
        config_utils.is_hybrid_att_model.cache_clear()


@pytest.fixture
def fake_config(monkeypatch):
    def install(cfg_json):
        monkeypatch.setattr(config_utils, "get_config_json", lambda model_path: cfg_json)
        return "dummy/model/dir"

    return install


def test_get_keyvalue_reads_top_level_key(fake_config):
    model_path = fake_config({"model_type": "llama", "hidden_size": 4096})

    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 4096


def test_get_keyvalue_does_not_crash_when_thinker_config_lacks_text_config(fake_config):
    cfg = {"model_type": "qwen3_omni_moe", "hidden_size": 4096, "thinker_config": {"model_type": "text"}}
    model_path = fake_config(cfg)

    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 4096


def test_get_keyvalue_keeps_top_level_value_when_thinker_text_config_lacks_key(fake_config):
    cfg = {
        "model_type": "qwen3_omni_moe",
        "hidden_size": 4096,
        "thinker_config": {"text_config": {"model_type": "text"}},
    }
    model_path = fake_config(cfg)

    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 4096


def test_get_keyvalue_prefers_thinker_text_config_value_when_present(fake_config):
    cfg = {
        "model_type": "qwen3_omni_moe",
        "hidden_size": 4096,
        "thinker_config": {"text_config": {"hidden_size": 2048}},
    }
    model_path = fake_config(cfg)

    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 2048


def test_get_keyvalue_returns_none_when_key_missing_everywhere(fake_config):
    model_path = fake_config({"model_type": "llama", "hidden_size": 4096})

    assert config_utils._get_config_llm_keyvalue(model_path, ["head_dim"]) is None


def test_get_keyvalue_handles_none_text_config(fake_config):
    model_path = fake_config({"model_type": "llama", "text_config": None})

    assert config_utils._get_config_llm_keyvalue(model_path, ["head_dim"]) is None


def test_get_keyvalue_falls_back_to_nested_when_top_level_is_none(fake_config):
    model_path = fake_config({"hidden_size": None, "text_config": {"hidden_size": 4096}})
    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 4096

    model_path = fake_config({"hidden_size": None, "llm_config": {"hidden_size": 2048}})
    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 2048


def test_get_keyvalue_does_not_overwrite_with_none_from_thinker_text_config(fake_config):
    cfg = {
        "model_type": "qwen3_omni_moe",
        "hidden_size": 4096,
        "thinker_config": {"text_config": {"hidden_size": None}},
    }
    model_path = fake_config(cfg)

    assert config_utils._get_config_llm_keyvalue(model_path, ["hidden_size"]) == 4096


@pytest.mark.parametrize(
    "cfg",
    [
        {"vocab_size": 152064, "text_config": None},
        {"vocab_size": 152064, "text_config": {"model_type": "text"}},
        {"vocab_size": 152064, "llm_config": {"model_type": "text"}},
        {"vocab_size": 152064, "thinker_config": None},
        {"vocab_size": 152064, "thinker_config": {"text_config": {"model_type": "text"}}},
    ],
)
def test_get_vocab_size_falls_back_when_nested_config_is_none_or_missing_key(fake_config, cfg):
    model_path = fake_config(cfg)

    assert config_utils.get_vocab_size(model_path) == 152064


def test_get_vocab_size_prefers_nested_configs_when_present(fake_config):
    assert config_utils.get_vocab_size(fake_config({"vocab_size": 100, "text_config": {"vocab_size": 200}})) == 200
    assert (
        config_utils.get_vocab_size(
            fake_config({"vocab_size": 100, "thinker_config": {"text_config": {"vocab_size": 300}}})
        )
        == 300
    )


def test_get_model_type_handles_none_text_config(fake_config, monkeypatch):
    errors = []
    monkeypatch.setattr(config_utils.logger, "error", lambda msg: errors.append(msg))
    model_path = fake_config({"text_config": None})

    assert config_utils.get_model_type(model_path) is None
    assert errors == []
