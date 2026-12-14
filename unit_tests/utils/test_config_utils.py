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
