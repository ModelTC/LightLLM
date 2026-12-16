"""模型启动和 CPU cache 必须使用同一份有效配置。"""

from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel import TpPartBaseModel
from lightllm.models.glm4_moe_lite_mtp.model import Glm4MoeLiteMTPModel
from lightllm.models.glm5_next_mtp.model import Glm5NextMTPModel
from lightllm.models.qwen3_5_dflash.model import Qwen3_5DFlashModel
from lightllm.models.qwen3_5_dspark.model import Qwen3_5DSparkModel
from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel
from lightllm.models.qwen3_dflash2.model import Qwen3DFlash2Model
from lightllm.server.core.objs.start_args_type import StartArgs


@pytest.mark.parametrize("model_class", [Qwen3DFlash2Model, Qwen3_5DFlashModel, Qwen3_5DSparkModel])
@pytest.mark.parametrize("nested", [False, True])
def test_dflash_runtime_and_cpu_state_use_overridden_config(
    model_class: type[TpPartBaseModel],
    tmp_path: Path,
    nested: bool,
) -> None:
    text_config = {
        "num_hidden_layers": 32,
        "n_layer": 32,
        "num_attention_heads": 8,
        "n_head": 8,
        "hidden_size": 1024,
        "num_key_value_heads": 4,
        "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5},
        "dflash_config": {"num_hidden_layers": 4, "num_attention_heads": 4, "hidden_size": 512},
    }
    raw_config = {"text_config": text_config} if nested else text_config
    original = deepcopy(raw_config)
    (tmp_path / "config.json").write_text(json.dumps(raw_config))

    # CPU 服务只调用类接口；模型启动从同一文件走真实 _init_config 调用链。
    cpu_config = model_class.normalize_model_config(raw_config)
    model = model_class.__new__(model_class)
    model.weight_dir_ = str(tmp_path)
    model.finetune_config = None
    model.max_seq_length, model.batch_max_tokens = 1024, 2048
    model._init_config()
    assert model.config == {**cpu_config, "max_seq_length": 2048}
    assert cpu_config["num_hidden_layers"] == cpu_config["n_layer"] == 4
    assert cpu_config["num_attention_heads"] == cpu_config["n_head"] == 4
    assert cpu_config["hidden_size"] == cpu_config["n_embd"] == cpu_config["n_embed"] == 512
    assert model_class.normalize_model_config(cpu_config) == cpu_config
    assert raw_config == original

    args = StartArgs(data_type="bfloat16", llm_kv_type="None", page_size=4)
    (state,) = model_class.create_full_att_states(
        model_config=cpu_config,
        args=args,
        model_logical_layer_ids=tuple(range(cpu_config["num_hidden_layers"])),
    )
    assert state.config.logical_layer_groups == ((0,), (1,), (2,), (3,))
    assert state.config.head_dim == 128


@pytest.mark.parametrize("model_class", [Glm4MoeLiteMTPModel, Glm5NextMTPModel, Qwen3_5MTPModel])
def test_native_mtp_runtime_matches_normalized_config(
    model_class: type[TpPartBaseModel],
    tmp_path: Path,
) -> None:
    text_config = {
        "num_hidden_layers": 32,
        "num_nextn_predict_layers": 1,
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "full_attention_interval": 4,
        "mhc": True,
        "scoring_func": "sigmoid",
    }
    original = deepcopy(text_config)
    raw_config = {"text_config": text_config, "vision_config": {}}
    (tmp_path / "config.json").write_text(json.dumps(raw_config))
    config = model_class.normalize_model_config(raw_config)
    model = model_class.__new__(model_class)
    model.weight_dir_ = str(tmp_path)
    model.finetune_config = None
    model.tp_world_size_ = 1
    model.main_model = SimpleNamespace(config=text_config)
    model.max_seq_length, model.batch_max_tokens = 1024, None
    model._init_config()

    assert model.config == {**config, "max_seq_length": 1024}
    assert config["num_hidden_layers"] == config["n_layer"] == 1
    assert model_class.normalize_model_config(config) == config
    assert text_config == original
    if model_class is Qwen3_5MTPModel:
        assert config["full_attention_interval"] == 1
    else:
        assert config["mtp_checkpoint_layer_start"] == 32


@pytest.mark.parametrize(
    "model_class,start,count",
    [(Glm4MoeLiteMTPModel, 47, 1), (Glm4MoeLiteMTPModel, 47, 2), (Glm5NextMTPModel, 45, 1)],
)
def test_glm_mtp_quantization_uses_checkpoint_layer_ids(
    model_class: type[TpPartBaseModel], start: int, count: int, tmp_path: Path
) -> None:
    model = model_class.__new__(model_class)
    model.config = model_class.normalize_model_config(
        {"num_hidden_layers": start, "num_nextn_predict_layers": count, "expert_dtype": "fp8"}
    )
    model.quant_type = "none"
    model.quant_cfg_path = None
    model.expert_dtype = None
    model._init_quant()

    fp8 = "fp8w8a8-b128-deepgemm"
    for layer in range(start, start + count):
        assert model.quant_cfg.get_quant_type(layer, "fused_moe") == fp8
    assert model.quant_cfg.get_quant_type(start + count, "fused_moe") == "none"

    model.quant_cfg_path = tmp_path / "quant.yaml"
    model.quant_cfg_path.write_text(
        "quant_type: none\nmix_bits:\n"
        f"  - {{name: fused_moe, layer_nums: [{start}], quant_type: none}}\n"
        f"  - {{name: q_b_proj, quant_type: {fp8}}}\n"
    )
    model._init_quant()
    assert model.quant_cfg.get_quant_type(start, "fused_moe") == "none"
    assert model.quant_cfg.get_quant_type(start, "q_b_proj") == fp8
    model.expert_dtype = "fp8"
    model._init_quant()
    assert model.quant_cfg.get_quant_type(start, "fused_moe") == fp8
    assert model.config["n_layer"] == model.config["num_hidden_layers"] == count


@pytest.mark.parametrize("model_class", [Glm4MoeLiteMTPModel, Glm5NextMTPModel])
def test_native_mtp_weights_keep_checkpoint_layer_start(
    model_class: type[TpPartBaseModel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = model_class.normalize_model_config(
        {
            "num_hidden_layers": 32,
            "num_nextn_predict_layers": 1,
            "hidden_size": 1024,
        }
    )
    module = importlib.import_module(model_class.pre_and_post_weight_class.__module__)
    names = []

    def init_base(self: object, data_type: torch.dtype, network_config: dict[str, object]) -> None:
        self.data_type_ = data_type

    def record_weight(**kwargs: object) -> SimpleNamespace:
        names.append(kwargs.get("weight_names", kwargs.get("weight_name")))
        return SimpleNamespace()

    monkeypatch.setattr(module.PreAndPostLayerWeight, "__init__", init_base)
    monkeypatch.setattr(module, "ROWMMWeight", record_weight)
    monkeypatch.setattr(module, "RMSNormWeight", record_weight)
    quant_cfg = SimpleNamespace(get_quant_method=lambda layer, name: None)
    pre_post_weight = model_class.pre_and_post_weight_class(
        data_type=torch.bfloat16,
        network_config=config,
        quant_cfg=quant_cfg,
    )
    assert len(names) == 4
    assert all(name.startswith("model.layers.32.") for name in names)

    model = model_class.__new__(model_class)
    model.config = config
    model.data_type = torch.bfloat16
    model.quant_cfg = quant_cfg
    model.main_model = SimpleNamespace(
        pre_post_weight=SimpleNamespace(
            wte_weight_=object(),
            lm_head_weight_=object(),
            final_norm_weight_=object(),
        )
    )
    model.pre_and_post_weight_class = lambda *args, **kwargs: pre_post_weight
    layers = []

    def record_layer(
        layer_num: int,
        data_type: torch.dtype,
        network_config: dict[str, object],
        quant_cfg: object,
    ) -> object:
        layers.append(layer_num)
        return SimpleNamespace(verify_load=lambda: None)

    model.transformer_weight_class = record_layer
    if model_class is Glm4MoeLiteMTPModel:
        model.weight_dir_ = "unused"
        model.weight_dict = None
        pre_post_weight.verify_load = lambda: None
        monkeypatch.setattr(importlib.import_module(model_class.__module__), "load_hf_weights", lambda *a, **kw: None)
    model._init_weights()
    assert layers == [32]


@pytest.mark.parametrize(
    "model_type,text_model_type,wrapper",
    [
        ("internvl_chat", kind, "llm_config")
        for kind in ("phi3", "internlm2", "llama", "qwen2", "deepseek_v2", "qwen3", "qwen3_moe")
    ]
    + [
        ("neo_chat", "qwen3", "llm_config"),
        ("neo_chat", "qwen3_moe", "llm_config"),
        ("qwen3_omni_moe", "qwen3_moe", "thinker_config"),
        ("qwen3_vl", "qwen3", "text_config"),
        ("llama", "llama", None),
    ],
)
def test_multimodal_cpu_layout_matches_runtime(model_type, text_model_type, wrapper, tmp_path, monkeypatch):
    from dataclasses import asdict
    from lightllm.common.attention.state import AttentionStateManager
    from lightllm.models import get_model_class
    from lightllm.utils.cpu_cache_layout import build_cpu_cache_layouts
    from lightllm.utils.envs_utils import get_env_start_args
    from lightllm.utils.llm_utils import get_llm_model_class

    text = dict(
        model_type=text_model_type,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=256,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
    )
    raw = (
        text
        if wrapper is None
        else {
            "model_type": model_type,
            wrapper: {"text_config": text} if wrapper == "thinker_config" else text,
        }
    )
    original = deepcopy(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    args = StartArgs(model_dir=str(tmp_path), data_type="bfloat16", enable_cpu_cache=True, cpu_cache_token_page_size=8)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(asdict(args)))
    get_env_start_args.cache_clear()
    get_llm_model_class.cache_clear()
    try:
        layouts = build_cpu_cache_layouts()
        cls = get_model_class(raw)
        model = cls.__new__(cls)
        model.weight_dir_, model.finetune_config = str(tmp_path), None
        model.max_seq_length, model.batch_max_tokens = 2048, 1024
        model._init_config()
        normalized = cls.normalize_model_config(raw)
        assert model.config == {**normalized, "max_seq_length": 2048}
        assert cls.normalize_model_config(normalized) == normalized
        assert raw == original
        manager = AttentionStateManager(request_capacity=0)
        for state in cls.create_full_att_states(
            model_config=model.config,
            args=args,
            model_logical_layer_ids=(0, 1),
        ):
            manager.register_state("main", state)
        manager.finish_state_registration()
        assert layouts and layouts == manager.get_cpu_cache_operator().get_page_layouts()
    finally:
        get_llm_model_class.cache_clear()
        get_env_start_args.cache_clear()
