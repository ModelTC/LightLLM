import dataclasses
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from lightllm.models.registry import ModelRegistry
from lightllm.models.sensenova_loop.config import get_loop_layer_indices, get_loop_layer_types
from lightllm.models.qwen3next.config import Qwen3NextResourceConfig
from lightllm.server.core.objs.start_args_type import StartArgs


def _config(layers=32, start=4, end=28, count=3):
    return {
        "model_type": "sensenova_loop",
        "loop_settings": {"start": start, "end": end, "eval_count": count, "use_gate": False},
        "text_config": {
            "num_hidden_layers": layers,
            "full_attention_interval": 4,
            "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(layers)],
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
        },
    }


@pytest.mark.parametrize("start,end,count", [(4, 28, 3), (4, 28, 2), (1, 6, 2)])
def test_cache_slots_follow_execution_depth_including_unaligned_loop(monkeypatch, start, end, count):
    config = _config(start=start, end=end, count=count)
    args = StartArgs(model_dir="unused", tp=4, dp=1, data_type="bfloat16", mtp_mode="eagle_with_att", mtp_step=3)
    monkeypatch.setattr("lightllm.models.qwen3next.config.get_env_start_args", lambda: args)
    monkeypatch.setattr("transformers.configuration_utils.PretrainedConfig.get_config_dict", lambda _: (config, {}))
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel

    normalized = SenseNovaLoopTpPartModel.normalize_model_config(config)
    cache = Qwen3NextResourceConfig.from_model_config(normalized, args)
    full_layers = cache.get_full_att_layer_indices()
    linear_layers = tuple(i for i in range(cache.all_layer_num) if i not in full_layers)
    indices = get_loop_layer_indices(config["loop_settings"], 32)
    kinds = get_loop_layer_types(config["loop_settings"], config["text_config"])
    assert len(kinds) == 32 + (end - start) * (count - 1)
    full = linear = 0
    slots = {}
    for execution, (physical, kind) in enumerate(zip(indices, kinds)):
        if kind == "full_attention":
            slot = full_layers.index(execution)
            assert slot == full
            full += 1
        else:
            slot = linear_layers.index(execution)
            assert slot == linear
            linear += 1
        assert slot not in slots.setdefault(physical, set())
        slots[physical].add(slot)
    assert len(full_layers) == full
    assert len(linear_layers) == linear
    assert len(set(full_layers) | set(linear_layers)) == len(indices)
    if (start, end, count) == (4, 28, 3):
        assert (cache.all_layer_num, full, linear) == (80, 20, 60)
    if (start, end, count) == (4, 28, 2):
        assert (cache.all_layer_num, full, linear) == (56, 14, 42)


def test_physical_weights_are_created_and_loaded_once(monkeypatch):
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel
    from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel

    model = object.__new__(SenseNovaLoopTpPartModel)
    model.loop_layer_indices = get_loop_layer_indices(_config()["loop_settings"], 32)
    model.num_physical_layers = 32
    model.config = {"n_layer": 80}
    model.data_type, model.quant_cfg = torch.bfloat16, None
    loaded = []

    def create_weight(index, dtype, network_config, quant_cfg):
        assert network_config is model.config
        return object()

    def load_weights(self, weights):
        loaded.extend(self.trans_layers_weight)

    model.pre_and_post_weight_class = lambda dtype, network_config: object()
    model.transformer_weight_class = create_weight
    monkeypatch.setattr(Qwen3_5TpPartModel, "load_weights", load_weights)
    model._init_weights()
    model.load_weights({})
    assert len(loaded) == len(set(loaded)) == 32
    assert len(model.trans_layers_weight) == 80
    for execution, physical in enumerate(model.loop_layer_indices):
        assert model.trans_layers_weight[execution] is loaded[physical]
    assert model.config["n_layer"] == 80


@pytest.mark.parametrize("streams,count", [(2, 2), (4, 3)])
def test_mhc_registry_and_embedded_mtp_reuse_existing_qwen_draft(tmp_path, streams, count):
    from lightllm.models.draft_registry import get_draft_model_class
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel
    from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel

    config = _config(count=count)
    config["mhc"] = dict(start=4, end=28, streams=streams, iterations=20)
    config["text_config"].update(num_attention_heads=16, hidden_size=4096, vocab_size=128)
    config["text_config"]["layer_types"] = ["linear_attention"] * 3 + ["full_attention"]
    config["text_config"]["layer_types"] *= 8
    (tmp_path / "config.json").write_text(json.dumps(config))
    registration = ModelRegistry.get_model_config(config)
    assert registration.model_class.endswith(":SenseNovaLoopTpPartModel")
    assert registration.is_multimodal
    assert get_draft_model_class(config, "eagle_with_att") is Qwen3_5MTPModel

    target = object.__new__(SenseNovaLoopTpPartModel)
    target.weight_dir_, target.finetune_config, target.tp_world_size_ = str(tmp_path), None, 4
    target.args = SimpleNamespace(**dataclasses.asdict(StartArgs()))
    target.max_seq_length, target.batch_max_tokens = 128, None
    target._init_config()
    assert target.config["n_layer"] == 32 + 24 * (count - 1)
    assert target.num_physical_layers == 32

    draft = object.__new__(Qwen3_5MTPModel)
    draft.weight_dir_, draft.finetune_config, draft.tp_world_size_ = str(tmp_path), None, 4
    draft.max_seq_length, draft.batch_max_tokens = 128, None
    draft._init_config()
    assert draft.config["n_layer"] == draft.config["full_attention_interval"] == 1
    assert draft.config["layer_types"] == ["full_attention"]


def test_loop_tokenizer_loads_without_hf_loop_autoconfig(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessorFast
    from lightllm.server.tokenizer import get_tokenizer

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"hello": 0, "[UNK]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path)
    Qwen2VLImageProcessorFast().save_pretrained(tmp_path)
    config = _config()
    config.update(
        architectures=["SenseNovaLoopForConditionalGeneration"],
        vision_config={},
        vision_start_token_id=2,
        vision_end_token_id=3,
        image_token_id=4,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    wrapped = get_tokenizer(str(tmp_path))
    assert wrapped.encode("hello") == [0]
    assert isinstance(wrapped.image_processor, Qwen2VLImageProcessorFast)


@pytest.mark.parametrize("custom_layout", [False, True])
def test_model_and_worker_use_the_same_loop_cache_layout(monkeypatch, custom_layout):
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel

    config = _config(start=1, end=6, count=2)
    if custom_layout:
        config["text_config"]["layer_types"] = ["full_attention", "linear_attention"] * 16
    original = deepcopy(config)
    args = StartArgs(tp=4, dp=1, data_type="bfloat16", linear_att_hash_page_size=256)
    monkeypatch.setattr("lightllm.models.qwen3next.config.get_env_start_args", lambda: args)
    monkeypatch.setattr("transformers.configuration_utils.PretrainedConfig.get_config_dict", lambda _: (config, {}))
    config["text_config"]["num_attention_heads"] = 16
    original = deepcopy(config)
    normalized = SenseNovaLoopTpPartModel.normalize_model_config(config)
    raw_cache = Qwen3NextResourceConfig.from_model_config(normalized, args)
    logical_ids = tuple(range(normalized["num_hidden_layers"]))
    (full,) = SenseNovaLoopTpPartModel.create_full_att_states(
        model_config=normalized,
        args=args,
        model_logical_layer_ids=logical_ids,
    )
    (bounded,) = SenseNovaLoopTpPartModel.create_bounded_att_states(
        model_config=normalized,
        args=args,
        model_logical_layer_ids=logical_ids,
    )
    full_layers = raw_cache.get_full_att_layer_indices()
    assert full.config.logical_layer_groups == tuple((i,) for i in full_layers)
    assert bounded.config.logical_layer_ids == tuple(i for i in logical_ids if i not in full_layers)
    assert config == original


def test_plain_loop_registry_does_not_enable_mhc():
    registration = ModelRegistry.get_model_config(_config())
    assert registration.model_class == "lightllm.models.sensenova_loop.model:SenseNovaLoopTpPartModel"
    assert registration.is_multimodal


def test_awq_config_applies_to_main_model_and_excludes_float_mtp():
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel
    from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel

    config = _config()
    quantization = {"quant_method": "awq", "bits": 4, "group_size": 128, "modules_to_not_convert": ["mtp"]}
    config["quantization_config"] = quantization
    original = deepcopy(config)
    assert SenseNovaLoopTpPartModel.normalize_model_config(config)["quantization_config"] == quantization
    assert "quantization_config" not in Qwen3_5MTPModel.normalize_model_config(config)
    assert config == original

    config["text_config"]["quantization_config"] = None
    assert SenseNovaLoopTpPartModel.normalize_model_config(config)["quantization_config"] == quantization


@pytest.mark.parametrize("suffix,factor", [("qweight", 8), ("qzeros", 8), ("scales", 1)])
def test_awq_fused_projections_split_on_output_axis(suffix, factor):
    from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import Qwen35TransformerLayerWeight

    method = SimpleNamespace(method_name="awq_marlin", pack_factor=8)
    layer = object.__new__(Qwen35TransformerLayerWeight)
    layer.layer_num_ = 0
    layer.linear_num_k_heads = 2
    layer.linear_num_v_heads = 4
    layer.linear_k_head_dim = layer.linear_v_head_dim = 16
    layer.linear_in_proj = SimpleNamespace(quant_method=method)
    prefix = "model.layers.0.linear_attn.in_proj_"
    qkv = torch.arange(256 // factor).reshape(2, 128 // factor)
    fused_name = f"{prefix}qkv.{suffix}"
    weights = {fused_name: qkv}
    layer._split_linear_in_proj_qkv(weights)
    q_end, k_end = 32 // factor, 64 // factor
    assert fused_name not in weights
    assert torch.equal(weights[f"{prefix}q.{suffix}"], qkv[:, :q_end])
    assert torch.equal(weights[f"{prefix}k.{suffix}"], qkv[:, q_end:k_end])
    assert torch.equal(weights[f"{prefix}v.{suffix}"], qkv[:, k_end:])

    layer.is_linear_attention_layer = False
    layer.q_head_num_, layer.head_dim = 2, 16
    layer.qkvo_gate_proj = SimpleNamespace(quant_method=method)
    layer._q_weight_name = "model.layers.0.self_attn.q_proj.weight"
    layer._o_gate_weight_name = "model.layers.0.self_attn.o_gate_proj.weight"
    q_name = f"model.layers.0.self_attn.q_proj.{suffix}"
    gate_name = f"model.layers.0.self_attn.o_gate_proj.{suffix}"
    head_width = layer.head_dim // factor
    q_gate = torch.arange(8 * head_width).reshape(2, 4 * head_width)
    q1, gate1, q2, gate2 = q_gate.split(head_width, dim=1)
    weights = {q_name: q_gate}
    layer._split_q_with_gate(weights)
    assert torch.equal(weights[q_name], torch.cat((q1, q2), dim=1))
    assert torch.equal(weights[gate_name], torch.cat((gate1, gate2), dim=1))
    layer._split_q_with_gate(weights)
    assert torch.equal(weights[q_name], torch.cat((q1, q2), dim=1))
    assert torch.equal(weights[gate_name], torch.cat((gate1, gate2), dim=1))


def test_loop_binds_split_gdn_projection_only_for_weights_with_separate_gates(monkeypatch):
    from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel
    from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
    from lightllm.models.qwen3next.layer_infer.transformer_layer_infer import Qwen3NextTransformerLayerInfer
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel
    from lightllm.models.sensenova_loop.layer_infer.transformer_layer_infer import SenseNovaLoopTransformerLayerInfer

    qkvz = torch.arange(8).reshape(2, 4)
    gates = torch.arange(8, 12).reshape(2, 2)
    fused = torch.cat((qkvz, gates), dim=-1)
    fused_weight = SimpleNamespace(linear_in_proj=SimpleNamespace(mm=lambda _: fused))
    split_weight = SimpleNamespace(
        linear_in_proj=SimpleNamespace(mm=lambda _: qkvz),
        linear_gate_proj=SimpleNamespace(mm=lambda _: gates),
    )
    model = object.__new__(SenseNovaLoopTpPartModel)
    model.trans_layers_weight = [fused_weight, split_weight, split_weight]
    layers = [object.__new__(SenseNovaLoopTransformerLayerInfer) for _ in model.trans_layers_weight]
    for layer in layers:
        layer.embed_dim_ = 4
    monkeypatch.setattr(Qwen3_5TpPartModel, "_init_infer_layer", lambda self, _: setattr(self, "layers_infer", layers))

    model._init_infer_layer()
    assert Qwen35TransformerLayerInfer._linear_in_proj is Qwen3NextTransformerLayerInfer._linear_in_proj
    assert layers[0]._linear_in_proj.__func__ is Qwen3NextTransformerLayerInfer._linear_in_proj
    for layer in layers[1:]:
        assert layer._linear_in_proj.__func__ is SenseNovaLoopTransformerLayerInfer._linear_in_proj_with_gates
    for layer, weight in zip(layers, model.trans_layers_weight):
        assert torch.equal(layer._linear_in_proj(torch.zeros(1, 2, 4), weight), fused)


def test_weight_load_failure_restores_execution_weights(monkeypatch):
    from lightllm.models.sensenova_loop.model import SenseNovaLoopTpPartModel
    from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel

    model = object.__new__(SenseNovaLoopTpPartModel)
    model.config = {"n_layer": 80}
    model.physical_layer_weights = [object()]
    model.trans_layers_weight = [object()]
    execution_config, execution_weights = model.config, model.trans_layers_weight

    def fail(*args):
        raise RuntimeError("weight load failed")

    monkeypatch.setattr(Qwen3_5TpPartModel, "load_weights", fail)
    with pytest.raises(RuntimeError, match="weight load failed"):
        model.load_weights({})
    assert model.config is execution_config
    assert model.trans_layers_weight is execution_weights


@pytest.fixture
def layer_runtime(monkeypatch):
    from lightllm.utils.envs_utils import get_env_start_args

    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(StartArgs())))
    for key, value in {
        "DP_WORLD_SIZE": 1,
        "CURRENT_RANK_IN_DP": 0,
        "CURRENT_DEVICE_ID": 0,
        "CURRENT_RANK_IN_NODE": 0,
    }.items():
        monkeypatch.setenv("LIGHTLLM_" + key, str(value))
    get_env_start_args.cache_clear()
    yield
    get_env_start_args.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mhc_enabled", [False, True])
def test_loop_layer_types_are_local_to_sensenova(cpu_rope, layer_runtime, tmp_path, mhc_enabled):
    from lightllm.common.quantization import Quantcfg
    from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
    from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import Qwen35TransformerLayerWeight
    from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel
    from lightllm.models.sensenova_loop.layer_infer.transformer_layer_infer import SenseNovaLoopTransformerLayerInfer
    from lightllm.models.sensenova_loop.layer_weights.transformer_layer_weight import (
        SenseNovaLoopTransformerLayerWeight,
    )

    config = _config(layers=8, start=1, end=6, count=2)
    text = config["text_config"]
    text.update(
        n_layer=8,
        max_seq_length=128,
        rope_theta=10000.0,
        rope_parameters={"mrope_section": [22, 21, 21], "mrope_interleaved": True},
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        rms_norm_eps=1e-6,
        vocab_size=128,
        layer_types=["full_attention", "linear_attention"] * 4,
    )
    if mhc_enabled:
        text["mhc"] = dict(start=1, end=6, streams=2, iterations=20)
    indices = get_loop_layer_indices(config["loop_settings"], 8)
    execution_config = {
        **text,
        "loop_physical_indices": indices,
        "layer_types": get_loop_layer_types(config["loop_settings"], text),
    }
    weights = [
        SenseNovaLoopTransformerLayerWeight(i, torch.bfloat16, execution_config, Quantcfg(execution_config))
        for i in range(8)
    ]
    for execution, physical in enumerate(indices):
        layer = SenseNovaLoopTransformerLayerInfer(execution, execution_config)
        expected_linear = text["layer_types"][physical] == "linear_attention"
        assert layer.is_linear_attention_layer == weights[physical].is_linear_attention_layer == expected_linear
        assert (layer.rope is None) == expected_linear
        assert hasattr(weights[physical], "linear_in_proj") == expected_linear
        assert hasattr(weights[physical], "qkvo_gate_proj") != expected_linear

    # The base model still uses its original periodic layout, even with layer_types present.
    base_layer = Qwen35TransformerLayerInfer(0, text)
    base_weight = Qwen35TransformerLayerWeight(0, torch.bfloat16, text, Quantcfg(text))
    assert base_layer.is_linear_attention_layer and base_weight.is_linear_attention_layer

    (tmp_path / "config.json").write_text(json.dumps(config))
    draft = object.__new__(Qwen3_5MTPModel)
    draft.weight_dir_, draft.finetune_config, draft.tp_world_size_ = str(tmp_path), None, 1
    draft.max_seq_length, draft.batch_max_tokens = 128, None
    draft._init_config()
    for global_index in (len(indices), len(indices) + 1):
        assert not Qwen35TransformerLayerInfer(global_index, draft.config).is_linear_attention_layer
