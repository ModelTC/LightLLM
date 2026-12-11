import weakref
import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.backend.backends.sparse_mla.nope.fa3_decode import (
    NopeFA3SparseMLADecodeBackend,
    NopeFA3SparseMLADecodeMetadata,
)
from lightllm.common.attention.backend.backends.sparse_mla.nope.flashmla_prefill import (
    NopeFlashMLASparsePrefillBackend,
    NopeFlashMLASparsePrefillMetadata,
)
from lightllm.common.quantization import Quantcfg
from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import (
    Glm5NextTransformerLayerInfer,
)
from lightllm.models.glm5_next.layer_weights.transformer_layer_weight import (
    Glm5NextTransformerLayerWeight,
)
from lightllm.models.glm5_next.model import Glm5NextTpPartModel
from lightllm.models.glm5_next_mtp.model import Glm5NextMTPModel
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.envs_utils import get_env_start_args
from unit_tests.common.attention.build_info import build_info, select_backend


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(StartArgs())))
    for name, value in {
        "GLOBAL_RANK": 0,
        "GLOBAL_WORLD_SIZE": 1,
        "DP_WORLD_SIZE": 1,
        "CURRENT_RANK_IN_DP": 0,
        "CURRENT_RANK_IN_NODE": 0,
        "CURRENT_DEVICE_ID": 0,
    }.items():
        monkeypatch.setenv("LIGHTLLM_" + name, str(value))
    get_env_start_args.cache_clear()
    torch.manual_seed(53)
    yield
    get_env_start_args.cache_clear()


@pytest.fixture
def config():
    return {
        "hidden_size": 128,
        "n_embed": 128,
        "intermediate_size": 128,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 4,
        "n_layer": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 256,
        "rms_norm_eps": 1e-5,
        "q_lora_rank": 128,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 0,
        "v_head_dim": 128,
        "index_n_heads": 4,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_kpool": 4,
        "linear_attn_config": {
            "num_heads": 4,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "kda_layers": [0, 1, 2],
        },
        "layer_types": ["linear_attention"] * 3 + ["deepseek_sparse_attention"],
        "mhc": False,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
        "n_group": 1,
        "topk_group": 1,
        "swiglu_limit": 10.0,
        "num_nextn_predict_layers": 1,
    }


def random_weight(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.05


def rmsnorm(x, eps):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def test_kda_projections_need_no_sparse_attention_config(config):
    for key in (
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
    ):
        del config[key]
    for key in list(config):
        if key.startswith("index_"):
            del config[key]
    layer = Glm5NextTransformerLayerInfer(0, config)
    weight = Glm5NextTransformerLayerWeight(0, torch.bfloat16, config, Quantcfg(config))
    projections = {
        name: random_weight(size, 128)
        for name, size in {
            "q": 512,
            "k": 512,
            "v": 512,
            "b": 4,
            "f_a": 128,
            "g_a": 128,
            "f_b": 512,
            "g_b": 512,
        }.items()
    }
    weight.load_hf_weights(
        {f"model.language_model.layers.0.self_attn.{name}_proj.weight": value for name, value in projections.items()}
    )
    hidden = random_weight(3, 128)
    actual = layer._kda_projections(hidden, SimpleNamespace(), weight)
    expected = (
        torch.cat([F.linear(hidden, projections[name]) for name in ("q", "k", "v")], dim=-1),
        F.linear(F.linear(hidden, projections["f_a"]), projections["f_b"]),
        F.linear(hidden, projections["b"]),
        F.linear(F.linear(hidden, projections["g_a"]), projections["g_b"]),
    )
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, atol=1e-3, rtol=0.01)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("is_prefill", [False, True])
def test_mla_loading_preserves_replicated_qkv_and_sharded_bmm(config, monkeypatch, rank, is_prefill):
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", str(rank))
    layer = Glm5NextTransformerLayerInfer(3, config)
    weight = Glm5NextTransformerLayerWeight(3, torch.bfloat16, config, Quantcfg(config))
    q_a, kv_a = random_weight(128, 128), random_weight(512, 128)
    q_b, kv_b, o = (
        random_weight(512, 128),
        random_weight(1024, 512),
        random_weight(128, 512),
    )
    tensors = {
        "q_a_proj.weight": q_a,
        "kv_a_proj_with_mqa.weight": kv_a,
        "q_b_proj.weight": q_b,
        "kv_b_proj.weight": kv_b,
        "o_proj.weight": o,
        "q_a_layernorm.weight": torch.ones(128, device="cuda", dtype=torch.bfloat16),
        "kv_a_layernorm.weight": torch.ones(512, device="cuda", dtype=torch.bfloat16),
    }
    weight.load_hf_weights(
        {f"model.language_model.layers.3.self_attn.{name}": value for name, value in tensors.items()}
    )
    hidden = random_weight(3, 128)
    state = SimpleNamespace(is_prefill=is_prefill)
    q, kv = layer._get_qkv(hidden, state, weight)
    q_lora = rmsnorm(F.linear(hidden, q_a), config["rms_norm_eps"])
    expected_q = F.linear(q_lora, q_b).view(3, 4, 128)[:, rank * 2 : (rank + 1) * 2]
    expected_kv = rmsnorm(F.linear(hidden, kv_a), config["rms_norm_eps"]).unsqueeze(1)
    torch.testing.assert_close(q, expected_q, atol=0.015, rtol=0.015)
    torch.testing.assert_close(kv, expected_kv, atol=0.015, rtol=0.015)
    head_weights = kv_b.view(4, 256, 512)[rank * 2 : (rank + 1) * 2]
    projected = weight.k_b_proj_.bmm(q.transpose(0, 1))
    torch.testing.assert_close(projected, torch.bmm(q.transpose(0, 1), head_weights[:, :128]))
    latent_output = random_weight(3, 2, 512)
    monkeypatch.setattr(layer, "_tpsp_reduce", lambda input, infer_state: input)
    actual = layer._get_o(latent_output, state, weight)
    values = torch.bmm(latent_output.transpose(0, 1), head_weights[:, 128:].transpose(1, 2))
    expected = F.linear(values.transpose(0, 1).reshape(3, 256), o[:, rank * 256 : (rank + 1) * 256])
    torch.testing.assert_close(actual, expected)


def test_sparse_layer_prefill_and_decode_match_dense_nope_attention(config):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("GLM sparse attention kernels require Hopper")
    layer = Glm5NextTransformerLayerInfer(3, config)
    weight = Glm5NextTransformerLayerWeight(3, torch.bfloat16, config, Quantcfg(config))
    kv_b = random_weight(1024, 512)
    weight.load_hf_weights({"model.layers.3.self_attn.kv_b_proj.weight": kv_b})
    q = random_weight(3, 4, 128)
    # Use noncontiguous token slots and a padded sparse index table.
    packed = random_weight(8, 1, 584)
    kv = packed[:, :, :512]
    slots = torch.tensor([7, 1, 5, 0, 3], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([2, 3, 5], device="cuda", dtype=torch.int32)
    indices = torch.full((3, 128), -1, device="cuda", dtype=torch.int32)
    for row, length in enumerate(lengths.tolist()):
        indices[row, :length] = slots[:length]
    layer.indexer = SimpleNamespace(_get_indices=lambda **kwargs: (indices, indices))
    state = InferStateInfo()
    state.get_topk_indices_params = {"hidden_states": None, "q_lora": None}
    state.att_state_role = "main"
    state.att_state_manager = SimpleNamespace(
        get_state=lambda **kwargs: SimpleNamespace(get_layer_view=lambda logical_layer_id: SimpleNamespace(kv=kv))
    )
    state.b1_cu_q_seq_len = torch.arange(4, device="cuda", dtype=torch.int32)
    state.max_q_seq_len = 1

    model = SimpleNamespace(
        data_type=torch.bfloat16,
        args=SimpleNamespace(llm_kv_type="None"),
    )
    spec = layer.attention_config(model)
    prefill = select_backend(spec.prefill, "prefill", "auto", build_info=build_info(), microbatch_index=0)
    decode = select_backend(spec.decode, "decode", "auto", build_info=build_info(), microbatch_index=0)
    assert (type(prefill), type(decode)) == (
        NopeFlashMLASparsePrefillBackend,
        NopeFA3SparseMLADecodeBackend,
    )
    backends = {"prefill": prefill, "decode": decode}
    state.attention_backend_manager = SimpleNamespace(get_backend=lambda *args, **kwargs: backends[kwargs["phase"]])
    # The attention state the group's backends would build for this batch.
    rows = SimpleNamespace(q_kv_seq_len=None, q_req_idx=None, q_kv_start_loc=None)
    prefill_att_state = NopeFlashMLASparsePrefillMetadata(query_rows=rows)
    decode_att_state = NopeFA3SparseMLADecodeMetadata(
        nsa_cache_seqlens=lengths,
        b1_cu_q_seq_len=state.b1_cu_q_seq_len,
        b1_cu_nsa_seq_len=F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)),
        max_q_seq_len=1,
    )
    assert decode.att_config.kpool == config["index_kpool"]
    projected = torch.bmm(q.transpose(0, 1), kv_b.view(4, 256, 512)[:, :128]).transpose(0, 1)
    expected = []
    for row, length in enumerate(lengths.tolist()):
        keys = kv[slots[:length].long(), 0].float()
        scores = projected[row].float() @ keys.T * config["qk_nope_head_dim"] ** -0.5
        expected.append(scores.softmax(-1) @ keys)
    expected = torch.stack(expected)
    state.att_metadata = {prefill.att_config: prefill_att_state}
    prefill = layer._context_attention_kernel(q, None, state, weight)
    state.get_topk_indices_params = {"hidden_states": None, "q_lora": None}
    state.att_metadata = {decode.att_config: decode_att_state}
    decode = layer._token_attention_kernel(q, state, weight)
    for output in (prefill, decode):
        torch.testing.assert_close(output.float(), expected, atol=1e-3, rtol=0.015)


@pytest.mark.parametrize(
    "source_dtype,enable_rl,expected_dtype",
    [
        (torch.bfloat16, False, torch.bfloat16),
        (torch.float32, False, torch.float32),
        (torch.bfloat16, True, torch.float32),
    ],
)
def test_router_preserves_checkpoint_precision(config, monkeypatch, source_dtype, enable_rl, expected_dtype):
    if torch.version.cuda is None or not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("native CUDA BF16 required")
    args = StartArgs(enable_rl=enable_rl)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(args)))
    get_env_start_args.cache_clear()
    layer = Glm5NextTransformerLayerInfer(3, config)
    weight = Glm5NextTransformerLayerWeight(3, torch.bfloat16, config, Quantcfg(config))
    reference = torch.randn((config["n_routed_experts"], config["hidden_size"]), device="cuda", dtype=source_dtype)
    weight.load_hf_weights({"model.language_model.layers.3.mlp.gate.weight": reference})
    assert weight.moe_gate.data_type_ == expected_dtype
    x = torch.randn(37, config["hidden_size"], dtype=torch.bfloat16, device="cuda")
    observed = []

    def capture(**kwargs):
        logits = kwargs["router_logits"]
        observed.append(logits)
        return logits.clone(), logits.argmax(-1)

    monkeypatch.setattr("lightllm.models.glm5_next.layer_infer.transformer_layer_infer.select_experts", capture)
    layer._select_experts(x, weight)
    assert observed[0].dtype == torch.float32
    torch.testing.assert_close(observed[0], x.float() @ reference.float().T, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("mode", ["dense", "moe", "fused_moe"])
@pytest.mark.parametrize("is_prefill", [False, True])
def test_ffn_dispatch_preserves_clamp_and_shared_expert(config, monkeypatch, mode, is_prefill):
    config["routed_scaling_factor"] = 2.5
    args = StartArgs(enable_fused_shared_experts=mode == "fused_moe")
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(args)))
    get_env_start_args.cache_clear()
    index = 0 if mode == "dense" else 3
    layer = Glm5NextTransformerLayerInfer(index, config)
    weight = Glm5NextTransformerLayerWeight(index, torch.bfloat16, config, Quantcfg(config))
    prefix = f"model.language_model.layers.{index}.mlp"
    eye = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    tensors = {}
    correction_bias = torch.tensor([0.25, -0.25, 0.5, -0.5], device="cuda")

    def mlp_weights(name, gate_scale, up_scale):
        tensors[f"{name}.gate_proj.weight"] = eye * gate_scale
        tensors[f"{name}.up_proj.weight"] = eye * up_scale
        tensors[f"{name}.down_proj.weight"] = eye

    if mode == "dense":
        mlp_weights(prefix, 1.5, 0.75)
    else:
        mlp_weights(f"{prefix}.shared_experts", 1.5, 0.75)
        for expert in range(4):
            mlp_weights(f"{prefix}.experts.{expert}", 1 + expert / 4, 2 + expert / 8)
        router = torch.zeros(4, 128, device="cuda", dtype=torch.float32)
        router[:, :4] = torch.eye(4, device="cuda") * 0.2
        tensors[f"{prefix}.gate.weight"] = router
        tensors[f"{prefix}.gate.e_score_correction_bias"] = correction_bias
    weight.load_hf_weights(tensors)
    x = torch.linspace(-25, 25, 3 * 128, device="cuda", dtype=torch.bfloat16).view(3, 128)

    def reference_mlp(gate_scale, up_scale):
        gate = (x * gate_scale).float().clamp(max=10)
        up = (x * up_scale).float().clamp(-10, 10)
        return (F.silu(gate).bfloat16().float() * up).bfloat16()

    expected = reference_mlp(1.5, 0.75)
    if mode != "dense":
        scores = F.linear(x.float(), router).sigmoid()
        ids = (scores + correction_bias).topk(2, dim=-1).indices
        probabilities = scores.gather(1, ids)
        probabilities /= probabilities.sum(-1, keepdim=True)
        probabilities *= config["routed_scaling_factor"]
        routed = torch.zeros_like(x)
        for expert in range(4):
            coefficient = (probabilities * (ids == expert)).sum(-1, keepdim=True)
            routed += (reference_mlp(1 + expert / 4, 2 + expert / 8).float() * coefficient).bfloat16()
        expected += routed
    captured = []
    monkeypatch.setattr(
        "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_moe_capture_callback",
        lambda *args: lambda ids: captured.append(ids.clone()),
    )
    actual = layer._ffn(x.clone(), SimpleNamespace(is_prefill=is_prefill), weight)
    torch.testing.assert_close(actual, expected, atol=0.25, rtol=0.015)
    if mode == "dense":
        assert not captured
    else:
        assert len(captured) == 1
        assert torch.equal(captured[0].sort(dim=-1).values, ids.sort(dim=-1).values)


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("routed_scaling_factor", [1.0, 2.5])
def test_ep_ffn_uses_combined_output_and_replicated_shared_expert(
    config, monkeypatch, is_prefill, routed_scaling_factor
):
    config["routed_scaling_factor"] = routed_scaling_factor
    args = StartArgs(tp=2, enable_ep_moe=True, enable_fused_shared_experts=True)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(args)))
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "1")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "1")
    get_env_start_args.cache_clear()
    layer = Glm5NextTransformerLayerInfer(3, config)
    weight = Glm5NextTransformerLayerWeight(3, torch.bfloat16, config, Quantcfg(config))
    assert weight.num_fused_shared_experts == 0
    prefix = "model.language_model.layers.3.mlp.shared_experts"
    eye = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    weight.load_hf_weights({f"{prefix}.{name}.weight": eye for name in ("gate_proj", "up_proj", "down_proj")})
    weight.experts.e_score_correction_bias.copy_(torch.arange(4, device="cuda", dtype=torch.bfloat16))
    x = torch.linspace(-25, 25, 3 * 128, device="cuda", dtype=torch.bfloat16).view(3, 128)
    original = x.clone()
    monkeypatch.setattr(weight.moe_gate, "mm", lambda x: torch.zeros(3, 4, device="cuda"))
    monkeypatch.setattr(
        layer,
        "_tpsp_reduce",
        lambda **kwargs: pytest.fail("EP output must not be TP-reduced again"),
    )

    events = []
    shared_ffn = layer._ffn_tp

    def run_shared(*args):
        events.append("shared")
        return shared_ffn(*args)

    def combined_output(input_tensor, **kwargs):
        events.append("combine")
        assert events == ["combine"]
        assert kwargs["is_prefill"] is is_prefill
        assert kwargs["alpha"] == 1.0 and kwargs["limit"] == 10.0
        assert kwargs["clamp_up_add_one"] is False
        torch.testing.assert_close(
            kwargs["topk_weights"],
            torch.full((3, 2), routed_scaling_factor / 2, device="cuda"),
        )
        assert torch.equal(
            kwargs["topk_ids"].sort(dim=-1).values,
            torch.tensor([[2, 3]] * 3, device="cuda"),
        )
        return torch.full_like(input_tensor, 17) + kwargs["shared_expert_func"]()

    monkeypatch.setattr(layer, "_ffn_tp", run_shared)
    monkeypatch.setattr(weight.experts.fuse_moe_impl, "_fused_experts", combined_output)
    actual = layer._ffn(x, SimpleNamespace(is_prefill=is_prefill), weight)
    shared = (F.silu(x.float().clamp(max=10)).bfloat16().float() * x.float().clamp(-10, 10)).bfloat16()
    torch.testing.assert_close(actual, shared + 17, atol=0.25, rtol=0.01)
    torch.testing.assert_close(x, original, atol=0, rtol=0)
    assert events == ["combine", "shared"]


def test_fp8_shared_expert_scales_and_bf16_kv_b_load_together(config, monkeypatch):
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(dataclasses.asdict(StartArgs(enable_fused_shared_experts=True))),
    )
    get_env_start_args.cache_clear()
    config["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    }
    weight = Glm5NextTransformerLayerWeight(3, torch.bfloat16, config, Quantcfg(config))
    prefix = "model.language_model.layers.3"
    tensors = {}
    for expert in range(5):
        name = f"experts.{expert}" if expert < 4 else "shared_experts"
        for projection in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"{prefix}.mlp.{name}.{projection}.weight"] = random_weight(128, 128).to(torch.float8_e4m3fn)
            tensors[f"{prefix}.mlp.{name}.{projection}.weight_scale_inv"] = torch.ones(1, 1, device="cuda")
    tensors[f"{prefix}.mlp.gate.e_score_correction_bias"] = torch.zeros(4, device="cuda")
    kv_b = random_weight(1024, 512)
    tensors[f"{prefix}.self_attn.kv_b_proj.weight"] = kv_b
    # There is deliberately no kv_b scale: this matrix stays BF16 in the FP8 checkpoint.
    weight.load_hf_weights(tensors)
    assert weight.experts.verify_load()
    assert weight.k_b_proj_.verify_load() and weight.v_b_proj_.verify_load()
    q = random_weight(4, 2, 128)
    actual = weight.k_b_proj_.bmm(q)
    expected = torch.bmm(q, kv_b.view(4, 256, 512)[:, :128])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("method", ["context_forward", "token_forward"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mtp_pre_layer_applies_main_norm_before_hidden_fusion(config, monkeypatch, method, dtype):
    from lightllm.common.basemodel.layer_weights.meta_weights import RMSNormWeight
    from lightllm.models.glm5_next_mtp.layer_infer.pre_layer_infer import (
        Glm5NextMTPPreLayerInfer,
    )
    from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import (
        LlamaMultimodalPreLayerInfer,
    )

    hidden_size, eps = config["hidden_size"], config["rms_norm_eps"]
    norms = [RMSNormWeight(hidden_size, name, dtype) for name in ("main_norm", "enorm", "hnorm")]
    for norm in norms:
        norm.weight.copy_(torch.randn_like(norm.weight))
    embeddings = torch.randn(5, hidden_size, device="cuda", dtype=dtype)
    hidden = torch.randn_like(embeddings)
    projection = torch.randn(2 * hidden_size, hidden_size, device="cuda", dtype=dtype) * 0.1
    weight = SimpleNamespace(
        main_norm_weight_=norms[0],
        enorm_weight_=norms[1],
        hnorm_weight_=norms[2],
        eh_proj_weight_=SimpleNamespace(mm=lambda input_tensor: input_tensor @ projection),
    )
    state = SimpleNamespace(mtp_draft_input_hiddens=hidden.clone())
    monkeypatch.setattr(
        LlamaMultimodalPreLayerInfer,
        method,
        lambda self, ids, state, weight: embeddings.clone(),
    )
    actual = getattr(Glm5NextMTPPreLayerInfer(config), method)(None, state, weight)

    def reference_norm(value, norm):
        return F.rms_norm(value.float(), (hidden_size,), norm.weight.float(), eps).to(dtype)

    normalized_hidden = reference_norm(reference_norm(hidden, norms[0]), norms[2])
    expected = torch.cat((reference_norm(embeddings, norms[1]), normalized_hidden), dim=-1) @ projection
    torch.testing.assert_close(actual, expected, atol=0.015 if dtype == torch.bfloat16 else 1e-5, rtol=0.015)


@pytest.mark.parametrize("model_class", [Glm5NextTpPartModel, Glm5NextMTPModel])
def test_glm_weight_loading_requires_hf(config, model_class):
    model = object.__new__(model_class)
    model.config, model.tp_world_size_ = config, 1
    model.args, model.load_way = StartArgs(), "HF"
    model._verify_params()
    model.load_way = "DS"
    with pytest.raises(AssertionError, match="only support HF format weights"):
        model._verify_params()


@pytest.mark.parametrize(
    "kv_type, data_type, kv_lora_rank",
    [
        ("fp8kv_sph", torch.bfloat16, 512),
        ("fp8kv_spt", torch.bfloat16, 512),
        ("fp8kv_dsa", torch.float16, 512),
        ("fp8kv_dsa", torch.bfloat16, 256),
    ],
)
def test_glm_rejects_unsupported_kv_config(config, kv_type, data_type, kv_lora_rank):
    model = object.__new__(Glm5NextTpPartModel)
    model.config = dict(config, kv_lora_rank=kv_lora_rank)
    model.tp_world_size_, model.data_type = 1, data_type
    model.args, model.load_way = StartArgs(llm_kv_type=kv_type), "HF"
    with pytest.raises(ValueError, match="GLM-5.3 Flash"):
        model._verify_params()


@pytest.mark.parametrize("tp_world_size", [1, 2])
def test_glm_rejects_tpsp(config, tp_world_size):
    model = object.__new__(Glm5NextTpPartModel)
    model.config, model.tp_world_size_ = config, tp_world_size
    model.args, model.load_way = StartArgs(), "HF"
    model._verify_params()

    model.args.enable_tpsp_mix_mode = True
    with pytest.raises(AssertionError, match="GLM-5.3 Flash does not support TP/SP mixed mode"):
        model._verify_params()


def test_native_drafts_share_weights_and_prepare_their_own_state(config):
    main = object.__new__(Glm5NextTpPartModel)
    main.config = dict(config, mhc=True)
    main.tp_world_size_ = 1
    main.args, main.load_way = (
        StartArgs(data_type="bfloat16", mtp_mode="vanilla_with_att", mtp_step=2),
        "HF",
    )
    main._verify_params()
    main._init_some_value()
    main.layers_infer = [SimpleNamespace(layer_num_=i) for i in range(config["num_hidden_layers"])]
    main.pre_post_weight = SimpleNamespace(wte_weight_=object(), lm_head_weight_=object(), final_norm_weight_=object())
    main.req_manager = object()
    main.max_req_num, main.tp_rank_ = 0, 0
    drafts = []
    for step in range(2):
        draft = object.__new__(Glm5NextMTPModel)
        draft.main_model, draft.mtp_previous_draft_models = main, list(drafts)
        draft.tp_world_size_, draft.tp_rank_, draft.data_type = 1, 0, torch.bfloat16
        draft.args = main.args
        draft.load_way = "HF"
        draft._init_config()
        draft._verify_params()
        draft.quant_cfg = Quantcfg(draft.config)
        draft._init_weights()
        draft._init_infer_layer()
        draft._init_some_value()
        draft.bind_req_manager(req_manager=main.req_manager)
        draft.max_req_num = main.max_req_num
        assert main.config["mhc"] and not draft.config["mhc"]
        assert draft.config["layer_types"] is not main.config["layer_types"]
        assert draft.layers_num == 1 and draft.head_dim_ == 512
        assert draft.layers_infer[0].layer_num_ == 4 + step
        assert draft.trans_layers_weight[0].layer_num_ == 4
        assert draft.pre_post_weight.wte_weight_ is main.pre_post_weight.wte_weight_
        assert draft.pre_post_weight.lm_head_weight_ is main.pre_post_weight.lm_head_weight_
        assert draft.pre_post_weight.main_norm_weight_ is main.pre_post_weight.final_norm_weight_
        assert draft.req_manager is main.req_manager
        drafts.append(draft)

    assert all(not hasattr(model, "att_state_manager") for model in (main, *drafts))
    assert all(not hasattr(model, "linear_config") for model in (main, *drafts))
    from contextlib import nullcontext

    for model in (main, *drafts):
        model.torch_memory_saver = SimpleNamespace(region=lambda **_: nullcontext())
    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from lightllm.common.attention.state import AttentionStateManager

    att_state_manager = AttentionStateManager(request_capacity=main.max_req_num + 1)
    attention_backend_manager = AttentionBackendManager()
    for model in (main, *drafts):
        model.bind_att_manager(
            att_state_manager=att_state_manager,
            attention_backend_manager=attention_backend_manager,
        )
    main.prepare_attention_states()
    assert main.att_state_manager.main_kda_conv_bf16_ssm_fp32_state.conv_state.is_cuda
    assert main.att_state_manager.main_compressor_indexer_w4_s4_bf16_state.buffer.is_cuda
    for step, draft in enumerate(drafts):
        draft.prepare_attention_states()
        assert draft.att_state_manager is main.att_state_manager
        state = getattr(draft.att_state_manager, f"draft{step}_mla_packed_bf16_state")
        assert state is not main.att_state_manager.main_mla_packed_bf16_state
        assert not hasattr(draft, "full_att_state")
        assert state.storage is None
        assert state.config.logical_layer_groups == ((4 + step,),)
        assert state.state_name == f"draft{step}_mla_packed_bf16_state"
        # The native draft has no KDA layers, so it keeps no KDA state.
        assert not hasattr(draft.att_state_manager, f"draft{step}_kda_conv_bf16_ssm_fp32_state")
        assert getattr(draft.att_state_manager, f"draft{step}_compressor_indexer_w4_s4_bf16_state").buffer.is_cuda

    # NoPE state initialization must not require a model-owned RoPE cache.
    for model in (main, *drafts):
        # The runtime is not initialized, so the step builds no attention metadata.
        model.attention_backend_manager = SimpleNamespace(has_attention=lambda role: False)
        state = model.infer_state_class()
        state.is_prefill = True
        state.input_ids = torch.zeros(3, device="cuda", dtype=torch.int64)
        state.b_ready_cache_len = torch.tensor([2], device="cuda", dtype=torch.int32)
        state.b_seq_len = torch.tensor([5], device="cuda", dtype=torch.int32)
        state.init_some_extra_state(model)
        torch.testing.assert_close(
            state.position_ids,
            torch.arange(2, 5, device="cuda", dtype=state.position_ids.dtype),
        )


@pytest.mark.parametrize("prefix", [0, 31])
@pytest.mark.parametrize("fp8", [False, True])
def test_dense_prefill_projects_per_head_kv_and_writes_cache(config, prefix, fp8):
    from unittest.mock import Mock
    from lightllm.common.attention.backend.backends.sparse_mla.nope import NopeSparseMLAAttConfig
    from lightllm.common.attention.backend.backends.sparse_mla.nope.fa3_prefill import NopeFA3SparseMLAPrefillBackend
    from unit_tests.common.attention.build_info import build_info
    from unit_tests.models.glm5_next.test_fp8_kv import _dequantize_kv_cache, write_fp8_e8m0_packed_kv
    from unit_tests.models.glm5_next.test_nvfp4_kv import dequantize, write_nvfp4_packed_kv

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("GLM prefill kernels require Hopper")
    torch.manual_seed(7204)
    config.update(qk_nope_head_dim=256, v_head_dim=256)
    layer = Glm5NextTransformerLayerInfer(3, config)
    heads, dim, latent_dim = 4, 256, 512
    lengths = [51, 256]
    rows = sum(lengths)
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    latent = torch.randn(rows, 1024, device="cuda", dtype=q.dtype)[:, -latent_dim:].unsqueeze(1)
    wk = torch.randn(heads, dim, latent_dim, device="cuda", dtype=q.dtype) * latent_dim ** -0.5
    wv = torch.randn(heads, latent_dim, dim, device="cuda", dtype=q.dtype) * latent_dim ** -0.5
    weights = SimpleNamespace(
        k_b_proj_=SimpleNamespace(weight=wk),
        v_b_proj_=SimpleNamespace(bmm=lambda x, out: torch.bmm(x, wv, out=out)),
        o_weight_=SimpleNamespace(mm=lambda x: x),
    )
    bounds = torch.tensor([0, lengths[0], rows], device="cuda", dtype=torch.int32)
    kv_lengths = [lengths[0] + prefix, lengths[1]]
    expected_latent = latent
    packed = None
    table = torch.zeros((2, max(kv_lengths)), dtype=torch.int32, device=q.device)
    if prefix:
        history = torch.randn(prefix, 1, latent_dim, device="cuda", dtype=q.dtype)
        slots = torch.randperm(prefix, device="cuda", dtype=torch.int32)
        table[0, :prefix] = slots
        if fp8:
            packed = torch.empty((prefix, 1, 720), dtype=torch.uint8, device="cuda")
            write_fp8_e8m0_packed_kv(history, slots, packed)
            decoded = _dequantize_kv_cache(packed)
        else:
            packed = torch.empty((prefix, 1, 288), dtype=torch.uint8, device="cuda")
            write_nvfp4_packed_kv(history, slots, packed)
            decoded = dequantize(packed)
        expected_latent = torch.cat([decoded[slots.long()], latent])

    # Leave exactly enough room for the history (when present) and both projections.
    workspace = torch.empty(
        (rows + prefix) * (int(bool(prefix)) + heads), 1, latent_dim, device=q.device, dtype=q.dtype
    )
    fmt = "fp8_group64_e8m0" if fp8 else "nvfp4"
    spec = NopeSparseMLAAttConfig(heads, 512, dim ** -0.5, q.dtype, fmt, 2048, 4)
    backend = NopeFA3SparseMLAPrefillBackend("main", 0, spec, build_info())
    state = InferStateInfo()
    state.is_prefill = True
    state.microbatch_index = 0
    state.att_state_role = "main"
    state.attention_backend_manager = SimpleNamespace(get_backend=lambda **kwargs: backend)
    kv_state = SimpleNamespace(get_layer_view=lambda **kwargs: SimpleNamespace(kv=packed))
    state.att_state_manager = SimpleNamespace(get_state=lambda **kwargs: kv_state)
    state.b1_cu_q_seq_len = bounds
    state.b1_cu_kv_seq_len = torch.tensor([0, kv_lengths[0], rows + prefix], device="cuda", dtype=torch.int32)
    state.b_req_idx = torch.arange(2, device=q.device, dtype=torch.int32)
    state.position_ids = torch.cat([torch.arange(prefix, kv_lengths[0]), torch.arange(kv_lengths[1])]).int().cuda()
    state.max_cache_len = prefix
    state.max_q_seq_len = max(lengths)
    state.max_kv_seq_len = max(kv_lengths)
    state.total_token_num = rows + prefix
    state.req_manager = SimpleNamespace(req_to_token_indexs=table)
    state.get_topk_indices_params = {"hidden_states": q}
    metadata = backend.create_att_metadata(state)
    state.att_metadata = {spec: metadata}
    layer.get_fp8_sparse_prefill_workspace = Mock(return_value={"gathered_kv": workspace[:-1]})
    assert layer._projection_plan(state) is None
    layer.get_fp8_sparse_prefill_workspace.return_value = {"gathered_kv": workspace}
    assert layer._projection_plan(state) is not None
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert layer._projection_plan(state) is None
    state.max_kv_seq_len = layer.indexer.index_topk + 1
    assert layer._projection_plan(state) is None
    state.max_kv_seq_len = max(kv_lengths)
    layer._get_qkv = Mock(return_value=(q, latent))
    layer._post_cache_kv = Mock()
    layer.indexer.write_k_pools = Mock()
    layer._tpsp_reduce = lambda input, infer_state: input
    output = layer.context_attention_forward(q, state, weights).view(rows, heads, dim)
    layer._post_cache_kv.assert_called_once_with(latent, state, weights)
    layer.indexer.write_k_pools.assert_called_once_with(q, state, weights, metadata.query_rows)
    assert not hasattr(state, "get_topk_indices_params")
    for queries, keys, actual in zip(q.split(lengths), expected_latent.split(kv_lengths), output.split(lengths)):
        # Independent absorbed MLA reference with FP32 logits and value reduction.
        projected_q = torch.bmm(queries.float().transpose(0, 1), wk.float())
        scores = projected_q @ keys[:, 0].float().T * layer.softmax_scale
        mask = torch.ones_like(scores[0], dtype=torch.bool).triu(1 + keys.size(0) - queries.size(0))
        prob = scores.masked_fill(mask, -torch.inf).softmax(-1)
        expected = torch.bmm(prob @ keys[:, 0].float(), wv.float()).transpose(0, 1)
        torch.testing.assert_close(actual.float(), expected, atol=0.025, rtol=0.025)
