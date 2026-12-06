"""CPU integration checks for Qwen3's optional fused QK normalization/RoPE.

Only GPU kernels and model-loading dependencies are replaced. The real layer
module and environment parser run against real CPU tensors; these tests do not
claim to validate Triton arithmetic or CUDA performance.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
FLAG = "LIGHTLLM_QWEN3_FUSED_QK_NORM_ROPE"


@pytest.fixture
def qwen3_module(monkeypatch):
    def stub(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    def load(name, relative_path):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    class LlamaLayer:
        def __init__(self, layer_num, network_config):
            self.parent_init = (layer_num, network_config)

    def unexpected_kernel(*args, **kwargs):
        raise AssertionError("Test did not install the expected kernel substitute")

    stub("lightllm.utils.log_utils", init_logger=lambda name: SimpleNamespace())
    stub("easydict", EasyDict=dict)
    load("lightllm.utils.envs_utils", "lightllm/utils/envs_utils.py")
    load("lightllm.utils.device_utils", "lightllm/utils/device_utils.py")
    stub(
        "lightllm.models.qwen3.layer_weights.transformer_layer_weight",
        Qwen3TransformerLayerWeight=object,
    )
    stub(
        "lightllm.models.llama.layer_infer.transformer_layer_infer",
        LlamaTransformerLayerInfer=LlamaLayer,
    )
    stub("lightllm.models.llama.infer_struct", LlamaInferStateInfo=object)
    stub("lightllm.models.llama.triton_kernel.rotary_emb", rotary_emb_fwd=unexpected_kernel)
    stub(
        "lightllm.common.basemodel.triton_kernel.norm.qk_norm_rope",
        qk_rmsnorm_rope_forward=unexpected_kernel,
    )
    return load("_qwen3_qk_norm_rope_integration", "lightllm/models/qwen3/layer_infer/transformer_layer_infer.py")


@pytest.mark.parametrize("value, expected", [(None, False), ("0", False), ("false", False), ("1", True), ("ON", True)])
def test_initialization_reads_opt_in_flag(qwen3_module, monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)
    config = {"head_dim": 128}
    layer = qwen3_module.Qwen3TransformerLayerInfer(3, config)
    assert layer.parent_init == (3, config)
    assert layer.head_dim_ == 128
    assert layer.use_fused_qk_norm_rope is expected


def make_case(module, monkeypatch, dtype=torch.float16, head_dim=64, enabled=True, balance=False):
    monkeypatch.setenv(FLAG, "1" if enabled else "0")
    module.enable_env_vars.cache_clear()
    layer = module.Qwen3TransformerLayerInfer(0, {"head_dim": head_dim})
    layer.embed_dim_ = 4
    layer.tp_q_head_num_ = 4
    layer.tp_k_head_num_ = 2
    layer.tp_v_head_num_ = 2
    layer.eps_ = 1e-6
    tokens = 3
    q = torch.arange(tokens, dtype=dtype)[:, None].expand(tokens, 4 * head_dim).clone() + 1
    kv = torch.empty((tokens, 4 * head_dim), dtype=dtype)
    kv[:, : 2 * head_dim] = torch.arange(tokens, dtype=dtype)[:, None] + 3
    kv[:, 2 * head_dim :] = torch.arange(tokens, dtype=dtype)[:, None] - 5
    original_q, original_kv = q.clone(), kv.clone()
    events = []
    input_tensor = torch.arange(tokens * layer.embed_dim_, dtype=dtype).view(1, tokens, layer.embed_dim_)
    gathered = input_tensor.view(tokens, layer.embed_dim_) + 1

    def gather(input_tensor_arg, infer_state):
        events.append("gather")
        assert input_tensor_arg.shape == (tokens, layer.embed_dim_)
        return gathered

    layer._tpsp_allgather = gather

    class Projection:
        def __init__(self, name, output):
            self.name, self.output = name, output

        def mm(self, input_tensor_arg):
            events.append(self.name)
            assert input_tensor_arg is gathered
            return self.output

    class Norm:
        platform = module.Platform.CUDA
        q_weight = torch.ones(head_dim, dtype=dtype)
        k_weight = torch.full((head_dim,), 2, dtype=dtype)

        def __call__(self, q_arg, k_arg, eps):
            events.append("norm")
            assert eps == layer.eps_
            check_views(q_arg, k_arg)
            q_arg.add_(1)
            k_arg.add_(2)

    norm = Norm()

    def check_views(q_arg, k_arg):
        assert q_arg is q
        assert k_arg.shape == (tokens, 2 * head_dim)
        assert k_arg.data_ptr() == kv.data_ptr()
        assert k_arg.stride(0) == kv.stride(0)
        assert not k_arg.is_contiguous()

    state = SimpleNamespace(
        position_cos=torch.ones((tokens, head_dim // 2), dtype=dtype),
        position_sin=torch.zeros((tokens, head_dim // 2), dtype=dtype),
        need_dp_prefill_balance=balance,
    )

    def rotary(q_arg, k_arg, cos, sin):
        events.append("rotary")
        assert q_arg.shape == (tokens, 4, head_dim)
        assert k_arg.shape == (tokens, 2, head_dim)
        assert cos is state.position_cos and sin is state.position_sin
        assert torch.equal(q_arg.reshape_as(q), original_q + 1)
        assert torch.equal(k_arg.reshape(tokens, -1), original_kv[:, : 2 * head_dim] + 2)
        q_arg.mul_(2)
        k_arg.mul_(3)

    def fused(q_arg, k_arg, wq, wk, cos, sin, eps):
        events.append("fused")
        check_views(q_arg, k_arg)
        assert wq is norm.q_weight and wk is norm.k_weight
        assert cos is state.position_cos and sin is state.position_sin
        assert eps == layer.eps_
        q_arg.add_(10)
        k_arg.add_(20)
        return q_arg, k_arg

    def unbalance(data):
        events.append("unbalance_q" if data.ndim == 2 else "unbalance_kv")
        assert "fused" in events or "rotary" in events
        return data.flip(0)

    state._all_to_all_unbalance_get = unbalance
    monkeypatch.setattr(module, "rotary_emb_fwd", rotary)
    monkeypatch.setattr(module, "qk_rmsnorm_rope_forward", fused)
    weights = SimpleNamespace(q_proj=Projection("q_proj", q), kv_proj=Projection("kv_proj", kv), qk_norm_weight_=norm)
    return SimpleNamespace(
        layer=layer,
        state=state,
        weights=weights,
        input=input_tensor,
        q=q,
        kv=kv,
        original_q=original_q,
        original_kv=original_kv,
        events=events,
    )


def assert_result(case, q_out, kv_out, fused, balance=False):
    dim = case.layer.head_dim_
    expected_q = case.original_q + 10 if fused else (case.original_q + 1) * 2
    expected_kv = case.original_kv.clone()
    expected_kv[:, : 2 * dim] = (
        case.original_kv[:, : 2 * dim] + 20 if fused else (case.original_kv[:, : 2 * dim] + 2) * 3
    )
    if balance:
        expected_q, expected_kv = expected_q.flip(0), expected_kv.flip(0)
    else:
        assert q_out is case.q
        assert kv_out.data_ptr() == case.kv.data_ptr()
    assert q_out.shape == (3, 4 * dim)
    assert kv_out.shape == (3, 4, dim)
    assert torch.equal(q_out, expected_q)
    assert torch.equal(kv_out.reshape(3, -1), expected_kv)
    assert torch.equal(case.kv[:, 2 * dim :], case.original_kv[:, 2 * dim :])


def test_disabled_fusion_preserves_original_pipeline(qwen3_module, monkeypatch):
    case = make_case(qwen3_module, monkeypatch, enabled=False)
    q_out, kv_out = case.layer._get_qkv(case.input, case.state, case.weights)
    assert case.events == ["gather", "q_proj", "kv_proj", "norm", "rotary"]
    assert_result(case, q_out, kv_out, fused=False)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("balance", [False, True])
def test_fusion_updates_q_and_strided_k_before_dp_reordering(qwen3_module, monkeypatch, dtype, head_dim, balance):
    case = make_case(qwen3_module, monkeypatch, dtype=dtype, head_dim=head_dim, balance=balance)
    q_out, kv_out = case.layer._get_qkv(case.input, case.state, case.weights)
    expected_events = ["gather", "q_proj", "kv_proj", "fused"]
    if balance:
        expected_events += ["unbalance_q", "unbalance_kv"]
    assert case.events == expected_events
    assert_result(case, q_out, kv_out, fused=True, balance=balance)


@pytest.mark.parametrize(
    "unsupported",
    ["platform", "dtype", "head_dim", "cos_dtype", "sin_dtype", "partial_rope", "weight_dtype", "weight_dim"],
)
def test_unsupported_configuration_uses_original_pipeline(qwen3_module, monkeypatch, unsupported):
    case = make_case(
        qwen3_module,
        monkeypatch,
        dtype=torch.float32 if unsupported == "dtype" else torch.float16,
        head_dim=32 if unsupported == "head_dim" else 64,
    )
    if unsupported == "platform":
        case.weights.qk_norm_weight_.platform = qwen3_module.Platform.MUSA
    elif unsupported == "cos_dtype":
        case.state.position_cos = case.state.position_cos.float()
    elif unsupported == "sin_dtype":
        case.state.position_sin = case.state.position_sin.float()
    elif unsupported == "partial_rope":
        case.state.position_cos = case.state.position_cos[:, :16]
        case.state.position_sin = case.state.position_sin[:, :16]
    elif unsupported == "weight_dtype":
        case.weights.qk_norm_weight_.q_weight = case.weights.qk_norm_weight_.q_weight.float()
    elif unsupported == "weight_dim":
        case.weights.qk_norm_weight_.k_weight = torch.ones(32, dtype=torch.float16)
    q_out, kv_out = case.layer._get_qkv(case.input, case.state, case.weights)
    assert case.events == ["gather", "q_proj", "kv_proj", "norm", "rotary"]
    assert_result(case, q_out, kv_out, fused=False)
