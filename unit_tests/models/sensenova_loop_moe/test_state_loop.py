"""StateLoop 的模型选择、两轮递推和跨请求状态搬运。"""

import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from lightllm.common.attention.state import AttentionStateManager
from lightllm.common.attention.state.bounded_att.ple import PLEState
from lightllm.common.attention.state.bounded_att.state_loop import StateLoopState
from lightllm.common.quantization import Quantcfg
from lightllm.models import get_draft_model_class, get_model_class
from lightllm.models.qwen4_moe.infer_struct import PackedBatchMetadata
from lightllm.models.qwen4_moe.layer_infer.transformer_layer_infer import Qwen4MoeTransformerLayerInfer
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe_mtp.model import Qwen4MoeMTPModel
from lightllm.models.sensenova_loop_moe.layer_infer import StateLoopDFlash2Collector
from lightllm.models.sensenova_loop_moe.model import SenseNovaLoopMoeTpPartModel
from lightllm.models.sensenova_loop_moe.scan import state_loop_scan
from lightllm.models.sensenova_loop_moe.weights import shared_core_layers
from lightllm.server.api_start import _set_envs_and_config
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.config_utils import get_eos_token_ids, is_hybrid_att_model

from unit_tests.models.qwen4_moe.helpers import checkpoint, prepost_checkpoint, qwen4_config, qwen4_weight_environment


@pytest.fixture
def loop_config(config: dict) -> dict:
    return {
        "model_type": "sensenova_loop_moe",
        "text_config": dict(config, num_hidden_layers=6, n_layer=6, model_type="qwen4_moe_text"),
        "loop_spec": {
            "source_layers": 4,
            "prelude_layers": 1,
            "core_layers": 2,
            "loop_passes": 2,
            "coda_layers": 1,
            "stateloop": {
                "input_dim": 64,
                "state_dim": 32,
                "update_type": "selective_ssm",
                "mixer": "segmented_affine_scan",
                "gate_compute_dtype": "float32",
                "state_dtype": "float32",
                "second_pass": "residual_2d",
                "prediction": "diagonal",
                "cache": "innovation_ema",
                "shared_update": True,
                "separate_final_readout": True,
            },
        },
    }


@pytest.mark.parametrize("model_type", ["sensenova_loop_moe", "qwen4_moe_stateloop", "qwen4_moe_loopop"])
def test_no_engram_layout(loop_config: dict, model_type: str, tmp_path: Path) -> None:
    loop_config["model_type"] = model_type
    (tmp_path / "config.json").write_text(json.dumps(loop_config))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [10, 11]}))
    assert get_model_class(loop_config) is SenseNovaLoopMoeTpPartModel
    assert is_hybrid_att_model(model_path=str(tmp_path))
    assert get_eos_token_ids(model_path=str(tmp_path)) == [10, 11]
    model = SenseNovaLoopMoeTpPartModel
    config = model.normalize_model_config(model_config=loop_config)
    assert model.normalize_model_config(model_config=config) == config
    assert config["model_type"] == "sensenova_loop_moe"
    assert config["loop_layer_ids"] == (2, 4)
    assert config["ple_layer_ids"] == []
    assert loop_config["text_config"]["ple_layer_ids"] == [1]
    args = StartArgs(data_type="bfloat16", linear_att_ssm_data_type="float32", tp=1, dp=1, mtp_step=0)
    ids = tuple(range(10, 16))
    states = model.create_bounded_att_states(model_config=config, args=args, model_logical_layer_ids=ids)
    assert not any(isinstance(state, PLEState) for state in states)
    assert isinstance(states[-1], StateLoopState)
    assert states[-1].logical_layer_ids == (12, 14)
    assert states[-1].pending is None
    assert states[-1].get_pd_transfer_regions()[0].byte_end == 2 * 32 * 4
    args.mtp_step = 1
    with pytest.raises(ValueError, match="speculative"):
        model.create_bounded_att_states(model_config=config, args=args, model_logical_layer_ids=ids)
    args.mtp_mode = "dflash2"
    args.mtp_step = 7
    states = model.create_bounded_att_states(model_config=config, args=args, model_logical_layer_ids=ids)
    assert states[-1].pending.shape == (1, 8, 2, 32)
    assert states[-1].get_pd_transfer_regions()[0].byte_end == 2 * 32 * 4
    loop_config["loop_spec"]["stateloop"]["cache"] = "readout"
    with pytest.raises(ValueError, match="StateLoop"):
        model.normalize_model_config(model_config=loop_config)


def test_external_qwen4_mtp(loop_config: dict) -> None:
    """官方 MTP 只读取预测头，目标模型的词嵌入、输出头和 HC 宽度须保持兼容。"""
    model = SenseNovaLoopMoeTpPartModel
    config = model.normalize_model_config(model_config=loop_config)
    args = StartArgs(
        data_type="bfloat16", linear_att_ssm_data_type="float32", tp=1, dp=1, mtp_step=3, mtp_mode="eagle_with_att"
    )
    states = model.create_bounded_att_states(model_config=config, args=args, model_logical_layer_ids=tuple(range(6)))
    assert states[-1].pending.shape == (1, 4, 2, 32)
    cls = get_draft_model_class(model_cfg={"model_type": "qwen4_moe"}, spec_mode=args.mtp_mode)
    assert cls is Qwen4MoeMTPModel
    draft = cls.__new__(cls)
    draft.main_model = SimpleNamespace(config=config)
    draft.mtp_previous_draft_models = []
    draft.config = cls.normalize_model_config(model_config=loop_config["text_config"])
    assert draft.config["ple_layer_ids"] == []
    keys = ["lm_head.weight", "model.language_model.embed_tokens.weight", "mtp.fc_hidden.weight", "mtp.layers.0.x"]
    assert draft._filter_hf_weight_keys(keys=keys) == keys[2:]
    with patch.object(Qwen4MoeTpPartModel, "_verify_params"):
        draft._verify_params()
        for key in ("hidden_size", "hc_count", "vocab_size"):
            with patch.dict(draft.config, {key: config[key] + 1}), pytest.raises(ValueError, match=key):
                draft._verify_params()


def test_qwen4_dflash2_features(tmp_path: Path) -> None:
    """仅拼接各源层最后一轮之后的单路注意力输入。"""
    spec = dict(source_layers=40, prelude_layers=12, core_layers=16)
    model = SimpleNamespace(layers_num=56, config={"loop_spec": spec})
    args = SimpleNamespace(mtp_draft_model_dir=[str(tmp_path)])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35]}}))
    with patch("lightllm.common.basemodel.hidden_collector.get_env_start_args", return_value=args):
        collector = StateLoopDFlash2Collector(model=model)
        config.write_text(json.dumps({"target_layer_ids": [39]}))
        with pytest.raises(ValueError, match="following attention"):
            StateLoopDFlash2Collector(model=model)
    assert collector.layer_ids == {35, 39, 43, 47, 51}
    current = collector.new_instance()
    for layer in range(56):
        mixed = torch.full((2, 1), layer)
        current.add_attention_input(layer_index=layer, hidden=mixed)
        mixed.zero_()
        current.add(layer_index=layer, hidden=torch.zeros((2, 4)))
    assert current._local_hidden().tolist() == [[36, 40, 44, 48, 52]] * 2
    assert not collector.layer_hiddens


@pytest.mark.parametrize(
    "checkpoint_type, expected",
    [
        ("sensenova_loop_moe", "sensenova_loop_moe"),
        ("qwen4_moe_stateloop", "sensenova_loop_moe"),
        ("qwen4_moe_loopop", "sensenova_loop_moe"),
        ("qwen4_moe", "default_model_name"),
        ("sensenova_loop", "default_model_name"),
    ],
)
def test_served_model_name(checkpoint_type: str, expected: str, tmp_path: Path) -> None:
    """按检查点确定缺省服务名，同时保留启动参数指定的名称。"""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": checkpoint_type}))
    args = StartArgs(model_dir=str(tmp_path))
    with patch("lightllm.server.api_start.mp.set_start_method"):
        _set_envs_and_config(args=args)
        assert args.model_name == expected
        args.model_name = "custom-model"
        _set_envs_and_config(args=args)
        assert args.model_name == "custom-model"


def test_core_sharing_requires_identical_non_router_manifest(tmp_path: Path) -> None:
    assert not shared_core_layers(weight_dir=str(tmp_path), loop_layer_ids=(2, 4))
    digests = {}
    for layer in range(1, 5):
        prefix = f"model.language_model.layers.{layer}."
        digests[prefix + "mlp.gate.weight"] = str(layer)
        digests[prefix + "mlp.experts.down_proj"] = "shared"
        digests[prefix + "attn.weight"] = "changed" if layer == 4 else "same"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": digests}))
    (tmp_path / "tensor_sha256.json").write_text(json.dumps(digests))
    assert shared_core_layers(weight_dir=str(tmp_path), loop_layer_ids=(2, 4)) == {3: 1}
    del digests["model.language_model.layers.1.attn.weight"]
    (tmp_path / "tensor_sha256.json").write_text(json.dumps(digests))
    assert not shared_core_layers(weight_dir=str(tmp_path), loop_layer_ids=(2, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("is_prefill", [True, False])
def test_two_pass_scan_matches_token_recurrence(is_prefill: bool) -> None:
    """覆盖变长、非整块、HOLD、冷启动槽及带历史的重排请求。"""
    torch.manual_seed(5518)
    cu = [0, 67, 70, 73] if is_prefill else [0, 1, 2, 3]
    lengths = [cu[1], 0, 19]
    slots = [2, -1, 0]
    dim = 155
    shape = (cu[-1], dim)
    a_log = torch.randn(dim, device="cuda") - 3
    p_diag = torch.randn_like(a_log)
    gamma = torch.tensor([0.3], device="cuda")
    runtime = torch.randn(4, 2, dim, device="cuda")
    expected = runtime.clone()
    previous = reference_s1 = None
    for step in range(2):
        candidate = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        delta = torch.randn(shape, device="cuda") * 10
        actual = state_loop_scan(
            candidate=candidate,
            delta=delta,
            a_log=a_log,
            p_diag=p_diag,
            gamma=gamma,
            previous=previous,
            carry=runtime[:, step],
            cu_seqlens=torch.tensor(cu, dtype=torch.int32, device="cuda"),
            requests=torch.tensor(slots, dtype=torch.int32, device="cuda"),
            lengths=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
            is_prefill=is_prefill,
        )
        target = torch.zeros_like(delta)
        z = -a_log.exp() * F.softplus(delta)
        u = candidate.float() if step == 0 else candidate.float() - p_diag * reference_s1
        for i, req in enumerate(slots):
            if req == -1:
                continue
            carry = expected[req, step]
            if lengths[i] == cu[i + 1] - cu[i]:
                carry.zero_()
            for row in range(cu[i], cu[i + 1]):
                carry = z[row].exp() * carry - z[row].expm1() * u[row]
                target[row] = carry if step == 0 else reference_s1[row] + gamma * carry
            expected[req, step] = carry
        torch.testing.assert_close(actual, target, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(runtime, expected, atol=3e-6, rtol=3e-6)
        previous, reference_s1 = actual, target


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_verify_commits_only_accepted_prefix() -> None:
    """混合宽度下覆盖全拒、部分接受、全接受、HOLD 和请求重排。"""
    torch.manual_seed(5518)
    dim = 155
    state = StateLoopState(
        logical_layer_ids=(27, 43), state_dim=dim, request_capacity=5, tp_rank=0, device="cuda", mtp_step=7
    )
    state.carries.normal_()
    initial = state.carries.clone()
    reference = initial.clone()
    a_log = torch.randn(dim, device="cuda") - 3
    p_diag = torch.randn_like(a_log)
    gamma = torch.tensor([0.1], device="cuda")
    slots, widths, accepted = [2, 0, 3, 4], [8, 4, 3, 1], [1, 2, 3, 1]
    cu = [0, 8, 12, 15, 16]

    def indices(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    batch = PackedBatchMetadata.prepare(
        requests=indices([slot for slot, width in zip(slots, widths, strict=True) for _ in range(width)]),
        lengths=indices([*range(18, 26), *range(13, 17), 7, 8, 9, 0]),
        query_lengths=None,
        token_count=cu[-1],
        hold_request=4,
        decode=True,
    )
    previous = reference_s1 = None
    for step, layer in enumerate(state.logical_layer_ids):
        candidate = torch.randn((cu[-1], dim), device="cuda", dtype=torch.bfloat16)
        delta = torch.randn_like(candidate, dtype=torch.float32)
        actual = state_loop_scan(
            candidate=candidate,
            delta=delta,
            a_log=a_log,
            p_diag=p_diag,
            gamma=gamma,
            previous=previous,
            carry=state.get_layer_view(logical_layer_id=layer),
            pending=state.get_pending_view(logical_layer_id=layer),
            cu_seqlens=batch.b1_cu_q_seq_len,
            requests=batch.active_rows,
            lengths=batch.key_lengths,
            is_prefill=False,
        )
        assert torch.equal(initial, state.carries)
        z = -a_log.exp() * F.softplus(delta)
        u = candidate.float() if step == 0 else candidate.float() - p_diag * reference_s1
        readout = torch.zeros_like(delta)
        for i, req in enumerate(slots[:-1]):
            carry = initial[req, step]
            for pos in range(cu[i], cu[i + 1]):
                carry = z[pos].exp() * carry - z[pos].expm1() * u[pos]
                readout[pos] = carry if step == 0 else reference_s1[pos] + gamma * carry
                if pos == cu[i] + accepted[i] - 1:
                    reference[req, step] = carry
        torch.testing.assert_close(actual, readout, rtol=3e-6, atol=3e-6)
        previous, reference_s1 = actual, readout
    state.commit_bounded_att_state(
        req_indices=indices(slots), accepted_steps=indices(accepted), req_verify_width=indices(widths)
    )
    torch.testing.assert_close(state.carries, reference, rtol=3e-6, atol=3e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_state_loop_prefix_dp_and_pd_roundtrip() -> None:
    """验证跨 TP 读写权限、非对齐前缀、大小页和槽位复用均保存 S1 与原始 M。"""
    states, operators = [], []
    for rank in (0, 1):
        manager = AttentionStateManager(request_capacity=5)
        state = StateLoopState(
            logical_layer_ids=(27, 43), state_dim=2048, request_capacity=5, tp_rank=rank, device="cuda"
        )
        state.initialize_page_pools(big_page_capacity=3, small_page_capacity=2, device="cuda", pin_memory=False)
        manager.register_state(model_role="main", state=state)
        manager.finish_state_registration()
        states.append(state)
        operators.append(manager.get_pd_operator())
    src, dst = states
    src.carries[1].normal_()
    original = src.carries[1].clone()
    assert torch.equal(src.get_layer_view(logical_layer_id=43)[1], original[1])
    page = torch.zeros((2, 16384), dtype=torch.uint8, device="cuda")
    for op, req in zip(operators, (1, 3)):
        op.write_page(
            pd_page_buffers=page,
            pd_page_index=1,
            kind="att_state",
            layouts=op.get_pd_bounded_att_page_layouts(),
            req_idx=req,
            state_token_len=513,
        )
    operators[1].read_page(
        pd_page_buffers=page,
        pd_page_index=1,
        kind="att_state",
        layouts=operators[1].get_pd_bounded_att_page_layouts(),
        req_idx=3,
        state_token_len=513,
    )
    assert torch.equal(dst.carries[3], original)
    src.save_bounded_att_runtime_to_pages(req_indices=[1], state_token_lens=[512], page_kind="big", page_slot_ids=[2])
    dst.copy_big_pages_from_dp(src_page_ids=[2], dst_page_ids=[0], remote_dp_bounded_state=src)
    dst.restore_bounded_att_runtime_from_pages(
        req_indices=[4], state_token_lens=[512], page_kind="big", page_slot_ids=[0]
    )
    assert torch.equal(dst.carries[4], original)
    dst.copy_runtime_state_from_dp(src_req_indices=[1], dst_req_indices=[2], remote_dp_bounded_state=src)
    dst.save_bounded_att_runtime_to_pages(req_indices=[2], state_token_lens=[512], page_kind="small", page_slot_ids=[1])
    dst.reset_bounded_att_state(req_indices=[2])
    assert not dst.carries[2].any()
    dst.restore_bounded_att_runtime_from_pages(
        req_indices=[2], state_token_lens=[512], page_kind="small", page_slot_ids=[1]
    )
    assert torch.equal(dst.carries[2], original)

    # CPU 读回也使用两份状态的同一字节布局，已就绪页不能被覆盖。
    cpu = torch.zeros((2, 16384), dtype=torch.uint8, pin_memory=True)
    layout = operators[0].get_pd_bounded_att_page_layouts()[src.state_name]
    src.write_state_pages_to_cpu(
        page_kind="big",
        page_slot_ids=[2, 2],
        cpu_page_buffers=cpu,
        cpu_page_indices=[0, 1],
        layout=layout,
        cpu_page_ready_flags=[True, False],
    )
    dst.read_state_pages_from_cpu(
        cpu_page_buffers=cpu, cpu_page_indices=[0, 1], big_page_slot_ids=[1, 2], layout=layout
    )
    dst.restore_bounded_att_runtime_from_pages(
        req_indices=[0, 1], state_token_lens=[512, 512], page_kind="big", page_slot_ids=[1, 2]
    )
    assert not dst.carries[0].any()
    assert torch.equal(dst.carries[1], original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_shared_layers_and_state_projections(
    loop_config: dict, weight_environment: StartArgs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """用展开的微型检查点验证独立路由、权重共享、边界和两轮读出。"""
    torch.manual_seed(512)
    model = SenseNovaLoopMoeTpPartModel.__new__(SenseNovaLoopMoeTpPartModel)
    config = model.normalize_model_config(model_config=loop_config)
    config["max_seq_length"] = 64
    weights = prepost_checkpoint(config=config)
    for i in range(6):
        tensors = checkpoint(config=config, layer=i)
        for name, value in tensors.items():
            if i in (3, 4) and not name.endswith(".mlp.gate.weight"):
                value = weights[name.replace(f"layers.{i}.", f"layers.{i - 2}.")].clone()
            weights[name] = value
    shapes = {
        "input_norm": (64,),
        "state_norm": (32,),
        "W_u": (32, 64),
        "W_delta": (32, 64),
        "delta_bias": (32,),
        "A_log": (32,),
        "P_diag": (32,),
        "gamma": (1,),
        "W_feedback": (64, 32),
        "W_out": (64, 32),
    }
    params = {name: torch.randn(shape, dtype=torch.bfloat16) * 0.2 for name, shape in shapes.items()}
    weights.update({f"model.language_model.state_loop.{k}": v for k, v in params.items()})
    save_file(tensors=weights, filename=tmp_path / "model.safetensors")
    index = {k: "model.safetensors" for k in weights}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    digests = {k: k if k.endswith(".mlp.gate.weight") else k.split(".", 4)[-1] for k in weights}
    (tmp_path / "tensor_sha256.json").write_text(json.dumps(digests))
    model.config, model.args, model.data_type = config, weight_environment, torch.bfloat16
    model.weight_dir_, model.quant_cfg = str(tmp_path), Quantcfg(network_config=config)
    model.quant_cfg_path = model.expert_dtype = model.weight_dict = model.prefill_graph = None
    model._init_weights()
    model.load_weights(weight_dict=None)
    model._init_infer_layer()
    assert model.shared_layers == {3: 1, 4: 2}
    for layer, source in model.shared_layers.items():
        first, second = model.trans_layers_weight[source], model.trans_layers_weight[layer]
        assert first.experts.w1 is second.experts.w1
        assert second.experts.layer_num_ == layer
        assert first.moe_gate is not second.moe_gate
        assert second.ngram_embedding is None
        x = torch.randn((1, 32), dtype=torch.bfloat16, device="cuda")
        gate = weights[f"model.language_model.layers.{layer}.mlp.gate.weight"]
        torch.testing.assert_close(second.moe_gate.mm(x), F.linear(input=x, weight=gate.cuda()))

    # 隔离两次更新，输入分别代表各自核心层的完整 HC 残差。
    monkeypatch.setattr(Qwen4MoeTransformerLayerInfer, "_forward", lambda self, residual, **kwargs: residual)
    state = StateLoopState(logical_layer_ids=(2, 4), state_dim=32, request_capacity=2, tp_rank=0, device="cuda")
    info = model.infer_state_class()
    info._qwen4_moe_model = weakref.ref(model)
    info.att_state_manager = AttentionStateManager(request_capacity=2)
    info.att_state_manager.register_state(model_role="main", state=state)
    info.att_state_manager.finish_state_registration()
    info.att_state_role = "main"
    info.b_req_idx = info.qwen4_active_req_idx = torch.tensor([1], dtype=torch.int32, device="cuda")
    info.qwen4_active_kv_seq_len = torch.tensor([1], dtype=torch.int32, device="cuda")
    info.qwen4_b1_cu_q_seq_len = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    params = {k: v.cuda() for k, v in params.items()}

    def norm(x: torch.Tensor, name: str) -> torch.Tensor:
        inv = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + config["rms_norm_eps"])
        return (x.float() * inv * params[name].float()).bfloat16()

    s1 = None
    for i in range(6):
        h = torch.randn((1, 64), device="cuda", dtype=torch.bfloat16)
        result = model.layers_infer[i]._forward(
            residual=h, infer_state=info, layer_weight=model.trans_layers_weight[i], is_prefill=True
        )
        if i not in (2, 4):
            assert torch.equal(result, h)
            continue
        u = norm(x=h, name="input_norm")
        z = -params["A_log"].float().exp() * F.softplus(
            F.linear(input=u.float(), weight=params["W_delta"].float(), bias=params["delta_bias"].float())
        )
        value = F.linear(input=u, weight=params["W_u"]).float()
        if i == 4:
            value -= params["P_diag"].float() * s1
        carry = -z.expm1() * value
        torch.testing.assert_close(state.get_layer_view(logical_layer_id=i)[1], carry[0])
        if i == 2:
            s1 = readout = carry
        else:
            readout = s1 + params["gamma"].float() * carry
        projection = params["W_feedback" if i == 2 else "W_out"]
        expected = h + F.linear(input=norm(x=readout, name="state_norm"), weight=projection)
        torch.testing.assert_close(result, expected)
    assert info.loop_s1 is None
