"""GDN backends and how GDN layers choose them."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend import selector
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.backend.backends.gdn import GDNAttConfig, NativeGDNAttConfig, ReplayGDNAttConfig
from lightllm.common.attention.backend.backends.gdn.native.triton_decode import TritonGDNDecodeBackend
from lightllm.common.attention.backend.backends.gdn.native.triton_prefill import TritonGDNPrefillBackend
from lightllm.common.attention.backend.backends.gdn.replay.triton_decode import ReplayGDNDecodeBackend
import lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk as fla_chunk
from lightllm.server.api_cli import make_argument_parser
from unit_tests.common.attention.build_info import build_info, select_backend


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_out", [False, True])
def test_prefill_output_storage_and_final_state_dtype(monkeypatch, cache_dtype, use_out):
    from lightllm.common.attention.backend.backends.gdn import GDNAttInputs
    from lightllm.common.attention.backend.backends.gdn.native.triton_prefill import TritonGDNPrefillMetadata
    from lightllm.common.attention.backend.kernels.gdn import causal_conv1d, fused_gdn_gating

    ssm_states = torch.zeros((1, 1, 2, 2), dtype=cache_dtype)
    final_state = torch.ones((1, 1, 2, 2), dtype=torch.float32)
    monkeypatch.setattr(fused_gdn_gating, "fused_gdn_gating", lambda _log, a, b, _bias: (a, b))
    monkeypatch.setattr(causal_conv1d, "causal_conv1d_fn", lambda mixed, *args, **kwargs: mixed)
    core = torch.zeros((1, 1, 1, 2), dtype=cache_dtype)
    monkeypatch.setattr(fla_chunk, "chunk_gated_delta_rule", lambda **kwargs: (core, final_state))
    att_config = GDNAttConfig(
        num_k_heads=1,
        num_v_heads=1,
        k_head_dim=2,
        v_head_dim=2,
        conv_kernel_size=2,
        activation="silu",
        dtype=cache_dtype,
    )
    zeros = torch.zeros((1, 1), dtype=cache_dtype)
    att_inputs = GDNAttInputs(
        mixed_qkv=torch.zeros((1, 6), dtype=cache_dtype),
        a=zeros,
        b=zeros,
        z=torch.zeros((1, 1, 2), dtype=cache_dtype),
        conv_weight=None,
        conv_bias=None,
        A_log=None,
        dt_bias=None,
        conv_states=torch.zeros((1, 6, 1), dtype=cache_dtype),
        ssm_states=ssm_states,
    )
    index = torch.tensor([0], dtype=torch.int64)
    att_metadata = TritonGDNPrefillMetadata(
        b_conv_buffer_idx=index,
        b_ssm_buffer_idx=index,
        b1_cu_q_seq_len=torch.tensor([0, 1], dtype=torch.int32),
        has_initial_state=index > 0,
    )
    out = torch.full((1, 1, 2), float("nan"), dtype=cache_dtype) if use_out else None

    result = TritonGDNPrefillBackend(
        role="main", att_config=att_config, build_info=build_info(), microbatch_index=0
    ).forward(InferStateInfo(), att_metadata, att_inputs, out=out)

    assert result.data_ptr() == (out if use_out else core).data_ptr()
    assert torch.equal(result, core.squeeze(0))
    assert ssm_states.dtype == cache_dtype
    assert torch.equal(ssm_states, final_state.to(cache_dtype))


def _decode_batch(b_req_idx, *, req_to_mtp_state_index=None, hold=-1):
    from unit_tests.common.attention.backends.step_fixture import make_infer_state

    state = make_infer_state(
        req_to_token_indexs=torch.zeros((8, 4), dtype=torch.int32),
        b_req_idx=b_req_idx,
        b_seq_len=torch.ones_like(b_req_idx),
        batch_size=b_req_idx.shape[0],
        max_kv_seq_len=1,
        total_token_num=b_req_idx.shape[0],
        pad_req_idx=hold,
        b_mtp_index=torch.zeros_like(b_req_idx),
    )
    if req_to_mtp_state_index is not None:
        state.att_state_manager = SimpleNamespace(
            get_bounded_attention_states=lambda role: (
                SimpleNamespace(mtp_state_index=req_to_mtp_state_index, get_state_type=lambda: "gdn"),
            )
        )
    return state


def test_decode_uses_request_slots_without_speculation():
    b_req_idx = torch.tensor([2, 4], dtype=torch.int32)
    att_metadata = TritonGDNDecodeBackend(
        role="main",
        att_config=gdn_config(),
        build_info=build_info(),
        microbatch_index=0,
    ).create_att_metadata(_decode_batch(b_req_idx))

    assert att_metadata.b_conv_buffer_idx is b_req_idx and att_metadata.b_ssm_buffer_idx is b_req_idx
    assert att_metadata.b1_cu_q_seq_len is None and att_metadata.b_num_accepted_tokens is None
    replay_args = ReplayGDNDecodeBackend(
        role="main",
        att_config=ReplayGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16),
        build_info=build_info(),
        microbatch_index=0,
    ).create_att_metadata(_decode_batch(b_req_idx))
    torch.testing.assert_close(replay_args.b1_cu_q_seq_len, torch.tensor([0, 1, 2], dtype=torch.int32))


def test_decode_groups_fixed_speculative_rows():
    b_req_idx = torch.tensor([2, 2, 2, 4, 4, 4], dtype=torch.int32)
    req_to_mtp_state_index = torch.tensor([0, 0, 1, 0, 2, 0], dtype=torch.int32)
    batch = _decode_batch(b_req_idx, req_to_mtp_state_index=req_to_mtp_state_index)

    att_metadata = TritonGDNDecodeBackend(
        role="main",
        att_config=gdn_config(),
        build_info=build_info(max_decode_rows_per_request=3),
        microbatch_index=0,
    ).create_att_metadata(batch)

    torch.testing.assert_close(att_metadata.b1_cu_q_seq_len, torch.tensor([0, 3, 6], dtype=torch.int32))
    torch.testing.assert_close(att_metadata.b_conv_buffer_idx, torch.tensor([2, 4], dtype=torch.int32))
    torch.testing.assert_close(att_metadata.b_num_accepted_tokens, torch.tensor([2, 3], dtype=torch.int32))
    torch.testing.assert_close(
        att_metadata.b_ssm_buffer_idx, torch.tensor([[6, 7, 8], [12, 13, 14]], dtype=torch.int32)
    )
    assert att_metadata.max_draft_tokens == 2
    # Replay state keeps one SSM slot per request.
    replay_args = ReplayGDNDecodeBackend(
        role="main",
        att_config=ReplayGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16),
        build_info=build_info(max_decode_rows_per_request=3),
        microbatch_index=0,
    ).create_att_metadata(batch)
    torch.testing.assert_close(replay_args.b_ssm_buffer_idx, torch.tensor([2, 4], dtype=torch.int32))


def test_decode_groups_dynamic_speculative_rows(monkeypatch):
    from lightllm.common.attention.backend.kernels.gdn import mtp_state_params

    b_req_idx = torch.tensor([2, 2, 4, 4, 4], dtype=torch.int32)
    req_to_mtp_state_index = torch.tensor([0, 0, 1, 0, 2, 0], dtype=torch.int32)
    expected_cu_q_seq_len = torch.tensor([0, 2, 5, 5, 5, 5], dtype=torch.int32)
    expected_conv_buffer_idx = torch.tensor([2, 4, 5, 5, 5], dtype=torch.int32)
    expected_num_accepted_tokens = torch.tensor([2, 3, 1, 1, 1], dtype=torch.int32)
    build_calls = []

    def build_params(**kwargs):
        build_calls.append(kwargs)
        return (
            expected_cu_q_seq_len,
            expected_conv_buffer_idx,
            expected_num_accepted_tokens,
        )

    monkeypatch.setattr(mtp_state_params, "build_dynamic_mtp_linear_att_state_params", build_params)
    batch = _decode_batch(b_req_idx, req_to_mtp_state_index=req_to_mtp_state_index, hold=5)

    att_metadata = TritonGDNDecodeBackend(
        role="main",
        att_config=gdn_config(),
        build_info=build_info(max_decode_rows_per_request=3, dynamic_verify=True),
        microbatch_index=0,
    ).create_att_metadata(batch)

    assert att_metadata.b1_cu_q_seq_len is expected_cu_q_seq_len
    assert att_metadata.b_conv_buffer_idx is expected_conv_buffer_idx
    assert att_metadata.b_num_accepted_tokens is expected_num_accepted_tokens
    torch.testing.assert_close(
        att_metadata.b_ssm_buffer_idx,
        torch.tensor(
            [[6, 7, 8], [12, 13, 14], [15, 16, 17], [15, 16, 17], [15, 16, 17]],
            dtype=torch.int32,
        ),
    )
    assert len(build_calls) == 1
    assert build_calls[0]["b_req_idx"] is batch.b_req_idx
    assert build_calls[0]["b_mtp_index"] is batch.b_mtp_index
    assert build_calls[0]["req_to_mtp_state_index"] is req_to_mtp_state_index
    assert build_calls[0]["hold_req_id"] == 5


def gdn_config(**fields) -> NativeGDNAttConfig:
    return NativeGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16, **fields)


def test_auto_selection_validates_flashqla(monkeypatch):
    validate_calls = []
    flashqla = ModuleType("flash_qla")
    flashqla.chunk_gated_delta_rule = lambda **kwargs: ("flashqla", kwargs)
    monkeypatch.setitem(sys.modules, "flash_qla", flashqla)

    def available(backend_cls, role, att_config, build_info):
        validate_calls.append(backend_cls.__name__)
        return True

    monkeypatch.setattr(selector, "runtime_is_available", available)
    backend = select_backend(gdn_config(), "prefill", "auto", build_info=build_info(), microbatch_index=0)

    assert type(backend).__name__ == "FlashQLAGDNPrefillBackend"
    assert validate_calls == ["FlashQLAGDNPrefillBackend"]


def test_auto_selection_falls_back_to_triton_when_flashqla_fails_validation(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "flash_qla", SimpleNamespace(chunk_gated_delta_rule=None))
    monkeypatch.setattr(
        selector,
        "runtime_is_available",
        lambda backend_cls, role, att_config, build_info: False,
    )
    backend = select_backend(gdn_config(), "prefill", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == "TritonGDNPrefillBackend"


@pytest.mark.parametrize(
    "replay, prefill, decode",
    [
        (False, "FlashQLAGDNPrefillBackend", "TritonGDNDecodeBackend"),
        (True, "ReplayFlashQLAGDNPrefillBackend", "ReplayGDNDecodeBackend"),
    ],
)
def test_replay_state_selects_the_state_kind(monkeypatch, replay, prefill, decode):
    from lightllm.common.attention.backend.backends.gdn import ReplayGDNAttConfig

    monkeypatch.setitem(sys.modules, "flash_qla", SimpleNamespace(chunk_gated_delta_rule=None))
    monkeypatch.setattr(
        selector,
        "runtime_is_available",
        lambda backend_cls, role, att_config, build_info: True,
    )
    config = ReplayGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16) if replay else gdn_config()
    assert (
        type(
            select_backend(
                config,
                "prefill",
                "flashqla",
                build_info=build_info(),
                microbatch_index=0,
            )
        ).__name__
        == prefill
    )
    assert (
        type(select_backend(config, "decode", "triton", build_info=build_info(), microbatch_index=0)).__name__ == decode
    )


def test_linear_layers_read_their_family_backend():
    args = SimpleNamespace(att_backend={"gdn.prefill": "triton", "gdn.decode": "triton"})
    family = selector.get_platform_registry()[type(gdn_config())]
    for phase in ("prefill", "decode"):
        assert args.att_backend.get(f"{family.name}.{phase}", "auto") == "triton"
    args.att_backend = {}
    assert args.att_backend.get(f"{family.name}.prefill", "auto") == "auto"


def test_cli_accepts_family_phase_backends():
    args = make_argument_parser().parse_args(
        [
            "--att_backend",
            "gqa.prefill=fa3",
            "gdn.prefill=flashqla",
            "gqa.decode=flashinfer",
            "gdn.decode=triton",
        ]
    )

    assert args.att_backend == {
        "gqa.prefill": "fa3",
        "gdn.prefill": "flashqla",
        "gqa.decode": "flashinfer",
        "gdn.decode": "triton",
    }


@pytest.mark.parametrize("replay", [False, True])
def test_flashqla_runtime_probe_tolerance_and_guards(monkeypatch, replay):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for FlashQLA runtime probe test")

    from lightllm.common.attention.backend.backends.gdn import ReplayGDNAttConfig
    from lightllm.common.attention.backend.backends.gdn.native.flashqla_prefill import FlashQLAGDNPrefillBackend
    from lightllm.common.attention.backend.backends.gdn.replay.flashqla_prefill import (
        ReplayFlashQLAGDNPrefillBackend,
    )
    from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
    )

    backend_cls = ReplayFlashQLAGDNPrefillBackend if replay else FlashQLAGDNPrefillBackend
    config = ReplayGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16) if replay else gdn_config()
    captured_q = []

    def fake_chunk_gated_delta_rule(**kwargs):
        out, state = fla_chunk_gated_delta_rule(**kwargs)
        captured_q.append(kwargs["q"].clone())
        if fake_mode == "nan":
            out = out.clone()
            out[0, 0, 0, 0] = float("nan")
        elif fake_mode != 0.0:
            out = (out.float() + fake_mode).to(out.dtype)
            state = state + fake_mode
        return out, state

    monkeypatch.setitem(sys.modules, "flash_qla", SimpleNamespace(chunk_gated_delta_rule=fake_chunk_gated_delta_rule))

    fake_mode = 0.025
    backend_cls.check_runtime_available("main", config, build_info())
    backend_cls.check_runtime_available("main", config, build_info())
    # 固定随机种子后，两次探针生成的输入应完全一致，且容忍正常 BF16 偏差。
    torch.testing.assert_close(captured_q[0], captured_q[1], rtol=0, atol=0)

    fake_mode = "nan"
    with pytest.raises(RuntimeError, match="non-finite"):
        backend_cls.check_runtime_available("main", config, build_info())

    fake_mode = 0.5
    with pytest.raises(RuntimeError, match="mismatch"):
        backend_cls.check_runtime_available("main", config, build_info())
