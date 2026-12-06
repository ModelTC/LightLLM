"""GDN backends, how GDN layers choose them, and the FlashQLA validator."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from lightllm.common.attention import selector
from lightllm.common.attention.backends.gdn import GDNAttConfig
from lightllm.common.attention.backends.gdn.native.triton import (
    TritonGDNDecodeBackend,
    TritonGDNPrefillBackend,
)
from lightllm.common.attention.backends.gdn.replay.triton import ReplayGDNDecodeBackend
import lightllm.common.attention.kernels.gdn.third_party_fla.ops.chunk as fla_chunk
from lightllm.models.qwen3next.config import Qwen3NextResourceConfig
from lightllm.server.api_cli import make_argument_parser
import lightllm.utils.backend_validator as backend_validator
from unit_tests.common.attention.build_info import build_info


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_out", [False, True])
def test_prefill_output_storage_and_final_state_dtype(monkeypatch, cache_dtype, use_out):
    from lightllm.common.attention.backends.gdn import GDNAttConfig, GDNAttInputs
    from lightllm.common.attention.backends.gdn.native.triton import GDNPrefillMetadata
    from lightllm.common.attention.kernels.gdn import causal_conv1d, fused_gdn_gating

    ssm_states = torch.zeros((1, 1, 2, 2), dtype=cache_dtype)
    final_state = torch.ones((1, 1, 2, 2), dtype=torch.float32)
    monkeypatch.setattr(fused_gdn_gating, "fused_gdn_gating", lambda _log, a, b, _bias: (a, b))
    monkeypatch.setattr(causal_conv1d, "causal_conv1d_fn", lambda mixed, *args, **kwargs: mixed)
    core = torch.zeros((1, 1, 1, 2), dtype=cache_dtype)
    monkeypatch.setattr(
        TritonGDNPrefillBackend,
        "load_chunk_kernel",
        staticmethod(lambda: lambda **kwargs: (core, final_state)),
    )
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
    att_metadata = GDNPrefillMetadata(
        conv_idx=index,
        ssm_idx=index,
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
        has_initial_state=index > 0,
    )
    out = torch.full((1, 1, 2), float("nan"), dtype=cache_dtype) if use_out else None

    result = TritonGDNPrefillBackend(role="main", att_config=att_config, build_info=build_info()).forward(
        att_metadata, att_inputs, out=out
    )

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
            get_bounded_attention_states=lambda role: (SimpleNamespace(mtp_state_index=req_to_mtp_state_index),)
        )
    return state


def test_decode_uses_request_slots_without_speculation():
    b_req_idx = torch.tensor([2, 4], dtype=torch.int32)
    att_metadata = TritonGDNDecodeBackend(
        role="main", att_config=gdn_config(), build_info=build_info()
    ).create_att_metadata(_decode_batch(b_req_idx))

    assert att_metadata.conv_idx is b_req_idx and att_metadata.ssm_idx is b_req_idx
    assert att_metadata.cu_seqlens is None and att_metadata.num_accepted_tokens is None
    replay_args = ReplayGDNDecodeBackend(
        role="main", att_config=gdn_config(use_ssm_replay=True), build_info=build_info()
    ).create_att_metadata(_decode_batch(b_req_idx))
    torch.testing.assert_close(replay_args.cu_seqlens, torch.tensor([0, 1, 2], dtype=torch.int32))


def test_decode_groups_fixed_speculative_rows():
    b_req_idx = torch.tensor([2, 2, 2, 4, 4, 4], dtype=torch.int32)
    req_to_mtp_state_index = torch.tensor([0, 0, 1, 0, 2, 0], dtype=torch.int32)
    batch = _decode_batch(b_req_idx, req_to_mtp_state_index=req_to_mtp_state_index)

    att_metadata = TritonGDNDecodeBackend(
        role="main", att_config=gdn_config(), build_info=build_info(max_decode_rows_per_request=3)
    ).create_att_metadata(batch)

    torch.testing.assert_close(att_metadata.cu_seqlens, torch.tensor([0, 3, 6], dtype=torch.int32))
    torch.testing.assert_close(att_metadata.conv_idx, torch.tensor([2, 4], dtype=torch.int32))
    torch.testing.assert_close(att_metadata.num_accepted_tokens, torch.tensor([2, 3], dtype=torch.int32))
    torch.testing.assert_close(att_metadata.ssm_idx, torch.tensor([[6, 7, 8], [12, 13, 14]], dtype=torch.int32))
    assert att_metadata.max_draft_tokens == 2
    # Replay state keeps one SSM slot per request.
    replay_args = ReplayGDNDecodeBackend(
        role="main", att_config=gdn_config(use_ssm_replay=True), build_info=build_info(max_decode_rows_per_request=3)
    ).create_att_metadata(batch)
    torch.testing.assert_close(replay_args.ssm_idx, torch.tensor([2, 4], dtype=torch.int32))


def test_decode_groups_dynamic_speculative_rows(monkeypatch):
    from lightllm.common.attention.kernels.gdn import mtp_state_params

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
        role="main", att_config=gdn_config(), build_info=build_info(max_decode_rows_per_request=3, dynamic_verify=True)
    ).create_att_metadata(batch)

    assert att_metadata.cu_seqlens is expected_cu_q_seq_len
    assert att_metadata.conv_idx is expected_conv_buffer_idx
    assert att_metadata.num_accepted_tokens is expected_num_accepted_tokens
    torch.testing.assert_close(
        att_metadata.ssm_idx,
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


def test_triton_prefill_uses_the_in_tree_chunk_kernel():
    assert (
        TritonGDNPrefillBackend(role="main", att_config=gdn_config(), build_info=build_info()).chunk_gated_delta_rule
        is fla_chunk.chunk_gated_delta_rule
    )


def gdn_config(**fields) -> GDNAttConfig:
    return GDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16, **fields)


def test_auto_selection_validates_flashqla(monkeypatch):
    validate_calls = []
    flashqla = ModuleType("flash_qla")
    flashqla.chunk_gated_delta_rule = lambda **kwargs: ("flashqla", kwargs)
    monkeypatch.setitem(sys.modules, "flash_qla", flashqla)

    backend = selector.select(
        gdn_config(),
        "prefill",
        "auto",
        runtime_available=lambda name, backend_cls, att_config: validate_calls.append(name) or True,
        build_info=build_info(),
    )

    assert type(backend).__name__ == "FlashQLAGDNPrefillBackend"
    assert backend.chunk_gated_delta_rule(q="q")[0] == "flashqla"
    assert validate_calls == ["flashqla"]


def test_auto_selection_falls_back_to_triton_when_flashqla_fails_validation(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "flash_qla", SimpleNamespace(chunk_gated_delta_rule=None))
    backend = selector.select(
        gdn_config(),
        "prefill",
        "auto",
        runtime_available=lambda name, backend_cls, att_config: False,
        build_info=build_info(),
    )
    assert type(backend).__name__ == "TritonGDNPrefillBackend"


@pytest.mark.parametrize(
    "replay, prefill, decode",
    [
        (False, "FlashQLAGDNPrefillBackend", "TritonGDNDecodeBackend"),
        (True, "ReplayFlashQLAGDNPrefillBackend", "ReplayGDNDecodeBackend"),
    ],
)
def test_replay_state_selects_the_state_kind(monkeypatch, replay, prefill, decode):
    monkeypatch.setitem(sys.modules, "flash_qla", SimpleNamespace(chunk_gated_delta_rule=None))
    config = gdn_config(use_ssm_replay=replay)
    assert (
        type(
            selector.select(
                config,
                "prefill",
                "flashqla",
                runtime_available=lambda name, backend_cls, att_config: True,
                build_info=build_info(),
            )
        ).__name__
        == prefill
    )
    assert type(selector.select(config, "decode", "triton", build_info=build_info())).__name__ == decode


def test_linear_layers_read_the_second_backend_value():
    args = SimpleNamespace(
        llm_prefill_att_backend=["fa3", "triton"],
        llm_decode_att_backend=["flashinfer", "triton"],
    )
    for phase in ("prefill", "decode"):
        assert selector.requested_backend_name(args, phase, gdn_config()) == "triton"
    args.llm_prefill_att_backend = ["fa3"]
    assert selector.requested_backend_name(args, "prefill", gdn_config()) == "auto"


def test_flashqla_validation_loads_linear_cache_config(monkeypatch):
    linear_config = SimpleNamespace(
        tp_world_size=2,
        global_linear_k_heads=4,
        global_linear_v_heads=8,
        head_linear_k_dim=8,
        head_linear_v_dim=16,
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=torch.float32,
    )
    load_calls = []
    monkeypatch.setattr(
        Qwen3NextResourceConfig,
        "load_from_args",
        staticmethod(lambda: load_calls.append(True) or linear_config),
    )

    kernel_calls = []

    def kernel(**kwargs):
        kernel_calls.append(kwargs)
        return kwargs["q"], kwargs["initial_state"]

    flashqla = ModuleType("flash_qla")
    flashqla.chunk_gated_delta_rule = kernel
    monkeypatch.setitem(sys.modules, "flash_qla", flashqla)
    monkeypatch.setattr(fla_chunk, "chunk_gated_delta_rule", kernel)

    original_randn = torch.randn
    original_rand = torch.rand
    original_tensor = torch.tensor

    def cpu_randn(*args, **kwargs):
        kwargs.pop("device", None)
        return original_randn(*args, **kwargs)

    def cpu_rand(*args, **kwargs):
        kwargs.pop("device", None)
        return original_rand(*args, **kwargs)

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(backend_validator.torch, "randn", cpu_randn)
    monkeypatch.setattr(backend_validator.torch, "rand", cpu_rand)
    monkeypatch.setattr(backend_validator.torch, "tensor", cpu_tensor)
    monkeypatch.setattr(backend_validator.torch.cuda, "synchronize", lambda: None)

    success, error = backend_validator._validate_flashqla()

    assert success is True
    assert error is None
    assert load_calls == [True]
    assert len(kernel_calls) == 2
    assert kernel_calls[0]["q"].shape == (1, 64, 2, 8)
    assert kernel_calls[0]["v"].shape == (1, 64, 4, 16)
    assert kernel_calls[0]["q"].dtype == torch.bfloat16
    assert kernel_calls[0]["initial_state"].shape == (1, 4, 8, 16)
    assert kernel_calls[0]["initial_state"].dtype == torch.float32


def test_cli_accepts_linear_backend_at_index_one():
    args = make_argument_parser().parse_args(
        [
            "--llm_prefill_att_backend",
            "fa3",
            "flashqla",
            "--llm_decode_att_backend",
            "flashinfer",
            "triton",
        ]
    )

    assert args.llm_prefill_att_backend == ["fa3", "flashqla"]
    assert args.llm_decode_att_backend == ["flashinfer", "triton"]
