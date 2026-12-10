"""GDN backends against a sequential fp32 reference."""

from dataclasses import fields
from functools import partial

import pytest
import torch

from lightllm.common.attention_backend.backends.gdn import (
    GDNAttConfig,
    GDNAttInputs,
    NativeGDNAttConfig,
    ReplayGDNAttConfig,
)
from lightllm.common.attention_backend.backends.gdn.native.flashqla_prefill import FlashQLAGDNPrefillBackend
from lightllm.common.attention_backend.backends.gdn.native.triton_decode import TritonGDNDecodeBackend
from lightllm.common.attention_backend.backends.gdn.native.triton_prefill import TritonGDNPrefillBackend
from lightllm.common.attention_backend.backends.gdn.replay.flashqla_prefill import ReplayFlashQLAGDNPrefillBackend
from lightllm.common.attention_backend.backends.gdn.replay.triton_decode import ReplayGDNDecodeBackend
from lightllm.common.attention_backend.backends.gdn.replay.triton_prefill import ReplayGDNPrefillBackend
from unit_tests.common.attention.build_info import build_info
from unit_tests.common.attention.backends.linear_ref import (
    CAPACITY,
    HOLD,
    REQS,
    GDNShape,
    decode_batch,
    gdn_token,
    run_prefill_then_decode,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _flashqla_available():
    try:
        import flash_qla  # noqa: F401
    except Exception:  # a broken build raises more than ImportError
        return False
    return True


class GDNFamily:
    def __init__(self, mtp_step, shape=None):
        self.shape = shape or GDNShape()
        s = self.shape
        self.config = GDNAttConfig(
            s.hk,
            s.hv,
            s.dk,
            s.dv,
            s.width,
            "silu",
            torch.bfloat16,
            state_draft_capacity=mtp_step,
        )
        self.params = {
            "conv_weight": torch.randn(s.conv_channels, s.width, device="cuda").mul_(0.3).bfloat16(),
            "A_log": torch.randn(s.hv, device="cuda").mul_(0.5),
            "dt_bias": torch.randn(s.hv, device="cuda").mul_(0.5),
        }
        self.token_fn = partial(gdn_token, s, self.params)

    def make_state(self, *, replay, mtp_step):
        from lightllm.common.attention_state.bounded_att import (
            ConvSSMStateConfig,
            create_gdn_state,
        )

        s = self.shape
        config = ConvSSMStateConfig((0,), s.hk, s.hv, s.dk, s.dv, s.width - 1, torch.bfloat16, torch.float32)
        mode = "replay" if replay else "native"
        return create_gdn_state(config, CAPACITY, mtp_step=mtp_step, device="cuda", ssm_state_mode=mode)

    def make_inputs(self, rows):
        s = self.shape
        bf16 = dict(device="cuda", dtype=torch.bfloat16)
        return {
            "mixed_qkv": torch.randn(rows, s.conv_channels, **bf16),
            "a": torch.randn(rows, s.hv, **bf16),
            "b": torch.randn(rows, s.hv, **bf16),
            "z": torch.randn(rows, s.hv, s.dv, **bf16),
        }

    def token_args(self, tensors, start, end):
        return (
            tensors["mixed_qkv"][start:end],
            tensors["a"][start:end],
            tensors["b"][start:end],
        )

    def att_inputs(self, tensors, conv, ssm, replay_state):
        return GDNAttInputs(
            **tensors,
            conv_weight=self.params["conv_weight"],
            conv_bias=None,
            A_log=self.params["A_log"],
            dt_bias=self.params["dt_bias"],
            conv_states=conv,
            ssm_states=ssm,
            replay_state=replay_state,
            logical_layer_id=0,
        )

    def alloc_out(self, rows):
        return torch.empty(rows, self.shape.hv, self.shape.dv, device="cuda", dtype=torch.bfloat16)


PREFILL_IMPLS = [
    pytest.param("triton", id="triton-prefill"),
    pytest.param(
        "flashqla",
        id="flashqla-prefill",
        marks=pytest.mark.skipif(not _flashqla_available(), reason="flash_qla not usable"),
    ),
]


@pytest.mark.parametrize("prefill", PREFILL_IMPLS)
@pytest.mark.parametrize("replay", [False, True], ids=["native", "replay"])
@pytest.mark.parametrize(
    "mtp_step,dynamic",
    [(0, False), (2, False), (2, True)],
    ids=["mtp0", "fixed", "dynamic"],
)
def test_gdn_prefill_then_speculative_decode_matches_reference(prefill, replay, mtp_step, dynamic):
    torch.manual_seed(11)
    # FlashQLA's chunk kernel supports only 128-dim key heads, as in Qwen3-Next.
    family = GDNFamily(mtp_step, GDNShape(dk=128, dv=128) if prefill == "flashqla" else None)
    layout = ReplayGDNAttConfig if replay else NativeGDNAttConfig
    family.config = layout(**{field.name: getattr(family.config, field.name) for field in fields(GDNAttConfig)})
    if prefill == "flashqla":
        prefill_cls = ReplayFlashQLAGDNPrefillBackend if replay else FlashQLAGDNPrefillBackend
    else:
        prefill_cls = ReplayGDNPrefillBackend if replay else TritonGDNPrefillBackend
    decode_cls = ReplayGDNDecodeBackend if replay else TritonGDNDecodeBackend
    run_prefill_then_decode(
        family,
        replay=replay,
        mtp_step=mtp_step,
        dynamic=dynamic,
        prefill_backend=prefill_cls(
            role="main",
            att_config=family.config,
            build_info=build_info(),
            microbatch_index=0,
        ),
        decode_backend=decode_cls(
            role="main",
            att_config=family.config,
            build_info=build_info(max_decode_rows_per_request=mtp_step + 1, dynamic_verify=dynamic),
            microbatch_index=0,
        ),
    )


def test_replay_decode_without_speculation_keeps_its_row_offsets():
    config = ReplayGDNAttConfig(2, 2, 16, 16, 4, "silu", torch.bfloat16)
    backend = ReplayGDNDecodeBackend(role="main", att_config=config, build_info=build_info(), microbatch_index=0)
    batch = decode_batch([2, 0, 3], [1, 1, 1], 1, HOLD, None, dynamic=False, graph=True)
    again = backend.create_att_metadata(decode_batch([1, 3, 2], [1, 1, 1], 1, HOLD, None, dynamic=False, graph=True))
    assert torch.equal(again.b1_cu_q_seq_len, torch.arange(4, dtype=torch.int32, device="cuda"))
    # Native state needs no derived tensors: the graph reads b_req_idx, which the caller rewrites in place.
    native = TritonGDNDecodeBackend(
        role="main",
        att_config=NativeGDNAttConfig(2, 2, 16, 16, 4, "silu", torch.bfloat16),
        build_info=build_info(),
        microbatch_index=0,
    ).create_att_metadata(batch)
    assert native.b_conv_buffer_idx is batch.b_req_idx and native.b1_cu_q_seq_len is None


def test_reqs_avoid_the_hold_slot():
    assert HOLD not in REQS
