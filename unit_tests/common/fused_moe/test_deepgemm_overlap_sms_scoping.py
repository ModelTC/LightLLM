import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    deepgemm as dg_mod,
    prefill_decode_sync as pds_mod,
    use_full_deepgemm_sms,
    use_overlap_deepgemm_sms,
)
from lightllm.distributed import communication_op
from lightllm.distributed.communication_op import (
    DistributeGroupManager,
    _should_scope_deepgemm_overlap_sms,
)


def test_should_scope_deepgemm_overlap_sms_policy(monkeypatch):
    decode_args = SimpleNamespace(
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    prefill_args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    normal_args = SimpleNamespace(
        run_mode="normal",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    overlap_decode_args = SimpleNamespace(
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=True,
    )
    overlap_prefill_args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_microbatch_overlap=True,
        enable_decode_microbatch_overlap=False,
    )

    monkeypatch.delenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", raising=False)
    assert _should_scope_deepgemm_overlap_sms(decode_args) is True
    assert _should_scope_deepgemm_overlap_sms(prefill_args) is True
    assert _should_scope_deepgemm_overlap_sms(normal_args) is False
    assert _should_scope_deepgemm_overlap_sms(overlap_decode_args) is False
    assert _should_scope_deepgemm_overlap_sms(overlap_prefill_args) is False

    monkeypatch.setenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", "0")
    assert _should_scope_deepgemm_overlap_sms(decode_args) is False
    assert _should_scope_deepgemm_overlap_sms(prefill_args) is False

    monkeypatch.setenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", "1")
    assert _should_scope_deepgemm_overlap_sms(normal_args) is True
    assert _should_scope_deepgemm_overlap_sms(prefill_args) is True
    # Microbatch overlap must still stay globally reserved even if env=1.
    assert _should_scope_deepgemm_overlap_sms(overlap_decode_args) is False
    assert _should_scope_deepgemm_overlap_sms(overlap_prefill_args) is False

    monkeypatch.setenv("LIGHTLLM_DEEPGEMM_SCOPE_OVERLAP_SMS", "maybe")
    with pytest.raises(ValueError):
        _should_scope_deepgemm_overlap_sms(decode_args)


def test_set_num_sms_for_deep_gemm_scoped_vs_legacy():
    mgr = DistributeGroupManager()
    state = {"sms": 132, "history": []}

    fake_dg = SimpleNamespace(
        get_num_sms=lambda: state["sms"],
        set_num_sms=lambda n: (state.__setitem__("sms", n), state["history"].append(n)),
    )

    with patch.object(communication_op, "get_device_sm_count", return_value=132), patch.dict(
        "sys.modules", {"deep_gemm": fake_dg, "deep_gemm.jit_kernels": None, "deep_gemm.jit_kernels.utils": None}
    ):
        mgr._set_num_sms_for_deep_gemm(14, scope_overlap_only=True)
        assert mgr.ep_num_sms == 14
        assert mgr.deepgemm_scoped_overlap_sms is True
        assert state["sms"] == 132

        mgr._set_num_sms_for_deep_gemm(14, scope_overlap_only=False)
        assert mgr.ep_num_sms == 14
        assert mgr.deepgemm_scoped_overlap_sms is False
        assert state["sms"] == 118

    # Without get_num_sms, scoped mode must safely fall back to global reservation (118).
    state2 = {"sms": 132}
    fake_dg_no_get = SimpleNamespace(set_num_sms=lambda n: state2.__setitem__("sms", n))
    with patch.object(communication_op, "get_device_sm_count", return_value=132), patch.dict(
        "sys.modules",
        {"deep_gemm": fake_dg_no_get, "deep_gemm.jit_kernels": None, "deep_gemm.jit_kernels.utils": None},
    ):
        mgr._set_num_sms_for_deep_gemm(14, scope_overlap_only=True)
        assert mgr.deepgemm_scoped_overlap_sms is False
        assert state2["sms"] == 118


def test_use_overlap_deepgemm_sms_scopes_and_restores_on_exception(monkeypatch):
    state = {"sms": 132, "history": []}
    fake_dg = SimpleNamespace(
        get_num_sms=lambda: state["sms"],
        set_num_sms=lambda n: (state.__setitem__("sms", n), state["history"].append(n)),
    )
    monkeypatch.setattr(dg_mod, "deep_gemm", fake_dg)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=132)
    )

    # Normal scope: 132 -> 118 inside, restored to 132 on exit.
    with use_overlap_deepgemm_sms(torch.device("cpu"), ep_overlap_sms=14):
        assert state["sms"] == 118
    assert state["sms"] == 132
    assert state["history"] == [118, 132]

    # Exception restores exact previous value (including custom previous=124).
    state["sms"] = 124
    state["history"].clear()
    with pytest.raises(RuntimeError, match="boom"):
        with use_overlap_deepgemm_sms(torch.device("cpu"), ep_overlap_sms=14):
            assert state["sms"] == 118
            raise RuntimeError("boom")
    assert state["sms"] == 124
    assert state["history"] == [118, 124]

    # Already throttled (previous <= target): no-op.
    state["sms"] = 110
    state["history"].clear()
    with use_overlap_deepgemm_sms(torch.device("cpu"), ep_overlap_sms=14):
        assert state["sms"] == 110
    assert state["history"] == []

    # Full SM helper works with same API when globally throttled.
    state["sms"] = 118
    state["history"].clear()
    with use_full_deepgemm_sms(torch.device("cpu"), enabled=True):
        assert state["sms"] == 132
    assert state["sms"] == 118
    assert state["history"] == [132, 118]


def test_combine_with_optional_shared_expert_scopes_deepgemm_sms(monkeypatch):
    state = {"sms": 132}
    observed = {}
    fake_dg = SimpleNamespace(
        get_num_sms=lambda: state["sms"],
        set_num_sms=lambda n: state.__setitem__("sms", n),
    )
    monkeypatch.setattr(dg_mod, "deep_gemm", fake_dg)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=132)
    )
    monkeypatch.setattr(pds_mod, "get_ep_num_sms", lambda overlap_with_compute=True: 14 if overlap_with_compute else 48)

    class _FakeEvent:
        def current_stream_wait(self):
            observed["at_wait"] = state["sms"]

    class _FakeBuffer:
        def combine(self, expert_output, handle, **kwargs):
            observed["combine_num_sms"] = kwargs["num_sms"]
            observed["at_combine"] = state["sms"]
            return expert_output.clone(), None, _FakeEvent()

    fake_deep_ep = SimpleNamespace(ElasticBuffer=SimpleNamespace(capture=lambda: "ev"))
    x = torch.ones((4, 16), dtype=torch.bfloat16)

    def shared_expert_func():
        observed["in_shared_expert"] = state["sms"]
        return torch.ones_like(x)

    with patch.dict("sys.modules", {"deep_ep": fake_deep_ep}):
        assert state["sms"] == 132
        out = pds_mod._combine_with_optional_shared_expert(
            buffer=_FakeBuffer(),
            expert_output=x,
            handle=None,
            previous_event=None,
            allocate_on_comm_stream=False,
            shared_expert_func=shared_expert_func,
        )

    assert torch.allclose(out, torch.full_like(x, 2.0))
    assert observed["combine_num_sms"] == 14
    assert observed["at_combine"] == 132
    assert observed["in_shared_expert"] == 118
    assert observed["at_wait"] == 132
    assert state["sms"] == 132
