"""The selector chooses an implementation per AttConfig and phase, skipping implementations that reject it."""

import dataclasses
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.attention import selector
from lightllm.common.attention.backend import (
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.attention.backends.gqa import GQAAttConfig
from unit_tests.common.attention.build_info import build_info


def gqa(**fields) -> GQAAttConfig:
    return GQAAttConfig(
        **{
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_dim": 64,
            "dtype": torch.bfloat16,
            **fields,
        }
    )


@pytest.fixture(autouse=True)
def runtime_checks_pass(monkeypatch):
    """Naming tests do not spawn a machine-check process. A test passes its own hook to record one."""

    def available(backend_cls, role, att_config, build_info):
        return True

    monkeypatch.setattr(selector, "runtime_is_available", available)


def record_runtime(monkeypatch, passing=None):
    """Replace the machine check and record the backend class names it sees.

    passing is the class names that succeed. None lets every checked backend succeed.
    """
    validated = []

    def available(backend_cls, role, att_config, build_info):
        validated.append(backend_cls.__name__)
        return passing is None or backend_cls.__name__ in passing

    monkeypatch.setattr(selector, "runtime_is_available", available)
    return validated


def test_selector_reuses_instances_by_resolved_name_phase_and_config():
    args = SimpleNamespace(
        att_backend={"gqa.decode": "triton"},
        llm_prefill_att_backend=["triton"],
        llm_decode_att_backend=["fa3"],
        mtp_step=0,
        enable_ep_moe=False,
    )
    selection = selector.BackendSelector(args, build_info=build_info())
    config = gqa()
    decode = selection.select(config, "decode", microbatch_index=0)

    assert type(decode).__name__ == "TritonGQADecodeBackend"
    assert selection.select(gqa(), "decode", microbatch_index=0) is decode
    assert selection.select(config, "prefill", microbatch_index=0) is not decode
    assert selection.select(gqa(head_dim=128), "decode", microbatch_index=0) is not decode
    assert selection.select(config, "decode", microbatch_index=1) is not decode
    assert (
        selector.BackendSelector(args, build_info=build_info()).select(config, "decode", microbatch_index=0)
        is not decode
    )


@pytest.mark.parametrize(
    "mtp_step,ep,expected",
    [(0, False, "flashinfer"), (2, False, "fa3"), (0, True, "fa3"), (2, True, "fa3")],
)
def test_selector_applies_model_policy_to_auto(monkeypatch, mtp_step, ep, expected):
    args = SimpleNamespace(
        llm_prefill_att_backend=["auto"],
        llm_decode_att_backend=["auto"],
        mtp_step=mtp_step,
        enable_ep_moe=ep,
    )
    validated = record_runtime(monkeypatch)
    selection = selector.BackendSelector(args, build_info=build_info())

    backend = selection.select(gqa(), "decode", microbatch_index=0)
    assert type(backend).__name__ == {
        "flashinfer": "FlashInferGQADecodeBackend",
        "fa3": "FA3GQADecodeBackend",
    }[expected]
    assert selection.select(gqa(), "decode", microbatch_index=0) is backend
    assert validated == [type(backend).__name__]


@pytest.mark.parametrize("phase", selector.PHASES)
@pytest.mark.parametrize("name", ["triton", "fa3", "flashinfer"])
def test_named_implementation_checks_runtime_when_the_backend_defines_one(monkeypatch, phase, name):
    validated = record_runtime(monkeypatch)
    backend = selector.select(gqa(), phase, name, build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == {
        ("triton", "prefill"): "TritonGQAPrefillBackend",
        ("triton", "decode"): "TritonGQADecodeBackend",
        ("fa3", "prefill"): "FA3GQAPrefillBackend",
        ("fa3", "decode"): "FA3GQADecodeBackend",
        ("flashinfer", "prefill"): "FlashInferGQAPrefillBackend",
        ("flashinfer", "decode"): "FlashInferGQADecodeBackend",
    }[name, phase]
    assert backend.att_config == gqa()
    assert validated == ([] if name == "triton" else [type(backend).__name__])


def test_named_implementation_that_fails_its_runtime_check_raises(monkeypatch):
    record_runtime(monkeypatch, passing=())
    with pytest.raises(ValueError, match="not available on this machine"):
        selector.select(gqa(), "prefill", "fa3", build_info=build_info(), microbatch_index=0)


def test_requested_attention_backends_let_att_backend_replace_a_deprecated_phase():
    overridden = SimpleNamespace(
        att_backend={"gqa.prefill": "fa3", "gqa.decode": "fa3"},
        llm_prefill_att_backend=["flashinfer"],
        llm_decode_att_backend=["flashinfer"],
    )
    assert selector.requested_attention_backends(overridden) == {"fa3"}
    decode_still_deprecated = SimpleNamespace(
        att_backend={"gqa.prefill": "fa3"},
        llm_prefill_att_backend=["auto"],
        llm_decode_att_backend=["flashinfer"],
    )
    assert "flashinfer" in selector.requested_attention_backends(decode_still_deprecated)
    deprecated_only = SimpleNamespace(
        att_backend={},
        llm_prefill_att_backend=["flashinfer"],
        llm_decode_att_backend=["auto"],
    )
    assert "flashinfer" in selector.requested_attention_backends(deprecated_only)


def test_named_implementation_that_rejects_the_config_raises():
    with pytest.raises(ValueError, match="flashinfer.*does not support"):
        selector.select(
            gqa(sliding_window=(15, 0)),
            "prefill",
            "flashinfer",
            build_info=build_info(),
            microbatch_index=0,
        )


def test_unknown_implementation_name_raises():
    with pytest.raises(ValueError, match="not available"):
        selector.select(
            gqa(),
            "decode",
            "flashmla_sparse",
            build_info=build_info(),
            microbatch_index=0,
        )


def test_one_name_covers_the_quantized_triton_backend():
    config = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    assert (
        type(selector.select(config, "decode", "triton", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonQuantGQADecodeBackend"
    )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_triton_rejects_unsupported_head_dim_during_selection(monkeypatch, phase):
    config = gqa(head_dim=96)
    with pytest.raises(ValueError, match="head_dim=96"):
        selector.select(config, phase, "triton", build_info=build_info(), microbatch_index=0)
    validated = record_runtime(monkeypatch)
    selected = selector.select(
        config,
        phase,
        "auto",
        priority=("triton", "fa3"),
        build_info=build_info(),
        microbatch_index=0,
    )
    assert type(selected).__name__ == f"FA3GQA{phase.title()}Backend"
    assert validated == [type(selected).__name__]


def test_triton_512_head_dim_depends_on_decode_kernel():
    mha = gqa(head_dim=512, num_kv_heads=8)
    assert (
        type(selector.select(mha, "prefill", "triton", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonGQAPrefillBackend"
    )
    with pytest.raises(ValueError, match="MHA decode does not support head_dim=512"):
        selector.select(mha, "decode", "triton", build_info=build_info(), microbatch_index=0)
    assert (
        type(
            selector.select(
                gqa(head_dim=512),
                "decode",
                "triton",
                build_info=build_info(),
                microbatch_index=0,
            )
        ).__name__
        == "TritonGQADecodeBackend"
    )


@pytest.mark.parametrize("kind", ["int4_group", "int8_group"])
def test_quantized_triton_checks_the_head_dims_of_each_kernel(kind):
    small = gqa(head_dim=32, kv_quant=kind, kv_quant_group_size=8)
    assert (
        type(selector.select(small, "decode", "triton", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonQuantGQADecodeBackend"
    )
    with pytest.raises(ValueError, match="head dimensions"):
        selector.select(small, "prefill", "triton", build_info=build_info(), microbatch_index=0)
    for phase in ("prefill", "decode"):
        with pytest.raises(ValueError, match="head dimensions"):
            selector.select(
                gqa(head_dim=96, kv_quant=kind, kv_quant_group_size=8),
                phase,
                "triton",
                build_info=build_info(),
                microbatch_index=0,
            )


def test_auto_follows_priority_and_validates_only_implementations_that_accept_the_config(
    monkeypatch,
):
    validated = record_runtime(monkeypatch)
    assert (
        type(selector.select(gqa(), "prefill", "auto", build_info=build_info(), microbatch_index=0)).__name__
        == "FA3GQAPrefillBackend"
    )
    assert validated == ["FA3GQAPrefillBackend"]

    # FA3 and FlashInfer reject an int8 cache, so neither is validated.
    validated = record_runtime(monkeypatch)
    config = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    backend = selector.select(config, "decode", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == "TritonQuantGQADecodeBackend"
    assert validated == []


def test_auto_skips_unsupported_configs_and_failed_validation(monkeypatch):
    # FlashInfer has no sliding window, so decode moves on to FA3.
    validated = record_runtime(monkeypatch)
    backend = selector.select(
        gqa(sliding_window=(15, 0)),
        "decode",
        "auto",
        build_info=build_info(),
        microbatch_index=0,
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"
    assert validated == ["FA3GQADecodeBackend"]

    validated = record_runtime(monkeypatch, passing=())
    assert (
        type(selector.select(gqa(), "decode", "auto", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonGQADecodeBackend"
    )
    assert validated == ["FlashInferGQADecodeBackend", "FA3GQADecodeBackend"]


def test_auto_honours_priority_and_exclusions():
    backend = selector.select(
        gqa(),
        "decode",
        "auto",
        priority=selector.auto_priority(gqa(), "decode", 1),
        build_info=build_info(),
        microbatch_index=0,
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"
    backend = selector.select(
        gqa(),
        "decode",
        "auto",
        excluded=("flashinfer",),
        build_info=build_info(),
        microbatch_index=0,
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"


def test_auto_falls_back_to_triton_without_validation(monkeypatch):
    validated = record_runtime(monkeypatch, passing=())
    assert (
        type(selector.select(gqa(), "prefill", "auto", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonGQAPrefillBackend"
    )
    assert validated == ["FA3GQAPrefillBackend", "FlashInferGQAPrefillBackend"]

    # Only FA3 runs an FP8 per-head cache; without it nothing is left.
    with pytest.raises(ValueError, match="no prefill attention implementation supports"):
        selector.select(
            gqa(kv_quant="fp8_per_head"),
            "prefill",
            "auto",
            build_info=build_info(),
            microbatch_index=0,
        )


def test_decode_priority_puts_fa3_first_with_mtp():
    assert selector.auto_priority(gqa(), "decode", 0) == ("flashinfer", "fa3", "triton")
    assert selector.auto_priority(gqa(), "decode", 2) == ("fa3", "flashinfer", "triton")
    assert selector.auto_priority(gqa(), "prefill", 2) == (
        "fa3",
        "flashinfer",
        "triton",
    )


def test_auto_reports_all_rejected_backends():
    with pytest.raises(ValueError) as error:
        selector.select(
            gqa(dtype=torch.float16, kv_quant="fp8_per_head"),
            "prefill",
            "auto",
            build_info=build_info(),
            microbatch_index=0,
        )
    for reason in (
        "needs a BF16 model",
        "FlashInferGQAPrefillBackend",
        "TritonGQAPrefillBackend",
    ):
        assert reason in str(error.value)


def _select_with_missing_flashqla(rank, store):
    from lightllm.common.attention.backends.gdn import NativeGDNAttConfig
    from lightllm.common.attention.backends.gdn.native.flashqla import (
        FlashQLAGDNPrefillBackend,
    )

    torch.distributed.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:

        def reject_flashqla(cls, role, att_config, build_info):
            if rank == 1:
                raise ImportError("missing FlashQLA")

        def available(backend_cls, role, att_config, build_info):
            torch.distributed.barrier()
            return True

        config = NativeGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16)
        with patch.object(FlashQLAGDNPrefillBackend, "check_att_config_supported", reject_flashqla), patch.object(
            selector, "runtime_is_available", available
        ):
            choice = selector.select(config, "prefill", "auto", build_info=build_info(), microbatch_index=0)
        assert type(choice).__name__ == "TritonGDNPrefillBackend"
    finally:
        torch.distributed.destroy_process_group()


def test_auto_falls_back_on_every_rank_if_one_cannot_load_flashqla(tmp_path):
    torch.multiprocessing.spawn(_select_with_missing_flashqla, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_every_registered_backend_runs_in_the_phase_it_is_registered_for():
    from importlib import import_module

    for family in selector._REGISTRY.values():
        for phase, implementations in family.backend_paths.items():
            for paths in implementations.values():
                for path in paths:
                    module_name, class_name = path.split(":")
                    try:
                        backend_cls = getattr(import_module(module_name), class_name)
                    except ImportError:
                        continue
                    base = PrefillAttentionBackend if phase == "prefill" else DecodeAttentionBackend
                    assert issubclass(backend_cls, base), f"{path} is registered for {phase}"


def test_a_backend_registered_for_the_other_phase_is_rejected(monkeypatch):
    family = selector._REGISTRY[GQAAttConfig]
    swapped = dataclasses.replace(family, backend_paths={"decode": family.backend_paths["prefill"]})
    monkeypatch.setitem(selector._REGISTRY, GQAAttConfig, swapped)
    with pytest.raises(
        TypeError,
        match="TritonGQAPrefillBackend is a prefill backend, registered for decode",
    ):
        selector.select(gqa(), "decode", "triton", build_info=build_info(), microbatch_index=0)


def test_unregistered_att_config_type_is_rejected():
    with pytest.raises(NotImplementedError, match="no attention implementations"):
        selector.select(object(), "prefill", "auto", build_info=build_info(), microbatch_index=0)


def test_mla_phases_have_their_own_att_config_types():
    from lightllm.common.attention.backends.mla import (
        MLADecodeAttConfig,
        MLAPrefillAttConfig,
    )

    common = dict(num_heads=16, qk_rope_head_dim=64, softmax_scale=0.1, dtype=torch.bfloat16)
    prefill = MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **common)
    decode = MLADecodeAttConfig(kv_lora_rank=512, **common)
    assert (
        type(
            selector.select(
                prefill,
                "prefill",
                "flashinfer",
                build_info=build_info(),
                microbatch_index=0,
            )
        ).__name__
        == "FlashInferMLAPrefillBackend"
    )
    assert (
        type(selector.select(decode, "decode", "fa3", build_info=build_info(), microbatch_index=0)).__name__
        == "FA3MLADecodeBackend"
    )
    triton = selector.select(decode, "decode", "triton", build_info=build_info(), microbatch_index=0)
    assert type(triton).__name__ == "TritonMLADecodeBackend"
    assert triton.att_config is decode
    assert selector.auto_priority(decode, "decode", 1) == (
        "fa3",
        "flashinfer",
        "triton",
    )
    with pytest.raises(ValueError, match="no decode attention implementations"):
        selector.select(prefill, "decode", "triton", build_info=build_info(), microbatch_index=0)


@pytest.mark.parametrize(
    "kv_cache_format, rope, expected",
    [
        ("bf16", 64, ("FlashMLASparsePrefillBackend", "FA3SparseMLADecodeBackend")),
        (
            "fp8_ds_mla",
            64,
            ("FlashMLASparsePrefillBackend", "FP8SparseMLADecodeBackend"),
        ),
        ("bf16", 0, ("FlashMLASparsePrefillBackend", "FA3SparseMLADecodeBackend")),
        (
            "fp8_group64_e8m0",
            0,
            ("FA3SparseMLAPrefillBackend", "FP8SparseMLADecodeBackend"),
        ),
    ],
)
def test_sparse_mla_runs_flashmla_where_it_supports_the_cache_and_fa3_elsewhere(
    monkeypatch, kv_cache_format, rope, expected
):
    from lightllm.common.attention.backends.sparse_mla import SparseMLAAttConfig

    config = SparseMLAAttConfig(
        num_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=rope,
        softmax_scale=0.1,
        dtype=torch.bfloat16,
        kv_cache_format=kv_cache_format,
        topk=2048,
    )
    names = tuple(
        type(
            selector.select(
                config,
                phase,
                "flashmla_sparse",
                build_info=build_info(),
                microbatch_index=0,
            )
        ).__name__
        for phase in selector.PHASES
    )
    assert names == expected
    assert selector.auto_priority(config, "decode", 2) == ("flashmla_sparse",)
    # Explicit providers preserve the same choice when supported and never switch libraries.
    for phase, expected_name in zip(selector.PHASES, expected):
        provider = "fa3" if expected_name.startswith("FA3") else "flashmla"
        assert (
            type(selector.select(config, phase, provider, build_info=build_info(), microbatch_index=0)).__name__
            == expected_name
        )
        other = "flashmla" if provider == "fa3" else "fa3"
        with pytest.raises(ValueError, match="does not support"):
            selector.select(config, phase, other, build_info=build_info(), microbatch_index=0)
    validated = record_runtime(monkeypatch, passing=expected)
    assert (
        tuple(
            type(selector.select(config, phase, "auto", build_info=build_info(), microbatch_index=0)).__name__
            for phase in selector.PHASES
        )
        == expected
    )
    assert validated == list(expected)


def test_att_backend_names_each_family_and_phase_and_wins_over_the_deprecated_flags():
    from lightllm.common.attention.backends.gdn import NativeGDNAttConfig

    gdn = NativeGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16)
    args = SimpleNamespace(
        att_backend={"gqa.prefill": "flashinfer", "gdn.prefill": "flashqla"},
        llm_prefill_att_backend=["fa3", "triton"],
        llm_decode_att_backend=["fa3"],
    )
    assert selector.requested_backend_name(args, "prefill", gqa()) == "flashinfer"
    assert selector.requested_backend_name(args, "prefill", gdn) == "flashqla"
    # Keys --att_backend leaves out fall back to the deprecated positional flags, then to auto.
    assert selector.requested_backend_name(args, "decode", "gqa") == "fa3"
    assert selector.requested_backend_name(args, "decode", "gdn") == "auto"
    assert selector.requested_backend_name(args, "prefill", "mla") == "fa3"


@pytest.mark.parametrize("phase", selector.PHASES)
def test_swa_sparse_mla_accepts_explicit_flashmla_and_the_legacy_alias(phase):
    from lightllm.common.attention.backends.sparse_mla import SWASparseMLAAttConfig

    config = SWASparseMLAAttConfig(64, 512, 0.1, torch.bfloat16)
    explicit = selector.select(config, phase, "flashmla", build_info=build_info(), microbatch_index=0)
    legacy = selector.select(config, phase, "flashmla_sparse", build_info=build_info(), microbatch_index=0)
    assert type(explicit) is type(legacy)
    with pytest.raises(ValueError, match="not available"):
        selector.select(config, phase, "fa3", build_info=build_info(), microbatch_index=0)


def test_att_backend_choices_come_from_the_registry():
    choices = selector.backend_choices()
    assert choices["gqa.decode"] == ("auto", "triton", "fa3", "flashinfer")
    assert choices["gdn.prefill"] == ("auto", "flashqla", "triton")
    assert choices["kda.prefill"] == ("auto", "triton", "flashkda")
    assert choices["sparse_mla.decode"] == (
        "auto",
        "flashmla",
        "fa3",
        "flashmla_sparse",
    )
    assert set(choices) == {
        f"{family}.{phase}" for family in ("gqa", "mla", "sparse_mla", "gdn", "kda") for phase in selector.PHASES
    }
    selector.validate_backend_overrides({"mla.decode": "flashinfer", "kda.prefill": "flashkda"})
    with pytest.raises(ValueError, match="invalid attention backend 'flashqla' for gqa.prefill"):
        selector.validate_backend_overrides({"gqa.prefill": "flashqla"})
    with pytest.raises(ValueError, match="unknown attention backend key 'gqa'"):
        selector.validate_backend_overrides({"gqa": "fa3"})


def test_att_backend_cli_collects_entries_and_rejects_bad_ones():
    from lightllm.server.api_cli import make_argument_parser

    parser = make_argument_parser()
    args = parser.parse_args(
        [
            "--att_backend",
            "gqa.prefill=fa3",
            "gdn.prefill=flashqla",
            "--att_backend",
            "kda.prefill=flashkda",
        ]
    )
    assert args.att_backend == {
        "gqa.prefill": "fa3",
        "gdn.prefill": "flashqla",
        "kda.prefill": "flashkda",
    }
    assert parser.parse_args([]).att_backend == {}
    for bad in (
        ["gqa.prefill"],
        ["gqa.prefill=flashqla"],
        ["gqa.prefill=fa3", "gqa.prefill=triton"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["--att_backend", *bad])


@pytest.mark.parametrize(
    "replay, decode",
    [(False, "TritonGDNDecodeBackend"), (True, "ReplayGDNDecodeBackend")],
)
def test_linear_attention_takes_triton_without_validation_and_follows_the_state_kind(monkeypatch, replay, decode):
    from lightllm.common.attention.backends.gdn import NativeGDNAttConfig, ReplayGDNAttConfig

    config_cls = ReplayGDNAttConfig if replay else NativeGDNAttConfig
    config = config_cls(
        num_k_heads=2,
        num_v_heads=4,
        k_head_dim=64,
        v_head_dim=64,
        conv_kernel_size=4,
        activation="silu",
        dtype=torch.bfloat16,
    )
    # Linear families read the second value of the deprecated --llm_{prefill,decode}_att_backend flags.
    args = SimpleNamespace(llm_prefill_att_backend=["fa3", "triton"], llm_decode_att_backend=["fa3"])
    assert selector.requested_backend_name(args, "prefill", config) == "triton"
    assert selector.requested_backend_name(args, "decode", config) == "auto"
    validated = record_runtime(monkeypatch, passing=())
    # FlashQLA is constructed, then this runtime check rejects it. Triton is taken without one.
    backend = selector.select(config, "prefill", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == "TritonGDNPrefillBackend"
    assert validated == ["FlashQLAGDNPrefillBackend"]
    backend = selector.select(config, "decode", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == decode


@pytest.mark.parametrize("name", ["triton", "flashkda"])
@pytest.mark.parametrize("replay", [False, True])
def test_flashkda_names_the_kda_backends_of_the_state_kind(name, replay):
    from lightllm.common.attention.backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig

    config_cls = ReplayKDAAttConfig if replay else NativeKDAAttConfig
    config = config_cls(
        num_heads=4,
        head_dim=128,
        conv_kernel_size=4,
        gate_lower_bound=-5.0,
        dtype=torch.bfloat16,
    )
    if name == "flashkda":
        expected = "FlashKDAPrefillBackend"
    else:
        expected = "ReplayKDAPrefillBackend" if replay else "KDAPrefillBackend"
    assert (
        type(selector.select(config, "prefill", name, build_info=build_info(), microbatch_index=0)).__name__ == expected
    )
    with pytest.raises(ValueError, match="not available"):
        selector.select(config, "decode", "flashkda", build_info=build_info(), microbatch_index=0)


def test_importing_the_selector_loads_no_implementation(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    script = """
import sys
import lightllm.common.attention.selector
backend_modules = [name for name in sys.modules if name.startswith("lightllm.common.attention.backends.")
         and name.rsplit(".", 1)[-1] not in ("backends", "gqa", "mla", "sparse_mla", "gdn", "kda")]
assert not backend_modules, backend_modules
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_named_implementation_loads_only_its_backends(monkeypatch):
    loaded = []
    real_import = selector.import_module
    monkeypatch.setattr(selector, "import_module", lambda name: loaded.append(name) or real_import(name))
    assert (
        type(selector.select(gqa(), "decode", "fa3", build_info=build_info(), microbatch_index=0)).__name__
        == "FA3GQADecodeBackend"
    )
    assert loaded == ["lightllm.common.attention.backends.gqa.fa3"]
