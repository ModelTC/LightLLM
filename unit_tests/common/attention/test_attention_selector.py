"""The selector chooses an implementation per AttConfig and phase, skipping implementations that reject it."""

import dataclasses
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.attention import selector
from lightllm.common.attention.backend import DecodeAttentionBackend, PrefillAttentionBackend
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

    def available(backend_cls, role, att_config, build_info, *, label):
        return True

    monkeypatch.setattr(selector, "runtime_is_available", available)


def recorder(passing=("fa3", "flashinfer", "triton", "flashmla_sparse", "flashqla")):
    validated = []

    def runtime_available(name, backend_cls, att_config):
        validated.append(name)
        return name in passing

    return validated, runtime_available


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
    decode = selection.select(config, "decode")

    assert type(decode).__name__ == "TritonGQADecodeBackend"
    assert selection.select(gqa(), "decode") is decode
    assert selection.select(config, "prefill") is not decode
    assert selection.select(gqa(head_dim=128), "decode") is not decode
    assert selector.BackendSelector(args, build_info=build_info()).select(config, "decode") is not decode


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
    validated, runtime_available = recorder()
    monkeypatch.setattr(
        selector,
        "select",
        partial(selector.select, runtime_available=runtime_available),
    )
    selection = selector.BackendSelector(args, build_info=build_info())

    backend = selection.select(gqa(), "decode")
    assert type(backend).__name__ == {
        "flashinfer": "FlashInferGQADecodeBackend",
        "fa3": "FA3GQADecodeBackend",
    }[expected]
    assert selection.select(gqa(), "decode") is backend
    assert validated == [expected]


@pytest.mark.parametrize("phase", selector.PHASES)
@pytest.mark.parametrize("name", ["triton", "fa3", "flashinfer"])
def test_named_implementation_checks_runtime_when_the_backend_defines_one(phase, name):
    validated, runtime_available = recorder()
    backend = selector.select(gqa(), phase, name, runtime_available=runtime_available, build_info=build_info())
    assert type(backend).__name__ == {
        ("triton", "prefill"): "TritonGQAPrefillBackend",
        ("triton", "decode"): "TritonGQADecodeBackend",
        ("fa3", "prefill"): "FA3GQAPrefillBackend",
        ("fa3", "decode"): "FA3GQADecodeBackend",
        ("flashinfer", "prefill"): "FlashInferGQAPrefillBackend",
        ("flashinfer", "decode"): "FlashInferGQADecodeBackend",
    }[name, phase]
    assert backend.att_config == gqa()
    assert validated == ([] if name == "triton" else [name])


def test_named_implementation_that_fails_its_runtime_check_raises():
    _, runtime_available = recorder(passing=())
    with pytest.raises(ValueError, match="not available on this machine"):
        selector.select(gqa(), "prefill", "fa3", runtime_available=runtime_available, build_info=build_info())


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
        selector.select(gqa(sliding_window=(15, 0)), "prefill", "flashinfer", build_info=build_info())


def test_unknown_implementation_name_raises():
    with pytest.raises(ValueError, match="not available"):
        selector.select(gqa(), "decode", "flashmla_sparse", build_info=build_info())


def test_one_name_covers_the_quantized_triton_backend():
    config = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    assert (
        type(selector.select(config, "decode", "triton", build_info=build_info())).__name__
        == "TritonQuantGQADecodeBackend"
    )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_triton_rejects_unsupported_head_dim_during_selection(phase):
    config = gqa(head_dim=96)
    with pytest.raises(ValueError, match="head_dim=96"):
        selector.select(config, phase, "triton", build_info=build_info())
    validated, validate = recorder()
    selected = selector.select(
        config, phase, "auto", priority=("triton", "fa3"), runtime_available=validate, build_info=build_info()
    )
    assert type(selected).__name__ == f"FA3GQA{phase.title()}Backend"
    assert validated == ["fa3"]


def test_triton_512_head_dim_depends_on_decode_kernel():
    mha = gqa(head_dim=512, num_kv_heads=8)
    assert (
        type(selector.select(mha, "prefill", "triton", build_info=build_info())).__name__ == "TritonGQAPrefillBackend"
    )
    with pytest.raises(ValueError, match="MHA decode does not support head_dim=512"):
        selector.select(mha, "decode", "triton", build_info=build_info())
    assert (
        type(selector.select(gqa(head_dim=512), "decode", "triton", build_info=build_info())).__name__
        == "TritonGQADecodeBackend"
    )


@pytest.mark.parametrize("kind", ["int4_group", "int8_group"])
def test_quantized_triton_checks_the_head_dims_of_each_kernel(kind):
    small = gqa(head_dim=32, kv_quant=kind, kv_quant_group_size=8)
    assert (
        type(selector.select(small, "decode", "triton", build_info=build_info())).__name__
        == "TritonQuantGQADecodeBackend"
    )
    with pytest.raises(ValueError, match="head dimensions"):
        selector.select(small, "prefill", "triton", build_info=build_info())
    for phase in ("prefill", "decode"):
        with pytest.raises(ValueError, match="head dimensions"):
            selector.select(
                gqa(head_dim=96, kv_quant=kind, kv_quant_group_size=8), phase, "triton", build_info=build_info()
            )


def test_auto_follows_priority_and_validates_only_implementations_that_accept_the_config():
    validated, validate = recorder()
    assert (
        type(selector.select(gqa(), "prefill", "auto", runtime_available=validate, build_info=build_info())).__name__
        == "FA3GQAPrefillBackend"
    )
    assert validated == ["fa3"]

    # FA3 and FlashInfer reject an int8 cache, so neither is validated.
    validated, validate = recorder()
    config = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    backend = selector.select(config, "decode", "auto", runtime_available=validate, build_info=build_info())
    assert type(backend).__name__ == "TritonQuantGQADecodeBackend"
    assert validated == []


def test_auto_skips_unsupported_configs_and_failed_validation():
    # FlashInfer has no sliding window, so decode moves on to FA3.
    validated, validate = recorder()
    backend = selector.select(
        gqa(sliding_window=(15, 0)), "decode", "auto", runtime_available=validate, build_info=build_info()
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"
    assert validated == ["fa3"]

    validated, validate = recorder(passing=("triton",))
    assert (
        type(selector.select(gqa(), "decode", "auto", runtime_available=validate, build_info=build_info())).__name__
        == "TritonGQADecodeBackend"
    )
    assert validated == ["flashinfer", "fa3"]


def test_auto_honours_priority_and_exclusions():
    _, validate = recorder()
    backend = selector.select(
        gqa(),
        "decode",
        "auto",
        priority=selector.auto_priority(gqa(), "decode", 1),
        runtime_available=validate,
        build_info=build_info(),
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"
    backend = selector.select(
        gqa(), "decode", "auto", excluded=("flashinfer",), runtime_available=validate, build_info=build_info()
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"


def test_auto_falls_back_to_triton_without_validation():
    validated, validate = recorder(passing=())
    assert (
        type(selector.select(gqa(), "prefill", "auto", runtime_available=validate, build_info=build_info())).__name__
        == "TritonGQAPrefillBackend"
    )
    assert validated == ["fa3", "flashinfer"]

    # Only FA3 runs an FP8 per-head cache; without it nothing is left.
    with pytest.raises(ValueError, match="no prefill attention implementation supports"):
        selector.select(
            gqa(kv_quant="fp8_per_head"),
            "prefill",
            "auto",
            runtime_available=lambda name, backend_cls, att_config: False,
            build_info=build_info(),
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
        selector.select(gqa(dtype=torch.float16, kv_quant="fp8_per_head"), "prefill", "auto", build_info=build_info())
    for reason in (
        "needs a BF16 model",
        "FlashInferGQAPrefillBackend",
        "TritonGQAPrefillBackend",
    ):
        assert reason in str(error.value)


def _select_with_missing_flashqla(rank, store):
    from lightllm.common.attention.backends.gdn import GDNAttConfig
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

        def load_kernel():
            if rank == 1:
                raise ImportError("missing FlashQLA")
            return object()

        def runtime_available(name, backend_cls, att_config):
            torch.distributed.barrier()
            return True

        config = GDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16)
        with patch.object(FlashQLAGDNPrefillBackend, "load_chunk_kernel", staticmethod(load_kernel)):
            choice = selector.select(
                config, "prefill", "auto", runtime_available=runtime_available, build_info=build_info()
            )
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
        selector.select(gqa(), "decode", "triton", build_info=build_info())


def test_unregistered_att_config_type_is_rejected():
    with pytest.raises(NotImplementedError, match="no attention implementations"):
        selector.select(object(), "prefill", "auto", build_info=build_info())


def test_mla_phases_have_their_own_att_config_types():
    from lightllm.common.attention.backends.mla import (
        MLADecodeAttConfig,
        MLAPrefillAttConfig,
    )

    common = dict(num_heads=16, qk_rope_head_dim=64, softmax_scale=0.1, dtype=torch.bfloat16)
    prefill = MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **common)
    decode = MLADecodeAttConfig(kv_lora_rank=512, **common)
    assert (
        type(selector.select(prefill, "prefill", "flashinfer", build_info=build_info())).__name__
        == "FlashInferMLAPrefillBackend"
    )
    assert type(selector.select(decode, "decode", "fa3", build_info=build_info())).__name__ == "FA3MLADecodeBackend"
    triton = selector.select(decode, "decode", "triton", build_info=build_info())
    assert type(triton).__name__ == "TritonMLADecodeBackend"
    assert triton.att_config is decode
    assert selector.auto_priority(decode, "decode", 1) == (
        "fa3",
        "flashinfer",
        "triton",
    )
    with pytest.raises(ValueError, match="no decode attention implementations"):
        selector.select(prefill, "decode", "triton", build_info=build_info())


@pytest.mark.parametrize(
    "kv_cache_format, rope, expected",
    [
        ("bf16", 64, ("FlashMLASparsePrefillBackend", "FA3SparseMLADecodeBackend")),
        ("fp8_ds_mla", 64, ("FlashMLASparsePrefillBackend", "FP8SparseMLADecodeBackend")),
        ("bf16", 0, ("FlashMLASparsePrefillBackend", "FA3SparseMLADecodeBackend")),
        ("fp8_group64_e8m0", 0, ("FA3SparseMLAPrefillBackend", "FP8SparseMLADecodeBackend")),
    ],
)
def test_sparse_mla_runs_flashmla_where_it_supports_the_cache_and_fa3_elsewhere(kv_cache_format, rope, expected):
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
        type(selector.select(config, phase, "flashmla_sparse", build_info=build_info())).__name__
        for phase in selector.PHASES
    )
    assert names == expected
    assert selector.auto_priority(config, "decode", 2) == ("flashmla_sparse",)
    # Explicit providers preserve the same choice when supported and never switch libraries.
    for phase, expected_name in zip(selector.PHASES, expected):
        provider = "fa3" if expected_name.startswith("FA3") else "flashmla"
        assert type(selector.select(config, phase, provider, build_info=build_info())).__name__ == expected_name
        other = "flashmla" if provider == "fa3" else "fa3"
        with pytest.raises(ValueError, match="does not support"):
            selector.select(config, phase, other, build_info=build_info())
    validated, validate = recorder(passing=("flashmla_sparse",))
    assert (
        tuple(
            type(selector.select(config, phase, "auto", runtime_available=validate, build_info=build_info())).__name__
            for phase in selector.PHASES
        )
        == expected
    )
    assert validated == ["flashmla_sparse", "flashmla_sparse"]


def test_att_backend_names_each_family_and_phase_and_wins_over_the_deprecated_flags():
    from lightllm.common.attention.backends.gdn import GDNAttConfig

    gdn = GDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16)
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
    explicit = selector.select(config, phase, "flashmla", build_info=build_info())
    legacy = selector.select(config, phase, "flashmla_sparse", build_info=build_info())
    assert type(explicit) is type(legacy)
    with pytest.raises(ValueError, match="not available"):
        selector.select(config, phase, "fa3", build_info=build_info())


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


@pytest.mark.parametrize("replay, decode", [(False, "TritonGDNDecodeBackend"), (True, "ReplayGDNDecodeBackend")])
def test_linear_attention_takes_triton_without_validation_and_follows_the_state_kind(replay, decode):
    from lightllm.common.attention.backends.gdn import GDNAttConfig

    config = GDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16, use_ssm_replay=replay)
    # Linear families read the second value of the deprecated --llm_{prefill,decode}_att_backend flags.
    args = SimpleNamespace(llm_prefill_att_backend=["fa3", "triton"], llm_decode_att_backend=["fa3"])
    assert selector.requested_backend_name(args, "prefill", config) == "triton"
    assert selector.requested_backend_name(args, "decode", config) == "auto"
    validated, validate = recorder(passing=())
    # FlashQLA fails validation here; Triton is taken without validating it.
    backend = selector.select(config, "prefill", "auto", runtime_available=validate, build_info=build_info())
    assert type(backend).__name__ == ("ReplayGDNPrefillBackend" if replay else "TritonGDNPrefillBackend")
    assert validated == (["flashqla"] if _imports("flash_qla") else [])
    backend = selector.select(config, "decode", "auto", runtime_available=validate, build_info=build_info())
    assert type(backend).__name__ == decode
    # Each decode backend runs over one kind of state.
    with pytest.raises(NotImplementedError, match="does not run over"):
        type(backend)(
            role="main",
            att_config=dataclasses.replace(config, use_ssm_replay=not replay),
            build_info=build_info(),
        )


def _imports(module):
    try:
        __import__(module)
    except Exception:
        return False
    return True


@pytest.mark.parametrize("name", ["triton", "flashkda"])
@pytest.mark.parametrize("replay", [False, True])
def test_flashkda_names_the_kda_backends_of_the_state_kind(name, replay):
    from lightllm.common.attention.backends.kda import KDAAttConfig

    config = KDAAttConfig(4, 128, 4, -5.0, torch.bfloat16, use_ssm_replay=replay, prefill_kernel=name)
    if name == "flashkda":
        expected = "ReplayFlashKDAPrefillBackend" if replay else "FlashKDAPrefillBackend"
    else:
        expected = "ReplayKDAPrefillBackend" if replay else "KDAPrefillBackend"
    assert type(selector.select(config, "prefill", name, build_info=build_info())).__name__ == expected
    with pytest.raises(ValueError, match="not available"):
        selector.select(config, "decode", "flashkda", build_info=build_info())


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
    assert type(selector.select(gqa(), "decode", "fa3", build_info=build_info())).__name__ == "FA3GQADecodeBackend"
    assert loaded == ["lightllm.common.attention.backends.gqa.fa3"]
