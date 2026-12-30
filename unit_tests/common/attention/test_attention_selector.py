"""The selector chooses an implementation per AttConfig and phase, skipping implementations that reject it."""

import dataclasses
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.attention.backend import selector
from lightllm.common.attention.backend.backend import (
    AttentionBackend,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig
from unit_tests.common.attention.build_info import build_info, gqa_att, select_backend


def gqa(**fields):
    return gqa_att(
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
        # runtime_is_available 对基类空检查直接返回，不把 Triton 记进子进程检查。
        if backend_cls.check_runtime_available.__func__ is AttentionBackend.check_runtime_available.__func__:
            return True
        validated.append(backend_cls.__name__)
        return passing is None or backend_cls.__name__ in passing

    monkeypatch.setattr(selector, "runtime_is_available", available)
    return validated


def test_selector_builds_a_new_instance_on_every_call():
    args = SimpleNamespace(
        att_backend={"gqa.prefill": "triton", "gqa.decode": "triton"},
        mtp_step=0,
        enable_ep_moe=False,
        hardware_platform="cuda",
    )
    selection = selector.BackendSelector(args, build_info=build_info())
    config = gqa()
    decode = selection.select(config, "decode", microbatch_index=0)

    assert type(decode).__name__ == "TritonGQADecodeBackend"
    assert selection.select(gqa(), "decode", microbatch_index=0) is not decode
    assert type(selection.select(config, "prefill", microbatch_index=0)).__name__ == "TritonGQAPrefillBackend"
    wider = selection.select(gqa(head_dim=128), "decode", microbatch_index=0)
    assert wider.att_config.head_dim == 128
    other_batch = selection.select(config, "decode", microbatch_index=1)
    assert other_batch is not decode
    assert other_batch.microbatch_index == 1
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
        att_backend={},
        mtp_step=mtp_step,
        enable_ep_moe=ep,
        hardware_platform="cuda",
    )
    validated = record_runtime(monkeypatch)
    selection = selector.BackendSelector(args, build_info=build_info())

    backend = selection.select(gqa(), "decode", microbatch_index=0)
    assert type(backend).__name__ == {
        "flashinfer": "FlashInferGQADecodeBackend",
        "fa3": "FA3GQADecodeBackend",
    }[expected]
    assert validated == [type(backend).__name__]


@pytest.mark.parametrize("phase", selector.PHASES)
@pytest.mark.parametrize("name", ["triton", "fa3", "flashinfer"])
def test_named_implementation_checks_runtime_when_the_backend_defines_one(monkeypatch, phase, name):
    validated = record_runtime(monkeypatch)
    backend = select_backend(gqa(), phase, name, build_info=build_info(), microbatch_index=0)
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
        select_backend(gqa(), "prefill", "fa3", build_info=build_info(), microbatch_index=0)


def test_named_implementation_that_rejects_the_config_raises():
    with pytest.raises(ValueError, match="flashinfer.*does not support"):
        select_backend(
            gqa(sliding_window=(15, 0)),
            "prefill",
            "flashinfer",
            build_info=build_info(),
            microbatch_index=0,
        )


def test_unknown_implementation_name_raises():
    with pytest.raises(ValueError, match="not available"):
        select_backend(
            gqa(),
            "decode",
            "flashmla_sparse",
            build_info=build_info(),
            microbatch_index=0,
        )


def test_one_name_covers_the_quantized_triton_backend():
    config = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    assert (
        type(select_backend(config, "decode", "triton", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonQuantGQADecodeBackend"
    )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_triton_rejects_unsupported_head_dim_during_selection(monkeypatch, phase):
    config = gqa(head_dim=96)
    with pytest.raises(ValueError, match="head_dim=96"):
        select_backend(config, phase, "triton", build_info=build_info(), microbatch_index=0)
    validated = record_runtime(monkeypatch)
    selected = select_backend(
        config,
        phase,
        "auto",
        build_info=build_info(),
        microbatch_index=0,
    )
    expected = "FA3GQAPrefillBackend" if phase == "prefill" else "FlashInferGQADecodeBackend"
    assert type(selected).__name__ == expected
    assert validated == [expected]


def test_triton_512_head_dim_depends_on_decode_kernel():
    mha = gqa(head_dim=512, num_kv_heads=8)
    assert (
        type(select_backend(mha, "prefill", "triton", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonGQAPrefillBackend"
    )
    with pytest.raises(ValueError, match="MHA decode does not support head_dim=512"):
        select_backend(mha, "decode", "triton", build_info=build_info(), microbatch_index=0)
    assert (
        type(
            select_backend(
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
        type(select_backend(small, "decode", "triton", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonQuantGQADecodeBackend"
    )
    with pytest.raises(ValueError, match="head dimensions"):
        select_backend(small, "prefill", "triton", build_info=build_info(), microbatch_index=0)
    for phase in ("prefill", "decode"):
        with pytest.raises(ValueError, match="head dimensions"):
            select_backend(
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
        type(select_backend(gqa(), "prefill", "auto", build_info=build_info(), microbatch_index=0)).__name__
        == "FA3GQAPrefillBackend"
    )
    assert validated == ["FA3GQAPrefillBackend"]

    # FA3 and FlashInfer reject an int8 cache, so neither is validated.
    validated = record_runtime(monkeypatch)
    config = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    backend = select_backend(config, "decode", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == "TritonQuantGQADecodeBackend"
    assert validated == []


def test_auto_skips_unsupported_configs_and_failed_validation(monkeypatch):
    # FlashInfer has no sliding window, so decode moves on to FA3.
    validated = record_runtime(monkeypatch)
    backend = select_backend(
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
        type(select_backend(gqa(), "decode", "auto", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonGQADecodeBackend"
    )
    assert validated == ["FlashInferGQADecodeBackend", "FA3GQADecodeBackend"]


def test_auto_honours_priority_and_exclusions():
    backend = select_backend(
        gqa(),
        "decode",
        "auto",
        build_info=build_info(),
        mtp_step=1,
        microbatch_index=0,
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"
    backend = select_backend(
        gqa(),
        "decode",
        "auto",
        build_info=build_info(),
        enable_ep_moe=True,
        microbatch_index=0,
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"


def test_auto_falls_back_to_triton_without_validation(monkeypatch):
    validated = record_runtime(monkeypatch, passing=())
    assert (
        type(select_backend(gqa(), "prefill", "auto", build_info=build_info(), microbatch_index=0)).__name__
        == "TritonGQAPrefillBackend"
    )
    assert validated == ["FA3GQAPrefillBackend", "FlashInferGQAPrefillBackend"]

    # Only FA3 runs an FP8 per-head cache; without it nothing is left.
    with pytest.raises(ValueError, match="no prefill attention implementation supports"):
        select_backend(
            gqa(kv_quant="fp8_per_head"),
            "prefill",
            "auto",
            build_info=build_info(),
            microbatch_index=0,
        )


def test_decode_priority_puts_fa3_first_with_mtp():
    config = gqa()
    family = selector.get_platform_registry()[type(config)]
    assert family.decode_auto_priority == ("flashinfer", "fa3", "triton")
    assert family.mtp_decode_auto_priority == ("fa3", "flashinfer", "triton")
    assert family.prefill_auto_priority(config) == ("fa3", "flashinfer", "triton")
    assert family.prefill_auto_priority(gqa(bidirectional_image_spans=True)) == ("fa3", "triton", "flashinfer")


def test_auto_reports_all_rejected_backends():
    with pytest.raises(ValueError) as error:
        select_backend(
            gqa(dtype=torch.float16, kv_quant="fp8_per_head"),
            "prefill",
            "auto",
            build_info=build_info(),
            microbatch_index=0,
        )
    for reason in (
        "needs a BF16 model",
        "FP8FlashInferGQAPrefillBackend",
    ):
        assert reason in str(error.value)


def _select_with_missing_flashqla(rank, store, backend):
    from lightllm.common.attention.backend.backends.gdn import NativeGDNAttConfig
    from lightllm.common.attention.backend.backends.gdn.native.flashqla_prefill import (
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
        with patch.object(
            FlashQLAGDNPrefillBackend, "check_att_config_supported", classmethod(reject_flashqla)
        ), patch.object(selector, "runtime_is_available", available):
            if backend == "auto":
                choice = select_backend(config, "prefill", backend, build_info=build_info(), microbatch_index=0)
                assert type(choice).__name__ == "TritonGDNPrefillBackend"
            else:
                with pytest.raises(ValueError, match="rank 1: FlashQLAGDNPrefillBackend: missing FlashQLA"):
                    select_backend(config, "prefill", backend, build_info=build_info(), microbatch_index=0)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("backend", ["auto", "flashqla"])
def test_every_rank_handles_missing_flashqla(tmp_path, backend):
    torch.multiprocessing.spawn(_select_with_missing_flashqla, args=((tmp_path / "store").as_uri(), backend), nprocs=2)


def test_every_registered_backend_runs_in_the_phase_it_is_registered_for():
    for family in selector.get_platform_registry().values():
        for phase, implementations in family.backend_paths.items():
            for backend_classes in implementations.values():
                for backend_cls in backend_classes:
                    base = PrefillAttentionBackend if phase == "prefill" else DecodeAttentionBackend
                    assert issubclass(backend_cls, base), f"{backend_cls.__name__} is registered for {phase}"


def test_a_backend_registered_for_the_other_phase_is_rejected(monkeypatch):
    family = selector.get_platform_registry()[GQAAttConfig]
    swapped = dataclasses.replace(family, backend_paths={"decode": family.backend_paths["prefill"]})
    monkeypatch.setitem(selector.get_platform_registry(), GQAAttConfig, swapped)
    with pytest.raises(
        TypeError,
        match="TritonGQAPrefillBackend is a prefill backend, registered for decode",
    ):
        select_backend(gqa(), "decode", "triton", build_info=build_info(), microbatch_index=0)


def test_unregistered_att_config_type_is_rejected():
    with pytest.raises(AssertionError):
        select_backend(object(), "prefill", "auto", build_info=build_info(), microbatch_index=0)


def test_mla_phases_have_their_own_att_config_types():
    from lightllm.common.attention.backend.backends.mla import (
        MLADecodeAttConfig,
        MLAPrefillAttConfig,
    )

    common = dict(num_heads=16, qk_rope_head_dim=64, softmax_scale=0.1, dtype=torch.bfloat16)
    prefill = MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **common)
    decode = MLADecodeAttConfig(kv_lora_rank=512, **common)
    assert (
        type(
            select_backend(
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
        type(select_backend(decode, "decode", "fa3", build_info=build_info(), microbatch_index=0)).__name__
        == "FA3MLADecodeBackend"
    )
    triton = select_backend(decode, "decode", "triton", build_info=build_info(), microbatch_index=0)
    assert type(triton).__name__ == "TritonMLADecodeBackend"
    assert triton.att_config is decode
    decode_family = selector.get_platform_registry()[type(decode)]
    assert decode_family.mtp_decode_auto_priority == ("fa3", "flashinfer", "triton")
    assert selector.get_platform_registry()[type(prefill)].decode_auto_priority == ()
    assert selector.get_platform_registry()[type(prefill)].mtp_decode_auto_priority is None
    with pytest.raises(AssertionError):
        select_backend(prefill, "decode", "triton", build_info=build_info(), microbatch_index=0)


@pytest.mark.parametrize(
    "kv_cache_format, rope, expected",
    [
        ("bf16", 64, ("RopeFlashMLASparsePrefillBackend", "RopeFA3SparseMLADecodeBackend")),
        (
            "fp8_ds_mla",
            64,
            ("RopeFlashMLASparsePrefillBackend", "RopeFP8SparseMLADecodeBackend"),
        ),
        ("bf16", 0, ("NopeFlashMLASparsePrefillBackend", "NopeFA3SparseMLADecodeBackend")),
        (
            "fp8_group64_e8m0",
            0,
            ("NopeFA3SparseMLAPrefillBackend", "NopeFP8SparseMLADecodeBackend"),
        ),
    ],
)
def test_sparse_mla_runs_flashmla_where_it_supports_the_cache_and_fa3_elsewhere(
    monkeypatch, kv_cache_format, rope, expected
):
    from lightllm.common.attention.backend.backends.sparse_mla.nope import NopeSparseMLAAttConfig
    from lightllm.common.attention.backend.backends.sparse_mla.rope import RopeSparseMLAAttConfig

    if rope:
        config = RopeSparseMLAAttConfig(
            num_heads=64,
            kv_lora_rank=512,
            qk_rope_head_dim=rope,
            softmax_scale=0.1,
            dtype=torch.bfloat16,
            kv_cache_format=kv_cache_format,
            topk=2048,
        )
    else:
        config = NopeSparseMLAAttConfig(
            num_heads=64,
            kv_lora_rank=512,
            softmax_scale=0.1,
            dtype=torch.bfloat16,
            kv_cache_format=kv_cache_format,
            topk=2048,
        )
    names = tuple(
        type(
            select_backend(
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
    sparse = selector.get_platform_registry()[type(config)]
    if rope:
        assert sparse.prefill_auto_priority == ("flashmla_sparse", "flashmla")
    else:
        assert sparse.prefill_auto_priority == ("flashmla_sparse", "flashmla", "fa3")
    assert sparse.decode_auto_priority == ("flashmla_sparse", "fa3", "flashmla")
    assert sparse.mtp_decode_auto_priority is None
    # Explicit providers preserve the same choice when supported and never switch libraries.
    for phase, expected_name in zip(selector.PHASES, expected):
        provider = "fa3" if "FA3" in expected_name else "flashmla"
        assert (
            type(select_backend(config, phase, provider, build_info=build_info(), microbatch_index=0)).__name__
            == expected_name
        )
        other = "flashmla" if provider == "fa3" else "fa3"
        with pytest.raises(ValueError, match="does not support|is not available"):
            select_backend(config, phase, other, build_info=build_info(), microbatch_index=0)
    validated = record_runtime(monkeypatch, passing=expected)
    assert (
        tuple(
            type(select_backend(config, phase, "auto", build_info=build_info(), microbatch_index=0)).__name__
            for phase in selector.PHASES
        )
        == expected
    )
    assert validated == list(expected)


def test_att_backend_names_each_family_and_phase():
    from lightllm.common.attention.backend.backends.gdn import NativeGDNAttConfig

    gdn = NativeGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16)
    args = SimpleNamespace(
        att_backend={
            "gqa.prefill": "flashinfer",
            "gqa.decode": "fa3",
            "gdn.prefill": "flashqla",
            "mla.prefill": "fa3",
        },
    )

    def chosen(phase, att_config):
        family = selector.get_platform_registry()[type(att_config)]
        return args.att_backend.get(f"{family.name}.{phase}", "auto")

    assert chosen("prefill", gqa()) == "flashinfer"
    assert chosen("decode", gqa()) == "fa3"
    assert chosen("prefill", gdn) == "flashqla"
    assert chosen("decode", gdn) == "auto"


@pytest.mark.parametrize("phase", selector.PHASES)
def test_cx_swa_accepts_only_flashmla(phase):
    from lightllm.common.attention.backend.backends.cx_swa import CxSWAAttConfig

    config = CxSWAAttConfig(64, 512, 0.1, torch.bfloat16)
    selected = select_backend(config, phase, "flashmla", build_info=build_info(), microbatch_index=0)
    assert type(selected).__name__.startswith("FlashMLACxSWA")
    for name in ("flashmla_sparse", "fa3"):
        with pytest.raises(ValueError, match="not available"):
            select_backend(config, phase, name, build_info=build_info(), microbatch_index=0)


def test_att_backend_overrides_come_from_the_registry():
    selector.validate_backend_overrides({"mla.decode": "flashinfer", "kda.prefill": "flashkda"})

    def rejected(overrides: dict[str, str]) -> str:
        with pytest.raises(ValueError) as error:
            selector.validate_backend_overrides(overrides)
        return str(error.value)

    assert rejected({"gqa.decode": "flashqla"}) == (
        "invalid attention backend 'flashqla' for gqa.decode; choose from auto, triton, fa3, flashinfer"
    )
    assert rejected({"gdn.prefill": "fa3"}) == (
        "invalid attention backend 'fa3' for gdn.prefill; choose from auto, flashqla, triton"
    )
    assert rejected({"kda.prefill": "fa3"}) == (
        "invalid attention backend 'fa3' for kda.prefill; choose from auto, triton, flashkda"
    )
    assert rejected({"sparse_mla.decode": "triton"}) == (
        "invalid attention backend 'triton' for sparse_mla.decode; choose from auto, flashmla, fa3, flashmla_sparse"
    )
    message = rejected({"gqa": "fa3"})
    assert message.startswith("unknown attention backend key 'gqa'; choose from ")
    assert set(message.split("choose from ", 1)[1].split(", ")) == {
        f"{family}.{phase}"
        for family in ("gqa", "mla", "sparse_mla", "cx_swa", "gdn", "kda", "qsa")
        for phase in selector.PHASES
    }


def test_gqa_configs_share_the_family_name():
    configs = (
        gqa(),
        gqa(kv_quant="int8_group", kv_quant_group_size=32),
        gqa(kv_quant="fp8_per_tensor"),
    )
    assert {selector.get_platform_registry()[type(config)].name for config in configs} == {"gqa"}
    selector.validate_backend_overrides({"gqa.prefill": "fa3", "gqa.decode": "triton"})
    intx = configs[1]
    with pytest.raises(ValueError, match="not available"):
        select_backend(intx, "prefill", "fa3", build_info=build_info(), microbatch_index=0)
    selected = select_backend(intx, "prefill", "triton", build_info=build_info(), microbatch_index=0)
    assert type(selected).__name__ == "TritonQuantGQAPrefillBackend"


def test_att_backend_cli_collects_entries_and_rejects_bad_ones():
    from lightllm.server.api_cli import make_argument_parser
    from lightllm.server.core.objs.start_args_type import StartArgs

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
    start_args = StartArgs(**vars(args))
    assert start_args.att_backend == {
        "gqa.prefill": "fa3",
        "gdn.prefill": "flashqla",
        "kda.prefill": "flashkda",
    }
    assert parser.parse_args([]).att_backend == {}
    help_text = parser.format_help()
    assert "Families: gqa, mla, sparse_mla, cx_swa, gdn, kda, qsa" in help_text
    assert "--llm_prefill_att_backend" not in help_text
    assert "--llm_decode_att_backend" not in help_text
    for bad in (
        ["gqa.prefill"],
        ["gqa.prefill=fa3", "gqa.prefill=triton"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["--att_backend", *bad])
    invalid_backend = parser.parse_args(["--att_backend", "gqa.prefill=flashqla"])
    with pytest.raises(ValueError, match="invalid attention backend 'flashqla' for gqa.prefill"):
        StartArgs(**vars(invalid_backend))


def test_platform_registry_mapping_is_decoupled_and_cli_order_independent(monkeypatch):
    from lightllm.server.api_cli import make_argument_parser
    from lightllm.server.core.objs.start_args_type import StartArgs

    cuda_registry = selector.get_platform_registry(platform_name="cuda")
    musa_registry = selector.get_platform_registry(platform_name="musa")
    ascend_registry = selector.get_platform_registry(platform_name="ascend")
    assert musa_registry is cuda_registry
    assert ascend_registry is not cuda_registry

    with pytest.raises(ValueError, match="Unsupported hardware platform"):
        selector.get_platform_registry(platform_name="missing_hw")

    # 1. 空 Ascend 静态表时，选择与校验均明确拒绝且不影响 CUDA 表
    with pytest.raises(AssertionError, match="No attention backend registered for GQAAttConfig on platform 'ascend'"):
        select_backend(gqa(), "prefill", "auto", build_info=build_info(), hardware_platform="ascend")
    with pytest.raises(
        ValueError,
        match="unknown attention backend key 'gqa.prefill'; no attention backends are registered for platform 'ascend'",
    ):
        selector.validate_backend_overrides({"gqa.prefill": "fa3"}, platform_name="ascend")

    # 2. 在 Ascend 静态表中登记独立实现，验证解耦选择与 CLI 参数顺序无关
    class _FakeAscendPrefillBackend(PrefillAttentionBackend):
        def create_att_metadata(self, infer_state):
            return None

        def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
            return out

    ascend_family = selector.Family(
        name="gqa",
        backend_paths={"prefill": {"ascend_fa": (_FakeAscendPrefillBackend,)}},
        prefill_auto_priority=("ascend_fa",),
        decode_auto_priority=(),
    )
    monkeypatch.setitem(ascend_registry, GQAAttConfig, ascend_family)

    chosen = select_backend(gqa(), "prefill", "auto", build_info=build_info(), hardware_platform="ascend")
    assert isinstance(chosen, _FakeAscendPrefillBackend)

    # --att_backend 与 --hardware_platform 无论先后顺序，构造 StartArgs 时均按 ascend 静态表校验
    parser = make_argument_parser()
    parsed_a = StartArgs(
        **vars(parser.parse_args(["--hardware_platform", "ascend", "--att_backend", "gqa.prefill=ascend_fa"]))
    )
    parsed_b = StartArgs(
        **vars(parser.parse_args(["--att_backend", "gqa.prefill=ascend_fa", "--hardware_platform", "ascend"]))
    )
    assert parsed_a.att_backend == {"gqa.prefill": "ascend_fa"}
    assert parsed_b.att_backend == {"gqa.prefill": "ascend_fa"}

    # CUDA 专属实现名在 ascend 平台上无论顺序均在 StartArgs 构造期被拒绝
    bad_a = parser.parse_args(["--att_backend", "gqa.prefill=fa3", "--hardware_platform", "ascend"])
    bad_b = parser.parse_args(["--hardware_platform", "ascend", "--att_backend", "gqa.prefill=fa3"])
    with pytest.raises(ValueError, match="invalid attention backend 'fa3' for gqa.prefill"):
        StartArgs(**vars(bad_a))
    with pytest.raises(ValueError, match="invalid attention backend 'fa3' for gqa.prefill"):
        StartArgs(**vars(bad_b))


@pytest.mark.parametrize(
    "replay, prefill, tried, decode",
    [
        (False, "TritonGDNPrefillBackend", "FlashQLAGDNPrefillBackend", "TritonGDNDecodeBackend"),
        (True, "ReplayGDNPrefillBackend", "ReplayFlashQLAGDNPrefillBackend", "ReplayGDNDecodeBackend"),
    ],
)
def test_linear_attention_takes_triton_without_validation_and_follows_the_state_kind(
    monkeypatch, replay, prefill, tried, decode
):
    from lightllm.common.attention.backend.backends.gdn import NativeGDNAttConfig, ReplayGDNAttConfig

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
    args = SimpleNamespace(att_backend={"gdn.prefill": "triton"})
    family = selector.get_platform_registry()[type(config)]
    assert args.att_backend.get(f"{family.name}.prefill", "auto") == "triton"
    assert args.att_backend.get(f"{family.name}.decode", "auto") == "auto"
    validated = record_runtime(monkeypatch, passing=())
    # FlashQLA is constructed, then this runtime check rejects it. Triton is taken without one.
    backend = select_backend(config, "prefill", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == prefill
    assert validated == [tried]
    backend = select_backend(config, "decode", "auto", build_info=build_info(), microbatch_index=0)
    assert type(backend).__name__ == decode


@pytest.mark.parametrize("name", ["triton", "flashkda"])
@pytest.mark.parametrize("replay", [False, True])
def test_flashkda_names_the_kda_backends_of_the_state_kind(name, replay):
    from lightllm.common.attention.backend.backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig

    config_cls = ReplayKDAAttConfig if replay else NativeKDAAttConfig
    config = config_cls(
        num_heads=4,
        head_dim=128,
        conv_kernel_size=4,
        gate_lower_bound=-5.0,
        dtype=torch.bfloat16,
    )
    if name == "flashkda":
        expected = "ReplayFlashKDAPrefillBackend" if replay else "FlashKDAPrefillBackend"
    else:
        expected = "ReplayKDAPrefillBackend" if replay else "KDAPrefillBackend"
    assert (
        type(select_backend(config, "prefill", name, build_info=build_info(), microbatch_index=0)).__name__ == expected
    )
    with pytest.raises(ValueError, match="not available"):
        select_backend(config, "decode", "flashkda", build_info=build_info(), microbatch_index=0)


def test_importing_the_selector_does_not_import_optional_operators():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    script = """
import sys
import lightllm.common.attention.backend.selector as selector
# 仅导入 selector 或查询非 CUDA 平台表时，不得提前导入 CUDA 登记表
selector.get_platform_registry(platform_name="ascend")
assert "lightllm.common.attention.backend.registries.cuda" not in sys.modules
assert "lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_prefill" not in sys.modules

# 按需加载 CUDA 登记表后，直接引用 backend 类但仍不得提前导入可选算子库
selector.get_platform_registry(platform_name="cuda")
optional = [
    name
    for name in ("flashinfer", "flash_attn", "flash_mla", "flash_qla", "flash_kda", "sgl_kernel")
    if name in sys.modules or any(loaded.startswith(name + ".") for loaded in sys.modules)
]
assert not optional, optional
assert "lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_prefill" in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_selector_checks_config_support_before_constructing_backend(monkeypatch):
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend

    init_calls = []
    original_init = FlashInferGQADecodeBackend.__init__

    def tracked_init(self, *args, **kwargs):
        init_calls.append(kwargs.get("att_config"))
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(FlashInferGQADecodeBackend, "__init__", tracked_init)
    backend = select_backend(
        gqa(sliding_window=(15, 0)),
        "decode",
        "auto",
        build_info=build_info(),
        microbatch_index=0,
    )
    assert type(backend).__name__ == "FA3GQADecodeBackend"
    assert init_calls == []
