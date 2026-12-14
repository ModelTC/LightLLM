import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lightllm.server.api_start import _launch_subprocesses
from lightllm.server.core.objs.start_args_type import StartArgs


class _StartupStopped(Exception):
    pass


def test_prefill_node_disables_decode_cuda_graph(monkeypatch):
    monkeypatch.setattr("lightllm.server.api_start._set_envs_and_config", lambda args: None)

    def stop(args):
        raise _StartupStopped

    monkeypatch.setattr("lightllm.server.api_start.auto_set_max_req_total_len", stop)
    args = StartArgs(run_mode="prefill", output_constraint_mode="none")

    with pytest.raises(_StartupStopped):
        _launch_subprocesses(args)

    assert args.disable_cudagraph is True


@pytest.mark.parametrize("role", ["normal", "prefill", "decode"])
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("cpu_cache", [False, True])
def test_decode_cpu_cache_rejects_only_effective_dp_fetch(role, dp, cpu_cache):
    from lightllm.server.api_start import _validate_pd_features

    args = StartArgs(run_mode=role, dp=dp, enable_cpu_cache=cpu_cache, enable_dp_prompt_cache_fetch=True)
    if role == "decode" and dp > 1 and cpu_cache:
        with pytest.raises(ValueError, match="enable_dp_prompt_cache_fetch"):
            _validate_pd_features(args)
    else:
        _validate_pd_features(args)
    args.enable_dp_prompt_cache_fetch = False
    _validate_pd_features(args)


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("page_size,explicit,expected", [(1, None, 2048), (384, None, 2304), (4, 512, 512)])
def test_decode_cpu_pages_are_independent_of_hybrid_checkpoint_pages(hybrid, page_size, explicit, expected):
    from lightllm.utils.config_utils import auto_set_cpu_cache_token_page_size

    args = StartArgs(
        run_mode="decode",
        enable_cpu_cache=True,
        page_size=page_size,
        cpu_cache_token_page_size=explicit,
        linear_att_page_block_num=10000000,
    )
    auto_set_cpu_cache_token_page_size(args, hybrid)
    assert args.cpu_cache_token_page_size == expected
    assert args.linear_att_page_block_num == 10000000


@pytest.mark.parametrize("has_layout", [False, True])
def test_decode_cpu_cache_metadata_rejects_empty_pages_without_changing_flags(monkeypatch, has_layout):
    from lightllm.utils import kv_cache_utils

    args = StartArgs(run_mode="decode", enable_cpu_cache=True, enable_disk_cache=True)
    monkeypatch.setattr(kv_cache_utils, "get_env_start_args", lambda: args)
    monkeypatch.setattr(
        "lightllm.utils.cpu_cache_layout.build_cpu_cache_layouts",
        lambda: {"kv": SimpleNamespace(byte_end=16)} if has_layout else {},
    )
    kv_cache_utils.calcu_cpu_cache_meta.cache_clear()
    try:
        if has_layout:
            meta = kv_cache_utils.calcu_cpu_cache_meta()
            assert meta.page_bytes == 16 and meta.page_num > 0
        else:
            with pytest.raises(ValueError, match="positive page size"):
                kv_cache_utils.calcu_cpu_cache_meta()
        assert args.enable_cpu_cache and args.enable_disk_cache
    finally:
        kv_cache_utils.calcu_cpu_cache_meta.cache_clear()


@pytest.mark.parametrize("storage_gib", [2, 3.125])
def test_decode_cpu_cache_budget_must_fit_one_page(monkeypatch, storage_gib):
    from lightllm.utils import kv_cache_utils

    args = StartArgs(
        run_mode="decode",
        enable_cpu_cache=True,
        cpu_cache_storage_size=storage_gib,
        cpu_cache_token_page_size=4096,
    )
    page_bytes = 40 * 40 * 128 * 4096 * 2 * 2  # 40-layer BF16 MHA
    monkeypatch.setattr(kv_cache_utils, "get_env_start_args", lambda: args)
    monkeypatch.setattr(
        "lightllm.utils.cpu_cache_layout.build_cpu_cache_layouts",
        lambda: {"kv": SimpleNamespace(byte_end=page_bytes)},
    )
    kv_cache_utils.calcu_cpu_cache_meta.cache_clear()
    try:
        if storage_gib == 2:
            with pytest.raises(ValueError, match=r"--cpu_cache_storage_size=2 GiB") as exc:
                kv_cache_utils.calcu_cpu_cache_meta()
            assert "4096 tokens" in str(exc.value)
            assert "3.125 GiB" in str(exc.value)
            assert "--cpu_cache_token_page_size aligned to --page_size" in str(exc.value)
        else:
            assert kv_cache_utils.calcu_cpu_cache_meta().size_bytes == page_bytes
    finally:
        kv_cache_utils.calcu_cpu_cache_meta.cache_clear()


@pytest.mark.parametrize("config_owned", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_startup_checks_only_locally_owned_rendezvous_ports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_owned: bool, rank: int
) -> None:
    from lightllm.server import api_start

    for name in (
        "_set_envs_and_config",
        "auto_set_max_req_total_len",
        "auto_set_fused_shared_experts",
        "set_unique_server_name",
        "auto_set_page_size",
        "auto_set_response_parsers",
        "auto_configure_allreduce_flags_from_args",
    ):
        monkeypatch.setattr(target=api_start, name=name, value=lambda args: None)
    (tmp_path / "config.json").write_text(data=json.dumps(obj={"model_type": "llama"}))
    args = StartArgs(
        run_mode="prefill",
        model_dir=str(tmp_path),
        tp=2,
        dp=2,
        nnodes=2,
        node_rank=rank,
        use_config_server_to_init_nccl=config_owned,
        config_server_host="127.0.0.1",
        nccl_host="127.0.0.1",
        port=8019,
        nccl_port=29501,
        max_req_total_len=8192,
        eos_id=[2],
        data_type="bfloat16",
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
    )

    def checked(ports: list[int]) -> None:
        assert ports == ([8019, 29501] if rank == 0 and not config_owned else [8019])
        raise RuntimeError("port validation reached")

    monkeypatch.setattr(target=api_start, name="validate_ports", value=checked)
    with pytest.raises(expected_exception=RuntimeError, match="port validation reached"):
        api_start._launch_subprocesses(args=args)


@pytest.fixture
def startup_args(monkeypatch):
    for name in (
        "_set_envs_and_config",
        "auto_set_max_req_total_len",
        "auto_set_fused_shared_experts",
        "set_unique_server_name",
    ):
        monkeypatch.setattr("lightllm.server.api_start." + name, lambda args: None)

    def validation_finished(args):
        raise RuntimeError("startup validation complete")

    monkeypatch.setattr("lightllm.server.api_start.auto_set_response_parsers", validation_finished)
    return StartArgs(
        model_dir="unused",
        max_req_total_len=8192,
        eos_id=[2],
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
    )


@pytest.mark.parametrize(
    "model_type,block_num,cpu_page_size,expected_blocks,expected_tokens",
    [
        ("deepseek_v4", 8, None, 8, 4096),
        ("deepseek_v4", 8, 4096, 8, 4096),
        ("deepseek_v4", 10000000, None, 16, 8192),
        ("deepseek_v4", 10000000, 4096, 8, 4096),
        ("glm5_next", 8, None, 8, 4096),
        ("glm5_next", 8, 256, 8, 4096),
        ("llama", 8, None, 8, 256),
        ("llama", 8, 1024, 8, 1024),
    ],
)
def test_cpu_cache_page_defaults_preserve_model_contracts(
    startup_args, monkeypatch, model_type, block_num, cpu_page_size, expected_blocks, expected_tokens
):
    monkeypatch.setattr("lightllm.utils.config_utils.get_model_type", lambda _: model_type)
    monkeypatch.setattr(
        "lightllm.server.api_start.is_hybrid_att_model", lambda _: model_type in ("deepseek_v4", "glm5_next")
    )
    args = startup_args
    args.enable_cpu_cache = True
    args.linear_att_page_block_num = block_num
    args.cpu_cache_token_page_size = cpu_page_size
    with pytest.raises(RuntimeError, match="startup validation complete"):
        _launch_subprocesses(args)
    assert args.cpu_cache_token_page_size == expected_tokens
    assert args.linear_att_page_block_num == expected_blocks


@pytest.mark.parametrize("model_type", ["deepseek_v4", "llama"])
@pytest.mark.parametrize("enable_cpu_cache", [False, True])
@pytest.mark.parametrize("disable_chunked_prefill", [False, True])
def test_model_kv_defaults_preserve_hash_pages_kv_selection_and_explicit_pd_tuning(
    startup_args, monkeypatch, model_type, enable_cpu_cache, disable_chunked_prefill
):
    monkeypatch.setattr("lightllm.utils.config_utils.get_model_type", lambda _: model_type)
    monkeypatch.setattr("lightllm.server.api_start.is_hybrid_att_model", lambda _: model_type == "deepseek_v4")
    args = startup_args
    args.enable_cpu_cache = enable_cpu_cache
    args.disable_chunked_prefill = disable_chunked_prefill
    args.pd_kv_page_num, args.pd_kv_page_size = 8, 2048
    if model_type == "deepseek_v4" and disable_chunked_prefill:
        with pytest.raises(AssertionError, match="hybrid attention models require chunked prefill"):
            _launch_subprocesses(args)
        return
    with pytest.raises(RuntimeError, match="startup validation complete"):
        _launch_subprocesses(args)
    assert args.page_size == (256 if model_type == "deepseek_v4" else 1)
    assert args.linear_att_hash_page_size == 512
    assert args.llm_kv_type == "None"
    assert (args.pd_kv_page_num, args.pd_kv_page_size) == (8, 2048)
    assert args.cache_placement_strategy == "adaptive"


def test_disabled_cpu_cache_keeps_page_size_unset(startup_args):
    with pytest.raises(RuntimeError, match="startup validation complete"):
        _launch_subprocesses(startup_args)
    assert startup_args.cpu_cache_token_page_size is None


def test_default_attention_factory_uses_gqa():
    import torch
    from lightllm.common.attention.state.full_att import GQAAttentionConfig, GQAFullAttentionState, create_gqa_state

    state = create_gqa_state(
        config=GQAAttentionConfig(
            logical_layer_groups=((0,),),
            global_head_num=4,
            head_dim=128,
            dtype=torch.bfloat16,
        ),
        device="meta",
    )
    assert isinstance(state, GQAFullAttentionState)


@pytest.mark.parametrize("block_num", [10000000, 8])
def test_dsv4_cpu_cache_factory_resolves_packed_layout_without_overriding_kv_type(
    startup_args, monkeypatch, tmp_path, block_num
):
    from lightllm.utils.cpu_cache_layout import build_cpu_cache_layouts
    from lightllm.utils.envs_utils import get_env_start_args, get_added_mtp_kv_layer_num, get_llm_data_type
    from lightllm.utils.llm_utils import get_llm_model_class
    from lightllm.utils.kv_cache_utils import calcu_cpu_cache_meta

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v4",
                "num_hidden_layers": 2,
                "head_dim": 512,
                "index_head_dim": 128,
                "qk_rope_head_dim": 64,
                "sliding_window": 128,
                "compress_ratios": [4, 128],
            }
        )
    )
    args = startup_args
    args.model_dir = str(tmp_path)
    args.enable_cpu_cache = True
    args.linear_att_page_block_num = block_num
    args.data_type = "bf16"
    with pytest.raises(RuntimeError, match="startup validation complete"):
        _launch_subprocesses(args)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(vars(args)))
    cached_functions = (
        get_env_start_args,
        get_added_mtp_kv_layer_num,
        get_llm_data_type,
        get_llm_model_class,
        calcu_cpu_cache_meta,
    )
    for function in cached_functions:
        function.cache_clear()
    try:
        layouts = build_cpu_cache_layouts()
        assert any("compressed_c4" in name for name in layouts)
        assert any("compressed_c128" in name for name in layouts)
        assert any("swa_w128_fp8" in name for name in layouts)
        assert any("compressor_kv_w8_s4" in name for name in layouts)
        assert not any("compressor_kv_w128" in name for name in layouts)
        meta = calcu_cpu_cache_meta()
        assert meta.page_num > 0
        assert args.cpu_cache_token_page_size == args.linear_att_hash_page_size * args.linear_att_page_block_num
        assert meta.page_bytes == max(layout.byte_end for layout in layouts.values())
        assert get_env_start_args().llm_kv_type == "None"
    finally:
        for function in cached_functions:
            function.cache_clear()


@pytest.mark.parametrize(
    "page_size,hash_page_size,cpu_page_size",
    [
        (1, 256, None),
        (256, 512, None),
        (256, 256, 4096),
        (256, 256, None),
        (256, 512, 4096),
        (512, 512, None),
        (768, 768, None),
        (1024, 1024, None),
    ],
)
def test_dsv4_page_and_checkpoint_configuration(startup_args, monkeypatch, page_size, hash_page_size, cpu_page_size):
    monkeypatch.setattr("lightllm.utils.config_utils.get_model_type", lambda model_dir: "deepseek_v4")
    monkeypatch.setattr("lightllm.server.api_start.is_hybrid_att_model", lambda model_dir: True)

    def validation_finished(args):
        assert args.page_size == (256 if page_size == 1 else page_size)
        assert args.linear_att_hash_page_size == hash_page_size
        assert args.cpu_cache_token_page_size == hash_page_size * 8
        assert args.llm_kv_type == "None"
        assert (args.pd_kv_page_num, args.pd_kv_page_size) == (16, 1024)
        raise RuntimeError("DSV4 page-size validation passed")

    monkeypatch.setattr("lightllm.server.api_start.auto_set_response_parsers", validation_finished)
    args = startup_args
    args.page_size = page_size
    args.linear_att_hash_page_size = hash_page_size
    args.linear_att_page_block_num = 8
    args.enable_cpu_cache = True
    args.cpu_cache_token_page_size = cpu_page_size
    with pytest.raises(RuntimeError, match="DSV4 page-size validation passed"):
        _launch_subprocesses(args)


@pytest.mark.parametrize(
    "page_size,hash_page_size,error",
    [
        (256, 128, "--linear_att_hash_page_size must be divisible by --page_size"),
        (256, 384, "--linear_att_hash_page_size must be divisible by --page_size"),
        (512, 256, "--linear_att_hash_page_size must be divisible by --page_size"),
        (0, 512, "--page_size must be >= 1"),
    ],
)
def test_dsv4_rejects_unaligned_cache_pages(startup_args, monkeypatch, page_size, hash_page_size, error):
    monkeypatch.setattr("lightllm.utils.config_utils.get_model_type", lambda _: "deepseek_v4")
    monkeypatch.setattr("lightllm.server.api_start.is_hybrid_att_model", lambda _: True)
    args = startup_args
    args.page_size = page_size
    args.linear_att_hash_page_size = hash_page_size
    with pytest.raises(ValueError, match=error):
        _launch_subprocesses(args)


def test_pd_cli_and_dataclass_keep_main_defaults():
    import argparse
    from lightllm.server.api_cli import add_cli_args

    parsed = add_cli_args(argparse.ArgumentParser()).parse_args([])
    args = StartArgs()
    assert (parsed.pd_kv_page_num, parsed.pd_kv_page_size) == (16, 1024)
    assert (args.pd_kv_page_num, args.pd_kv_page_size) == (16, 1024)


def test_pd_master_does_not_apply_model_local_cpu_cache_restrictions(monkeypatch):
    from lightllm.server.api_start import pd_master_start

    monkeypatch.setattr("lightllm.server.api_start._set_envs_and_config", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.set_unique_server_name", lambda args: None)

    def validation_finished(args):
        raise RuntimeError("PD master uses no local CPU cache")

    monkeypatch.setattr("lightllm.server.api_start.auto_set_max_req_total_len", validation_finished)
    pd_master_args = StartArgs(run_mode="pd_master", model_dir="unused", enable_cpu_cache=True)
    with pytest.raises(RuntimeError, match="PD master uses no local CPU cache"):
        pd_master_start(pd_master_args)


def test_pd_kv_page_size_must_be_divisible_by_model_page_size(monkeypatch):
    monkeypatch.setattr("lightllm.server.api_start._set_envs_and_config", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.auto_set_max_req_total_len", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.auto_set_fused_shared_experts", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.set_unique_server_name", lambda args: None)
    args = StartArgs(
        run_mode="decode",
        page_size=4,
        pd_kv_page_size=6,
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
    )

    with pytest.raises(AssertionError, match="--pd_kv_page_size must be divisible by --page_size"):
        _launch_subprocesses(args)


def test_normal_mode_does_not_validate_pd_kv_page_size(monkeypatch):
    monkeypatch.setattr("lightllm.server.api_start._set_envs_and_config", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.auto_set_max_req_total_len", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.auto_set_fused_shared_experts", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.set_unique_server_name", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.is_hybrid_att_model", lambda model_dir: False)

    def validation_finished(args):
        raise RuntimeError("PD page-size validation passed")

    monkeypatch.setattr("lightllm.server.api_start.auto_set_response_parsers", validation_finished)
    args = StartArgs(
        run_mode="normal",
        model_dir="unused",
        page_size=4,
        pd_kv_page_size=6,
        eos_id=[2],
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
    )

    with pytest.raises(RuntimeError, match="PD page-size validation passed"):
        _launch_subprocesses(args)


@pytest.mark.parametrize("llm_kv_type", ["fp8kv_sph", "fp8kv_spt"])
def test_fp8_kv_cache_allows_multi_token_model_pages(monkeypatch, llm_kv_type):
    monkeypatch.setattr("lightllm.server.api_start._set_envs_and_config", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.auto_set_max_req_total_len", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.auto_set_fused_shared_experts", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.set_unique_server_name", lambda args: None)
    monkeypatch.setattr("lightllm.server.api_start.is_hybrid_att_model", lambda model_dir: False)

    def validation_finished(args):
        raise RuntimeError("FP8 page-size validation passed")

    monkeypatch.setattr("lightllm.server.api_start.auto_set_response_parsers", validation_finished)
    args = StartArgs(
        llm_kv_type=llm_kv_type,
        kv_quant_calibration_config_path="unused",
        model_dir="unused",
        page_size=16,
        eos_id=[2],
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
    )

    with pytest.raises(RuntimeError, match="FP8 page-size validation passed"):
        _launch_subprocesses(args)
