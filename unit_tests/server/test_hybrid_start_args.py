import json

import pytest

from lightllm.server.api_start import _launch_subprocesses
from lightllm.server.core.objs.start_args_type import StartArgs


@pytest.fixture
def launch_args(monkeypatch, tmp_path):
    for name in (
        "_set_envs_and_config",
        "auto_set_max_req_total_len",
        "auto_set_fused_shared_experts",
        "set_unique_server_name",
    ):
        monkeypatch.setattr(f"lightllm.server.api_start.{name}", lambda args: None)

    def validation_finished(args):
        raise RuntimeError("startup validation passed")

    monkeypatch.setattr("lightllm.server.api_start.auto_set_response_parsers", validation_finished)

    def make_args(model_type, **kwargs):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
        return StartArgs(
            model_dir=str(tmp_path),
            max_req_total_len=2048,
            eos_id=[2],
            router_token_ratio=0.0,
            disable_vision=True,
            disable_audio=True,
            disable_shm_warning=True,
            **kwargs,
        )

    return make_args


@pytest.mark.parametrize("run_mode", ["normal", "prefill", "decode"])
@pytest.mark.parametrize("output_constraint_mode", ["none", "xgrammar"])
@pytest.mark.parametrize(
    "options, message",
    [
        ({"disable_dynamic_prompt_cache": True}, "hybrid attention models require dynamic prompt cache"),
        ({"disable_chunked_prefill": True}, "hybrid attention models require chunked prefill"),
        ({"diverse_mode": True}, "--diverse_mode does not support hybrid attention models"),
    ],
)
def test_hybrid_rejects_unsupported_modes(launch_args, run_mode, output_constraint_mode, options, message):
    args = launch_args("qwen3_5_text", run_mode=run_mode, output_constraint_mode=output_constraint_mode, **options)
    with pytest.raises(AssertionError, match=message):
        _launch_subprocesses(args)


@pytest.mark.parametrize("output_constraint_mode", ["none", "xgrammar"])
@pytest.mark.parametrize(
    "model_type, options",
    [
        ("qwen3_5_text", {}),
        ("qwen3", {"disable_dynamic_prompt_cache": True}),
        ("qwen3", {"disable_chunked_prefill": True}),
        ("qwen3", {"diverse_mode": True}),
    ],
)
def test_supported_models_pass_startup_validation(launch_args, output_constraint_mode, model_type, options):
    args = launch_args(model_type, output_constraint_mode=output_constraint_mode, **options)
    with pytest.raises(RuntimeError, match="startup validation passed"):
        _launch_subprocesses(args)


@pytest.mark.parametrize(
    "model_type,disable_mm,disable_vision,batch_tokens,passes",
    [
        ("qwen3", True, False, 512, False),
        ("qwen3", True, False, 1024, True),
        ("qwen3", True, False, 2048, True),
        ("qwen3", True, False, None, True),
        ("qwen3", False, False, 512, True),
        ("qwen3", True, True, 512, True),
        ("neo_chat", False, False, 512, False),
        ("deepseek_v4", False, False, 512, False),
        ("gemma4", False, False, 512, False),
        ("neo_chat", False, False, 1024, True),
        ("qwen3_vl", False, False, 512, True),
        ("qwen3_5", False, False, 512, True),
    ],
)
def test_whole_image_blocks_fit_batch_at_startup(
    launch_args, model_type, disable_mm, disable_vision, batch_tokens, passes
):
    args = launch_args(
        model_type,
        disable_chunked_mm_input=disable_mm,
        batch_max_tokens=batch_tokens,
        max_image_token_count=1024,
    )
    args.disable_vision = disable_vision
    if passes:
        with pytest.raises(RuntimeError, match="startup validation passed"):
            _launch_subprocesses(args)
    else:
        with pytest.raises(AssertionError, match="batch_max_tokens >= max_image_token_count"):
            _launch_subprocesses(args)


@pytest.mark.parametrize("mode,step", [("native", 0), ("replay", 0), ("replay", 4)])
def test_s3_configuration_is_prepared_before_ssm_validation(launch_args, monkeypatch, tmp_path, mode, step):
    from pathlib import Path
    from lightllm.utils.petrel_helper import PetrelHelper

    monkeypatch.chdir(tmp_path)
    model_dir = "s3://test-bucket/qwen"
    config = {"model_type": "qwen3_5_text"}
    downloads = []

    def list_files(path, extension):
        assert path == model_dir
        return ["config.json"] if extension == "json" else []

    def download_json(remote, local):
        downloads.append(remote)
        Path(local).write_text(json.dumps(config))

    monkeypatch.setattr(PetrelHelper, "list", list_files)
    monkeypatch.setattr(PetrelHelper, "download_json", download_json)
    args = launch_args("qwen3_5_text", ssm_state_mode=mode, mtp_step=step, mtp_mode="eagle_with_att" if step else None)
    args.model_dir = model_dir
    assert not Path(model_dir, "config.json").exists()
    with pytest.raises(RuntimeError, match="startup validation passed"):
        _launch_subprocesses(args)
    assert downloads == [model_dir + "/config.json"]
    if mode == "replay":
        expected_compute_mode = "precompute" if step > 0 else "inline"
        assert args.ssm_replay_config == {
            "cache_len": 16,
            "compute_mode": expected_compute_mode,
        }


@pytest.mark.parametrize(
    "model_type,role,options,blocks,tokens",
    [
        ("deepseek_v41", "normal", {}, 16, 8192),
        ("deepseek_v41", "prefill", {"cpu_cache_token_page_size": 3000}, 6, 3072),
        ("qwen3_5_text", "prefill", {"linear_att_hash_page_size": 768}, 11, 8448),
        ("deepseek_v41", "normal", {"linear_att_page_block_num": 10_000_001}, 10_000_001, 5_120_000_512),
        ("deepseek_v41", "normal", {"enable_cpu_cache": False}, 10000000, None),
        ("deepseek_v41", "decode", {}, 10000000, 2048),
    ],
)
def test_cpu_cache_checkpoint_interval(launch_args, model_type, role, options, blocks, tokens):
    args = launch_args(model_type, run_mode=role, **{"enable_cpu_cache": True, **options})
    with pytest.raises(RuntimeError, match="startup validation passed"):
        _launch_subprocesses(args)
    assert args.linear_att_page_block_num == blocks
    assert args.cpu_cache_token_page_size == tokens


@pytest.mark.parametrize(
    "option", ["linear_att_hash_page_size", "linear_att_page_block_num", "cpu_cache_token_page_size"]
)
def test_hybrid_cpu_cache_rejects_nonpositive_sizes(launch_args, option):
    args = launch_args("deepseek_v41", enable_cpu_cache=True, **{option: 0})
    with pytest.raises(ValueError, match=option):
        _launch_subprocesses(args)
