from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lightllm.utils import envs_utils
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    is_stop_matching_in_reasoning_enabled,
    get_pd_cache_high_priority_max_age_seconds,
    get_pd_cache_high_priority_min_prompt_tokens,
    get_pd_decode_token_batch_wait_ms,
    get_pd_long_prefix_affinity_max_age_seconds,
    get_pd_master_haproxy_keep_alive_timeout_seconds,
    get_pd_master_tokenizer_threads,
    get_pd_node_busy_retry_timeout_seconds,
    get_pd_node_continuation_resource_wait_timeout_seconds,
    get_pd_node_resource_wait_timeout_seconds,
)


def test_stop_in_reasoning_defaults_to_false(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_STOP_IN_REASONING", raising=False)
    is_stop_matching_in_reasoning_enabled.cache_clear()
    assert is_stop_matching_in_reasoning_enabled() is False
    is_stop_matching_in_reasoning_enabled.cache_clear()


def test_stop_in_reasoning_reads_environment(monkeypatch):
    for value, expected in [("1", True), ("true", True), ("ON", True), ("0", False), ("false", False)]:
        monkeypatch.setenv("LIGHTLLM_STOP_IN_REASONING", value)
        is_stop_matching_in_reasoning_enabled.cache_clear()
        assert is_stop_matching_in_reasoning_enabled() is expected
    is_stop_matching_in_reasoning_enabled.cache_clear()


@pytest.mark.parametrize(
    "disable, value, expected, should_warn",
    [
        (None, None, 2, False),
        (None, "0", 0, False),
        (None, "7", 7, False),
        (None, "-1", 2, True),
        (None, "2ms", 2, True),
        (None, "", 2, True),
        ("0", "7", 7, False),
        ("1", None, 0, False),
        ("true", "7", 0, False),
        ("ON", "abc", 0, False),
    ],
)
def test_pd_decode_token_batch_wait_ms(monkeypatch, disable, value, expected, should_warn):
    warning = Mock()
    monkeypatch.setattr(envs_utils.logger, "warning", warning)
    disable_name = "LIGHTLLM_DISABLE_PD_DECODE_TOKEN_BATCHING"
    if disable is None:
        monkeypatch.delenv(disable_name, raising=False)
    else:
        monkeypatch.setenv(disable_name, disable)
    name = "LIGHTLLM_PD_DECODE_TOKEN_BATCH_WAIT_MS"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    envs_utils.enable_env_vars.cache_clear()
    get_pd_decode_token_batch_wait_ms.cache_clear()
    try:
        assert get_pd_decode_token_batch_wait_ms() == expected
        # 同一进程再次读取缓存值，不应重复告警。
        assert get_pd_decode_token_batch_wait_ms() == expected
        if should_warn:
            warning.assert_called_once()
            message = warning.call_args.args[0]
            assert name in message and repr(value) in message and "2 ms" in message
        else:
            warning.assert_not_called()
    finally:
        get_pd_decode_token_batch_wait_ms.cache_clear()
        envs_utils.enable_env_vars.cache_clear()


def test_pd_cache_high_priority_max_age_defaults_to_180_seconds(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_CACHE_HIGH_PRIORITY_MAX_AGE_SECONDS", raising=False)
    get_pd_cache_high_priority_max_age_seconds.cache_clear()

    assert get_pd_cache_high_priority_max_age_seconds() == 180

    get_pd_cache_high_priority_max_age_seconds.cache_clear()


def test_pd_cache_high_priority_max_age_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_CACHE_HIGH_PRIORITY_MAX_AGE_SECONDS", "30")
    get_pd_cache_high_priority_max_age_seconds.cache_clear()

    assert get_pd_cache_high_priority_max_age_seconds() == 30

    get_pd_cache_high_priority_max_age_seconds.cache_clear()


def test_pd_cache_high_priority_min_prompt_tokens_defaults_to_2048(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_CACHE_HIGH_PRIORITY_MIN_PROMPT_TOKENS", raising=False)
    get_pd_cache_high_priority_min_prompt_tokens.cache_clear()

    assert get_pd_cache_high_priority_min_prompt_tokens() == 2048

    get_pd_cache_high_priority_min_prompt_tokens.cache_clear()


def test_pd_cache_high_priority_min_prompt_tokens_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_CACHE_HIGH_PRIORITY_MIN_PROMPT_TOKENS", "2048")
    get_pd_cache_high_priority_min_prompt_tokens.cache_clear()

    assert get_pd_cache_high_priority_min_prompt_tokens() == 2048

    get_pd_cache_high_priority_min_prompt_tokens.cache_clear()


def test_pd_long_prefix_affinity_max_age_defaults_to_180_seconds(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_LONG_PREFIX_AFFINITY_MAX_AGE_SECONDS", raising=False)
    get_pd_long_prefix_affinity_max_age_seconds.cache_clear()

    assert get_pd_long_prefix_affinity_max_age_seconds() == 180

    get_pd_long_prefix_affinity_max_age_seconds.cache_clear()


def test_pd_long_prefix_affinity_max_age_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_LONG_PREFIX_AFFINITY_MAX_AGE_SECONDS", "30")
    get_pd_long_prefix_affinity_max_age_seconds.cache_clear()

    assert get_pd_long_prefix_affinity_max_age_seconds() == 30

    get_pd_long_prefix_affinity_max_age_seconds.cache_clear()


def test_pd_node_resource_wait_timeout_defaults_to_20_seconds(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_NODE_RESOURCE_WAIT_TIMEOUT_SECONDS", raising=False)
    get_pd_node_resource_wait_timeout_seconds.cache_clear()

    assert get_pd_node_resource_wait_timeout_seconds() == 20

    get_pd_node_resource_wait_timeout_seconds.cache_clear()


def test_pd_node_resource_wait_timeout_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_NODE_RESOURCE_WAIT_TIMEOUT_SECONDS", "30")
    get_pd_node_resource_wait_timeout_seconds.cache_clear()

    assert get_pd_node_resource_wait_timeout_seconds() == 30

    get_pd_node_resource_wait_timeout_seconds.cache_clear()


def test_pd_node_continuation_resource_wait_timeout_defaults_to_60_seconds(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_NODE_CONTINUATION_RESOURCE_WAIT_TIMEOUT_SECONDS", raising=False)
    get_pd_node_continuation_resource_wait_timeout_seconds.cache_clear()

    assert get_pd_node_continuation_resource_wait_timeout_seconds() == 60

    get_pd_node_continuation_resource_wait_timeout_seconds.cache_clear()


def test_pd_node_continuation_resource_wait_timeout_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_NODE_CONTINUATION_RESOURCE_WAIT_TIMEOUT_SECONDS", "90")
    get_pd_node_continuation_resource_wait_timeout_seconds.cache_clear()

    assert get_pd_node_continuation_resource_wait_timeout_seconds() == 90

    get_pd_node_continuation_resource_wait_timeout_seconds.cache_clear()


def test_pd_node_busy_retry_timeout_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS", raising=False)
    get_pd_node_busy_retry_timeout_seconds.cache_clear()

    assert get_pd_node_busy_retry_timeout_seconds() == 0

    get_pd_node_busy_retry_timeout_seconds.cache_clear()


def test_pd_node_busy_retry_timeout_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS", "60")
    get_pd_node_busy_retry_timeout_seconds.cache_clear()

    assert get_pd_node_busy_retry_timeout_seconds() == 60

    get_pd_node_busy_retry_timeout_seconds.cache_clear()


def test_pd_master_tokenizer_threads_defaults_to_6_and_validates(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS", raising=False)
    get_pd_master_tokenizer_threads.cache_clear()
    try:
        assert get_pd_master_tokenizer_threads() == 6

        monkeypatch.setenv("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS", "2")
        get_pd_master_tokenizer_threads.cache_clear()
        assert get_pd_master_tokenizer_threads() == 2

        monkeypatch.setenv("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS", "0")
        get_pd_master_tokenizer_threads.cache_clear()
        with pytest.raises(ValueError, match="positive integer"):
            get_pd_master_tokenizer_threads()
    finally:
        get_pd_master_tokenizer_threads.cache_clear()


def test_pd_master_haproxy_keep_alive_timeout_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = "LIGHTLLM_PD_MASTER_HAPROXY_KEEP_ALIVE_TIMEOUT"
    fallback = "LIGHTLLM_PD_MASTER_HTTP_KEEP_ALIVE_TIMEOUT"
    monkeypatch.delenv(primary, raising=False)
    monkeypatch.delenv(fallback, raising=False)
    assert get_pd_master_haproxy_keep_alive_timeout_seconds() == 10

    monkeypatch.setenv(primary, "   ")
    monkeypatch.setenv(fallback, " 120 ")
    assert get_pd_master_haproxy_keep_alive_timeout_seconds() == 120

    monkeypatch.setenv(primary, "45")
    assert get_pd_master_haproxy_keep_alive_timeout_seconds() == 45

    for invalid_value in ("0", "-1", "abc", "1.5"):
        monkeypatch.setenv(primary, invalid_value)
        with pytest.raises(ValueError, match=primary):
            get_pd_master_haproxy_keep_alive_timeout_seconds()


def test_deepep_decode_buffer_capacity_covers_mtp_rows_and_safety_margin(monkeypatch):
    monkeypatch.delenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE", raising=False)
    monkeypatch.setattr(
        envs_utils,
        "get_env_start_args",
        lambda: SimpleNamespace(running_max_req_size=256, mtp_step=2),
    )
    monkeypatch.setattr(
        "lightllm.utils.config_utils.get_running_max_req_size_per_dp",
        lambda args: args.running_max_req_size,
    )
    get_deepep_num_max_dispatch_tokens_per_rank_decode.cache_clear()

    assert get_deepep_num_max_dispatch_tokens_per_rank_decode() == 784

    get_deepep_num_max_dispatch_tokens_per_rank_decode.cache_clear()


def test_deepep_decode_buffer_capacity_uses_per_dp_request_capacity(monkeypatch):
    monkeypatch.delenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE", raising=False)
    monkeypatch.setattr(
        envs_utils,
        "get_env_start_args",
        lambda: SimpleNamespace(
            model_dir="/model",
            running_max_req_size=256,
            mtp_step=2,
            dp=8,
            nnodes=1,
            enable_dp_prompt_cache_fetch=False,
            diverse_mode=False,
        ),
    )
    monkeypatch.setattr("lightllm.utils.config_utils.is_hybrid_att_model", lambda _: True)
    get_deepep_num_max_dispatch_tokens_per_rank_decode.cache_clear()

    # ceil(256 / 8) requests per local DP rank, then 3 MTP rows/request + 12 slack.
    assert get_deepep_num_max_dispatch_tokens_per_rank_decode() == 112

    get_deepep_num_max_dispatch_tokens_per_rank_decode.cache_clear()


def test_deepep_prefill_buffer_capacity_adds_safety_margin(monkeypatch):
    monkeypatch.delenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL", raising=False)
    monkeypatch.setattr(
        envs_utils,
        "get_env_start_args",
        lambda: SimpleNamespace(batch_max_tokens=6000, run_mode="normal"),
    )
    get_deepep_num_max_dispatch_tokens_per_rank_prefill.cache_clear()

    assert get_deepep_num_max_dispatch_tokens_per_rank_prefill() == 6128

    get_deepep_num_max_dispatch_tokens_per_rank_prefill.cache_clear()


def test_deepep_prefill_buffer_capacity_uses_decode_margin(monkeypatch):
    monkeypatch.delenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL", raising=False)
    monkeypatch.setattr(
        envs_utils,
        "get_env_start_args",
        lambda: SimpleNamespace(batch_max_tokens=6000, run_mode="decode"),
    )
    get_deepep_num_max_dispatch_tokens_per_rank_prefill.cache_clear()

    assert get_deepep_num_max_dispatch_tokens_per_rank_prefill() == 6016

    get_deepep_num_max_dispatch_tokens_per_rank_prefill.cache_clear()


def test_deepep_buffer_capacity_uses_larger_phase_capacity(monkeypatch):
    monkeypatch.setattr(envs_utils, "get_env_start_args", lambda: SimpleNamespace(run_mode="normal"))
    cases = [
        (4096, 256, 4096),
        (256, 512, 512),
    ]

    for prefill_capacity, decode_capacity, expected_capacity in cases:
        monkeypatch.setattr(
            envs_utils,
            "get_deepep_num_max_dispatch_tokens_per_rank_prefill",
            lambda prefill_capacity=prefill_capacity: prefill_capacity,
        )
        monkeypatch.setattr(
            envs_utils,
            "get_deepep_num_max_dispatch_tokens_per_rank_decode",
            lambda decode_capacity=decode_capacity: decode_capacity,
        )
        get_deepep_num_max_dispatch_tokens_per_rank.cache_clear()
        assert get_deepep_num_max_dispatch_tokens_per_rank() == expected_capacity

    get_deepep_num_max_dispatch_tokens_per_rank.cache_clear()


def test_deepep_buffer_capacity_covers_both_startup_warmup_phases(monkeypatch):
    monkeypatch.setattr(envs_utils, "get_env_start_args", lambda: SimpleNamespace(run_mode="normal"))
    for prefill_capacity, decode_capacity in ((4096, 512), (256, 512)):
        monkeypatch.setattr(
            envs_utils,
            "get_deepep_num_max_dispatch_tokens_per_rank_prefill",
            lambda prefill_capacity=prefill_capacity: prefill_capacity,
        )
        monkeypatch.setattr(
            envs_utils,
            "get_deepep_num_max_dispatch_tokens_per_rank_decode",
            lambda decode_capacity=decode_capacity: decode_capacity,
        )
        get_deepep_num_max_dispatch_tokens_per_rank.cache_clear()
        assert get_deepep_num_max_dispatch_tokens_per_rank() == max(prefill_capacity, decode_capacity)

    get_deepep_num_max_dispatch_tokens_per_rank.cache_clear()


def test_deepep_buffer_capacity_keeps_explicit_environment_override(monkeypatch):
    monkeypatch.setenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL", "1024")
    monkeypatch.setenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE", "128")
    get_deepep_num_max_dispatch_tokens_per_rank_prefill.cache_clear()
    get_deepep_num_max_dispatch_tokens_per_rank_decode.cache_clear()

    assert get_deepep_num_max_dispatch_tokens_per_rank_prefill() == 1024
    assert get_deepep_num_max_dispatch_tokens_per_rank_decode() == 128

    get_deepep_num_max_dispatch_tokens_per_rank_prefill.cache_clear()
    get_deepep_num_max_dispatch_tokens_per_rank_decode.cache_clear()


def test_grammar_cache_env_helpers_defaults_overrides_and_validation(monkeypatch):
    getters = [
        envs_utils.get_grammar_cache_max_items,
        envs_utils.get_grammar_cache_max_bytes,
        envs_utils.get_grammar_cache_max_entry_bytes,
        envs_utils.get_grammar_cache_max_total_shm_bytes,
        envs_utils.get_grammar_shm_reserve_bytes,
        envs_utils.get_grammar_cache_write_timeout_s,
        envs_utils.get_model_grammar_cache_max_items,
        envs_utils.get_model_grammar_cache_max_bytes,
        envs_utils.get_model_grammar_cache_max_entry_bytes,
    ]
    env_names = [
        "LIGHTLLM_GRAMMAR_CACHE_MAX_ITEMS",
        "LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES",
        "LIGHTLLM_GRAMMAR_CACHE_MAX_ENTRY_BYTES",
        "LIGHTLLM_GRAMMAR_CACHE_MAX_TOTAL_SHM_BYTES",
        "LIGHTLLM_GRAMMAR_SHM_RESERVE_BYTES",
        "LIGHTLLM_GRAMMAR_CACHE_WRITE_TIMEOUT_S",
        "LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ITEMS",
        "LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_BYTES",
        "LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES",
    ]
    for name in env_names:
        monkeypatch.delenv(name, raising=False)
    for fn in getters:
        fn.cache_clear()

    assert envs_utils.get_grammar_cache_max_items() == 512
    assert envs_utils.get_grammar_cache_max_bytes() == 256 * 1024 * 1024
    assert envs_utils.get_grammar_cache_max_entry_bytes() == 32 * 1024 * 1024
    assert envs_utils.get_grammar_cache_max_total_shm_bytes() == 512 * 1024 * 1024
    assert envs_utils.get_grammar_shm_reserve_bytes() == 256 * 1024 * 1024
    assert envs_utils.get_grammar_cache_write_timeout_s() == 60.0
    assert envs_utils.get_model_grammar_cache_max_items(default=16) == 16
    assert envs_utils.get_model_grammar_cache_max_bytes() == 256 * 1024 * 1024
    assert envs_utils.get_model_grammar_cache_max_entry_bytes() == 32 * 1024 * 1024

    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_MAX_ITEMS", "0")
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES", str(1024 * 1024 * 1024))
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_MAX_ENTRY_BYTES", "-1")
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_SHM_RESERVE_BYTES", "4096")
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_WRITE_TIMEOUT_S", "12.5")
    monkeypatch.setenv("LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ITEMS", "abc")
    monkeypatch.setenv("LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_BYTES", "1024")
    monkeypatch.setenv("LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES", "0")
    for fn in getters:
        fn.cache_clear()

    assert envs_utils.get_grammar_cache_max_items() == 512
    assert envs_utils.get_grammar_cache_max_bytes() == 1024 * 1024 * 1024
    assert envs_utils.get_grammar_cache_max_entry_bytes() == 32 * 1024 * 1024
    assert envs_utils.get_grammar_cache_max_total_shm_bytes() == 1024 * 1024 * 1024
    assert envs_utils.get_grammar_shm_reserve_bytes() == 4096
    assert envs_utils.get_grammar_cache_write_timeout_s() == 12.5
    assert envs_utils.get_model_grammar_cache_max_items(default=16) == 16
    assert envs_utils.get_model_grammar_cache_max_bytes() == 1024
    assert envs_utils.get_model_grammar_cache_max_entry_bytes() == 0

    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES", "0")
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_MAX_TOTAL_SHM_BYTES", "-5")
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_SHM_RESERVE_BYTES", "bad")
    monkeypatch.setenv("LIGHTLLM_GRAMMAR_CACHE_WRITE_TIMEOUT_S", "0")
    for fn in getters:
        fn.cache_clear()
    assert envs_utils.get_grammar_cache_max_bytes() == 0
    assert envs_utils.get_grammar_cache_max_total_shm_bytes() == 512 * 1024 * 1024
    assert envs_utils.get_grammar_shm_reserve_bytes() == 256 * 1024 * 1024
    assert envs_utils.get_grammar_cache_write_timeout_s() == 60.0

    for fn in getters:
        fn.cache_clear()
