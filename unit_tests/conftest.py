"""Shared fixtures for tests that construct runtime resources."""

from __future__ import annotations

import os
from contextlib import suppress
from uuid import uuid4

import pytest


@pytest.fixture(autouse=True)
def default_runtime_start_args(monkeypatch: pytest.MonkeyPatch):
    """Workspace sizing reads run_mode. A test that does not publish startup args is a normal node."""
    import json
    from dataclasses import asdict

    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.utils.envs_utils import get_env_start_args

    if "LIGHTLLM_START_ARGS" not in os.environ:
        monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(asdict(StartArgs())))
    get_env_start_args.cache_clear()
    yield
    get_env_start_args.cache_clear()


@pytest.fixture(autouse=True)
def single_rank_environment(monkeypatch: pytest.MonkeyPatch):
    """Default standalone tests to one rank without overriding explicit settings."""
    for key, value in {
        "LIGHTLLM_GLOBAL_RANK": "0",
        "LIGHTLLM_CURRENT_DEVICE_ID": "0",
        "LIGHTLLM_CURRENT_RANK_IN_DP": "0",
        "LIGHTLLM_CURRENT_RANK_IN_NODE": "0",
        "LIGHTLLM_DP_WORLD_SIZE": "1",
    }.items():
        if key not in os.environ:
            monkeypatch.setenv(key, value)


@pytest.fixture
def runtime_start_args(monkeypatch: pytest.MonkeyPatch):
    import json
    from dataclasses import asdict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.utils.envs_utils import get_env_start_args

    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(asdict(StartArgs())))
    get_env_start_args.cache_clear()
    yield
    get_env_start_args.cache_clear()


@pytest.fixture
def cpu_rope(monkeypatch):
    """Construct inference layers with CPU tables and no GPU worker."""
    import torch

    from lightllm.common.rope.rope import _RopeBase

    init_rope = _RopeBase.__init__

    def init_cpu_rope(self, config, dtype, device="cpu"):
        init_rope(self, config, dtype=dtype, device="cpu")

    monkeypatch.setattr("lightllm.utils.envs_utils.get_llm_data_type", lambda: torch.float32)
    monkeypatch.setattr(_RopeBase, "__init__", init_cpu_rope)


@pytest.fixture
def kv_allocator_environment(monkeypatch: pytest.MonkeyPatch):
    """Provide a service identity and reclaim the allocator's real shared counters."""
    from lightllm.common.attention.state import AttentionStateManager
    from lightllm.common.attention.state.allocators import full_att_kv_allocator
    from lightllm.utils.envs_utils import get_unique_server_name

    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_NODE", "0")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_kv_allocator_" + uuid4().hex)
    get_unique_server_name.cache_clear()
    counters = []
    shared_int = full_att_kv_allocator.SharedInt

    def track_counter(name: str):
        counter = shared_int(name)
        counters.append(counter)
        return counter

    monkeypatch.setattr(full_att_kv_allocator, "SharedInt", track_counter)
    yield
    AttentionStateManager._get_states.cache_clear()
    names = set()
    for counter in counters:
        if counter.shm.name not in names:
            with suppress(FileNotFoundError):
                counter.shm.unlink()
            names.add(counter.shm.name)
        counter.shm.close()
    get_unique_server_name.cache_clear()
