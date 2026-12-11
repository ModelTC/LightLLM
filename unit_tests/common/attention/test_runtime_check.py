"""Unit tests for runtime_check _spawn_check caching and fast-path behavior."""

import pytest
import torch

from lightllm.common.attention_backend import runtime_check
from lightllm.common.attention_backend.backend import AttentionBackend
from lightllm.common.attention_backend.backends.gqa.gqa_noquant import GQAAttConfig
from unit_tests.common.attention.build_info import build_info


class _NoopBackend(AttentionBackend):
    def create_att_metadata(self, infer_state):
        return None

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        return out


class _ProbeBackendA(AttentionBackend):
    def create_att_metadata(self, infer_state):
        return None

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        return out

    @classmethod
    def check_runtime_available(cls, role, att_config, build_info):
        return None


class _ProbeBackendB(_ProbeBackendA):
    pass


@pytest.fixture(autouse=True)
def reset_runtime_cache():
    runtime_check._spawn_check.cache_clear()
    yield
    runtime_check._spawn_check.cache_clear()


def _install_fake_mp(monkeypatch):
    spawn_calls = []

    class FakePipe:
        def __init__(self, result):
            self._result = result

        def poll(self):
            return True

        def recv(self):
            return self._result

    class FakeProc:
        def __init__(self, backend_name):
            self._backend_name = backend_name
            self.exitcode = 0

        def start(self):
            spawn_calls.append(self._backend_name)

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return False

    class CleanContext:
        def __init__(self):
            self._pending_pipe = None

        def Pipe(self, duplex=False):
            pipe = FakePipe((True, None))
            self._pending_pipe = pipe
            return pipe, None

        def Process(self, target, args):
            _, class_name, role, att_config, info, _ = args
            passed = class_name == "_ProbeBackendA"
            self._pending_pipe._result = (passed, None if passed else "RuntimeError: unsupported")
            return FakeProc((class_name, role, att_config, info))

    monkeypatch.setattr(runtime_check.mp, "get_context", lambda method: CleanContext())
    return spawn_calls


def test_spawn_check_lru_cache_reuses_probe_results(monkeypatch):
    spawn_calls = _install_fake_mp(monkeypatch)
    monkeypatch.setattr(runtime_check, "get_global_rank", lambda: 0)

    cfg1 = GQAAttConfig(num_heads=8, num_kv_heads=2, head_dim=128, dtype=torch.bfloat16)
    cfg2 = GQAAttConfig(num_heads=8, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16)
    info1 = build_info()
    info2 = build_info(page_size=32)

    # 同一参数重复检查（例如 overlap 的两个 microbatch）只 spawn 一次。
    assert runtime_check.runtime_is_available(_ProbeBackendA, "main", cfg1, info1) is True
    assert runtime_check.runtime_is_available(_ProbeBackendA, "main", cfg1, info1) is True
    assert len(spawn_calls) == 1

    # 失败结果 (False) 同样会被缓存。
    assert runtime_check.runtime_is_available(_ProbeBackendB, "main", cfg1, info1) is False
    assert runtime_check.runtime_is_available(_ProbeBackendB, "main", cfg1, info1) is False
    assert len(spawn_calls) == 2

    # 任一参数变化会触发新的 spawn。
    assert runtime_check.runtime_is_available(_ProbeBackendA, "main", cfg2, info1) is True
    assert runtime_check.runtime_is_available(_ProbeBackendA, "main", cfg1, info2) is True
    assert runtime_check.runtime_is_available(_ProbeBackendA, "draft0", cfg1, info1) is True
    assert len(spawn_calls) == 5


def test_noop_backend_does_not_spawn(monkeypatch):
    spawn_calls = _install_fake_mp(monkeypatch)
    monkeypatch.setattr(runtime_check, "get_global_rank", lambda: 0)

    cfg = GQAAttConfig(num_heads=8, num_kv_heads=2, head_dim=128, dtype=torch.bfloat16)
    assert runtime_check.runtime_is_available(_NoopBackend, "main", cfg, build_info()) is True
    assert spawn_calls == []
