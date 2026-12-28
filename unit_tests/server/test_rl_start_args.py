import pytest

from lightllm.server.api_start import _launch_subprocesses
from lightllm.server.core.objs.start_args_type import StartArgs


class _StartupStopped(Exception):
    pass


@pytest.mark.parametrize("enable_disk_cache", [False, True])
def test_rl_rejects_disk_cache(monkeypatch, enable_disk_cache):
    monkeypatch.setattr("lightllm.server.api_start._set_envs_and_config", lambda args: None)

    def stop(args):
        raise _StartupStopped

    monkeypatch.setattr("lightllm.server.api_start.auto_set_max_req_total_len", stop)
    args = StartArgs(
        enable_rl=True,
        enable_cpu_cache=True,
        enable_disk_cache=enable_disk_cache,
        output_constraint_mode="none",
    )

    # flush_cache 只能清空 GPU 和 CPU 两级 prompt cache，disk cache 会在更新权重后继续命中旧 KV。
    expected = ValueError if enable_disk_cache else _StartupStopped
    with pytest.raises(expected):
        _launch_subprocesses(args)
