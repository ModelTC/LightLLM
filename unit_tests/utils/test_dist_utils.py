import types

import pytest

import lightllm.utils.dist_utils as dist_utils


@pytest.mark.parametrize(
    "version, expected",
    [
        ("2.5.1", "pg_options"),
        ("2.5.1+cu121", "pg_options"),
        ("2.6.0", "backend_options"),
        ("2.6.0+cu121", "backend_options"),
        ("2.9.3", "backend_options"),
        # String comparison gets this one wrong: "2.10.0" < "2.6" lexicographically.
        ("2.10.0", "backend_options"),
        ("2.10.0+cu128", "backend_options"),
        ("2.11.0a0", "backend_options"),
        ("10.0.0", "backend_options"),
    ],
)
def test_pg_options_param_name_follows_pytorch_version(version, expected):
    assert dist_utils._pg_options_param_name(version) == expected


def test_pg_options_param_name_rejects_the_old_string_comparison():
    # The check this replaces: (str(torch.__version__) >= "2.6") is False on PyTorch 2.10.
    assert (("2.10.0" >= "2.6")) is False
    assert dist_utils._pg_options_param_name("2.10.0") == "backend_options"


def test_init_custom_process_group_without_group_name_skips_prefix_store(monkeypatch):
    from torch.distributed import distributed_c10d

    calls = {}

    class FakeStore:
        def set_timeout(self, timeout):
            calls["timeout"] = timeout

    def fake_rendezvous(*args, **kwargs):
        return iter([(FakeStore(), 0, 1)])

    def fake_prefix_store(prefix, store):
        calls["prefix_store"] = (prefix, store)
        return store

    def fake_new_process_group_helper(*args, **kwargs):
        calls["helper_kwargs"] = kwargs
        return "pg", None

    monkeypatch.setattr(distributed_c10d, "rendezvous", fake_rendezvous)
    monkeypatch.setattr(distributed_c10d, "PrefixStore", fake_prefix_store)
    monkeypatch.setattr(distributed_c10d, "_new_process_group_helper", fake_new_process_group_helper)
    monkeypatch.setattr(distributed_c10d, "_world", types.SimpleNamespace(pg_group_ranks={}))

    group = dist_utils.init_custom_process_group(init_method="tcp://127.0.0.1:29500", world_size=1, rank=0)

    assert group == "pg"
    assert "prefix_store" not in calls
    assert "backend_options" in calls["helper_kwargs"]
