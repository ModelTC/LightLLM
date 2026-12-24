import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.kv_cache_mem_manager.deepseek4_mem_manager import (
    DeepseekV4AttStatePageHelper,
    DeepseekV4MemoryManager,
)
from lightllm.server.router.model_infer.mode_backend import base_backend, generic_post_process
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl.decode_trans_process import (
    _DecodeTransModule,
)
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_trans_process import (
    _PrefillTransModule,
)


def test_warmup_sampling_backend_skips_triton(monkeypatch):
    monkeypatch.setattr(
        generic_post_process,
        "get_env_start_args",
        lambda: SimpleNamespace(sampling_backend="triton"),
    )
    assert generic_post_process.warmup_sampling_backend() is False


def test_warmup_sampling_backend_invokes_flashinfer(monkeypatch):
    calls = []
    sync_calls = []

    def fake_sample(probs, top_ks, top_ps, *, filter_apply_order, check_nan):
        calls.append((probs.shape, probs.dtype, top_ks.dtype, top_ps.dtype, filter_apply_order, check_nan))
        return torch.zeros((probs.shape[0],), dtype=torch.int32)

    fake_sampling_mod = types.ModuleType("flashinfer.sampling")
    fake_sampling_mod.top_k_top_p_sampling_from_probs = fake_sample
    fake_pkg = types.ModuleType("flashinfer")
    fake_pkg.sampling = fake_sampling_mod
    monkeypatch.setitem(sys.modules, "flashinfer", fake_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.sampling", fake_sampling_mod)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    real_full = torch.full
    real_tensor = torch.tensor
    monkeypatch.setattr(
        torch, "full", lambda shape, fill_value, **kw: real_full(shape, fill_value, dtype=kw.get("dtype"))
    )
    monkeypatch.setattr(torch, "tensor", lambda data, **kw: real_tensor(data, dtype=kw.get("dtype")))
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(synchronize=lambda: sync_calls.append(True)),
    )

    assert generic_post_process.warmup_sampling_backend("flashinfer") is True
    assert calls == [((1, 128), torch.float32, torch.int32, torch.float32, "joint", False)]
    assert sync_calls == [True]


@pytest.mark.parametrize("is_master", [True, False])
def test_mode_backend_warmup_sampling_orders_node_master_before_peers(monkeypatch, is_master):
    events = []
    logs = []
    node_group = object()

    def fake_warmup(backend_name):
        events.append(("warmup", backend_name))
        return True

    def fake_all_gather(out_list, obj, group=None):
        assert len(out_list) == 8 and group is node_group
        out_list[:] = [None] * len(out_list)
        out_list[0 if is_master else 1] = obj
        events.append(("sync", group))

    monkeypatch.setattr(base_backend, "warmup_sampling_backend", fake_warmup)
    monkeypatch.setattr(base_backend.dist, "all_gather_object", fake_all_gather)

    backend = base_backend.ModeBackend.__new__(base_backend.ModeBackend)
    backend.args = SimpleNamespace(sampling_backend="flashinfer")
    backend.is_master_in_node = is_master
    backend.node_gloo_group = node_group
    backend.node_world_size = 8
    backend.node_rank = 1
    backend.logger = SimpleNamespace(info=logs.append)

    backend._warmup_sampling_backend()

    if is_master:
        assert events == [("warmup", "flashinfer"), ("sync", node_group), ("sync", node_group)]
        assert len(logs) == 1 and "warmed sampling_backend=flashinfer" in logs[0]
    else:
        assert events == [("sync", node_group), ("warmup", "flashinfer"), ("sync", node_group)]
        assert logs == []

    # Peer error must fail fast on master rather than hanging
    if is_master:
        call_num = [0]

        def fail_peer(out_list, obj, group=None):
            call_num[0] += 1
            out_list[:] = [None] * len(out_list)
            if call_num[0] == 2:
                out_list[3] = "RuntimeError('peer load failed')"

        monkeypatch.setattr(base_backend.dist, "all_gather_object", fail_peer)
        with pytest.raises(RuntimeError, match="failed on local peer"):
            backend._warmup_sampling_backend()


def test_mode_backend_warmup_sampling_skips_barrier_when_single_rank_or_triton(monkeypatch):
    events = []
    monkeypatch.setattr(base_backend, "warmup_sampling_backend", lambda b: events.append(("warmup", b)) or True)
    monkeypatch.setattr(
        base_backend.dist, "all_gather_object", lambda *a, **kw: events.append(("sync", kw.get("group")))
    )

    backend = base_backend.ModeBackend.__new__(base_backend.ModeBackend)
    backend.is_master_in_node = True
    backend.node_gloo_group = object()
    backend.node_world_size = 1
    backend.node_rank = 0
    backend.logger = SimpleNamespace(info=lambda msg: None)

    backend.args = SimpleNamespace(sampling_backend="triton")
    backend._warmup_sampling_backend()
    assert events == []

    backend.args = SimpleNamespace(sampling_backend="flashinfer")
    backend._warmup_sampling_backend()
    assert events == [("warmup", "flashinfer")]


def test_dsv4_warmup_pd_trans_attaches_unique_checkpoint_shms_once(monkeypatch):
    created = []

    class FakeLayerCache:
        def __init__(self, *, size, dtype, shape, layer_num, device, size_first, shm_name, shm_create):
            assert shm_create is False
            assert device == "cpu"
            assert dtype == torch.uint8
            assert layer_num == 1
            assert size_first is True
            created.append((shm_name, size, shape))
            self.buffer = torch.zeros((size, layer_num, *shape), dtype=dtype)

    import lightllm.common.state_cache_manager.layer_cache as layer_cache_mod

    monkeypatch.setattr(layer_cache_mod, "LayerCache", FakeLayerCache)

    mem0 = DeepseekV4MemoryManager.__new__(DeepseekV4MemoryManager)
    mem0.att_state_page_helper = DeepseekV4AttStatePageHelper(mem0)
    mem0.pd_checkpoint_metas = {
        "small": ("srv_dsv4_small_pages", 4, 64),
        "big": ("srv_dsv4_big_pages", 2, 64),
    }
    mem1 = SimpleNamespace(
        pd_checkpoint_metas={
            "small": ("srv_dsv4_small_pages", 4, 64),
            "big": ("srv_dsv4_big_pages", 2, 64),
        }
    )

    mem0.warmup_pd_trans([mem0, mem1])
    assert created == [
        ("srv_dsv4_small_pages", 4, (64,)),
        ("srv_dsv4_big_pages", 2, (64,)),
    ]

    # Subsequent runtime checkpoint access must reuse the warmed mapping.
    slot = mem0.att_state_page_helper._checkpoint(mem1, ("small", 1))
    assert slot.shape == (64,)
    assert len(created) == 2

    # Metadata mismatch for an already-cached SHM name must fail loudly.
    bad_mem = SimpleNamespace(pd_checkpoint_metas={"small": ("srv_dsv4_small_pages", 4, 128)})
    with pytest.raises(ValueError, match="metadata mismatch"):
        mem0.att_state_page_helper._checkpoint(bad_mem, ("small", 0))


def test_decode_and_prefill_trans_warmup_call_warmup_pd_trans(monkeypatch):
    calls = []

    class FakeMem:
        def read_page_kv_move_buffer_to_mem(self, **kwargs):
            calls.append(("read", kwargs["dp_index"]))

        def write_mem_to_page_kv_move_buffer(self, **kwargs):
            calls.append(("write", kwargs["dp_index"]))

        def warmup_pd_trans(self, mem_managers):
            calls.append(("warmup_pd_trans", len(mem_managers)))

    monkeypatch.setattr(torch.cuda, "stream", lambda stream=None: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: None))

    mem = FakeMem()
    dec = _DecodeTransModule.__new__(_DecodeTransModule)
    dec.args = SimpleNamespace(dp=16, nnodes=2)
    dec.device_id = 0
    dec.dp_world_size = 1
    dec.copy_cuda_stream = None
    dec.mem_managers = [mem, mem]
    dec._warmup()

    pre = _PrefillTransModule.__new__(_PrefillTransModule)
    pre.args = SimpleNamespace(dp=16, nnodes=2)
    pre.device_id = 0
    pre.dp_world_size = 1
    pre.copy_cuda_stream = None
    pre.mem_managers = [mem, mem]
    pre._warmup()

    assert ("warmup_pd_trans", 2) in calls
    assert calls.count(("warmup_pd_trans", 2)) == 2
