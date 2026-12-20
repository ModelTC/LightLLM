import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lightllm.server.core.objs.shm_objs_io_buffer import ShmObjsIOBuffer
from lightllm.server.pd_io_struct import PDChunckedTransTaskRet
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend


def _make_in_memory_buffer(node_world_size=4, byte_size=4096):
    buf = object.__new__(ShmObjsIOBuffer)
    buf.name = "test_buf"
    buf.byte_size = byte_size
    buf.node_world_size = node_world_size
    buf.lock = threading.Lock()
    raw = bytearray(byte_size)
    buf.shm = SimpleNamespace(buf=memoryview(raw))
    buf.int_view = buf.shm.buf.cast("i")
    buf.int_view[0] = 0
    return buf


def _make_ret(req_id: int) -> PDChunckedTransTaskRet:
    return PDChunckedTransTaskRet(
        request_id=req_id,
        start_kv_index=0,
        end_kv_index=256,
        has_error=False,
    )


def test_shm_buffer_coalesces_unclaimed_appends_and_defers_while_claimed():
    buf = _make_in_memory_buffer(node_world_size=2)
    assert buf.is_empty()
    assert not buf.claim_ready()

    r10, r20, r30, r40 = _make_ret(10), _make_ret(20), _make_ret(30), _make_ret(40)
    assert buf.try_append_list([r10]) is True
    assert not buf.is_empty()
    assert buf.try_append_list([r20, r30]) is True

    # Rank 0 claims atomically; writer must defer while readers drain.
    assert buf.claim_ready() is True
    assert buf.try_append_list([r40]) is False

    # Both ranks read the coalesced batch and decrement state back to 0.
    assert buf.read_obj() == [r10, r20, r30]
    buf.sub_state()
    assert buf.try_append_list([r40]) is False
    assert buf.read_obj() == [r10, r20, r30]
    buf.sub_state()
    assert buf.is_empty()

    # Once drained, deferred writes succeed immediately.
    assert buf.try_append_list([r40]) is True
    assert buf.claim_ready() is True
    assert buf.read_obj() == [r40]
    buf.sub_state()
    buf.sub_state()
    assert buf.is_empty()


def test_shm_buffer_overflow_defers_when_nonempty_and_raises_when_empty():
    buf = _make_in_memory_buffer(node_world_size=1, byte_size=128)
    assert buf.try_append_list(["x" * 30]) is True
    # Too large to append to existing unclaimed payload -> defer without corrupting existing items.
    assert buf.try_append_list(["y" * 90]) is False
    assert buf.claim_ready() is True
    assert buf.read_obj() == ["x" * 30]
    buf.sub_state()
    assert buf.is_empty()

    # Single payload larger than empty buffer raises ValueError instead of spinning forever.
    with pytest.raises(ValueError, match="exceeds"):
        buf.try_append_list(["z" * 200])


def test_shm_buffer_claim_ready_remains_compatible_with_legacy_set_ready():
    buf = _make_in_memory_buffer(node_world_size=2)
    buf.write_obj(["legacy"])
    buf.set_ready()
    assert buf.claim_ready() is True
    assert buf.read_obj() == ["legacy"]
    buf.sub_state()
    buf.sub_state()
    assert buf.is_empty()


def test_backend_claims_coalesced_pd_trans_receipts(monkeypatch):
    backend = object.__new__(ModeBackend)
    backend.dp_rank_in_node = 0
    backend.is_master_in_node = True
    backend.is_pd_mode = True
    backend.args = SimpleNamespace(node_rank=0)
    backend.node_world_size = 1
    backend.node_gloo_group = None
    backend.node_nccl_group = None
    backend._init_reqs = MagicMock()
    received = []

    class _DummyTensor:
        def __init__(self):
            self.v = 0

        def fill_(self, v):
            self.v = v

        def detach(self):
            return self

        def item(self):
            return self.v

    import torch

    backend.node_broadcast_tensor = _DummyTensor()
    backend.pd_control_tensor = torch.zeros(1, dtype=torch.uint8)
    backend.pd_bind_snapshot = None
    monkeypatch.setattr("lightllm.server.router.model_infer.mode_backend.base_backend.broadcast", lambda *a, **k: None)

    reqs_buf = _make_in_memory_buffer(node_world_size=1)
    trans_buf = _make_in_memory_buffer(node_world_size=1)
    backend.shm_reqs_io_buffer = reqs_buf
    backend.shm_pd_trans_io_buffer = trans_buf

    def fake_read_trans():
        received.extend(trans_buf.read_obj())
        trans_buf.sub_state()

    backend._read_pd_trans_io_buffer_and_update_req_status = fake_read_trans

    assert trans_buf.try_append_list([_make_ret(101)]) is True
    assert trans_buf.try_append_list([_make_ret(102), _make_ret(103)]) is True

    backend._try_read_new_reqs_normal()

    assert [r.request_id for r in received] == [101, 102, 103]
    assert trans_buf.is_empty()


def test_router_prefill_publish_retry_and_rank_fence():
    from lightllm.server.router.manager import RouterManager
    from collections import Counter
    import time

    router = RouterManager.__new__(RouterManager)
    buf = router.shm_reqs_io_buffer = _make_in_memory_buffer(node_world_size=2)
    router._add_new_batch_to_running_batch = MagicMock()
    counts = Counter()

    def pending(i):
        req = SimpleNamespace(
            infer_start_time=0, to_router_rpc_obj=lambda: (i, i, {}, 0), _pd_admission=(time.monotonic(), counts)
        )
        router.schedule_new_batch = SimpleNamespace(reqs=[req])
        return req

    first = pending(1)
    assert router._try_append_prefill()
    second = pending(2)
    assert router._try_append_prefill()
    assert first.infer_start_time and second.infer_start_time
    assert buf.claim_ready()
    third = pending(3)
    for _ in range(2):
        assert not router._try_append_prefill()
        assert not third.infer_start_time and router.schedule_new_batch.reqs == [third]
        assert counts["dispatched"] == 2
        assert [r[0] for r in buf.read_obj()] == [1, 2]
        buf.sub_state()
    assert router._try_append_prefill()
    assert counts["dispatched"] == 3 and router.schedule_new_batch is None
    assert router._add_new_batch_to_running_batch.call_count == 3
    assert buf.claim_ready()
    for _ in range(2):
        assert [r[0] for r in buf.read_obj()] == [3]
        buf.sub_state()
    assert buf.is_empty()
