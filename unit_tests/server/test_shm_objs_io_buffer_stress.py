import multiprocessing
import os
import pickle
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from lightllm.server.core.objs.shm_objs_io_buffer import ShmObjsIOBuffer
from lightllm.server.pd_io_struct import PDChunckedTransTaskRet
from lightllm.utils.envs_utils import get_unique_server_name


def _make_in_memory_buffer(node_world_size=2, byte_size=4096):
    buf = object.__new__(ShmObjsIOBuffer)
    buf.name = "test_framed_buf"
    buf.byte_size = byte_size
    buf.node_world_size = node_world_size
    buf.lock = threading.Lock()
    raw = bytearray(byte_size)
    buf.shm = SimpleNamespace(buf=memoryview(raw))
    buf.int_view = buf.shm.buf.cast("i")
    buf.int_view[0] = 0
    buf.int_view[1] = 0
    buf.int_view[2] = 0
    return buf


def test_try_append_list_never_pickles_while_holding_lock():
    buf = _make_in_memory_buffer(node_world_size=1, byte_size=8192)
    lock_held = {"flag": False}

    class _TrackingLock:
        def __enter__(self):
            lock_held["flag"] = True

        def __exit__(self, *args):
            lock_held["flag"] = False
            return False

    buf.lock = _TrackingLock()
    orig_dumps = pickle.dumps
    orig_loads = pickle.loads
    dumps_under_lock = []
    loads_under_lock = []

    def spy_dumps(*args, **kwargs):
        dumps_under_lock.append(lock_held["flag"])
        return orig_dumps(*args, **kwargs)

    def spy_loads(*args, **kwargs):
        loads_under_lock.append(lock_held["flag"])
        return orig_loads(*args, **kwargs)

    with patch("lightllm.server.core.objs.shm_objs_io_buffer.pickle.dumps", side_effect=spy_dumps), patch(
        "lightllm.server.core.objs.shm_objs_io_buffer.pickle.loads", side_effect=spy_loads
    ):
        assert buf.try_append_list([1, 2]) is True
        assert buf.try_append_list([3, 4, 5]) is True
        assert buf.try_append_list([6]) is True

    # Zero pickle.loads during append, and every pickle.dumps ran OUTSIDE the lock!
    assert loads_under_lock == []
    assert dumps_under_lock == [False, False, False]

    assert buf.claim_ready() is True
    assert buf.read_obj() == [1, 2, 3, 4, 5, 6]
    buf.sub_state()
    assert buf.is_empty()


def test_framed_and_single_pickle_modes_interleave_and_validate_corruption():
    buf = _make_in_memory_buffer(node_world_size=1, byte_size=4096)

    # Framed mode -> drain -> single-pickle mode -> drain -> framed mode
    assert buf.try_append_list(["a", "b"]) is True
    assert buf.try_append_list(["c"]) is True
    assert buf.claim_ready() is True
    assert buf.read_obj() == ["a", "b", "c"]
    buf.sub_state()
    assert buf.is_empty()

    buf.write_obj({"hello": [1, 2, 3]})
    buf.set_ready()
    assert buf.is_ready() is True
    assert buf.read_obj() == {"hello": [1, 2, 3]}
    buf.sub_state()
    assert buf.is_empty()

    assert buf.try_append_list([100]) is True
    assert buf.claim_ready() is True
    assert buf.read_obj() == [100]
    buf.sub_state()
    assert buf.is_empty()

    # Corrupt truncated frame length must raise ValueError.
    assert buf.try_append_list(["ok"]) is True
    assert buf.claim_ready() is True
    buf.int_view[1] = 2  # smaller than 4-byte frame header
    with pytest.raises(ValueError, match="truncated frame header"):
        buf.read_obj()


def _mp_writer_worker(service_name, tail, tp, total_items, batch_size, err_q):
    try:
        os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
        get_unique_server_name.cache_clear()
        fake_args = SimpleNamespace(tp=tp, nnodes=1)
        with patch("lightllm.server.core.objs.shm_objs_io_buffer.get_env_start_args", return_value=fake_args):
            buf = ShmObjsIOBuffer(tail_str=tail, byte_size=256 * 1024)
            try:
                sent = 0
                while sent < total_items:
                    end = min(sent + batch_size, total_items)
                    batch = [
                        PDChunckedTransTaskRet(
                            request_id=i,
                            start_kv_index=0,
                            end_kv_index=64,
                            has_error=False,
                        )
                        for i in range(sent, end)
                    ]
                    while not buf.try_append_list(batch):
                        time.sleep(0.0005)
                    sent = end
            finally:
                buf.int_view.release()
                buf.shm.close()
                buf.lock.shm.close()
    except BaseException as exc:
        err_q.put(f"writer:{exc!r}")


def _mp_reader_worker(rank, service_name, tail, tp, total_items, barrier, out_q, err_q):
    try:
        os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
        get_unique_server_name.cache_clear()
        fake_args = SimpleNamespace(tp=tp, nnodes=1)
        with patch("lightllm.server.core.objs.shm_objs_io_buffer.get_env_start_args", return_value=fake_args):
            buf = ShmObjsIOBuffer(tail_str=tail, byte_size=256 * 1024)
            try:
                seen_ids = []
                while len(seen_ids) < total_items:
                    if rank == 0:
                        ready = buf.claim_ready()
                        while not ready:
                            time.sleep(0.0002)
                            ready = buf.claim_ready()
                    barrier.wait(timeout=15.0)
                    items = buf.read_obj()
                    buf.sub_state()
                    seen_ids.extend(item.request_id for item in items)
                    barrier.wait(timeout=15.0)
                out_q.put((rank, seen_ids))
            finally:
                buf.int_view.release()
                buf.shm.close()
                buf.lock.shm.close()
    except BaseException as exc:
        err_q.put(f"reader-{rank}:{exc!r}")


def test_shm_objs_io_buffer_multiprocess_stress():
    service_name = f"test_shm_stress_{uuid.uuid4().hex[:8]}"
    tail = f"pd_{uuid.uuid4().hex[:6]}"
    tp = 4
    total_items = 600
    batch_size = 7

    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
    get_unique_server_name.cache_clear()
    fake_args = SimpleNamespace(tp=tp, nnodes=1)
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(tp)
    out_q = ctx.Queue()
    err_q = ctx.Queue()

    with patch("lightllm.server.core.objs.shm_objs_io_buffer.get_env_start_args", return_value=fake_args):
        owner_buf = ShmObjsIOBuffer(tail_str=tail, byte_size=256 * 1024)

    procs = [
        ctx.Process(target=_mp_writer_worker, args=(service_name, tail, tp, total_items, batch_size, err_q)),
        *[
            ctx.Process(
                target=_mp_reader_worker,
                args=(rank, service_name, tail, tp, total_items, barrier, out_q, err_q),
            )
            for rank in range(tp)
        ],
    ]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=20.0)
            assert p.exitcode == 0, f"worker exited with {p.exitcode}"
        assert err_q.empty(), f"worker errors: {err_q.get_nowait()}"

        expected = list(range(total_items))
        results = [out_q.get(timeout=5.0) for _ in range(tp)]
        assert len(results) == tp
        for rank, ids in results:
            assert ids == expected, f"rank {rank} mismatch: len={len(ids)}"
        assert owner_buf.is_empty()
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        owner_buf.int_view.release()
        owner_buf.shm.close()
        owner_buf.shm.unlink()
        owner_buf.lock.shm.close()
        owner_buf.lock.shm.unlink()
        os.environ.pop("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", None)
        get_unique_server_name.cache_clear()
