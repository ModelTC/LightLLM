import multiprocessing as mp
import os
import threading
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server.core.objs.atomic_array_lock import AtomicShmArrayLock
from lightllm.server.core.objs.atomic_lock import AtomicShmLock
from lightllm.server.core.objs.shm_objs_io_buffer import ShmObjsIOBuffer
from lightllm.utils import envs_utils, shm_utils


def _late_attach_atomic_lock_worker(service_name, lock_name, attached_ev, acquired_ev, done_ev, result_q):
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
    envs_utils.get_unique_server_name.cache_clear()
    lock = AtomicShmLock(lock_name)
    try:
        # Must NOT have clobbered the held lock (1 -> 0).
        val_after_attach = lock.shm.buf.cast("i")[0]
        result_q.put(("val_after_attach", val_after_attach))
        attached_ev.set()

        # Now acquire; must wait until holder exits.
        with lock:
            acquired_ev.set()
            done_ev.wait(timeout=5.0)
        result_q.put(("worker_ok", True))
    finally:
        lock.shm.close()


def _late_attach_array_lock_worker(service_name, lock_name, lock_num, slot, attached_ev, result_q):
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
    envs_utils.get_unique_server_name.cache_clear()
    arr_lock = AtomicShmArrayLock(lock_name, lock_num=lock_num)
    try:
        item = arr_lock.get_lock_context(slot)
        val_after_attach = arr_lock.shm.buf.cast("i")[slot]
        could_acquire = item.try_acquire()
        result_q.put(("val_after_attach", val_after_attach))
        result_q.put(("could_acquire", could_acquire))
        attached_ev.set()
        with item:
            result_q.put(("worker_acquired_after_release", True))
    finally:
        if "item" in locals():
            item._buf.release()
        arr_lock.shm.close()


class TestShmLateAttachLivelock(unittest.TestCase):
    def setUp(self):
        self._prev_service_name = os.environ.get("LIGHTLLM_UNIQUE_SERVICE_NAME_ID")
        self.service_name = f"test_shm_late_attach_{uuid.uuid4().hex[:12]}"
        os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = self.service_name
        envs_utils.get_unique_server_name.cache_clear()
        self._shms_to_cleanup = []

    def tearDown(self):
        for shm in self._shms_to_cleanup:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass
        if self._prev_service_name is None:
            os.environ.pop("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", None)
        else:
            os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = self._prev_service_name
        envs_utils.get_unique_server_name.cache_clear()

    def test_atomic_shm_lock_late_attach_does_not_clobber_or_livelock(self):
        lock_name = f"lock_{uuid.uuid4().hex[:8]}"
        lock = AtomicShmLock(lock_name)
        self._shms_to_cleanup.append(lock.shm)

        ctx = mp.get_context("spawn")
        attached_ev = ctx.Event()
        acquired_ev = ctx.Event()
        done_ev = ctx.Event()
        result_q = ctx.Queue()

        proc = ctx.Process(
            target=_late_attach_atomic_lock_worker,
            args=(self.service_name, lock_name, attached_ev, acquired_ev, done_ev, result_q),
        )

        # Hold lock while late-attaching process constructs AtomicShmLock(lock_name).
        # Previously, __init__ reset shm[0] = 0 and __exit__ spun forever in cmpxchg_weak(1, 0).
        exited = threading.Event()
        holder_err = []

        def holder():
            try:
                with lock:
                    proc.start()
                    self.assertTrue(attached_ev.wait(timeout=10.0), "late-attaching worker timed out")
                    # Worker must not have acquired while we hold the lock.
                    self.assertFalse(
                        acquired_ev.wait(timeout=0.1),
                        f"worker acquired while held! lock_val={lock.shm.buf.cast('i')[0]}",
                    )
                exited.set()
            except BaseException as exc:
                holder_err.append(exc)
                exited.set()

        t = threading.Thread(target=holder, daemon=True)
        t.start()
        self.assertTrue(exited.wait(timeout=12.0), "AtomicShmLock.__exit__ livelocked after late attach!")
        t.join(timeout=2.0)
        if holder_err:
            raise holder_err[0]

        self.assertTrue(acquired_ev.wait(timeout=5.0), "worker failed to acquire after holder released")
        done_ev.set()
        proc.join(timeout=5.0)
        self.assertEqual(proc.exitcode, 0)

        results = {}
        while not result_q.empty():
            k, v = result_q.get_nowait()
            results[k] = v
        self.assertEqual(results.get("val_after_attach"), 1)
        self.assertTrue(results.get("worker_ok"))
        self.assertEqual(lock.shm.buf.cast("i")[0], 0)

    def test_atomic_shm_lock_release_unexpected_state_does_not_spin(self):
        lock_name = f"lock_unexp_{uuid.uuid4().hex[:8]}"
        lock = AtomicShmLock(lock_name)
        self._shms_to_cleanup.append(lock.shm)

        # Force lock word to 0 without acquiring; release/__exit__ must not spin forever.
        lock.shm.buf.cast("i")[0] = 0
        with patch("lightllm.server.core.objs.atomic_lock.logger.error") as mock_err:
            lock.release()
            lock.__exit__(None, None, None)
        self.assertEqual(mock_err.call_count, 2)
        self.assertEqual(lock.shm.buf.cast("i")[0], 0)

    def test_atomic_shm_array_lock_late_attach_does_not_clobber(self):
        lock_name = f"arr_lock_{uuid.uuid4().hex[:8]}"
        arr_lock = AtomicShmArrayLock(lock_name, lock_num=4)
        self._shms_to_cleanup.append(arr_lock.shm)

        ctx = mp.get_context("spawn")
        attached_ev = ctx.Event()
        result_q = ctx.Queue()
        slot = 2

        proc = ctx.Process(
            target=_late_attach_array_lock_worker,
            args=(self.service_name, lock_name, 4, slot, attached_ev, result_q),
        )

        exited = threading.Event()

        def holder():
            holder_item = arr_lock.get_lock_context(slot)
            try:
                with holder_item:
                    proc.start()
                    self.assertTrue(attached_ev.wait(timeout=10.0), "late-attaching worker timed out")
            finally:
                holder_item._buf.release()
            exited.set()

        t = threading.Thread(target=holder, daemon=True)
        t.start()
        self.assertTrue(exited.wait(timeout=12.0), "AtomicLockItem.__exit__ livelocked after late attach!")
        t.join(timeout=2.0)

        proc.join(timeout=5.0)
        self.assertEqual(proc.exitcode, 0)

        results = {}
        while not result_q.empty():
            k, v = result_q.get_nowait()
            results[k] = v
        self.assertEqual(results.get("val_after_attach"), 1)
        self.assertFalse(results.get("could_acquire"))
        self.assertTrue(results.get("worker_acquired_after_release"))
        self.assertEqual(arr_lock.shm.buf.cast("i")[slot], 0)

        # Unexpected state 0 on __exit__ must not spin forever.
        item = arr_lock.get_lock_context(slot)
        try:
            with patch("lightllm.server.core.objs.atomic_array_lock.logger.error") as mock_err:
                item.__exit__(None, None, None)
            self.assertEqual(mock_err.call_count, 1)
        finally:
            item._buf.release()

    def test_shm_objs_io_buffer_late_attach_preserves_unclaimed_and_claimed_states(self):
        fake_args = SimpleNamespace(tp=2, nnodes=1)
        tail = f"pd_{uuid.uuid4().hex[:8]}"
        with patch("lightllm.server.core.objs.shm_objs_io_buffer.get_env_start_args", return_value=fake_args):
            buf_a = ShmObjsIOBuffer(tail_str=tail, byte_size=4096)
            self._shms_to_cleanup.append(buf_a.shm)
            self._shms_to_cleanup.append(buf_a.lock.shm)

            # 1) Unclaimed state (-1): late attach must NOT wipe int_view[0] back to 0.
            self.assertTrue(buf_a.try_append_list(["item1", "item2"]))
            self.assertEqual(buf_a.int_view[0], -1)

            buf_b = ShmObjsIOBuffer(tail_str=tail, byte_size=4096)
            try:
                self.assertEqual(buf_b.int_view[0], -1)
                self.assertTrue(buf_a.claim_ready())
                self.assertEqual(buf_a.int_view[0], 2)

                # 2) Claimed state (>0): another late attach must NOT wipe reader count to 0.
                buf_c = ShmObjsIOBuffer(tail_str=tail, byte_size=4096)
                try:
                    self.assertEqual(buf_c.int_view[0], 2)
                    self.assertEqual(buf_c.read_obj(), ["item1", "item2"])
                    buf_a.sub_state()
                    buf_b.sub_state()
                    self.assertTrue(buf_a.is_empty())
                finally:
                    buf_c.int_view.release()
                    buf_c.shm.close()
                    buf_c.lock.shm.close()
            finally:
                buf_b.int_view.release()
                buf_b.shm.close()
                buf_b.lock.shm.close()
            buf_a.int_view.release()

    def test_create_or_link_shm_init_fn_only_on_create_and_unlinks_on_error(self):
        name = f"init_fn_{uuid.uuid4().hex[:8]}"
        calls = []

        def init_fn(shm):
            calls.append("init")
            shm.buf.cast("i")[0] = 42

        shm1 = shm_utils.create_or_link_shm(name, 16, init_fn=init_fn)
        self._shms_to_cleanup.append(shm1)
        self.assertEqual(calls, ["init"])
        self.assertEqual(shm1.buf.cast("i")[0], 42)

        # Modify value; second smart call links existing segment and must NOT re-run init_fn.
        shm1.buf.cast("i")[0] = 99
        shm2 = shm_utils.create_or_link_shm(name, 16, init_fn=init_fn)
        try:
            self.assertEqual(calls, ["init"])
            self.assertEqual(shm2.buf.cast("i")[0], 99)
        finally:
            shm2.close()

        # Size growth on smart mode (e.g. dynamic shm_logprobs_<idx> 8424 -> 9000) recreates
        # the segment with the new size and runs init_fn on the newly created segment.
        grow_name = f"shm_logprobs_{uuid.uuid4().hex[:8]}"
        shm_small = shm_utils.create_or_link_shm(grow_name, 8424)
        self._shms_to_cleanup.append(shm_small)
        self.assertEqual(shm_small.size, 8424)
        shm_big = shm_utils.create_or_link_shm(grow_name, 9000, init_fn=init_fn)
        self._shms_to_cleanup.append(shm_big)
        self.assertEqual(shm_big.size, 9000)
        self.assertEqual(calls, ["init", "init"])
        self.assertEqual(shm_big.buf.cast("i")[0], 42)

        # Failing init_fn must unlink the newly created SHM so no half-initialized segment remains.
        bad_name = f"bad_init_{uuid.uuid4().hex[:8]}"

        def failing_init(_shm):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            shm_utils.create_or_link_shm(bad_name, 16, init_fn=failing_init)
        with self.assertRaises(FileNotFoundError):
            shm_utils.create_or_link_shm(bad_name, 16, force_mode="link")

    def test_concurrent_force_link_has_zero_poll_serialization_and_waits_for_init_fn(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        # 1) 8 concurrent force_mode="link" threads x 20 links = 160 links must finish in <50ms
        #    (previously FileLock's 50ms poll_interval caused 50-250ms+ stalls).
        name = f"parallel_link_{uuid.uuid4().hex[:8]}"
        base_shm = shm_utils.create_or_link_shm(name, 64, force_mode="create")
        self._shms_to_cleanup.append(base_shm)
        barrier = threading.Barrier(8)

        def _link_worker():
            barrier.wait(timeout=5.0)
            t0 = time.perf_counter()
            for _ in range(20):
                s = shm_utils.create_or_link_shm(name, 64, force_mode="link")
                s.close()
            return (time.perf_counter() - t0) * 1000.0

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_link_worker) for _ in range(8)]
            elapsed_ms = max(f.result(timeout=5.0) for f in futs)
        self.assertLess(elapsed_ms, 50.0, f"8-way concurrent force_mode='link' took {elapsed_ms:.2f}ms")

        # 2) force_mode="link" (LOCK_SH) still waits for creator's init_fn (LOCK_EX) to complete.
        init_name = f"init_block_{uuid.uuid4().hex[:8]}"
        in_init = threading.Event()
        release_init = threading.Event()

        def slow_init(shm):
            in_init.set()
            release_init.wait(timeout=5.0)
            shm.buf.cast("i")[0] = 777

        seen_val = []

        def creator():
            shm = shm_utils.create_or_link_shm(init_name, 16, force_mode="create", init_fn=slow_init)
            self._shms_to_cleanup.append(shm)

        def linker():
            self.assertTrue(in_init.wait(timeout=5.0))
            s = shm_utils.create_or_link_shm(init_name, 16, force_mode="link")
            try:
                seen_val.append(s.buf.cast("i")[0])
            finally:
                s.close()

        tc = threading.Thread(target=creator)
        tl = threading.Thread(target=linker)
        tc.start()
        tl.start()
        self.assertTrue(in_init.wait(timeout=5.0))
        time.sleep(0.03)
        self.assertEqual(seen_val, [], "linker bypassed LOCK_EX before init_fn finished!")
        release_init.set()
        tc.join(timeout=5.0)
        tl.join(timeout=5.0)
        self.assertEqual(seen_val, [777])


if __name__ == "__main__":
    unittest.main()
