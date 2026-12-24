import fcntl
import multiprocessing as mp
import os
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server.core.objs.atomic_array_lock import AtomicShmArrayLock
from lightllm.server.core.objs.shm_objs_io_buffer import ShmObjsIOBuffer
from lightllm.utils import envs_utils, shm_utils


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
        holder_err = []

        def holder():
            try:
                holder_item = arr_lock.get_lock_context(slot)
                try:
                    with holder_item:
                        proc.start()
                        self.assertTrue(attached_ev.wait(timeout=10.0), "late-attaching worker timed out")
                finally:
                    holder_item._buf.release()
            except BaseException as exc:
                holder_err.append(exc)
            finally:
                exited.set()

        t = threading.Thread(target=holder, daemon=True)
        t.start()
        self.assertTrue(exited.wait(timeout=12.0), "AtomicLockItem.__exit__ livelocked after late attach!")
        t.join(timeout=2.0)
        if holder_err:
            raise holder_err[0]

        proc.join(timeout=5.0)
        self.assertEqual(proc.exitcode, 0)

        results = {}
        for _ in range(3):
            k, v = result_q.get(timeout=5.0)
            results[k] = v
        self.assertEqual(results.get("val_after_attach"), 1)
        self.assertFalse(results.get("could_acquire"))
        self.assertTrue(results.get("worker_acquired_after_release"))
        self.assertEqual(arr_lock.shm.buf.cast("i")[slot], 0)

    def test_shm_objs_io_buffer_late_attach_preserves_reader_count(self):
        fake_args = SimpleNamespace(tp=2, nnodes=1)
        tail = f"pd_{uuid.uuid4().hex[:8]}"
        with patch("lightllm.server.core.objs.shm_objs_io_buffer.get_env_start_args", return_value=fake_args):
            buf_a = ShmObjsIOBuffer(tail_str=tail)
            self._shms_to_cleanup.append(buf_a.shm)
            self._shms_to_cleanup.append(buf_a.lock.shm)

            buf_a.write_obj(["item1", "item2"])
            buf_a.set_ready()

            buf_b = ShmObjsIOBuffer(tail_str=tail)
            try:
                self.assertTrue(buf_b.is_ready())
                buf_a.sub_state()

                buf_c = ShmObjsIOBuffer(tail_str=tail)
                try:
                    self.assertEqual(buf_c.int_view[0], 1)
                    self.assertEqual(buf_c.read_obj(), ["item1", "item2"])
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

    def test_force_link_waits_for_init_fn_and_allows_concurrent_readers(self) -> None:
        # 1) force_mode="link" (LOCK_SH) must block until creator's init_fn (LOCK_EX) finishes.
        init_name = f"init_block_{uuid.uuid4().hex[:8]}"
        in_init = threading.Event()
        linker_contended = threading.Event()
        release_init = threading.Event()
        real_flock = fcntl.flock

        def slow_init(shm) -> None:
            in_init.set()
            if not release_init.wait(timeout=5.0):
                raise TimeoutError("timed out waiting to release init_fn")
            shm.buf.cast("i")[0] = 777

        def record_contention(fd: int, op: int):
            if op == fcntl.LOCK_SH and in_init.is_set() and not linker_contended.is_set():
                with self.assertRaises(BlockingIOError):
                    real_flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                linker_contended.set()
            return real_flock(fd, op)

        def creator() -> None:
            shm = shm_utils.create_or_link_shm(name=init_name, expected_size=16, force_mode="create", init_fn=slow_init)
            self._shms_to_cleanup.append(shm)

        def linker() -> int:
            if not in_init.wait(timeout=5.0):
                raise TimeoutError("creator did not enter init_fn")
            s = shm_utils.create_or_link_shm(name=init_name, expected_size=16, force_mode="link")
            try:
                return int(s.buf.cast("i")[0])
            finally:
                s.close()

        with patch("lightllm.utils.shm_utils.fcntl.flock", side_effect=record_contention):
            with ThreadPoolExecutor(max_workers=2) as ex:
                fut_creator = ex.submit(creator)
                fut_linker = ex.submit(linker)
                try:
                    self.assertTrue(in_init.wait(timeout=5.0), "creator did not enter init_fn")
                    self.assertTrue(
                        linker_contended.wait(timeout=5.0),
                        "linker did not contend on LOCK_SH while creator held LOCK_EX",
                    )
                    self.assertFalse(fut_linker.done(), "linker bypassed LOCK_EX before init_fn finished")
                finally:
                    release_init.set()
                    creator_err = fut_creator.exception(timeout=5.0)
                    linker_err = fut_linker.exception(timeout=5.0)
        if creator_err is not None:
            raise creator_err
        if linker_err is not None:
            raise linker_err
        self.assertEqual(fut_linker.result(timeout=5.0), 777)

        # 2) While one reader holds LOCK_SH, a second reader can acquire LOCK_SH | LOCK_NB.
        lock_name = f"/tmp/{shm_utils.get_service_shm_name(init_name)}.lock"
        fd1 = os.open(lock_name, os.O_CREAT | os.O_RDWR, 0o666)
        fd2 = os.open(lock_name, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            real_flock(fd1, fcntl.LOCK_SH)
            try:
                real_flock(fd2, fcntl.LOCK_SH | fcntl.LOCK_NB)
                real_flock(fd2, fcntl.LOCK_UN)
            finally:
                real_flock(fd1, fcntl.LOCK_UN)
        finally:
            os.close(fd2)
            os.close(fd1)

    def test_create_or_link_shm_uses_expected_flock_modes(self) -> None:
        name = f"flock_modes_{uuid.uuid4().hex[:8]}"
        real_flock = fcntl.flock
        ops = []

        def record_flock(fd: int, op: int):
            ops.append(op)
            return real_flock(fd, op)

        with patch("lightllm.utils.shm_utils.fcntl.flock", side_effect=record_flock):
            created = shm_utils.create_or_link_shm(name=name, expected_size=16, force_mode="create")
            self._shms_to_cleanup.append(created)
            linked = shm_utils.create_or_link_shm(name=name, expected_size=16, force_mode="link")
            linked.close()
            smart = shm_utils.create_or_link_shm(name=name, expected_size=16)
            smart.close()

        self.assertEqual(
            ops,
            [
                fcntl.LOCK_EX,
                fcntl.LOCK_UN,
                fcntl.LOCK_SH,
                fcntl.LOCK_UN,
                fcntl.LOCK_EX,
                fcntl.LOCK_UN,
            ],
        )

    def test_force_create_releases_flock_on_init_fn_exception(self) -> None:
        name = f"flock_err_{uuid.uuid4().hex[:8]}"

        def fail_init(shm) -> None:
            raise RuntimeError("init failed")

        with self.assertRaisesRegex(RuntimeError, "init failed"):
            shm_utils.create_or_link_shm(name=name, expected_size=16, force_mode="create", init_fn=fail_init)

        lock_name = f"/tmp/{shm_utils.get_service_shm_name(name)}.lock"
        fd = os.open(lock_name, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

        recovered = shm_utils.create_or_link_shm(name=name, expected_size=16, force_mode="create")
        self._shms_to_cleanup.append(recovered)
        self.assertEqual(recovered.size, 16)


if __name__ == "__main__":
    unittest.main()
