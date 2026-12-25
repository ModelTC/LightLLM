import ctypes
import multiprocessing as mp
import os
import sys
import threading
import uuid

import pytest

from lightllm.server.core.objs.atomic_array_lock import AtomicShmArrayLock
from lightllm.server.core.objs.atomic_lock import AtomicShmLock


@pytest.fixture(autouse=True)
def service_name():
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = f"test_atomic_{uuid.uuid4().hex}"
    yield


def _discard_lock(lock):
    lock.shm.close()
    lock.shm.unlink()


def _array_worker(name, counter, iterations):
    lock = AtomicShmArrayLock(name, 2)
    item = lock.get_lock_context(1)
    try:
        for _ in range(iterations):
            with item:
                value = counter[0]
                counter[0] = value + 1
    finally:
        item._buf.release()
        lock.shm.close()


def _single_worker(name, counter, iterations):
    lock = AtomicShmLock(name)
    try:
        for _ in range(iterations):
            with lock:
                value = counter[0]
                counter[0] = value + 1
    finally:
        lock.shm.close()


def _assert_multiprocess_mutual_exclusion(name, worker):
    counter = mp.RawArray(ctypes.c_int, 1)
    iterations = 1000
    context = mp.get_context("fork")
    processes = [context.Process(target=worker, args=(name, counter, iterations)) for _ in range(4)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
        assert counter[0] == len(processes) * iterations
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(10)


def test_array_lock_reuse_and_multiprocess_mutual_exclusion():
    name = f"test_array_{uuid.uuid4().hex}"
    lock = AtomicShmArrayLock(name, 2)
    item = lock.get_lock_context(1)
    try:
        for _ in range(100):
            with item:
                pass
        _assert_multiprocess_mutual_exclusion(name, _array_worker)
    finally:
        item._buf.release()
        _discard_lock(lock)


def test_single_lock_reuse_and_multiprocess_mutual_exclusion():
    name = f"test_single_{uuid.uuid4().hex}"
    lock = AtomicShmLock(name)
    try:
        for _ in range(100):
            with lock:
                pass
        _assert_multiprocess_mutual_exclusion(name, _single_worker)
    finally:
        _discard_lock(lock)


def test_single_lock_shared_between_threads():
    lock = AtomicShmLock(f"test_threads_{uuid.uuid4().hex}")
    counter = [0]
    previous_switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(0.00001)

    def worker():
        for _ in range(500):
            with lock:
                value = counter[0]
                counter[0] = value + 1

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(4)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
            assert not thread.is_alive()
        assert counter[0] == 2000
    finally:
        sys.setswitchinterval(previous_switch_interval)
        _discard_lock(lock)


def test_array_lock_exception_releases_lock():
    lock = AtomicShmArrayLock(f"test_exception_{uuid.uuid4().hex}", 1)
    item = lock.get_lock_context(0)
    try:
        with pytest.raises(RuntimeError):
            with item:
                raise RuntimeError("test")
        with item:
            pass
    finally:
        item._buf.release()
        _discard_lock(lock)
