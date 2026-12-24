import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import call, patch
from uuid import uuid4

import numpy as np
import pytest

from lightllm.server.core.objs.shm_array import ShmArray
from lightllm.utils import envs_utils, shm_utils


@pytest.fixture(autouse=True)
def service_name(monkeypatch):
    name = f"test_shm_optimistic_{uuid4().hex}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", name)
    envs_utils.get_unique_server_name.cache_clear()
    yield name
    envs_utils.get_unique_server_name.cache_clear()


def _attach_worker(name, index, result_queue):
    array = ShmArray(name, (16,), np.int64)
    try:
        array.create_shm()
        array.arr[index] = index + 100
        result_queue.put((index, int(array.arr[index]), array.shm.size))
    except BaseException as exc:
        result_queue.put((index, repr(exc), -1))
    finally:
        array.detach_shm()


def test_create_shm_reuses_existing_segment_without_smart_lock():
    name = f"reuse_{uuid4().hex}"
    owner = ShmArray(name, (16,), np.int64)
    attached = ShmArray(name, (16,), np.int64)
    owner.create_shm()
    owner.arr[:] = 17
    try:
        with patch(
            "lightllm.server.core.objs.shm_array.create_or_link_shm",
            wraps=shm_utils.create_or_link_shm,
        ) as wrapped:
            attached.create_shm()
        assert wrapped.call_args_list == [call(name, owner.dest_size, force_mode="link")]
        assert attached.arr[0] == 17
        assert attached.shm.size == owner.dest_size
    finally:
        attached.detach_shm()
        owner.close_shm()


def test_create_shm_falls_back_to_locked_create_when_missing():
    name = f"missing_{uuid4().hex}"
    array = ShmArray(name, (16,), np.int64)
    try:
        with patch(
            "lightllm.server.core.objs.shm_array.create_or_link_shm",
            wraps=shm_utils.create_or_link_shm,
        ) as wrapped:
            array.create_shm()
        assert wrapped.call_args_list == [
            call(name, array.dest_size, force_mode="link"),
            call(name, array.dest_size),
        ]
        assert array.shm.size == array.dest_size
    finally:
        array.close_shm()


def test_create_shm_preserves_size_changing_recreate():
    name = f"resize_{uuid4().hex}"
    owner = ShmArray(name, (4,), np.int64)
    resized = ShmArray(name, (16,), np.int64)
    owner.create_shm()
    owner.arr[:] = 23
    try:
        resized.create_shm()
        assert resized.shm.size == resized.dest_size
        assert resized.arr.shape == (16,)
        resized.arr[:] = 42
        assert np.all(resized.arr == 42)
    finally:
        resized.close_shm()
        owner.detach_shm()


def test_concurrent_missing_creators_keep_locked_fallback():
    name = f"concurrent_{uuid4().hex}"
    arrays = [ShmArray(name, (16,), np.int64) for _ in range(16)]
    try:
        with ThreadPoolExecutor(max_workers=16) as executor:
            list(executor.map(lambda array: array.create_shm(), arrays))
        for index, array in enumerate(arrays):
            array.arr[index] = index
        assert arrays[0].arr.tolist() == list(range(16))
        assert all(array.shm.size == arrays[0].dest_size for array in arrays)
    finally:
        for array in arrays[1:]:
            array.detach_shm()
        arrays[0].close_shm()


def test_multiprocess_attach_and_detach_preserves_segment():
    name = f"multiprocess_{uuid4().hex}"
    owner = ShmArray(name, (16,), np.int64)
    owner.create_shm()
    owner.arr[:] = 0
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    processes = [context.Process(target=_attach_worker, args=(name, index, result_queue)) for index in range(4)]
    try:
        for process in processes:
            process.start()
        results = [result_queue.get(timeout=20) for _ in processes]
        for process in processes:
            process.join(timeout=20)
            assert process.exitcode == 0
        assert sorted(results) == sorted((index, index + 100, owner.dest_size) for index in range(4))
        for index in range(4):
            assert owner.arr[index] == index + 100
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        owner.close_shm()
