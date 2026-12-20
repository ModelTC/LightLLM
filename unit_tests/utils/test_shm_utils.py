from concurrent.futures import ThreadPoolExecutor
from multiprocessing import resource_tracker, shared_memory
from threading import Event
from uuid import uuid4

import pytest

from lightllm.utils import shm_utils


def test_get_service_shm_name_requires_service_name(monkeypatch):
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: None)

    with pytest.raises(RuntimeError, match="LIGHTLLM_UNIQUE_SERVICE_NAME_ID is unset"):
        shm_utils.get_service_shm_name("req_pool")


def test_get_service_shm_name_adds_prefix_once(monkeypatch):
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: "service_uuid_0")

    assert shm_utils.get_service_shm_name("req_pool") == "service_uuid_0_req_pool"
    assert shm_utils.get_service_shm_name("service_uuid_0_req_pool") == "service_uuid_0_req_pool"


def test_create_or_link_shm_passes_scoped_name_to_shared_memory_layer(monkeypatch):
    created_names = []
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: "service_uuid_1")
    monkeypatch.setattr(
        shm_utils,
        "_force_create_shm",
        lambda name, expected_size, init_fn=None: created_names.append((name, expected_size)) or object(),
    )

    shm_utils.create_or_link_shm("token_load", 128, force_mode="create")

    assert created_names == [("service_uuid_1_token_load", 128)]


@pytest.mark.parametrize("method, tracker_method", [("__init__", "register"), ("unlink", "unregister")])
def test_service_shm_concurrent_calls_restore_tracker(monkeypatch, method, tracker_method):
    original_tracker_method = getattr(resource_tracker, tracker_method)
    # 即使回归导致 patch 恢复错误，也不污染后续测试。
    monkeypatch.setattr(resource_tracker, tracker_method, original_tracker_method)
    first_entered = Event()
    second_started = Event()
    second_entered = Event()
    release_first = Event()
    first_finished = Event()

    def ordered_operation(self, *args, **kwargs):
        if self._test_index == 0:
            first_entered.set()
            assert release_first.wait(5)
        else:
            second_entered.set()
            # 无锁时强制先退出第一个 patch，再退出第二个，复现恢复顺序错误。
            assert first_finished.wait(5)

    monkeypatch.setattr(shared_memory.SharedMemory, method, ordered_operation)

    def worker(index):
        # 只测试 patch 生命周期，不申请真实共享内存。
        shm = shm_utils.ServiceSharedMemory.__new__(shm_utils.ServiceSharedMemory)
        shm._test_index = index
        if index == 1:
            second_started.set()
        try:
            if method == "__init__":
                shm.__init__(name="test_tracker")
            else:
                shm.unlink()
        finally:
            if index == 0:
                first_finished.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(worker, 0)
        try:
            assert first_entered.wait(5)
            second = executor.submit(worker, 1)
            assert second_started.wait(5)
            overlapped = second_entered.wait(0.2)
        finally:
            release_first.set()
        first.result(timeout=5)
        second.result(timeout=5)

    assert not overlapped, "Concurrent calls entered the patched operation together"
    assert getattr(resource_tracker, tracker_method) is original_tracker_method


def test_create_or_link_shm_runs_init_fn_only_on_create(monkeypatch):
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: service_name)
    calls = []

    def init_word(shm, value):
        calls.append(value)
        shm.buf.cast("i")[0] = value

    owner = shm_utils.create_or_link_shm(
        name="word",
        expected_size=4,
        init_fn=lambda shm: init_word(shm=shm, value=7),
    )
    attached = None
    recreated = None
    try:
        assert owner.buf.cast("i")[0] == 7
        assert calls == [7]

        owner.buf.cast("i")[0] = 42
        attached = shm_utils.create_or_link_shm(
            name="word",
            expected_size=4,
            init_fn=lambda shm: init_word(shm=shm, value=9),
        )
        assert attached.buf.cast("i")[0] == 42
        assert calls == [7]

        recreated = shm_utils.create_or_link_shm(
            name="word",
            expected_size=4,
            force_mode="create",
            init_fn=lambda shm: init_word(shm=shm, value=11),
        )
        assert recreated.buf.cast("i")[0] == 11
        assert calls == [7, 11]
    finally:
        for shm in (attached, owner, recreated):
            if shm is not None:
                shm.close()
        if recreated is not None:
            recreated.unlink()
        else:
            owner.unlink()


def test_create_or_link_shm_ignores_init_fn_on_force_link(monkeypatch):
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: service_name)
    calls = []

    owner = shm_utils.create_or_link_shm(name="word", expected_size=4)
    attached = None
    try:
        owner.buf.cast("i")[0] = 42
        attached = shm_utils.create_or_link_shm(
            name="word",
            expected_size=4,
            force_mode="link",
            init_fn=lambda shm: calls.append(shm),
        )
        assert attached.buf.cast("i")[0] == 42
        assert calls == []
    finally:
        for shm in (attached, owner):
            if shm is not None:
                shm.close()
        owner.unlink()


def test_create_or_link_shm_logs_and_raises_when_init_fn_fails(monkeypatch, caplog):
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: service_name)
    created = []

    def fail_init(shm):
        created.append(shm)
        raise RuntimeError("boom")

    try:
        with pytest.raises(RuntimeError, match="boom"):
            shm_utils.create_or_link_shm(name="word", expected_size=4, init_fn=fail_init)
        assert f"Failed to initialize shared memory {service_name}_word" in caplog.text
    finally:
        for shm in created:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass


def test_create_or_link_shm_preserves_init_error_with_exported_memoryview(monkeypatch):
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: service_name)

    def fail_init(shm):
        values = shm.buf.cast("i")
        values[0] = 7
        raise RuntimeError("original-init-error")

    with pytest.raises(RuntimeError, match="original-init-error"):
        shm_utils.create_or_link_shm(name="word", expected_size=4, init_fn=fail_init)

    with pytest.raises(FileNotFoundError):
        shm_utils.create_or_link_shm(name="word", expected_size=4, force_mode="link")
