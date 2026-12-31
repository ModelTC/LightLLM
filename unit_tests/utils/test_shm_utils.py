import os
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import resource_tracker, shared_memory
from threading import Event
from typing import Any
from uuid import uuid4

from filelock import FileLock, Timeout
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
            shm.unlink()
            shm.close()


def test_create_or_link_shm_uses_fast_poll_filelock_for_create_and_smart_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(target=shm_utils, name="get_unique_server_name", value=lambda: service_name)
    acquire_calls: list[tuple[str, float | None]] = []

    class RecordingFileLock(FileLock):
        def acquire(self, poll_interval: float | None = None) -> Any:
            acquire_calls.append((str(self.lock_file), poll_interval))
            return super().acquire(poll_interval=poll_interval)

    monkeypatch.setattr(target=shm_utils, name="FileLock", value=RecordingFileLock)
    created = None
    linked = None
    smart = None
    lock_path = f"/tmp/{service_name}_flock_modes.lock"
    missing_lock_path = f"/tmp/{service_name}_missing_link.lock"
    try:
        created = shm_utils.create_or_link_shm(name="flock_modes", expected_size=16, force_mode="create")
        linked = shm_utils.create_or_link_shm(name="flock_modes", expected_size=16, force_mode="link")
        smart = shm_utils.create_or_link_shm(name="flock_modes", expected_size=16)

        with pytest.raises(FileNotFoundError):
            shm_utils.create_or_link_shm(name="missing_link", expected_size=16, force_mode="link")

        assert acquire_calls == [
            (lock_path, 0.001),
            (lock_path, 0.001),
        ]
        assert not os.path.exists(missing_lock_path)
    finally:
        for shm in (linked, smart, created):
            if shm is not None:
                shm.close()
        if created is not None:
            created.unlink()
        for path in (lock_path, missing_lock_path):
            if os.path.exists(path):
                os.unlink(path)


def test_create_or_link_shm_smart_mode_blocks_attacher_until_init_fn_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(target=shm_utils, name="get_unique_server_name", value=lambda: service_name)
    in_init = Event()
    attacher_contended = Event()
    release_init = Event()
    attacher_init_called: list[bool] = []

    class ContentionFileLock(FileLock):
        def acquire(self, poll_interval: float | None = None) -> Any:
            if in_init.is_set() and not attacher_contended.is_set():
                with pytest.raises(Timeout):
                    FileLock(self.lock_file).acquire(blocking=False)
                attacher_contended.set()
            return super().acquire(poll_interval=poll_interval)

    monkeypatch.setattr(target=shm_utils, name="FileLock", value=ContentionFileLock)
    created: list[shm_utils.ServiceSharedMemory] = []
    lock_path = f"/tmp/{service_name}_init_block.lock"

    def slow_init(shm: shm_utils.ServiceSharedMemory) -> None:
        in_init.set()
        if not release_init.wait(timeout=5.0):
            raise TimeoutError("timed out waiting to release init_fn")
        shm.buf.cast("i")[0] = 777

    def creator() -> None:
        shm = shm_utils.create_or_link_shm(name="init_block", expected_size=16, init_fn=slow_init)
        created.append(shm)

    def attacher() -> int:
        if not in_init.wait(timeout=5.0):
            raise TimeoutError("creator did not enter init_fn")
        shm = shm_utils.create_or_link_shm(
            name="init_block",
            expected_size=16,
            init_fn=lambda _shm: attacher_init_called.append(True),
        )
        try:
            return int(shm.buf.cast("i")[0])
        finally:
            shm.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut_creator = executor.submit(creator)
            fut_attacher = executor.submit(attacher)
            try:
                assert in_init.wait(timeout=5.0), "creator did not enter init_fn"
                assert attacher_contended.wait(timeout=5.0), "attacher did not contend on FileLock during init_fn"
                assert not fut_attacher.done(), "attacher bypassed FileLock before init_fn finished"
            finally:
                release_init.set()
            fut_creator.result(timeout=5.0)
            assert fut_attacher.result(timeout=5.0) == 777
        assert attacher_init_called == []
    finally:
        for shm in created:
            shm.close()
            shm.unlink()
        if os.path.exists(lock_path):
            os.unlink(lock_path)


def test_create_or_link_shm_releases_filelock_on_init_fn_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    service_name = "shm_utils_test_" + uuid4().hex
    monkeypatch.setattr(target=shm_utils, name="get_unique_server_name", value=lambda: service_name)
    lock_path = f"/tmp/{service_name}_flock_err.lock"
    created_on_fail: list[shm_utils.ServiceSharedMemory] = []

    def fail_init(shm: shm_utils.ServiceSharedMemory) -> None:
        created_on_fail.append(shm)
        raise RuntimeError("init failed")

    recovered = None
    try:
        with pytest.raises(RuntimeError, match="init failed"):
            shm_utils.create_or_link_shm(name="flock_err", expected_size=16, force_mode="create", init_fn=fail_init)

        with FileLock(lock_path).acquire(blocking=False):
            pass

        recovered = shm_utils.create_or_link_shm(name="flock_err", expected_size=16, force_mode="create")
        assert recovered.size == 16
    finally:
        for shm in created_on_fail:
            shm.close()
        if recovered is not None:
            recovered.close()
            recovered.unlink()
        elif created_on_fail:
            created_on_fail[0].unlink()
        if os.path.exists(lock_path):
            os.unlink(lock_path)
