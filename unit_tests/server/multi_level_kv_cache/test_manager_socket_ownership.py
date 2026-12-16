import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import zmq

from lightllm.server.core.objs.io_objs import GroupReqIndexes
from lightllm.server.multi_level_kv_cache import manager as manager_impl
from lightllm.server.multi_level_kv_cache.manager import MultiLevelKVCacheManager


class StopLoop(BaseException):
    pass


@pytest.fixture
def manager(monkeypatch):
    socket_threads = []
    sent = Queue()
    send_started = threading.Event()
    send_allowed = threading.Event()
    send_allowed.set()
    send_socket = MagicMock()
    recv_socket = Mock()
    context = Mock()
    test_context = zmq.Context()
    receiver = test_context.socket(zmq.PULL)
    receiver.bind("inproc://cache-test")
    sender = test_context.socket(zmq.PUSH)
    sender.connect("inproc://cache-test")

    def socket(kind):
        if kind == zmq.PULL:
            return recv_socket
        assert kind == zmq.PUSH
        socket_threads.append(threading.get_ident())
        return send_socket

    def send(group, protocol):
        socket_threads.append(threading.get_ident())
        assert protocol == pickle.HIGHEST_PROTOCOL
        send_started.set()
        assert send_allowed.wait(5)
        sent.put(group)

    context.socket.side_effect = socket
    send_socket.connect.side_effect = lambda address: socket_threads.append(threading.get_ident())
    send_socket.send_pyobj.side_effect = send
    monkeypatch.setattr(manager_impl.zmq, "Context", lambda _: context)
    monkeypatch.setattr(
        manager_impl, "get_shm_port_args", lambda: SimpleNamespace(multi_level_kv_cache_port=1, router_port=2)
    )
    monkeypatch.setattr(manager_impl, "CpuKvCacheClient", Mock())
    monkeypatch.setattr(manager_impl, "ShmReqManager", Mock())
    monkeypatch.setattr(MultiLevelKVCacheManager, "cpu_cache_hanle_loop", lambda self: None)
    cache_manager = MultiLevelKVCacheManager(
        SimpleNamespace(zmq_mode="tcp://", enable_cpu_cache=True, enable_disk_cache=False, running_max_req_size=2)
    )
    cache_manager.zmq_recv_socket = receiver
    cache_manager.test_sender = sender
    try:
        yield cache_manager, sent, send_started, send_allowed, socket_threads
    finally:
        sender.close(0)
        receiver.close(0)
        test_context.term()
        send_allowed.set()
        cache_manager.cpu_cache_thread.join(timeout=5)
        cache_manager.executor.shutdown(wait=False)
        assert set(socket_threads) == {threading.get_ident()}
        send_socket.connect.assert_called_once_with("tcp://127.0.0.1:2")


def run_until_sent(cache_manager, sent, count):
    # Use real poll events and fail promptly if a notification gets lost.
    original = zmq.Poller.poll
    deadline = time.monotonic() + 5

    def poll(poller, timeout=None):
        if sent.qsize() >= count:
            raise StopLoop()
        assert time.monotonic() < deadline
        events = original(poller, 5000 if timeout is None else timeout)
        if timeout is None:
            assert events, "cache completion did not wake the poller"
        return events

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(zmq.Poller, "poll", poll)
        with pytest.raises(StopLoop):
            cache_manager.task_loop()


@pytest.mark.skipif(not hasattr(os, "eventfd"), reason="requires eventfd")
def test_coalesced_completions(manager):
    cache_manager, sent, *_ = manager
    groups = [GroupReqIndexes(i, None, [], time.time()) for i in range(2)]
    for group in groups:
        cache_manager._queue_finished_group(group)
    run_until_sent(cache_manager, sent, 2)
    assert [sent.get_nowait() for _ in groups] == groups
    with pytest.raises(BlockingIOError):
        os.eventfd_read(cache_manager.finished_req_fd)


def test_completion_without_eventfd(manager):
    cache_manager, sent, *_ = manager
    cache_manager.finished_req_fd = None
    group = GroupReqIndexes(1, None, [], time.time())
    cache_manager._queue_finished_group(group)
    run_until_sent(cache_manager, sent, 1)
    assert sent.get_nowait() is group


@pytest.mark.parametrize("expired", [False, True])
def test_concurrent_workers_send_on_task_loop_thread(manager, expired):
    cache_manager, sent, _, _, socket_threads = manager
    groups = [GroupReqIndexes(i, None, [], time.time()) for i in range(100)]
    start_time = time.time() - 10 if expired else time.time()
    worker_threads = []

    def match(group):
        worker_threads.append(threading.get_ident())
        cache_manager._handle_group_req_multi_cache_match(group, start_time)

    def run_workers():
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(match, groups))

    with ThreadPoolExecutor(max_workers=1) as executor:
        workers = executor.submit(run_workers)
        run_until_sent(cache_manager, sent, len(groups))
        workers.result(timeout=5)
    assert sorted(sent.get(timeout=5).group_req_id for _ in groups) == list(range(100))
    assert sent.empty()
    assert set(socket_threads).isdisjoint(worker_threads)


def test_send_before_recv(manager):
    cache_manager, sent, _, _, _ = manager
    pending = GroupReqIndexes(1, None, [], time.time())
    incoming = GroupReqIndexes(2, None, [], time.time())
    cache_manager._queue_finished_group(pending)
    cache_manager.test_sender.send_pyobj(incoming)
    assert cache_manager.zmq_recv_socket.poll(1000, zmq.POLLIN)

    def send(group, protocol):
        assert cache_manager.recv_queue.empty()
        sent.put(group)

    cache_manager.send_to_router.send_pyobj.side_effect = send
    run_until_sent(cache_manager, sent, 1)
    assert cache_manager.recv_queue.get_nowait() == incoming
    assert sent.get_nowait() is pending


def test_blocked_send_holds_recv_on_the_same_thread(manager):
    cache_manager, sent, send_started, send_allowed, _ = manager
    groups = [GroupReqIndexes(i, None, [], time.time()) for i in range(4)]
    incoming = GroupReqIndexes(9, None, [], time.time())
    send_allowed.clear()
    cache_manager._queue_finished_group(groups[0])
    cache_manager.test_sender.send_pyobj(incoming)
    assert cache_manager.zmq_recv_socket.poll(1000, zmq.POLLIN)
    worker_blocked = threading.Event()
    put = cache_manager.send_to_router_queue.put

    def publish(group, *args, **kwargs):
        worker_blocked.set()
        put(group, *args, **kwargs)

    def fill_queue():
        assert send_started.wait(5)
        assert cache_manager.recv_queue.empty()
        cache_manager._queue_finished_group(groups[1])
        cache_manager._queue_finished_group(groups[2])
        cache_manager.send_to_router_queue.put = publish
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(cache_manager._handle_group_req_multi_cache_match, groups[3], time.time() - 10)
            try:
                assert worker_blocked.wait(5)
                assert cache_manager.send_to_router_queue.full()
                assert not future.done()
                assert cache_manager.recv_queue.empty()
            finally:
                send_allowed.set()
            future.result(timeout=5)

    filler = threading.Thread(target=fill_queue)
    filler.start()
    run_until_sent(cache_manager, sent, len(groups))
    filler.join(timeout=5)
    assert not filler.is_alive()
    assert [sent.get(timeout=5).group_req_id for _ in range(4)] == list(range(4))
    assert cache_manager.recv_queue.get_nowait() == incoming
