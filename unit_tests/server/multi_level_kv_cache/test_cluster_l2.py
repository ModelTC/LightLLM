import concurrent.futures
import ctypes
import os
import time
import socket
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.server.multi_level_kv_cache.cluster_l2 import ClusterConfig, CpuClusterL2, NixlWindow
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


class Window:
    """Loopback metadata/ack protocol with synchronous memory copies instead of UCX."""

    def __init__(self, size):
        self.buffer = np.empty(size, dtype=np.uint8)
        self.address = self.buffer.ctypes.data
        self.name = self.metadata = "test"

    def read(self, host, reply, size):
        ctypes.memmove(self.address, reply["addr"], size)

    def close(self):
        pass


@pytest.fixture
def clusters(cpu_cache_factory, request):
    options = dict(getattr(request, "param", {}))
    window_cls = options.pop("window_cls", Window)
    capacity = options.pop("capacity", 6)
    nodes = ("127.0.0.1", "127.0.0.2", "127.0.0.3")
    with socket.socket() as sock:
        sock.bind((nodes[0], 0))
        port = sock.getsockname()[1]
    cfg = ClusterConfig(nodes, "test", b"x" * 32, port, timeout=2, batch=2, **options)
    created = []
    try:
        for node in nodes:
            client = cpu_cache_factory(CpuKVCacheMeta(capacity, 1, 1, 1, 256, torch.uint8, 0, torch.uint8))
            lock = threading.Lock()
            client.lock = SimpleNamespace(acquire_sleep1ms=lock.acquire, release=lock.release)
            created.append(CpuClusterL2(client, cfg, node, "test", window_cls))
        yield created
    finally:
        for c in created:
            c.close()


def publish(c, *keys):
    assert c.track_text(None, keys, [8192 * (i + 1) for i in range(len(keys))])
    for k in keys:
        slot = c.client.import_ready_page(k, np.full(c.size, k % 256, np.uint8))
        assert slot is not None
        c.client.deref_one_page(slot)


def test_split_prefix_gap_and_tail(clusters):
    a, b, c = clusters
    keys = [2 ** 127 + i for i in range(6)]
    publish(a, keys[0])
    publish(b, keys[1], keys[2], keys[5])
    publish(c, keys[3], keys[4], keys[5])
    pages = [a.client.query_one_page(keys[0])[0]]
    a.extend(keys, [8192, 16384, 24576, 32768, 40960, 41472], pages, 1)
    assert [int(a.pages[p, 0]) for p in pages] == [0, 1, 2, 3, 4]
    assert a.imported == 4 and a.client.page_hash_dict.get(keys[5]) is None
    for p in pages:
        assert a.client.page_items.linked_items[p].ref_count == 1
    a.client.deref_pages(pages)
    for cluster in clusters:
        assert all(cluster.client.page_items.linked_items[i].ref_count == 0 for i in range(6))
    pages = []
    a.extend([99, keys[5]], [8192, 16384], pages, 1)
    assert not pages


def test_timeout_cannot_publish_or_queue(clusters, monkeypatch):
    a, b, _ = clusters
    publish(b, 3)
    block = threading.Event()
    reader = a._readers.get_nowait()
    a._readers.put_nowait(reader)
    read = reader.read

    def slow(*args):
        block.wait(1)
        read(*args)

    monkeypatch.setattr(reader, "read", slow)
    pages = []
    try:
        a.extend([3], [8192], pages, 0.05)
        a.extend([3], [8192], pages)
        assert a.timeouts == 1 and a.busy == 1
    finally:
        block.set()
    a._io.submit(lambda: None).result(timeout=2)
    assert not pages and a.client.page_hash_dict.get(3) is None


def test_wrong_layout_and_missing_ack(clusters, monkeypatch):
    a, b, _ = clusters
    publish(b, 4)
    pages = []
    with monkeypatch.context() as m:
        m.setattr(b, "layout", "other")
        a.extend([4], [8192], pages, 1)
        assert not pages

    send = ClusterConfig.send

    def interrupt(self, sock, msg):
        if "commit" not in msg:
            send(self, sock, msg)

    monkeypatch.setattr(ClusterConfig, "send", interrupt)
    a.extend([4], [8192], pages, 1)
    assert not pages and a.client.page_hash_dict.get(4) is None


def test_import_respects_loading_and_rolls_back(clusters):
    a, b, _ = clusters
    client = a.client
    publish(b, 8)
    pending, _ = client.allocate_pages([8], False)
    pages = []
    a.extend([8], [8192], pages, 1)
    assert not pages and not client.check_allpages_ready(pending)
    assert client.page_items.linked_items[pending[0]].ref_count == 1
    client.recycle_pages(pending)
    with pytest.raises(ValueError):
        client.import_ready_page(10, np.zeros(255, dtype=np.uint8))
    assert client.page_hash_dict.get(10) is None
    slots, _ = client.allocate_pages(list(range(6)), False)
    assert -1 not in slots
    assert client.import_ready_page(10, a.pages[0]) is None
    client.recycle_pages(slots)


def test_local_writer_wins_during_copy(clusters):
    a, _, _ = clusters
    client = a.client

    class ConcurrentCopy:
        def __array__(self, *args, **kwargs):
            assert client.page_hash_dict.get(7) is None
            publish(a, 7)
            return np.full(a.size, 88, np.uint8)

    slot = client.import_ready_page(7, ConcurrentCopy())
    assert np.all(a.pages[slot] == 7)
    assert client.page_items.linked_items[slot].ref_count == 1
    client.deref_one_page(slot)


def test_off_by_default_and_decode_ignored(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_CLUSTER_L2_NODES", raising=False)
    assert CpuClusterL2.from_env(SimpleNamespace(run_mode="prefill", enable_cpu_cache=True), None) is None
    monkeypatch.setenv("LIGHTLLM_CLUSTER_L2_NODES", "a,b")
    assert CpuClusterL2.from_env(SimpleNamespace(run_mode="decode"), None) is None


def test_background_init_does_not_block_match(cpu_cache_factory):
    client = cpu_cache_factory(CpuKVCacheMeta(1, 1, 1, 1, 256, torch.uint8, 0, torch.uint8))
    cfg = ClusterConfig(("127.0.0.1", "127.0.0.2"), "test", b"x" * 32, port=0)
    release = threading.Event()

    def slow(size):
        assert release.wait(2)
        return Window(size)

    cluster = CpuClusterL2(client, cfg, cfg.nodes[0], "test", slow, background=True)
    try:
        assert not cluster.ready.is_set()
        cluster.extend([123], [8192], [])
        assert cluster.busy == cluster.timeouts == 0
        release.set()
        assert cluster.ready.wait(2)
    finally:
        release.set()
        cluster.close()


def test_media_and_partial_keys_not_exported(clusters):
    a, b, _ = clusters
    b.client.import_ready_page(13, np.zeros(b.size, np.uint8))
    for mm in (SimpleNamespace(images=[1], audios=[]), SimpleNamespace(images=[], audios=[1])):
        assert not b.track_text(mm, [13], [8192])
    assert b.track_text(None, [13], [4096])
    pages = []
    a.extend([13], [8192], pages, 1)
    assert not pages
    assert b.track_text(SimpleNamespace(images=[], audios=[]), [13], [8192])
    a.extend([13], [8192], pages, 1)
    assert len(pages) == 1
    a.client.deref_pages(pages)


@pytest.mark.parametrize("clusters", [dict(continuous=True, hints=True)], indirect=True)
def test_hint_stream_reuses_probe_and_socket(clusters, monkeypatch):
    a, b, c = clusters
    keys = list(range(1, 7))
    publish(c, *keys)
    connects = []
    connect = socket.create_connection

    def record(addr, *args, **kwargs):
        connects.append(addr[0])
        return connect(addr, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", record)
    pages = []
    a.extend(keys, [k * 8192 for k in keys], pages, 1, hint=c.node)
    assert [int(a.pages[p, 0]) for p in pages] == keys
    assert connects == [c.node, c.node]
    assert a.stats["hint_hits"] == a.stats["probes"] == 1
    assert a.stats["reads"] == 3 and a.stats["new_tokens"] == 6 * 8192
    a.client.deref_pages(pages)


@pytest.mark.parametrize("clusters", [dict(continuous=True, hints=True)], indirect=True)
def test_busy_hint_and_unknown_hint(clusters):
    a, b, c = clusters
    publish(b, 13, 14)
    publish(c, 13, 14)
    held = b._exports.get_nowait()
    try:
        for hint in (b.node, "invalid.invalid"):
            pages = []
            a.extend([13, 14], [8192, 16384], pages, 1, hint=hint)
            assert [int(a.pages[p, 0]) for p in pages] == [13, 14]
            a.client.deref_pages(pages)
    finally:
        b._exports.put_nowait(held)
    assert a.stats["remote_busy"] >= 1 and a.stats["hint_probes"] == 1
    assert a.stats["local_ready"] == 2 and a.stats["new_tokens"] == 16384


@pytest.mark.parametrize("clusters", [dict(windows=4, continuous=True)], indirect=True)
def test_four_concurrent_leases(clusters, monkeypatch):
    a, b, _ = clusters
    publish(b, 11, 12, 13, 14)
    barrier = threading.Barrier(5)
    unblock = threading.Event()
    read = Window.read

    def blocked(*args):
        barrier.wait(timeout=2)
        assert unblock.wait(2)
        read(*args)

    monkeypatch.setattr(Window, "read", blocked)
    targets = [[] for _ in range(4)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(a.extend, [11 + i], [8192], dst, 2) for i, dst in enumerate(targets)]
        try:
            barrier.wait(timeout=2)
            assert a._readers.empty() and b._exports.empty()
            a.extend([11], [8192], [])
            assert a.busy == 1
        finally:
            unblock.set()
        for task in tasks:
            task.result()
    for i, dst in enumerate(targets):
        assert len(dst) == 1 and int(a.pages[dst[0], 0]) == i + 11
        a.client.deref_pages(dst)
    assert a._readers.qsize() == b._exports.qsize() == 4


@pytest.mark.parametrize("clusters", [dict(continuous=True, capacity=36, max_pages=32)], indirect=True)
def test_probe_cap_plus_one_does_not_import_extra_page(clusters):
    a, b, _ = clusters
    keys = list(range(1, 34))
    publish(b, *keys)
    pages = []
    a.extend(keys, [8192 * k for k in keys], pages, 2)
    assert len(pages) == 32
    assert a.stats["probe_beyond_cap"] == a.stats["at_cap"] == 1
    assert a.stats["probes"] == len(a.peers)  # One full-prefix probe per peer.
    assert a.client.page_hash_dict.get(33) is None
    a.client.deref_pages(pages)


def test_unconfirmed_dma_is_not_released(monkeypatch):
    class Agent:
        def get_xfer_descs(self, *args):
            return args

        def initialize_xfer(self, *args):
            return 41

        def transfer(self, handle):
            return "PROC"

        def check_xfer_state(self, handle):
            return "PROC"

        def release_xfer_handle(self, handle):
            pytest.fail("released an unconfirmed transfer")

    window = NixlWindow.__new__(NixlWindow)
    window.address = 1
    window.agent = Agent()
    window.peers = {"b": "b1"}
    window.transport_timeout = 0.001
    with pytest.raises(IOError):
        window.read("b", dict(agent="b1", addr=2), 1)
    assert window.pending[0] == 41


def test_unknown_transfer_isolates_both_windows(clusters, monkeypatch):
    a, b, _ = clusters
    publish(b, 3)

    def fail(reader, *args):
        reader.pending = object()
        raise IOError("unconfirmed DMA")

    monkeypatch.setattr(Window, "read", fail)
    pages = []
    a.extend([3], [8192], pages, 1)
    until = time.monotonic() + 1
    while not b.stats["export_quarantined"] and time.monotonic() < until:
        time.sleep(0.001)
    assert a.stats["reader_quarantined"] == b.stats["export_quarantined"] == 1
    assert not pages and a._readers.empty() and b._exports.empty()


@pytest.mark.skipif(os.getenv("TEST_CLUSTER_L2_NIXL") != "1", reason="requires NIXL with UCX")
@pytest.mark.parametrize(
    "clusters", [dict(continuous=True, windows=4, hints=True, capacity=36, window_cls=NixlWindow)], indirect=True
)
def test_nixl_concurrent_loopback(clusters):
    a, b, _ = clusters
    keys = [11, 12, 13, 14, 15, 16]
    publish(b, *keys)
    dst = [[] for _ in range(4)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(a.extend, keys, [i * 8192 for i in range(1, 7)], pages, 2, b.node) for pages in dst]
        for task in tasks:
            task.result()
    for pages in dst:
        assert [int(a.pages[p, 0]) for p in pages] == keys
        a.client.deref_pages(pages)
    assert a.stats["new_tokens"] == 6 * 8192
    assert a.stats["imported"] == 24
    assert not a.stats["timeouts"] and not a.stats["reader_quarantined"]


@pytest.mark.parametrize("clusters", [dict(continuous=True)], indirect=True)
def test_prefix_cursor_rechecks_snapshot_after_eviction(clusters, monkeypatch):
    a, b, c = clusters
    publish(b, 1, 2, 3, 4)
    publish(c, 3, 4)
    real = b._snapshot

    def evicted(keys, window):
        return False if keys[0] == 3 else real(keys, window)

    monkeypatch.setattr(b, "_snapshot", evicted)
    pages = []
    a.extend([1, 2, 3, 4], [8192, 16384, 24576, 32768], pages, 1)
    assert [int(a.pages[p, 0]) for p in pages] == [1, 2, 3, 4]
    assert b.stats["snapshot_miss"] == 1 and c.exported == 2
    assert a.stats["peer_rejected"] == 1
    a.client.deref_pages(pages)


def test_count_partial_import_loss(clusters):
    a, b, _ = clusters
    publish(b, 1, 2)
    pending, _ = a.client.allocate_pages([1], False)
    pages = []
    a.extend([1, 2], [8192, 16384], pages, 1)
    assert not pages
    assert a.stats["received"] == 2
    assert a.stats["local_loading"] == a.stats["discarded_tail"] == 1
    a.client.recycle_pages(pending)


@pytest.mark.parametrize("clusters", [dict(continuous=True, windows=4)], indirect=True)
def test_only_late_window_is_unavailable(clusters, monkeypatch):
    a, b, _ = clusters
    publish(b, 1, 2)
    release = threading.Event()
    called = threading.Event()
    read = Window.read

    def slow(reader, *args):
        if not called.is_set():
            called.set()
            release.wait(2)
        return read(reader, *args)

    monkeypatch.setattr(Window, "read", slow)
    first, second = [], []
    try:
        a.extend([1], [8192], first, 0.1)
        assert called.is_set() and a.timeouts == 1 and a._readers.qsize() == 3
        a.extend([2], [8192], second, 1)
        assert not first and len(second) == 1
        a.client.deref_pages(second)
    finally:
        release.set()
    limit = time.monotonic() + 1
    while a._readers.qsize() < 4 and time.monotonic() < limit:
        time.sleep(0.001)
    assert a._readers.qsize() == 4 and a.stats["late_pages"] == 1
    assert a.client.page_hash_dict.get(1) is None


@pytest.mark.parametrize("clusters", [dict(continuous=True, hints=True)], indirect=True)
def test_probe_timeout_retried_only_after_alternatives(clusters, monkeypatch):
    a, b, c = clusters
    publish(b, 11)
    attempts = []
    request = ClusterConfig.request

    def transient(cfg, peer, op, *args, **kwargs):
        if op == "probe":
            attempts.append(peer)
            if len(attempts) == 1:
                raise socket.timeout()
        return request(cfg, peer, op, *args, **kwargs)

    monkeypatch.setattr(ClusterConfig, "request", transient)
    pages = []
    a.extend([11], [8192], pages, 1, hint=b.node)
    assert len(pages) == 1 and attempts == [b.node, c.node, b.node]
    assert a.stats["probe_timeout"] == a.stats["probe_retry"] == 1
    a.client.deref_pages(pages)
