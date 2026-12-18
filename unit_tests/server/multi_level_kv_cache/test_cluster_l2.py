import ctypes
import socket
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.server.multi_level_kv_cache.cluster_l2 import ClusterConfig, CpuClusterL2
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
def clusters(cpu_cache_factory):
    nodes = ("127.0.0.1", "127.0.0.2", "127.0.0.3")
    with socket.socket() as sock:
        sock.bind((nodes[0], 0))
        port = sock.getsockname()[1]
    cfg = ClusterConfig(nodes, "test", b"x" * 32, port, timeout=2, batch=2)
    created = []
    try:
        for node in nodes:
            client = cpu_cache_factory(CpuKVCacheMeta(6, 1, 1, 1, 256, torch.uint8, 0, torch.uint8))
            lock = threading.Lock()
            client.lock = SimpleNamespace(acquire_sleep1ms=lock.acquire, release=lock.release)
            created.append(CpuClusterL2(client, cfg, node, "test", Window))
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
    read = a._reader.read

    def slow(*args):
        block.wait(1)
        read(*args)

    monkeypatch.setattr(a._reader, "read", slow)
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
