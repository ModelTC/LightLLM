import contextlib
import secrets
import socket
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lightllm.common.kv_cache.cluster_l2 import ClusterConfig, ClusterL2
from lightllm.common.kv_cache.host_prefix_l2 import HostPrefixL2Config, HostPrefixL2Layout, HostPrefixL2Store


class LoopbackWindow:
    """Exercise the real control protocol with an in-process memory fabric."""

    buffers = {}
    metadata = ""
    name = "test"
    after_read = None

    def __init__(self, size):
        self.buffer = np.zeros(size, dtype=np.uint8)
        self.address = id(self.buffer)
        self.buffers[self.address] = self.buffer

    def read(self, host, reply, size):
        self.buffer[:size] = self.buffers[reply["addr"]][:size]
        if self.after_read:
            self.after_read()

    def close(self):
        self.buffers.pop(self.address)


def store(size=4096):
    return HostPrefixL2Store(
        HostPrefixL2Layout(8192, size, (), ()), HostPrefixL2Config(max_pages_override=8), use_cuda_pin=False
    )


@pytest.fixture
def cluster():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cfg = ClusterConfig(("127.0.0.1", "127.0.0.2", "127.0.0.3"), "ckpt", secrets.token_bytes(32), port, batch=2)
    with contextlib.ExitStack() as stack:
        nodes = []
        for h in cfg.nodes:
            node = ClusterL2(store(), cfg, h, True, LoopbackWindow)
            stack.callback(node.close)
            nodes.append(node)
        yield nodes


def page(n):
    return 2**126 + n, n * 8192


def publish(node, n):
    slot, gen, *_ = node.store.reserve_write_slot_info(page(n))
    node.store.slab[slot].fill_(n)
    assert node.store.finish_write_slot(slot, gen, True)[0]


def test_contiguous_read_with_remote_delta_and_gap(cluster):
    a, b, reader = cluster
    publish(reader, 1)
    publish(a, 2)
    publish(a, 3)
    publish(b, 4)
    publish(b, 6)
    keys = list(map(page, range(1, 7)))
    req = SimpleNamespace()
    now = time.monotonic()
    reader.defer(req, keys, now, now + 2)
    reader.pending[req._cluster_l2_probe].result(timeout=3)
    assert not reader.defer(req, keys, now, now + 2)
    pins = reader.store.lookup_and_pin_prefix_ex(keys)
    assert len(pins) == 4 and reader.imported == 3
    for n, (_, slot, _, _) in enumerate(pins, 1):
        assert np.all(reader.store.slab[slot].numpy() == n)
        reader.store.unpin_read_slot(slot)
    assert not reader.store.contains_key(page(6))


@pytest.mark.parametrize("target", [0, 2])
def test_flush_during_dma_discards_uncommitted_bytes(cluster, target):
    a, _, reader = cluster
    publish(a, 1)
    reader._reader.after_read = cluster[target].store.invalidate_all
    reader.fetch([page(1)], reader.store.generation, time.monotonic() + 2)
    assert not reader.store.is_key_ready(page(1))
    assert not reader.imported


def test_isolation(cluster):
    a, _, reader = cluster
    publish(a, 1)
    for change in [dict(namespace="different"), dict(secret=secrets.token_bytes(32))]:
        with pytest.raises(EOFError):
            replace(reader.config, **change).probe(a.node, [page(1)])
    reader.layout += 1
    reader.fetch([page(1)], reader.store.generation, time.monotonic() + 2)
    assert not reader.store.contains_key(page(1))


def test_retention_across_ranks_and_compaction(tmp_path):
    from lightllm.common.kv_cache.agent_retention import AgentRetention
    from unit_tests.server.test_wave3_l2_victim_and_dspark_fp4 import _create_index_pair

    a, b = _create_index_pair(tmp_path, num_pages=3)
    leases = AgentRetention(a, ttl=5)

    def add(n):
        slot, gen, *_ = b.reserve_write_slot_info(page(n))
        assert slot is not None
        assert b.finish_write_slot(slot, gen, True)[0]

    try:
        leases.observe("main", 1, [page(1), page(3)], 1)
        leases.observe("child", 1, [page(1), page(2)], 1)
        for n in (1, 2, 3):
            add(n)
        leases.refresh(2)
        leases.observe("child", 3, [], 3)
        leases.observe("child", 2, [page(2)], 3)
        add(4)
        assert not b.is_key_ready(page(2)) and b.is_key_ready(page(3)) and b.is_key_ready(page(1))
        leases.observe("main", 4, [page(4)], 4)
        add(5)
        assert not b.is_key_ready(page(3)) and b.is_key_ready(page(4))
        leases.refresh(10)
        assert not leases.refs
    finally:
        b.close()
        a.close()


def test_only_complete_negative_snapshot_skips_worker_probe(cluster, monkeypatch):
    import asyncio
    from lightllm.server.httpserver_for_pd_master.pd_selector.cluster_cache import ClusterRouter

    router = ClusterRouter(cluster[0].config)
    ids = list(range(24000))
    local = (None, 0, b"key")
    assert asyncio.run(router.lookup(ids, {}, local)) == (local, True)
    assert asyncio.run(router.lookup(ids[:40], {}, local)) == (local, False)
    probe = ClusterConfig.probe

    def partial(self, host, *args):
        if host == cluster[1].node:
            raise TimeoutError()
        return probe(self, host, *args)

    monkeypatch.setattr(ClusterConfig, "probe", partial)
    assert asyncio.run(router.lookup(ids, {}, local)) == (local, False)


def test_remote_cost_can_outweigh_locality(cluster):
    import asyncio
    from lightllm.server.httpserver_for_pd_master.pd_selector.cluster_cache import ClusterRouter
    from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import CacheAwarePolicy, CacheAwareConfig
    from lightllm.utils.kv_cache_utils import compute_token_list_hash

    a, b, _ = cluster
    ids = list(range(24000))
    router = ClusterRouter(a.config)
    keys = router._keys(ids)
    assert [k[0] for k in keys] == compute_token_list_hash(ids, 512)[15::16]
    for key in keys:
        slot, gen, *_ = a.store.reserve_write_slot_info(key)
        a.store.finish_write_slot(slot, gen, True)
    policy = SimpleNamespace(
        config=CacheAwareConfig(), _find_worker_match_info=CacheAwarePolicy._find_worker_match_info
    )
    local = (SimpleNamespace(prefill_node=None), 1, b"key")
    match, miss = asyncio.run(router.lookup(ids, {}, local))
    assert not miss
    workers = [
        SimpleNamespace(
            client_ip_port=f"{w.node}:8000", connection_key=w.node, dispatched_req_num=0, dispatched_prompt_chars=0
        )
        for w in (b, a)
    ]
    assert router.select(match, workers, policy, 24000, 24000)[0] is workers[1]
    workers[1].dispatched_prompt_chars = 1000
    best, info = router.select(match, workers, policy, 24000, 24000)
    assert best is workers[0] and info.estimated_cache_hit_rate == 16384 / 24000
    router.remote_bps = 1
    assert router.select(match, workers, policy, 24000, 24000)[0] is workers[1]


def test_decode_delta_only_accepted_complete_pages(cluster):
    from lightllm.common.kv_cache.decode_delta import DecodeDelta
    from lightllm.utils.kv_cache_utils import compute_token_list_hash

    store = cluster[0].store
    manager = SimpleNamespace(
        store=store,
        layout=SimpleNamespace(bounded_specs=()),
        big_page_tokens=8192,
        backend=SimpleNamespace(args=SimpleNamespace(mtp_step=5)),
        _is_multimodal_req=lambda req: False,
        _copy_ring_to_slab=lambda ring, slot: store.slab[slot].fill_(7),
    )
    delta = DecodeDelta(manager)
    ids = np.arange(16390, dtype=np.int64)
    req = SimpleNamespace(
        cur_kv_len=16386,
        shm_req=SimpleNamespace(input_len=16381, shm_cur_output_len=4, shm_prompt_ids=SimpleNamespace(arr=ids)),
        sampling_param=SimpleNamespace(disable_prompt_cache=False),
        infer_aborted=False,
        pd_task_failed_num=0,
        skip_radix_cache=True,
    )
    packs = [SimpleNamespace(req_obj=req, output_len=i) for i in range(2, 7)]

    def capture(pack, end, stream):
        pack.delta_snapshot = (store.acquire_ring_slot(), end, store.generation)

    delta._snapshot = capture
    delta.capture(packs, None)
    assert [p.output_len for p in packs if hasattr(p, "delta_snapshot")] == [4]
    key = (compute_token_list_hash(ids, 512)[31], 16384)
    for attr in ["cancel", "stale", "early_stop", "ok"]:
        capture(packs[2], 16384, None) if attr != "cancel" else None
        req.infer_aborted = attr == "cancel"
        if attr == "stale":
            store.invalidate_all()
        req.shm_req.shm_cur_output_len = 3 if attr == "early_stop" else 4
        delta.publish(packs[2])
        assert store.is_key_ready(key) == (attr == "ok")
    assert delta.published == 1


def test_elastic_drain_and_last_worker(monkeypatch):
    import asyncio
    from lightllm.server.httpserver_for_pd_master.elastic import ElasticController
    from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import PDSelector
    from lightllm.server.pd_io_struct import PD_Client_Obj, ObjType
    from lightllm.utils.pd_wire_codec import pd_wire_loads

    async def scenario():
        selector = object.__new__(PDSelector)
        selector.selection_lock = asyncio.Lock()
        p, swing, d = [
            PD_Client_Obj(i, str(i), mode, dict(pd_swing=i == 1, pd_role_epoch=2))
            for i, mode in enumerate(["prefill", "prefill", "decode"])
        ]
        m = SimpleNamespace(
            prefill_nodes=[p, swing], decode_nodes=[d], selector=selector, url_to_pd_nodes={swing.connection_key: swing}
        )
        messages = []

        class Socket:
            async def send_bytes(self, payload):
                messages.append(pd_wire_loads(payload))
                m.url_to_pd_nodes.clear()

        swing.sub_connections[1] = Socket()
        swing.role_claims = 1
        d.run_status.total_token_usage_rate = 0.95
        ctl = ElasticController(m)
        now = ctl.last_change + 100
        assert [ctl.choose(now + i) for i in range(3)] == [None, None, swing]
        ctl.drain = 0.01
        await ctl.move(swing)
        assert not messages and selector.prefill_nodes == [p, swing]
        swing.role_claims = 0
        await ctl.move(swing)
        assert selector.prefill_nodes == [p] and messages == [(ObjType.PD_SWITCH_ROLE, "decode", 3)]
        m.prefill_nodes = [swing]
        assert not any(ctl.choose(now + i) for i in range(5))

    asyncio.run(scenario())
