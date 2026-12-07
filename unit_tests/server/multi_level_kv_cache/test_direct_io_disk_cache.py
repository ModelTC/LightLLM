from dataclasses import asdict
import json
import os
import threading
import time
from typing import List

import pytest
import torch

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.multi_level_kv_cache.disk_backends import (
    BaseDiskCacheBackend,
    DirectIoDiskCacheBackend,
    DiskTaskState,
    LightMemDiskCacheBackend,
    create_disk_cache_backend,
    parse_disk_cache_dirs,
)
from lightllm.server.multi_level_kv_cache.disk_cache_worker import DiskCacheWorker
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


def _make_pattern_pages(num_pages: int, page_bytes: int, seed: int = 42) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 256, (num_pages, page_bytes), dtype=torch.uint8, generator=g).contiguous()


def test_start_args_and_cli_disk_cache_options():
    parser = make_argument_parser()
    parsed = parser.parse_args([])
    defaults = StartArgs()

    assert parsed.disk_cache_backend == defaults.disk_cache_backend == "direct_io"
    assert parsed.disk_cache_num_workers == defaults.disk_cache_num_workers is None
    assert parsed.disk_cache_dirs == defaults.disk_cache_dirs is None
    assert parsed.disk_cache_num_shards == defaults.disk_cache_num_shards is None

    cli_action = next(a for a in parser._actions if a.dest == "disk_cache_backend")
    assert set(cli_action.choices) == set(StartArgs.__dataclass_fields__["disk_cache_backend"].metadata["choices"])

    parsed_custom = parser.parse_args(
        [
            "--enable_disk_cache",
            "--disk_cache_backend",
            "lightmem",
            "--disk_cache_num_workers",
            "12",
            "--disk_cache_dirs",
            "/tmp/d1,/tmp/d2",
            "--disk_cache_num_shards",
            "16",
        ]
    )
    assert parsed_custom.disk_cache_backend == "lightmem"
    assert parsed_custom.disk_cache_num_workers == 12
    assert parsed_custom.disk_cache_dirs == "/tmp/d1,/tmp/d2"
    assert parsed_custom.disk_cache_num_shards == 16
    assert parse_disk_cache_dirs(disk_cache_dirs=parsed_custom.disk_cache_dirs) == ["/tmp/d1", "/tmp/d2"]


@pytest.mark.parametrize("page_bytes", [4096, 16384, 1500, 6000])
def test_direct_io_crud_aligned_and_unaligned(tmp_path, page_bytes: int):
    num_pages = 8
    tensor = _make_pattern_pages(num_pages, page_bytes, seed=100 + page_bytes)
    expected = tensor.clone()

    # Include large 128-bit hash values
    hashes = [(1 << 127) + (i * 0x9E3779B97F4A7C15) + i for i in range(num_pages)]
    indexer = torch.arange(num_pages, dtype=torch.int32)

    with DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=4 * 1024 * 1024,
        cache_dirs=[str(tmp_path / "cache")],
        num_workers=4,
    ) as backend:
        assert isinstance(backend, BaseDiskCacheBackend)
        assert backend.pages_per_block == 1
        assert backend._n == 1
        assert backend.query(hashes) == [False] * num_pages

        # Write all pages
        w_task = backend.write_pages(hashes, indexer, timeout=10.0)
        assert w_task.data_safe()
        assert w_task.ready()
        assert w_task.page_already_list == []
        assert all(s == DiskTaskState.FINISHED for s in w_task.state())
        assert backend.query(hashes) == [True] * num_pages

        # Duplicate write returns all pages in page_already_list immediately
        dup_task = backend.create(hashes, indexer, mode="w")
        assert dup_task.ready()
        assert dup_task.data_safe()
        assert sorted(dup_task.page_already_list) == list(range(num_pages))

        # Corrupt tensor in memory and restore from disk
        tensor.fill_(0xAA)
        assert backend.read_pages(hashes, indexer, timeout=10.0)
        assert torch.equal(tensor, expected)

        # Partial read using start_pos
        tensor[4:].fill_(0x55)
        assert backend.read_pages(hashes, indexer, start_pos=4, timeout=10.0)
        assert torch.equal(tensor, expected)

        assert backend.active_threads("r") == 0
        assert backend.active_threads("w") == 0


def test_direct_io_multi_dir_striping(tmp_path):
    dirs = [str(tmp_path / f"ssd{i}") for i in range(3)]
    num_pages = 12
    page_bytes = 8192
    tensor = _make_pattern_pages(num_pages, page_bytes, seed=7)
    expected = tensor.clone()
    hashes = [1000 + i for i in range(num_pages)]
    indexer = torch.arange(num_pages, dtype=torch.int32)

    with DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=num_pages * page_bytes * 2,
        cache_dirs=dirs,
        num_workers=6,
        num_shards=6,
    ) as backend:
        assert backend.num_shards == 6
        assert backend.cache_dirs == dirs

        w_task = backend.write_pages(hashes, indexer, timeout=10.0)
        assert all(s == DiskTaskState.FINISHED for s in w_task.state())

        # Verify shard files exist in every stripe directory
        for d in dirs:
            files = list((tmp_path / os.path.basename(d)).glob("cache_file_*"))
            assert len(files) == 2

        # Verify keys were distributed across all 3 directories
        used_dirs = {backend._shards[entry.shard_id].directory for entry in backend._index.values()}
        assert used_dirs == set(dirs)

        tensor.zero_()
        assert backend.read_pages(hashes, indexer, timeout=10.0)
        assert torch.equal(tensor, expected)


def test_direct_io_lru_eviction(tmp_path):
    page_bytes = 4096
    num_pages = 8
    tensor = _make_pattern_pages(num_pages, page_bytes, seed=19)
    expected = tensor.clone()
    hashes = [500 + i for i in range(num_pages)]

    # Exact capacity for 4 slots
    with DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=4 * page_bytes,
        cache_dirs=[str(tmp_path / "lru")],
        num_workers=2,
        num_shards=2,
    ) as backend:
        assert backend.total_slots == 4

        # Insert 0, 1, 2, 3 one-by-one so LRU order is strictly 0 < 1 < 2 < 3
        for i in range(4):
            t = backend.write_pages([hashes[i]], torch.tensor([i], dtype=torch.int32), timeout=10.0)
            assert all(s == DiskTaskState.FINISHED for s in t.state())
        assert backend.query(hashes[:4]) == [True, True, True, True]

        # Read hash 0 so it becomes MRU; now LRU order is 1 < 2 < 3 < 0
        tensor[0].zero_()
        assert backend.read_pages([hashes[0]], torch.tensor([0], dtype=torch.int32), timeout=10.0)
        assert torch.equal(tensor[0], expected[0])

        # Write hash 4 -> must evict hash 1, keeping 0, 2, 3, 4
        t4 = backend.write_pages([hashes[4]], torch.tensor([4], dtype=torch.int32), timeout=10.0)
        assert all(s == DiskTaskState.FINISHED for s in t4.state())
        assert backend.query(hashes[:5]) == [True, False, True, True, True]

        # Verify surviving pages match exact bytes
        tensor[0].zero_()
        tensor[4].zero_()
        assert backend.read_pages([hashes[0], hashes[4]], torch.tensor([0, 4], dtype=torch.int32), timeout=10.0)
        assert torch.equal(tensor[0], expected[0])
        assert torch.equal(tensor[4], expected[4])


def test_direct_io_pages_per_block_gt_1(tmp_path):
    page_bytes = 4096
    num_pages = 7  # 2 full blocks of 3 + 1 partial trailing block of 1
    tensor = _make_pattern_pages(num_pages, page_bytes, seed=31)
    expected = tensor.clone()
    hashes = [100 + i for i in range(num_pages)]
    indexer = torch.arange(num_pages, dtype=torch.int32)

    with DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=4 * 1024 * 1024,
        cache_dirs=[str(tmp_path / "blk3")],
        num_workers=2,
        pages_per_block=3,
    ) as backend:
        assert backend.pages_per_block == 3
        assert backend._n == 3
        assert backend.query(hashes) == [False, False, False]

        w_task = backend.write_pages(hashes, indexer, timeout=10.0)
        assert all(s == DiskTaskState.FINISHED for s in w_task.state())
        assert backend.query(hashes) == [True, True, True]

        # Non-contiguous page indices gather/scatter test
        rev_indexer = torch.tensor(list(reversed(range(num_pages))), dtype=torch.int32)
        tensor.zero_()
        assert backend.read_pages(hashes, rev_indexer, timeout=10.0)
        for i in range(num_pages):
            assert torch.equal(tensor[num_pages - 1 - i], expected[i])


def test_direct_io_concurrent_rw_and_eviction_safety(tmp_path):
    """Hammer concurrent readers and writers under heavy LRU eviction; verify zero torn reads."""
    page_bytes = 8192
    num_keys = 32
    # Reserve first 32 rows as canonical write sources, next 32 rows as per-reader destinations
    tensor = torch.zeros((num_keys * 2, page_bytes), dtype=torch.uint8).contiguous()
    for k in range(num_keys):
        # Distinct deterministic pattern per key
        tensor[k].fill_((k * 7 + 13) % 256)
        tensor[k, :8] = torch.tensor([(k >> b) & 0xFF for b in range(8)], dtype=torch.uint8)
    expected = tensor[:num_keys].clone()
    hashes = [9000 + k for k in range(num_keys)]

    # Tight cache (only 8 slots for 32 keys -> constant eviction!)
    with DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=8 * page_bytes,
        cache_dirs=[str(tmp_path / "stress0"), str(tmp_path / "stress1")],
        num_workers=8,
        num_shards=4,
    ) as backend:
        errors: List[str] = []
        stop = threading.Event()

        def writer_fn(tid: int):
            try:
                for step in range(40):
                    k = (tid * 7 + step) % num_keys
                    t = backend.write_pages([hashes[k]], torch.tensor([k], dtype=torch.int32), timeout=10.0)
                    assert t.ready()
            except Exception as e:
                errors.append(f"writer-{tid}: {e!r}")

        def reader_fn(tid: int):
            try:
                dst_page = num_keys + tid
                for step in range(80):
                    k = (tid * 5 + step) % num_keys
                    tensor[dst_page].fill_(0xFF)
                    task = backend.create([hashes[k]], torch.tensor([dst_page], dtype=torch.int32), mode="r")
                    assert task.wait(timeout=10.0)
                    st = task.state()[0]
                    if st == DiskTaskState.FINISHED:
                        if not torch.equal(tensor[dst_page], expected[k]):
                            errors.append(f"reader-{tid} CORRUPT DATA for key {k}")
                            stop.set()
                            return
                    else:
                        assert st == DiskTaskState.ABORTED
            except Exception as e:
                errors.append(f"reader-{tid}: {e!r}")

        threads = [threading.Thread(target=writer_fn, args=(i,)) for i in range(4)]
        threads += [threading.Thread(target=reader_fn, args=(i,)) for i in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30.0)

        assert not errors, f"Concurrency errors: {errors}"
        assert backend.active_threads("r") == 0
        assert backend.active_threads("w") == 0


def test_direct_io_abort_and_close_safety(tmp_path):
    page_bytes = 65536
    num_pages = 32
    tensor = _make_pattern_pages(num_pages, page_bytes, seed=99)
    hashes = [7000 + i for i in range(num_pages)]
    indexer = torch.arange(num_pages, dtype=torch.int32)

    backend = DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=num_pages * page_bytes * 2,
        cache_dirs=[str(tmp_path / "abort")],
        num_workers=2,
        num_shards=2,
    )
    # Submit write batch and immediately abort
    w_task = backend.create(hashes, indexer, mode="w")
    backend.abort(w_task)
    assert w_task.ready()
    assert w_task.data_safe()
    assert any(s in (DiskTaskState.FINISHED, DiskTaskState.ABORTED) for s in w_task.state())
    assert backend.active_threads("w") == 0

    # Backend remains healthy after abort
    single_hash = [888888]
    single_idx = torch.tensor([0], dtype=torch.int32)
    t_ok = backend.write_pages(single_hash, single_idx, timeout=10.0)
    assert all(s == DiskTaskState.FINISHED for s in t_ok.state())
    expected0 = tensor[0].clone()
    tensor[0].zero_()
    assert backend.read_pages(single_hash, single_idx, timeout=10.0)
    assert torch.equal(tensor[0], expected0)

    # Idempotent close + post-close guard
    backend.close()
    backend.close()
    with pytest.raises(RuntimeError):
        backend.create(single_hash, single_idx, mode="r")


def test_direct_io_zero_idle_cpu(tmp_path):
    """Verify idle DirectIoDiskCacheBackend consumes <= 0.05 CPU cores (no busy polling)."""
    tensor = torch.zeros((4, 4096), dtype=torch.uint8).contiguous()
    with DirectIoDiskCacheBackend(
        kvcache_tensor=tensor,
        storage_size=1024 * 1024,
        cache_dirs=[str(tmp_path / "idle")],
        num_workers=8,
    ) as backend:
        # Warm up thread startup
        time.sleep(0.1)
        t0_wall = time.monotonic()
        t0_cpu = time.process_time()
        time.sleep(1.0)
        dt_wall = time.monotonic() - t0_wall
        dt_cpu = time.process_time() - t0_cpu
        idle_cores = dt_cpu / dt_wall
        assert idle_cores <= 0.05, f"Expected <=0.05 idle CPU cores, measured {idle_cores:.4f}"
        assert backend.active_threads("r") == 0
        assert backend.active_threads("w") == 0


def test_disk_cache_worker_integration_with_direct_io(cpu_cache_factory, tmp_path, monkeypatch):
    client = cpu_cache_factory(CpuKVCacheMeta(4, 4096))
    pages, _ = client.allocate_pages([111, 222, 333], False)
    for idx in pages:
        client.cpu_kv_cache_tensor[idx].fill_(idx + 17)
    client.update_pages_status_to_ready(pages, disk_offload_enable=True, token_num_in_page_list=768)
    expected = client.cpu_kv_cache_tensor[pages].clone()

    d1 = str(tmp_path / "stripe1")
    d2 = str(tmp_path / "stripe2")
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(
            asdict(
                StartArgs(
                    enable_cpu_cache=True,
                    enable_disk_cache=True,
                    disk_cache_backend="direct_io",
                    disk_cache_num_workers=4,
                    disk_cache_dirs=f"{d1},{d2}",
                )
            )
        ),
    )

    worker = DiskCacheWorker(
        disk_cache_storage_size=0.0625,
        cpu_cache_client=client,
        disk_cache_dir=None,
    )
    try:
        assert isinstance(worker.service, DirectIoDiskCacheBackend)
        assert worker.service.cache_dirs == [d1, d2]

        for payloads in worker._gather_offload_payloads():
            worker._persist_pages_to_disk(payloads)

        assert worker.query_loadable_pages([111, 222, 333], start_pos=0) == 3
        assert worker.query_loadable_pages([111, 222, 999], start_pos=0) == 2
        assert worker.query_loadable_pages([999, 222, 333], start_pos=1) == 2

        # Overwrite CPU buffer and reload from disk
        client.cpu_kv_cache_tensor.fill_(0x5A)
        assert worker.load_pages([111, 222, 333], pages, start_pos=0)
        assert torch.equal(client.cpu_kv_cache_tensor[pages], expected)

        # Verify background run() thread stops cleanly
        bg = threading.Thread(target=worker.run, daemon=True)
        bg.start()
        time.sleep(0.15)
        worker.stop()
        bg.join(timeout=2.0)
        assert not bg.is_alive()
    finally:
        worker.close()


def test_factory_unknown_backend_and_lightmem_optional(tmp_path):
    tensor = torch.zeros((4, 4096), dtype=torch.uint8).contiguous()
    with pytest.raises(ValueError, match="Unknown disk cache backend"):
        create_disk_cache_backend(
            backend="nonexistent_backend",
            kvcache_tensor=tensor,
            storage_size=1024 * 1024,
            cache_dirs=[str(tmp_path / "x")],
        )

    pytest.importorskip("light_mem")
    tensor.random_(0, 256)
    expected = tensor.clone()
    hashes = [11, 22, 33, 44]
    indexer = torch.arange(4, dtype=torch.int32)
    with create_disk_cache_backend(
        backend="lightmem",
        kvcache_tensor=tensor,
        storage_size=16 * 1024 * 1024,
        cache_dirs=[str(tmp_path / "lm")],
        num_workers=2,
        num_shards=1,
    ) as lm_backend:
        assert isinstance(lm_backend, LightMemDiskCacheBackend)
        w_task = lm_backend.write_pages(hashes, indexer, timeout=10.0, wait_for_data_safe=False)
        assert w_task.ready()
        assert all(lm_backend.query(hashes))
        tensor.zero_()
        assert lm_backend.read_pages(hashes, indexer, timeout=10.0)
        assert torch.equal(tensor, expected)
