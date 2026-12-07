"""Unit tests for MFlashKV IoLink LBA allocator, CUDA bridge, and MFlashKVDiskBackend.

Runnable with either ``python3 -m unittest`` or ``pytest``.
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import List

import torch

from lightllm.server.multi_level_kv_cache.disk_backends.mflashkv_backend import (
    DiskTaskState,
    MFlashKVDiskBackend,
)
from lightllm.server.multi_level_kv_cache.mflashkv_iolink import (
    BLOCK_BYTES,
    ContextConfig,
    ExtentTransfer,
    IoCode,
    LinkConfig,
    LinkLifecycle,
    NativeCudaIoLinkTransport,
    Operation,
    ReadPolicy,
    StripedLBAAllocator,
    TransportMode,
    align_up_4k,
    blocks_for_bytes,
)

# DeepSeek-V4.1-Flash KV page geometry: 8,192 tokens * 1,800 B/tok = 14,745,600 B = 3,600 * 4 KiB
V41_PAGE_BYTES = 14_745_600
V41_BLOCKS_PER_PAGE = 3_600


def _make_hash128(seed: int) -> int:
    """Generate a deterministic full-width 128-bit positive integer hash."""
    return ((seed * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)) << 64 | (
        (seed * 0x94D049BB133111EB + 0x123456789ABCDEF1) & ((1 << 64) - 1)
    )


class TestStripedLBAAllocator(unittest.TestCase):
    """CPU-only tests for Hash-128 -> striped 4 KiB LBA slab allocator."""

    def test_v41_striping_balance_across_8_16_32_links(self) -> None:
        self.assertEqual(V41_PAGE_BYTES, V41_BLOCKS_PER_PAGE * BLOCK_BYTES)
        self.assertEqual(align_up_4k(V41_PAGE_BYTES), V41_PAGE_BYTES)
        self.assertEqual(blocks_for_bytes(V41_PAGE_BYTES), V41_BLOCKS_PER_PAGE)

        for num_links in (8, 16, 32):
            with self.subTest(num_links=num_links):
                alloc = StripedLBAAllocator(
                    page_bytes=V41_PAGE_BYTES,
                    num_links=num_links,
                    link_block_counts=[V41_BLOCKS_PER_PAGE * 2] * num_links,
                )
                self.assertEqual(alloc.blocks_per_page, V41_BLOCKS_PER_PAGE)
                self.assertEqual(alloc.padding_bytes, 0)

                for i in range(num_links):
                    h = _make_hash128(100 + i)
                    ext, already = alloc.allocate_write(h)
                    self.assertFalse(already)
                    self.assertIsNotNone(ext)
                    assert ext is not None
                    self.assertEqual(ext.total_blocks(), V41_BLOCKS_PER_PAGE)
                    counts = [s.block_count for s in ext.slices]
                    self.assertEqual(len(counts), num_links)
                    # Every single page differs by at most 1 block across all SSD links.
                    self.assertLessEqual(max(counts) - min(counts), 1)
                    covered = sorted(
                        blk for s in ext.slices for off, cnt in s.page_runs for blk in range(off, off + cnt)
                    )
                    self.assertEqual(covered, list(range(V41_BLOCKS_PER_PAGE)))
                    self.assertTrue(alloc.commit_write(h))

                # After num_links pages, slot rotation guarantees PERFECT global balance (variance == 0).
                st = alloc.stats()
                self.assertEqual(st.ready_pages, num_links)
                self.assertEqual(max(st.per_link_allocated_blocks), min(st.per_link_allocated_blocks))
                self.assertEqual(sum(st.per_link_allocated_blocks), num_links * V41_BLOCKS_PER_PAGE)

    def test_fine_grained_stripe_blocks_coverage(self) -> None:
        alloc = StripedLBAAllocator(
            page_bytes=V41_PAGE_BYTES,
            num_links=8,
            link_block_counts=[4096] * 8,
            stripe_blocks=16,  # 64 KiB stripe unit
        )
        ext, already = alloc.allocate_write(_make_hash128(7))
        self.assertFalse(already)
        self.assertIsNotNone(ext)
        assert ext is not None
        covered = sorted(blk for s in ext.slices for off, cnt in s.page_runs for blk in range(off, off + cnt))
        self.assertEqual(covered, list(range(V41_BLOCKS_PER_PAGE)))
        counts = [s.block_count for s in ext.slices]
        self.assertLessEqual(max(counts) - min(counts), 16)

    def test_non_4k_page_alignment(self) -> None:
        alloc = StripedLBAAllocator(page_bytes=10_000, num_links=4, link_block_counts=[64] * 4)
        self.assertEqual(alloc.aligned_bytes, 12_288)
        self.assertEqual(alloc.padding_bytes, 2_288)
        self.assertEqual(alloc.blocks_per_page, 3)
        ext, _ = alloc.allocate_write(_make_hash128(1))
        self.assertIsNotNone(ext)
        assert ext is not None
        self.assertEqual(ext.total_blocks(), 3)
        self.assertEqual(len(ext.slices), 3)

    def test_lru_refcounting_and_two_phase_write(self) -> None:
        alloc = StripedLBAAllocator(
            page_bytes=8192,
            num_links=2,
            link_block_counts=[3] * 2,  # 1 block/link/slot -> capacity 3 pages
        )
        self.assertEqual(alloc.capacity_pages, 3)

        h0, h1, h2, h3 = [_make_hash128(i) for i in range(4)]

        # WRITING page is invisible to query() until commit_write().
        ext0, already = alloc.allocate_write(h0)
        self.assertFalse(already)
        self.assertIsNotNone(ext0)
        self.assertEqual(alloc.query([h0]), [False])
        self.assertIsNone(alloc.acquire_read(h0))
        self.assertTrue(alloc.commit_write(h0))
        self.assertEqual(alloc.query([h0]), [True])

        # Abort releases slot cleanly.
        ext_abort, _ = alloc.allocate_write(h1)
        self.assertIsNotNone(ext_abort)
        self.assertTrue(alloc.abort_write(h1))
        self.assertEqual(alloc.query([h1]), [False])
        self.assertEqual(alloc.stats().free_slots, 2)

        # Fill all 3 slots: LRU order = [h0, h1, h2].
        for h in (h1, h2):
            e, _ = alloc.allocate_write(h)
            self.assertIsNotNone(e)
            self.assertTrue(alloc.commit_write(h))
        self.assertEqual(alloc.stats().free_slots, 0)

        # Pin h0 (oldest) & h1 -> only h2 is unpinned, so allocating h3 MUST evict h2.
        self.assertIsNotNone(alloc.acquire_read(h0))
        self.assertIsNotNone(alloc.acquire_read(h1))

        ext3, already = alloc.allocate_write(h3)
        self.assertFalse(already)
        self.assertIsNotNone(ext3)
        self.assertTrue(alloc.commit_write(h3))
        self.assertEqual(alloc.query([h0, h1, h2, h3]), [True, True, False, True])
        self.assertEqual(alloc.stats().evictions, 1)

        # Pin h3 -> all 3 slots pinned -> new allocation returns (None, False).
        self.assertIsNotNone(alloc.acquire_read(h3))
        ext4, already = alloc.allocate_write(_make_hash128(99))
        self.assertIsNone(ext4)
        self.assertFalse(already)

        # Release all pins -> eviction works again.
        alloc.release(h0)
        alloc.release(h1)
        alloc.release(h3)
        ext4, _ = alloc.allocate_write(_make_hash128(99))
        self.assertIsNotNone(ext4)
        self.assertTrue(alloc.commit_write(_make_hash128(99)))

    def test_concurrent_stress(self) -> None:
        alloc = StripedLBAAllocator(page_bytes=16_384, num_links=4, link_block_counts=[64] * 4)
        errors: List[Exception] = []

        def worker(tid: int) -> None:
            try:
                for step in range(40):
                    h = _make_hash128(tid * 1000 + (step % 25))
                    ext, already = alloc.allocate_write(h)
                    if ext is not None and not already:
                        if step % 7 == 0:
                            alloc.abort_write(h)
                        else:
                            alloc.commit_write(h)
                    r = alloc.acquire_read(h)
                    if r is not None:
                        alloc.release(h)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        st = alloc.stats()
        self.assertEqual(st.pinned_pages, 0)
        self.assertEqual(st.writing_pages, 0)


class TestMFlashKVCudaBridge(unittest.TestCase):
    """GPU tests for the compiled C++/CUDA MFlashKV IoLink bridge."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_graph_replay_split_submit_finish_and_error_handling(self) -> None:
        num_links = 8
        blocks_per_link = 2048  # holds 4 V4.1 pages (4 * 450 = 1800 <= 2048)
        alloc = StripedLBAAllocator(
            page_bytes=V41_PAGE_BYTES,
            num_links=num_links,
            link_block_counts=[blocks_per_link] * num_links,
        )
        links = [LinkConfig(ssd_id=i, block_count=blocks_per_link, queue_depth=256) for i in range(num_links)]
        tr = NativeCudaIoLinkTransport(ContextConfig(gpu=0), links, use_loopback=True)

        try:
            self.assertEqual(tr.abi_version, 6)
            for i in range(num_links):
                self.assertEqual(tr.query_link_state(i), LinkLifecycle.READY)

            src = torch.randint(0, 256, (3, V41_PAGE_BYTES), dtype=torch.uint8, device="cuda")
            dst = torch.zeros_like(src)
            reg_src = tr.register_gpu_tensor(src)
            reg_dst = tr.register_gpu_tensor(dst)
            stream = torch.cuda.Stream()

            # Write 3 distinct V4.1 pages through the SAME captured Write CUDA Graph
            extents = []
            for idx in range(3):
                h = _make_hash128(500 + idx)
                ext, already = alloc.allocate_write(h)
                self.assertFalse(already)
                assert ext is not None
                transfers = [
                    ExtentTransfer(
                        link_idx=s.link_id,
                        start_lba=s.start_lba,
                        block_count=s.block_count,
                        gpu_addr=src.data_ptr() + idx * V41_PAGE_BYTES + s.page_runs[0][0] * BLOCK_BYTES,
                        lkey=reg_src.lkey,
                    )
                    for s in ext.slices
                ]
                ok, errs, code = tr.execute_extents(transfers, Operation.WRITE, stream=stream, use_cuda_graph=True)
                self.assertTrue(ok)
                self.assertEqual(errs, 0)
                self.assertEqual(code, IoCode.SUCCESS)
                alloc.commit_write(h)
                extents.append(ext)

            # Read pages 0 and 1 via CUDA Graph replay (Fused policy)
            for idx in (0, 1):
                transfers = [
                    ExtentTransfer(
                        link_idx=s.link_id,
                        start_lba=s.start_lba,
                        block_count=s.block_count,
                        gpu_addr=dst.data_ptr() + idx * V41_PAGE_BYTES + s.page_runs[0][0] * BLOCK_BYTES,
                        lkey=reg_dst.lkey,
                    )
                    for s in extents[idx].slices
                ]
                ok, errs, code = tr.execute_extents(
                    transfers,
                    Operation.READ,
                    stream=stream,
                    read_policy=ReadPolicy.FUSED,
                    use_cuda_graph=True,
                )
                self.assertTrue(ok)
                self.assertEqual(errs, 0)
                self.assertEqual(code, IoCode.SUCCESS)
                self.assertTrue(torch.equal(src[idx], dst[idx]))

            # Read page 2 via split submit_extents + overlapped GPU work + finish_extents (Pipelined)
            transfers2 = [
                ExtentTransfer(
                    link_idx=s.link_id,
                    start_lba=s.start_lba,
                    block_count=s.block_count,
                    gpu_addr=dst.data_ptr() + 2 * V41_PAGE_BYTES + s.page_runs[0][0] * BLOCK_BYTES,
                    lkey=reg_dst.lkey,
                )
                for s in extents[2].slices
            ]
            tr.submit_extents(transfers2, Operation.READ, stream=stream)
            with torch.cuda.stream(stream):
                dummy = torch.randn((256, 256), device="cuda") @ torch.randn((256, 256), device="cuda")
                self.assertEqual(tuple(dummy.shape), (256, 256))
            ok, errs, code = tr.finish_extents(read_policy=ReadPolicy.PIPELINED, stream=stream)
            self.assertTrue(ok)
            self.assertEqual(errs, 0)
            self.assertEqual(code, IoCode.SUCCESS)
            self.assertTrue(torch.equal(src[2], dst[2]))

            # Out-of-range LBA -> IoCode.NVME_ERROR
            bad_xfer = [
                ExtentTransfer(
                    link_idx=0,
                    start_lba=blocks_per_link + 10,
                    block_count=1,
                    gpu_addr=dst.data_ptr(),
                    lkey=reg_dst.lkey,
                )
            ]
            ok, errs, code = tr.execute_extents(bad_xfer, Operation.READ, stream=stream, use_cuda_graph=False)
            self.assertFalse(ok)
            self.assertEqual(errs, 1)
            self.assertEqual(code, IoCode.NVME_ERROR)

            # Unaligned GPU address -> IoCode.TRANSPORT_ERROR
            unaligned_xfer = [
                ExtentTransfer(
                    link_idx=0,
                    start_lba=0,
                    block_count=1,
                    gpu_addr=dst.data_ptr() + 128,
                    lkey=reg_dst.lkey,
                )
            ]
            ok, errs, code = tr.execute_extents(unaligned_xfer, Operation.READ, stream=stream, use_cuda_graph=False)
            self.assertFalse(ok)
            self.assertEqual(errs, 1)
            self.assertEqual(code, IoCode.TRANSPORT_ERROR)

            st0 = tr.get_link_stats(0)
            self.assertEqual(st0.failures, 2)
            self.assertEqual(st0.fault, 0)
        finally:
            tr.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_multi_wave_partitioning_with_small_plan_capacity(self) -> None:
        """Verify batches larger than max_requests_per_link partition cleanly across CUDA Graph waves."""
        num_links = 8
        blocks_per_link = 1024
        alloc = StripedLBAAllocator(
            page_bytes=V41_PAGE_BYTES,
            num_links=num_links,
            link_block_counts=[blocks_per_link] * num_links,
        )
        links = [LinkConfig(ssd_id=i, block_count=blocks_per_link, queue_depth=256) for i in range(num_links)]
        # Each V4.1 page needs 450 blocks/link > max_requests_per_link=200 -> 3 waves per link!
        tr = NativeCudaIoLinkTransport(
            ContextConfig(gpu=0),
            links,
            use_loopback=True,
            max_requests_per_link=200,
            max_extents=16,
        )
        try:
            src = torch.randint(0, 256, (1, V41_PAGE_BYTES), dtype=torch.uint8, device="cuda")
            dst = torch.zeros_like(src)
            reg_src = tr.register_gpu_tensor(src)
            reg_dst = tr.register_gpu_tensor(dst)
            ext, _ = alloc.allocate_write(_make_hash128(777))
            assert ext is not None

            w_xfers = [
                ExtentTransfer(
                    link_idx=s.link_id,
                    start_lba=s.start_lba,
                    block_count=s.block_count,
                    gpu_addr=src.data_ptr() + s.page_runs[0][0] * BLOCK_BYTES,
                    lkey=reg_src.lkey,
                )
                for s in ext.slices
            ]
            ok, errs, code = tr.execute_extents(w_xfers, Operation.WRITE, use_cuda_graph=True)
            self.assertTrue(ok)
            self.assertEqual(errs, 0)
            self.assertEqual(code, IoCode.SUCCESS)

            r_xfers = [
                ExtentTransfer(
                    link_idx=s.link_id,
                    start_lba=s.start_lba,
                    block_count=s.block_count,
                    gpu_addr=dst.data_ptr() + s.page_runs[0][0] * BLOCK_BYTES,
                    lkey=reg_dst.lkey,
                )
                for s in ext.slices
            ]
            ok, errs, code = tr.execute_extents(r_xfers, Operation.READ, use_cuda_graph=True)
            self.assertTrue(ok)
            self.assertEqual(errs, 0)
            self.assertEqual(code, IoCode.SUCCESS)
            self.assertTrue(torch.equal(src, dst))
            # 450 blocks split into 200+200+50 = 3 batches per op * 2 ops = 6 batches
            self.assertEqual(tr.get_link_stats(0).batches, 6)
            self.assertEqual(tr.get_link_stats(0).nvme_submitted, 900)
        finally:
            tr.close()


class TestMFlashKVDiskBackend(unittest.TestCase):
    """End-to-end tests for MFlashKVDiskBackend matching BaseDiskCacheBackend + GPU-direct fast path."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_cuda_loopback_v41_gpu_direct_and_cpu_interop(self) -> None:
        num_pages = 4
        cpu_pool = torch.zeros((num_pages, V41_PAGE_BYTES), dtype=torch.uint8)
        backend = MFlashKVDiskBackend(
            kvcache_tensor=cpu_pool,
            storage_size=8 * V41_PAGE_BYTES,
            cache_dirs=[],
            num_workers=4,
            transport_mode=TransportMode.CUDA_LOOPBACK,
            num_links=8,
            gpu=0,
            use_cuda_graph=True,
        )
        try:
            self.assertEqual(backend.pages_per_block, 1)
            self.assertEqual(backend._n, 1)
            self.assertTrue(backend.supports_gpu_direct)
            self.assertEqual(backend.active_threads("r"), 0)
            self.assertEqual(backend.active_threads("w"), 0)

            hashes = [_make_hash128(1000 + i) for i in range(num_pages)]
            self.assertEqual(backend.query(hashes), [False] * num_pages)

            # 1) Persist 4 V4.1 pages directly from GPU HBM (zero-copy 4 KiB aligned path)
            gpu_src = torch.randint(0, 256, (num_pages, V41_PAGE_BYTES), dtype=torch.uint8, device="cuda")
            gpu_dst = torch.zeros_like(gpu_src)
            self.assertTrue(backend.persist_pages_from_gpu(hashes, gpu_src, [0, 1, 2, 3]))
            self.assertEqual(backend.query(hashes), [True] * num_pages)

            # 2) Reload directly into GPU HBM in permuted page order (zero-copy fast path)
            self.assertTrue(backend.load_pages_to_gpu(hashes, gpu_dst, [3, 2, 1, 0]))
            for i in range(num_pages):
                self.assertTrue(torch.equal(gpu_src[i], gpu_dst[num_pages - 1 - i]))

            # 3) Cross-path interop: read GPU-persisted pages via BaseDiskCacheBackend CPU path
            cpu_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
            self.assertTrue(backend.read_pages(hashes, cpu_idx, timeout=30.0))
            self.assertTrue(torch.equal(cpu_pool, gpu_src.cpu()))

            # 4) Miss on load_pages_to_gpu returns False cleanly and releases read pins
            self.assertFalse(backend.load_pages_to_gpu([hashes[0], _make_hash128(99999)], gpu_dst, [0, 1]))
            self.assertEqual(backend.get_allocator_stats().pinned_pages, 0)

            # 5) Split submit/finish GPU-direct reload
            gpu_split_dst = torch.zeros_like(gpu_src)
            s = torch.cuda.Stream()
            self.assertTrue(backend.submit_load_pages_to_gpu(hashes[:2], gpu_split_dst, [0, 1], stream=s))
            self.assertTrue(backend.finish_load_pages_to_gpu(stream=s, read_policy=ReadPolicy.PIPELINED))
            self.assertTrue(torch.equal(gpu_src[:2], gpu_split_dst[:2]))

            # 6) Duplicate write populates page_already_list immediately
            dup_task = backend.create(hashes[:2], torch.tensor([0, 1], dtype=torch.int32), mode="w")
            self.assertEqual(dup_task.page_already_list, [0, 1])
            self.assertTrue(dup_task.wait(timeout=5.0, for_data_safe=True))
            self.assertEqual(dup_task.state(), [DiskTaskState.FINISHED, DiskTaskState.FINISHED])

            # 7) Zero idle active threads
            self.assertEqual(backend.active_threads("r"), 0)
            self.assertEqual(backend.active_threads("w"), 0)
        finally:
            backend.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_non_4k_page_padding_gpu_and_cpu(self) -> None:
        page_bytes = 10_000  # Pads to 12,288 = 3 x 4 KiB blocks
        cpu_pool = torch.randint(0, 256, (4, page_bytes), dtype=torch.uint8)
        backend = MFlashKVDiskBackend(
            kvcache_tensor=cpu_pool,
            storage_size=16 * align_up_4k(page_bytes),
            cache_dirs=[],
            transport_mode=TransportMode.CUDA_LOOPBACK,
            num_links=4,
            gpu=0,
        )
        try:
            self.assertEqual(backend.aligned_page_bytes, 12_288)
            self.assertEqual(backend.blocks_per_page, 3)

            h_cpu = [_make_hash128(2000), _make_hash128(2001)]
            task = backend.write_pages(h_cpu, torch.tensor([0, 1], dtype=torch.int32), timeout=10.0)
            self.assertTrue(task.data_safe())
            self.assertEqual(task.state(), [DiskTaskState.FINISHED, DiskTaskState.FINISHED])

            cpu_pool[2:].zero_()
            self.assertTrue(backend.read_pages(h_cpu, torch.tensor([2, 3], dtype=torch.int32), timeout=10.0))
            self.assertTrue(torch.equal(cpu_pool[0], cpu_pool[2]))
            self.assertTrue(torch.equal(cpu_pool[1], cpu_pool[3]))

            # Load CPU-written non-4K pages directly to GPU (uses GPU-side 4K pad staging)
            gpu_dst = torch.zeros((2, page_bytes), dtype=torch.uint8, device="cuda")
            self.assertTrue(backend.load_pages_to_gpu(h_cpu, gpu_dst, [0, 1]))
            self.assertTrue(torch.equal(gpu_dst.cpu(), cpu_pool[:2]))

            # Persist non-4K GPU pages and reload directly to GPU
            h_gpu = [_make_hash128(2002), _make_hash128(2003)]
            gpu_src = torch.randint(0, 256, (2, page_bytes), dtype=torch.uint8, device="cuda")
            self.assertTrue(backend.persist_pages_from_gpu(h_gpu, gpu_src, [0, 1]))
            gpu_dst.zero_()
            self.assertTrue(backend.load_pages_to_gpu(h_gpu, gpu_dst, [0, 1]))
            self.assertTrue(torch.equal(gpu_src, gpu_dst))
        finally:
            backend.close()

    def test_file_loopback_persistence_start_pos_and_lru_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            dirs = [str(tmp_path / f"ssd_{i}") for i in range(4)]
            page_bytes = 65_536  # 16 x 4 KiB blocks -> 4 blocks/link across 4 SSD files
            cpu_pool = torch.randint(0, 256, (6, page_bytes), dtype=torch.uint8)
            hashes = [_make_hash128(3000 + i) for i in range(6)]

            # Capacity of 4 pages -> writing 6 pages triggers 2 LRU evictions
            backend1 = MFlashKVDiskBackend(
                kvcache_tensor=cpu_pool,
                storage_size=4 * page_bytes,
                cache_dirs=dirs,
                num_workers=4,
                transport_mode=TransportMode.FILE_LOOPBACK,
            )
            try:
                t1 = backend1.write_pages(hashes[:4], torch.tensor([0, 1, 2, 3], dtype=torch.int32), timeout=10.0)
                self.assertTrue(t1.data_safe())
                self.assertEqual(backend1.query(hashes[:4]), [True] * 4)

                # Write 2 more pages -> evicts hashes[0], hashes[1]
                t2 = backend1.write_pages(hashes[4:], torch.tensor([4, 5], dtype=torch.int32), timeout=10.0)
                self.assertTrue(t2.data_safe())
                self.assertEqual(backend1.query(hashes), [False, False, True, True, True, True])
                self.assertEqual(backend1.get_allocator_stats().evictions, 2)

                for i, d in enumerate(dirs):
                    self.assertTrue((Path(d) / f"mflashkv_ssd_link_{i}.blk").exists())
            finally:
                backend1.close()

            # Reopen fresh backend from same dirs -> metadata + striped blocks survive restart
            cpu_pool2 = torch.zeros_like(cpu_pool)
            backend2 = MFlashKVDiskBackend(
                kvcache_tensor=cpu_pool2,
                storage_size=4 * page_bytes,
                cache_dirs=dirs,
                num_workers=4,
                transport_mode=TransportMode.FILE_LOOPBACK,
            )
            try:
                self.assertEqual(backend2.query(hashes), [False, False, True, True, True, True])
                # Exercise start_pos=2 reading hashes[2:] into cpu_pool2[2:]
                self.assertTrue(
                    backend2.read_pages(
                        hashes, torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32), start_pos=2, timeout=10.0
                    )
                )
                self.assertTrue(torch.equal(cpu_pool2[2:], cpu_pool[2:]))
                self.assertTrue(torch.all(cpu_pool2[:2] == 0))

                if torch.cuda.is_available():
                    gpu_dst = torch.zeros((4, page_bytes), dtype=torch.uint8, device="cuda")
                    self.assertTrue(backend2.load_pages_to_gpu(hashes[2:], gpu_dst, [0, 1, 2, 3]))
                    self.assertTrue(torch.equal(gpu_dst.cpu(), cpu_pool[2:]))
            finally:
                backend2.close()

    def test_factory_contract_auto_mode_abort_and_zero_idle_cpu(self) -> None:
        """Verify exact BaseDiskCacheBackend factory constructor contract, abort(), and zero idle CPU."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dirs = [str(Path(tmpdir) / f"d{i}") for i in range(2)]
            page_bytes = 32_768
            cpu_pool = torch.randint(0, 256, (4, page_bytes), dtype=torch.uint8)
            # Invoke with ONLY the exact factory positional/keyword args from disk_backends/__init__.py
            backend = MFlashKVDiskBackend(
                kvcache_tensor=cpu_pool,
                storage_size=8 * page_bytes,
                cache_dirs=dirs,
                num_workers=4,
            )
            try:
                self.assertEqual(backend.transport.mode, TransportMode.FILE_LOOPBACK)
                self.assertTrue(backend.supports_gpu_direct)
                self.assertEqual(backend.pages_per_block, 1)

                # Verify idle CPU consumption is near-zero (sleeping workers, no busy polling)
                t_cpu0 = time.process_time()
                time.sleep(0.25)
                t_cpu_delta = time.process_time() - t_cpu0
                self.assertLess(t_cpu_delta / 0.25, 0.05)

                # Verify abort() on a task completes cleanly without leaving refcount/writing leaks
                hashes = [_make_hash128(4100 + i) for i in range(2)]
                task = backend.create(hashes, torch.tensor([0, 1], dtype=torch.int32), mode="w")
                backend.abort(task)
                self.assertTrue(task.wait(timeout=5.0, for_data_safe=True))
                st = backend.get_allocator_stats()
                self.assertEqual(st.writing_pages, 0)
                self.assertEqual(st.pinned_pages, 0)
                self.assertEqual(backend.active_threads("w"), 0)
            finally:
                backend.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_v41_direct_gpu_vs_cpu_bounce_throughput_benchmark(self) -> None:
        """Benchmark 128K-token DeepSeek-V4.1-Flash prefix reload (16 pages = 225 MiB = 57,600 x 4 KiB blocks)."""
        num_pages = 16  # 16 * 8,192 = 131,072 tokens = 225.0 MiB
        total_gib = (num_pages * V41_PAGE_BYTES) / (1024**3)

        cpu_pool = torch.empty((num_pages, V41_PAGE_BYTES), dtype=torch.uint8, pin_memory=True)
        gpu_pool = torch.randint(0, 256, (num_pages, V41_PAGE_BYTES), dtype=torch.uint8, device="cuda")
        gpu_dst = torch.zeros_like(gpu_pool)
        hashes = [_make_hash128(9000 + i) for i in range(num_pages)]
        page_idxs = list(range(num_pages))
        cpu_indexer = torch.tensor(page_idxs, dtype=torch.int32)

        backend = MFlashKVDiskBackend(
            kvcache_tensor=cpu_pool,
            storage_size=(num_pages + 4) * V41_PAGE_BYTES,
            cache_dirs=[],
            num_workers=4,
            transport_mode=TransportMode.CUDA_LOOPBACK,
            num_links=8,
            gpu=0,
            use_cuda_graph=True,
        )
        try:
            self.assertTrue(backend.persist_pages_from_gpu(hashes, gpu_pool, page_idxs))

            # Warm up CUDA Graph capture & verify bit-exactness
            self.assertTrue(backend.load_pages_to_gpu(hashes, gpu_dst, page_idxs))
            self.assertTrue(backend.read_pages(hashes, cpu_indexer, timeout=30.0))
            self.assertTrue(torch.equal(gpu_pool, gpu_dst))
            self.assertTrue(torch.equal(gpu_pool.cpu(), cpu_pool))

            iters = 10
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                self.assertTrue(backend.load_pages_to_gpu(hashes, gpu_dst, page_idxs))
            torch.cuda.synchronize()
            gpu_direct_s = (time.perf_counter() - t0) / iters
            gpu_direct_gibs = total_gib / gpu_direct_s

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                self.assertTrue(backend.read_pages(hashes, cpu_indexer, timeout=30.0))
                gpu_dst.copy_(cpu_pool, non_blocking=False)
            torch.cuda.synchronize()
            cpu_bounce_s = (time.perf_counter() - t0) / iters
            cpu_bounce_gibs = total_gib / cpu_bounce_s

            print(
                f"\n[V4.1 128K Prefix Reload Benchmark (16 pages = 225 MiB, 8 IoLinks, GPU 4)]\n"
                f"  Zero-Copy GPU-Direct (CUDA Graph): {gpu_direct_s * 1000:.2f} ms ({gpu_direct_gibs:.2f} GiB/s)\n"
                f"  CPU-Bounce (Storage->DRAM->GPU)  : {cpu_bounce_s * 1000:.2f} ms ({cpu_bounce_gibs:.2f} GiB/s)\n"
                f"  Speedup                          : {cpu_bounce_s / gpu_direct_s:.2f}x",
                flush=True,
            )
            self.assertGreater(gpu_direct_gibs, cpu_bounce_gibs)
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
