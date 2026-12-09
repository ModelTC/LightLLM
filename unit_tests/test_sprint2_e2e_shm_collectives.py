"""Unit & 8-process x 10,000-iteration stress tests for lightllm.distributed.shm_collectives."""

import multiprocessing as mp
import time
import uuid

import numpy as np
import pytest
import torch

from lightllm.distributed.shm_collectives import ShmNodeCollective


def test_shm_collective_world_size_1_and_validation():
    name = f"u1_{uuid.uuid4().hex[:10]}"
    with ShmNodeCollective(name=name, rank=0, world_size=1, max_elems=8) as coll:
        coll.barrier()
        assert coll.epoch == 1
        np.testing.assert_array_equal(coll.all_reduce_int64([3, -4, 5], op="sum"), np.array([3, -4, 5]))
        np.testing.assert_array_equal(coll.all_gather_int64([7, 8]), np.array([[7, 8]]))
        np.testing.assert_array_equal(coll.broadcast_int64([9, 10], src=0), np.array([9, 10]))

        t = torch.tensor([1, 2, 3], dtype=torch.int64)
        coll.all_reduce_tensor(t, op="max")
        assert t.tolist() == [1, 2, 3]
        coll.broadcast_tensor(t, src=0)
        assert t.tolist() == [1, 2, 3]
        out_list = [torch.zeros(3, dtype=torch.int64)]
        coll.all_gather_tensor(out_list, t)
        assert out_list[0].tolist() == [1, 2, 3]

        epoch_before = coll.epoch
        with pytest.raises(ValueError):
            coll.all_reduce_int64([1] * 9, op="sum")
        with pytest.raises(ValueError):
            coll.all_reduce_int64([1], op="invalid_op")
        with pytest.raises(ValueError):
            coll.broadcast_int64([1], src=1)
        # Failed validation must never advance or desynchronize the epoch counter.
        assert coll.epoch == epoch_before

        # Read-only out buffer must fail upfront before publishing.
        ro = np.zeros(2, dtype=np.int64)
        ro.setflags(write=False)
        with pytest.raises(ValueError, match="writeable"):
            coll.all_reduce_int64([1, 2], op="sum", out=ro)
        assert coll.epoch == epoch_before


def test_shm_collective_poisons_on_timeout_and_closes_cleanly_on_header_mismatch(tmp_path):
    name = f"poison_{uuid.uuid4().hex[:10]}"
    c0 = ShmNodeCollective(
        name=name,
        rank=0,
        world_size=2,
        max_elems=8,
        create=True,
        default_timeout_sec=0.05,
        spin_iters=10,
        shm_dir=str(tmp_path),
    )
    try:
        # Shape mismatch on follower must raise RuntimeError cleanly (never BufferError on mmap.close).
        with pytest.raises(RuntimeError, match="shape mismatch"):
            ShmNodeCollective(
                name=name,
                rank=1,
                world_size=2,
                max_elems=4,
                create=False,
                attach_timeout_sec=1.0,
                shm_dir=str(tmp_path),
            )
        # Timeout poisons the collective (both locally and in shared SHM header) so
        # neither rank 0 nor a late peer rank 1 can silently succeed or reuse the epoch.
        c1 = ShmNodeCollective(
            name=name,
            rank=1,
            world_size=2,
            max_elems=8,
            create=False,
            default_timeout_sec=0.05,
            spin_iters=10,
            shm_dir=str(tmp_path),
        )
        try:
            with pytest.raises(TimeoutError):
                c0.barrier(timeout_sec=0.02)
            with pytest.raises(RuntimeError, match="poisoned"):
                c0.barrier(timeout_sec=0.02)
            # Late peer observes the shared header poisoned flag and refuses to succeed.
            with pytest.raises(RuntimeError, match="poisoned"):
                c1.barrier(timeout_sec=0.02)
        finally:
            c1.close(unlink=False)

        # A world_size=1 instance sharing the same name must never unlink c0's file on close.
        w1 = ShmNodeCollective(name=name, rank=0, world_size=1, max_elems=8, shm_dir=str(tmp_path))
        w1.close(unlink=True)
        assert (tmp_path / f"lightllm_shm_coll_{name}").exists()
    finally:
        c0.close(unlink=True)


def _stress_worker(name: str, rank: int, world_size: int, iterations: int, result_queue):
    with ShmNodeCollective(
        name=name,
        rank=rank,
        world_size=world_size,
        max_elems=16,
        create=(rank == 0),
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
    ) as coll:
        # Warmup barrier so all 8 processes are live before timing.
        coll.barrier()
        t0 = time.perf_counter()

        expected_sum_base = world_size * (world_size - 1) // 2
        in_buf = np.empty(4, dtype=np.int64)
        out_red = np.empty(4, dtype=np.int64)
        out_bcast = np.empty(4, dtype=np.int64)
        out_gather = np.empty((world_size, 2), dtype=np.int64)

        for it in range(iterations):
            mode = it & 3
            if mode == 0:
                coll.barrier()
            elif mode == 1:
                in_buf[0] = it + rank
                in_buf[1] = -(it + rank)
                in_buf[2] = rank
                in_buf[3] = 1 << rank
                coll.all_reduce_int64(in_buf, op="sum", out=out_red)
                assert out_red[0] == world_size * it + expected_sum_base
                assert out_red[1] == -(world_size * it + expected_sum_base)
                assert out_red[2] == expected_sum_base
                assert out_red[3] == (1 << world_size) - 1
            elif mode == 2:
                src = it % world_size
                if rank == src:
                    in_buf[0] = it * 17 + src
                    in_buf[1] = -it - src
                    in_buf[2] = src
                    in_buf[3] = 0x5A5A5A5A ^ it
                else:
                    in_buf[:] = -999999
                coll.broadcast_int64(in_buf, src=src, out=out_bcast)
                assert out_bcast[0] == it * 17 + src
                assert out_bcast[1] == -it - src
                assert out_bcast[2] == src
                assert out_bcast[3] == (0x5A5A5A5A ^ it)
            else:
                coll.all_gather_int64([it, rank * 100 + (it & 0xFF)], out=out_gather)
                for r in range(world_size):
                    assert out_gather[r, 0] == it
                    assert out_gather[r, 1] == r * 100 + (it & 0xFF)

        elapsed_sec = time.perf_counter() - t0
        # Also verify max/min/band/bor & torch.Tensor wrappers across all 8 processes.
        t_max = torch.tensor([rank, -rank], dtype=torch.int64)
        coll.all_reduce_tensor(t_max, op="max")
        assert t_max.tolist() == [world_size - 1, 0]

        t_min = torch.tensor([rank, -rank], dtype=torch.int32)
        coll.all_reduce_tensor(t_min, op="min")
        assert t_min.tolist() == [0, -(world_size - 1)]

        bor_res = coll.all_reduce_int64([1 << rank], op="bor")
        assert int(bor_res[0]) == (1 << world_size) - 1

        band_res = coll.all_reduce_int64([0xFF & ~(1 << rank)], op="band")
        assert int(band_res[0]) == (0xFF & ~((1 << world_size) - 1))

        t_bcast = torch.tensor([rank * 11, rank * 22], dtype=torch.int32)
        coll.broadcast_tensor(t_bcast, src=world_size - 1)
        assert t_bcast.tolist() == [(world_size - 1) * 11, (world_size - 1) * 22]

        g_list = [torch.zeros(2, dtype=torch.int64) for _ in range(world_size)]
        coll.all_gather_tensor(g_list, torch.tensor([rank, rank + 10], dtype=torch.int64))
        for r in range(world_size):
            assert g_list[r].tolist() == [r, r + 10]

        # Final barrier before rank 0 exits and unlinks.
        coll.barrier()
        result_queue.put((rank, elapsed_sec, coll.epoch))


def test_shm_collective_8proc_10000_iters_stress():
    world_size = 8
    iterations = 10000
    name = f"stress8_{uuid.uuid4().hex[:10]}"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_stress_worker, args=(name, r, world_size, iterations, q))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"worker {p.name} exited with {p.exitcode}"

    results = [q.get(timeout=5) for _ in range(world_size)]
    assert len(results) == world_size
    max_us_per_op = max(elapsed * 1e6 / iterations for _, elapsed, _ in results)
    mean_us_per_op = sum(elapsed * 1e6 / iterations for _, elapsed, _ in results) / world_size
    print(f"\n[ShmNodeCollective 8p x {iterations}] mean={mean_us_per_op:.2f}us/op, max={max_us_per_op:.2f}us/op")
    # Every rank must have completed the exact same number of epochs.
    expected_epochs = 1 + iterations + 6 + 1
    for rank, _, ep in results:
        assert ep == expected_epochs, f"rank {rank} epoch={ep} != {expected_epochs}"
    # Even on a shared dev box, 10,000 ops must be orders of magnitude faster than Gloo TCP (1.5-2.5ms).
    assert mean_us_per_op < 200.0
