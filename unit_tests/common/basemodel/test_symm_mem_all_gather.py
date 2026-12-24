import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_tp_all_gather(rank, world_size, rendezvous):
    from lightllm.server.core.objs.start_args_type import StartArgs

    os.environ["LIGHTLLM_START_ARGS"] = json.dumps(vars(StartArgs(enable_tpsp_mix_mode=True)))

    from lightllm.common.basemodel.layer_infer.base_layer_infer import BaseLayerInfer
    from lightllm.distributed import CustomProcessGroup
    from lightllm.distributed.symm_mem_all_reduce import SymmMemAllreduce

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        group = dist.group.WORLD
        dist.barrier(device_ids=[rank])
        symmetric = SymmMemAllreduce(group, rank)
        available = torch.tensor(int(not symmetric.disabled and symmetric.use_small_all_gather), device=rank)
        dist.all_reduce(available, op=dist.ReduceOp.MIN)
        if not available.item():
            if rank == 0:
                Path(f"{rendezvous}.unsupported").touch()
            return

        tp_group = CustomProcessGroup.__new__(CustomProcessGroup)
        tp_group.device_group, tp_group.dp_world_size = group, world_size
        tp_group.symm_mem_reduce = symmetric
        layer = SimpleNamespace(tp_world_size_=world_size, alloc_tensor=torch.empty)
        state = SimpleNamespace(dist_group=tp_group)
        fast_path = symmetric.try_all_gather
        used = []

        def record(inp, out):
            result = fast_path(inp, out)
            used.append(result)
            return result

        symmetric.try_all_gather = record

        def gather(inp):
            return BaseLayerInfer._tpsp_allgather(layer, inp, state)

        def reference(inp):
            expected = inp.new_empty((world_size * inp.shape[0], inp.shape[1]))
            dist.all_gather_into_tensor(expected, inp, group=group)
            return expected

        for rows, width, dtype, eligible in (
            (4, 2048, torch.bfloat16, True),
            (128, 2048, torch.bfloat16, True),
            (129, 2048, torch.bfloat16, False),
            (1, 10, torch.bfloat16, False),
            (4, 2048, torch.float32, False),
        ):
            inp = torch.randn(rows, width, device=rank, dtype=dtype)
            torch.testing.assert_close(gather(inp), reference(inp), rtol=0, atol=0)
            assert used[-1] == eligible

        # A contiguous view can be misaligned on only one rank.
        offset = int(rank == 0)
        inp = torch.zeros(4 * 2048 + offset, device=rank, dtype=torch.bfloat16)[offset:].view(4, 2048)
        reduced = torch.empty_like(inp)

        def gather_and_reduce():
            first = gather(inp)
            reduced.fill_(rank + 1)
            symmetric.all_reduce(reduced)
            return first, gather(inp)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                gather_and_reduce()
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            first, second = gather_and_reduce()
        assert used[-2:] == [True, True]
        for _ in range(3):
            inp.normal_()
            graph.replay()
            expected = reference(inp)
            torch.testing.assert_close(first, expected, rtol=0, atol=0)
            torch.testing.assert_close(second, expected, rtol=0, atol=0)
            assert torch.all(reduced == world_size * (world_size + 1) // 2)
        graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_all_gather_reuses_symmetric_buffer(world_size, tmp_path):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} CUDA devices")
    rendezvous = str(tmp_path / "rendezvous")
    mp.spawn(_check_tp_all_gather, args=(world_size, rendezvous), nprocs=world_size, join=True)
    if Path(f"{rendezvous}.unsupported").exists():
        pytest.skip("Requires symmetric-memory multicast on Hopper")
