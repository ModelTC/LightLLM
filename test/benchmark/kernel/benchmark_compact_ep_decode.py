"""Compare the two serial FP8 DeepEP decode layouts on Hopper, without model weights.

    torchrun --standalone --nproc-per-node=4 test/benchmark/kernel/benchmark_compact_ep_decode.py --model-dir /config

The benchmark fixes clamped SwiGLU (alpha=1, limit=10) and opts into
compact dispatch on every rank. Each graph includes
dispatch, both expert GEMMs, activation, reduction and combine.
For each replay we take the maximum event duration over the ranks. Output is JSON
with the median of those maxima in microseconds. Concentrated routing is included
to make the cost of choosing a small M tile visible.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import deep_ep
import deep_gemm
import torch
import torch.distributed as dist

from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import prefill_decode_sync as ep
from lightllm.distributed import dist_group_manager
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.envs_utils import set_env_start_args


def make_weights(experts, n, k):
    weight = torch.randn((experts, n, k), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scale = torch.rand((experts, n // 128, k // 128), device="cuda") * 0.02
    return weight, scale


def set_routes(ids, case, experts):
    rows, k = ids.shape
    ids.copy_(torch.randn((rows, experts), device="cuda").topk(k).indices)
    if case == "concentrated":
        ids.copy_(torch.arange(k, device="cuda"))
    elif case == "one_hot_expert":
        ids[:, 0] = 0
        ids[:, 1:] = torch.randn((rows, experts - 1), device="cuda").topk(k - 1).indices + 1
    elif case == "partial":
        ids[rows // 2 :] = -1
    elif case == "empty" or (case == "idle_rank" and dist.get_rank() == 0):
        ids.fill_(-1)


def time_graph(graph, iterations):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations + 1)]
    for _ in range(5):
        graph.replay()
    for event in events[:-1]:
        event.record()
        graph.replay()
    events[-1].record()
    events[-1].synchronize()
    times = torch.tensor([a.elapsed_time(b) for a, b in zip(events, events[1:])], device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times * 1000


def measure(args, rows, buffer, up, down):
    w1, s1 = up
    w2, s2 = down
    x = torch.randn((rows, args.hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.softmax(torch.randn((rows, args.topk), device="cuda"), dim=1)
    ids = torch.empty((rows, args.topk), device="cuda", dtype=torch.int64)
    set_routes(ids, "uniform", args.experts)
    capacity = ep.get_deepep_num_max_dispatch_tokens_per_rank_decode() * dist.get_world_size() * args.topk
    if not ep.select_compact_decode_layout(x, w1, s1, w2, s2, capacity, serial=True):
        raise ValueError("This platform, dispatch capacity or expert layout does not support compact decode")

    def forward():
        return ep.fused_experts_impl(
            hidden_states=x,
            w1=w1,
            w2=w2,
            topk_weights=weights,
            topk_idx=ids,
            num_experts=args.experts,
            buffer=buffer,
            is_prefill=False,
            use_fp8_w8a8=True,
            use_fp8_all2all=True,
            w1_scale=s1,
            w2_scale=s2,
            alpha=1.0,
            limit=10.0,
            clamp_up_add_one=False,
        )

    graphs = {}
    outputs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for layout in ("deepgemm", "compact"):
            selector = ep.select_compact_decode_layout if layout == "compact" else lambda *args, **kwargs: None
            with patch.object(ep, "select_compact_decode_layout", selector):
                for _ in range(3):
                    forward()
                stream.synchronize()
                graphs[layout] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[layout], stream=stream):
                    outputs[layout] = forward()
    torch.cuda.current_stream().wait_stream(stream)
    for case in ("uniform", "one_hot_expert", "concentrated", "partial", "idle_rank", "empty"):
        set_routes(ids, case, args.experts)
        weights.copy_(torch.softmax(torch.randn_like(weights), dim=1))
        weights.masked_fill_(ids == -1, 0)
        times = {key: [] for key in graphs}
        for i in range(args.rounds):
            for key in reversed(graphs) if i % 2 else graphs:
                times[key].append(time_graph(graphs[key], args.iterations))
        mismatch = (outputs["deepgemm"] != outputs["compact"]).sum()
        dist.all_reduce(mismatch)
        if mismatch.item():
            raise AssertionError(f"{case}, {rows} rows per rank, {mismatch.item()} different output elements")
        if dist.get_rank() == 0:
            us = {key: torch.cat(values).median().item() for key, values in times.items()}
            change = 100 * (1 - us["compact"] / us["deepgemm"])
            print(json.dumps(dict(rows_per_rank=rows, case=case, median_us=us, reduction_pct=change)), flush=True)


def main():
    os.environ["LIGHTLLM_ENABLE_COMPACT_EP_DECODE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Model directory for the runtime configuration")
    parser.add_argument("--rows", type=int, nargs="+", default=[4, 12, 24, 48])
    parser.add_argument("--capacity", type=int, default=80, help="Maximum dispatch rows per rank")
    parser.add_argument("--experts", type=int, default=288)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if not (Path(args.model_dir) / "config.json").is_file():
        parser.error("--model-dir must contain config.json")
    world = int(os.environ["WORLD_SIZE"])
    if min(args.rows) < 1 or max(args.rows) > args.capacity or args.capacity % 8:
        parser.error("rows must fit within a positive multiple-of-eight dispatch capacity")
    if min(args.hidden, args.intermediate, args.topk, args.rounds, args.iterations) < 1:
        parser.error("model dimensions and iteration counts must be positive")
    if args.hidden % 128 or args.intermediate % 128 or args.experts % world or args.experts < args.topk:
        parser.error("use block-aligned widths and a valid number of evenly distributed experts")
    os.environ["NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE"] = str(args.capacity)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(1178 + rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    set_env_start_args(StartArgs(model_dir=args.model_dir, tp=world, dp=world, enable_ep_moe=True))
    deep_gemm.set_mk_alignment_for_contiguous_layout(128)
    sms = torch.cuda.get_device_properties(rank).multi_processor_count
    dist_group_manager.ep_non_overlap_num_sms = int(sms * 0.6) // 2 * 2
    buffer = deep_ep.ElasticBuffer(
        dist.group.WORLD,
        num_max_tokens_per_rank=args.capacity,
        hidden=args.hidden,
        num_topk=args.topk,
        use_fp8_dispatch=True,
        allow_multiple_reduction=True,
        explicitly_destroy=True,
    )
    try:
        up = make_weights(args.experts // world, 2 * args.intermediate, args.hidden)
        down = make_weights(args.experts // world, args.hidden, args.intermediate)
        if dist.get_rank() == 0:
            print(json.dumps(dict(device=torch.cuda.get_device_name(), world=world, **vars(args))), flush=True)
        for rows in args.rows:
            measure(args, rows, buffer, up, down)
        dist.barrier()
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
