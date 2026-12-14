r"""Compare Qwen3's QK RMSNorm + RoPE with their in-place fused kernel.

Examples (run in an environment with CUDA PyTorch and Triton installed)::

    python test/benchmark/kernel/benchmark_qk_norm_rope.py --output qk_rope.json
    python test/benchmark/kernel/benchmark_qk_norm_rope.py \
        --tokens 1 8 128 2048 --dtype fp16 bf16 --head-dim 64 128 256
    ncu --profile-from-start off --set full -o qk_rope_fused \
        python test/benchmark/kernel/benchmark_qk_norm_rope.py \
        --profile --provider fused --mode eager --tokens 128

The service integration is experimental and opt-in. For service A/B testing,
keep the model, server arguments and request workload identical between runs::

    LIGHTLLM_QWEN3_FUSED_QK_NORM_ROPE=0 python -m lightllm.server.api_server --model_dir /path/to/Qwen3
    LIGHTLLM_QWEN3_FUSED_QK_NORM_ROPE=1 python -m lightllm.server.api_server --model_dir /path/to/Qwen3

This microbenchmark calls both kernels directly, independently of that flag.
GPU correctness and performance are pending until actually measured: the script
does not ship performance results or imply an end-to-end improvement. JSON
validation statuses start as pending and change only after a successful run.

Each sample times ONE computation with CUDA events. For graph mode, start/stop
are external event nodes INSIDE the captured graph, surrounding computation;
Python's graph submission latency is outside that interval. PyTorch 2.8+ uses
Event(external=True); older versions use CUDA's equivalent driver API. Eager
intervals include device-side idle gaps during Python/kernel/event submission.
Input restoration happens before graph replay or the eager start event, so
every call consumes the same unnormalized, unrotated input. Neither reset nor
post-computation synchronization is timed. Resets warm the input cache equally
for both providers. Event instrumentation still has overhead/resolution limits
for very short kernels. This is a hot-input operator benchmark, not an end-to-end
service throughput measurement.

The default kv_slice layout models Qwen3 dense: a contiguous Q projection and
K sliced from the separate KV projection. The optional split layout models Q
and K views into a fused QKV projection, including row stride and K offset.
Correctness is checked against the existing two-kernel path before any timing
or profiler range, and again for graph replay.
"""

import argparse
import ctypes
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 128, 512, 2048])
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", nargs="+", type=int, choices=[64, 128, 256], default=[128])
    parser.add_argument("--dtype", nargs="+", choices=["fp16", "bf16"], default=["bf16"])
    parser.add_argument("--layout", choices=["kv_slice", "split", "contiguous"], default="kv_slice")
    parser.add_argument("--mode", nargs="+", choices=["eager", "graph"], default=["eager", "graph"])
    parser.add_argument("--provider", choices=["both", "separate", "fused"], default="both")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--position-offset", type=int, default=127, help="Use nonzero RoPE positions even for one token."
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, help="Write metadata, correctness results and raw latency samples as JSON."
    )
    parser.add_argument(
        "--profile", action="store_true", help="Profile one case/provider; use ncu --profile-from-start off."
    )
    parser.add_argument("--profile-iterations", type=int, default=1)
    args = parser.parse_args()
    if min(args.tokens) < 1 or min(args.q_heads, args.kv_heads, args.samples, args.warmup, args.profile_iterations) < 1:
        parser.error("Token/head counts, samples, warmup and profile-iterations must be positive.")
    if args.q_heads % args.kv_heads:
        parser.error("Qwen3 GQA requires q-heads to be a multiple of kv-heads.")
    if not math.isfinite(args.eps) or args.eps <= 0:
        parser.error("eps must be finite and positive.")
    if args.device < 0 or args.position_offset < 0:
        parser.error("device and position-offset must be nonnegative.")
    if args.profile and (
        args.provider == "both"
        or any(len(values) != 1 for values in (args.tokens, args.dtype, args.head_dim, args.mode))
    ):
        parser.error("--profile requires one token count, dtype, head dimension, mode and an explicit provider.")
    return args


def load_kernel(name, relative_path):
    """Avoid importing service/model dependencies just to benchmark a kernel."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def git_output(*arguments):
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *arguments], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def metadata(torch, triton, args):
    properties = torch.cuda.get_device_properties(args.device)
    status = git_output("status", "--porcelain")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": properties.name,
        "compute_capability": list(torch.cuda.get_device_capability(args.device)),
        "gpu_memory_bytes": properties.total_memory,
        "device": args.device,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "commit": git_output("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "git_status": status,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "timing_version": 2,
        "timing": {
            "graph": "external event nodes captured around computation; excludes host graph submission and reset",
            "eager": "host-submitted CUDA events around computation; includes Python/kernel/event submission gaps",
            "sample": "one computation per sample; input reset before measured interval; no overhead subtraction",
        },
        "cache_state": "hot input after copy_ reset; no explicit L2 flush",
        "baseline": "qk_rmsnorm_fused_forward(fp32_multiply=False) + rotary_emb_fwd(partial_rotary_factor=1.0)",
        "implementation": {
            "status": "experimental_opt_in",
            "service_flag": "LIGHTLLM_QWEN3_FUSED_QK_NORM_ROPE",
            "service_baseline_value": "0",
            "service_experimental_value": "1",
            "benchmark_calls_kernels_directly": True,
        },
        "validation": {
            "gpu_correctness": "pending",
            "gpu_latency": "pending",
            "end_to_end_performance": "not_measured_by_this_benchmark",
        },
    }


def make_case(torch, args, tokens, dtype_name, head_dim, norm, rotary, fused):
    torch.manual_seed(args.seed)
    dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    if args.layout == "split":
        projection = torch.randn(tokens, (args.q_heads + 2 * args.kv_heads) * head_dim, dtype=dtype, device="cuda")
        q, k, _ = projection.split([args.q_heads * head_dim, args.kv_heads * head_dim, args.kv_heads * head_dim], dim=1)
    else:
        q = torch.randn(tokens, args.q_heads * head_dim, dtype=dtype, device="cuda")
        if args.layout == "kv_slice":
            kv = torch.randn(tokens, 2 * args.kv_heads * head_dim, dtype=dtype, device="cuda")
            k, _ = kv.split(args.kv_heads * head_dim, dim=1)
        else:
            k = torch.randn(tokens, args.kv_heads * head_dim, dtype=dtype, device="cuda")
    original_q, original_k = q.clone(), k.clone()
    w_q = (1 + 0.2 * torch.randn(head_dim, device="cuda")).to(dtype)
    w_k = (1 + 0.2 * torch.randn(head_dim, device="cuda")).to(dtype)
    inverse_frequency = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    positions = torch.arange(tokens, device="cuda", dtype=torch.float32) + args.position_offset
    angles = positions[:, None] * inverse_frequency[None, :]
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)

    def reset():
        q.copy_(original_q)
        k.copy_(original_k)

    def separate():
        norm(q, k, w_q, w_k, eps=args.eps, fp32_multiply=False)
        rotary(q.view(tokens, args.q_heads, head_dim), k.view(tokens, args.kv_heads, head_dim), cos, sin)

    def together():
        return fused(q, k, w_q, w_k, cos, sin, eps=args.eps)

    case = {
        "tokens": tokens,
        "q_heads": args.q_heads,
        "kv_heads": args.kv_heads,
        "head_dim": head_dim,
        "dtype": dtype_name,
        "layout": args.layout,
        "q_stride": list(q.stride()),
        "k_stride": list(k.stride()),
        "k_storage_offset": k.storage_offset(),
    }
    return case, q, k, reset, {"separate": separate, "fused": together}


def check_output(torch, actual, expected, dtype_name):
    # Compare to the production two-kernel rounding behavior, including its
    # low-precision normalized intermediate and RoPE multiply/add rounding.
    tolerance = {"fp16": (3e-3, 3e-3), "bf16": (2e-2, 3e-2)}[dtype_name]
    errors = {}
    for name, value, reference in zip(("q", "k"), actual, expected):
        torch.testing.assert_close(value, reference, rtol=tolerance[0], atol=tolerance[1], equal_nan=False)
        errors[f"{name}_max_abs_error"] = (value.float() - reference.float()).abs().max().item()
        errors[f"{name}_exact_match_fraction"] = (value == reference).float().mean().item()
    return {"passed": True, "rtol": tolerance[0], "atol": tolerance[1], **errors}


class CapturedRunner:
    """Keep the graph and its timestamp events alive across every replay."""

    def __init__(self, graph, start, stop, event_backend):
        self.graph = graph
        self.start = start
        self.stop = stop
        self.event_backend = event_backend

    def __call__(self):
        self.graph.replay()


def graph_timing_events(torch):
    """Use real event-record graph nodes, also on PyTorch 2.7 / CUDA 11.8."""
    try:
        start = torch.cuda.Event(enable_timing=True, external=True)
        stop = torch.cuda.Event(enable_timing=True, external=True)
        return start, stop, lambda event, stream: event.record(stream), "torch_external"
    except TypeError:
        # external= was added in PyTorch 2.8. CUDA 11.8 already supports
        # cuEventRecordWithFlags(CU_EVENT_RECORD_EXTERNAL); use it without
        # requiring an environment upgrade or another Python dependency.
        # CUDA documents runtime/driver event and stream handle interchange:
        # https://docs.nvidia.com/cuda/archive/11.8.0/cuda-runtime-api/group__CUDART__DRIVER.html
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        try:
            driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
            record_external = driver.cuEventRecordWithFlags
        except (OSError, AttributeError) as error:
            raise RuntimeError(
                "Graph timing needs PyTorch Event(external=True) or CUDA cuEventRecordWithFlags; "
                "use a supported CUDA driver/PyTorch version or --mode eager."
            ) from error
        record_external.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        record_external.restype = ctypes.c_int

        def record(event, stream):
            # Only called DURING capture. Events are initialized via normal
            # record() beforehand, so cuda_event is a valid, PyTorch-owned handle.
            code = record_external(event.cuda_event, stream.cuda_stream, 0x1)  # CU_EVENT_RECORD_EXTERNAL
            if code:
                raise RuntimeError(f"cuEventRecordWithFlags(CU_EVENT_RECORD_EXTERNAL) failed: CUDA error {code}")

        return start, stop, record, "cuda_driver_external"


def capture_runner(torch, reset, function):
    start, stop, record, event_backend = graph_timing_events(torch)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reset()
        function()
        # Materialize both event handles outside capture (required by the
        # driver fallback), and complete the warmup before recording the graph.
        start.record(stream)
        stop.record(stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        record(start, stream)
        function()
        record(stop, stream)
    torch.cuda.current_stream().wait_stream(stream)
    return CapturedRunner(graph, start, stop, event_backend)


def distribution(samples):
    ordered = sorted(samples)

    def percentile(fraction):
        index = (len(ordered) - 1) * fraction
        lower, upper = math.floor(index), math.ceil(index)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "min_us": min(samples),
        "max_us": max(samples),
        "p10_us": percentile(0.1),
        "p90_us": percentile(0.9),
        "stdev_us": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "samples_us": samples,
    }


def time_runners(torch, reset, runners, args):
    events = {
        name: (runner.start, runner.stop)
        if isinstance(runner, CapturedRunner)
        else (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for name, runner in runners.items()
    }
    for name, runner in runners.items():
        for _ in range(args.warmup):
            reset()
            runner()
        if not isinstance(runner, CapturedRunner):
            for event in events[name]:
                event.record()
    torch.cuda.synchronize()
    samples = {name: [] for name in runners}
    names = list(runners)
    for index in range(args.samples):
        # Alternate the A/B order to reduce monotonic clock/temperature drift.
        for name in names if index % 2 == 0 else names[::-1]:
            start, stop = events[name]
            reset()
            runner = runners[name]
            if isinstance(runner, CapturedRunner):
                # Do not record timestamps from Python around replay: the GPU
                # can otherwise idle between those host API submissions. The
                # graph records its own timestamps without host intervention.
                runner()
                # Synchronize the replay stream before reading timestamps; this
                # also avoids observing an event's previous replay occurrence.
                torch.cuda.current_stream().synchronize()
            else:
                start.record()
                runner()
                stop.record()
                stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000.0)
    return {name: distribution(values) for name, values in samples.items()}


def profile_runner(torch, reset, runner, args):
    for _ in range(args.warmup):
        reset()
        runner()
    torch.cuda.synchronize()
    for _ in range(args.profile_iterations):
        reset()
        torch.cuda.synchronize()
        # With --profile-from-start off, ncu skips compilation, correctness,
        # warmup and reset copies and collects just the selected computation.
        torch.cuda.profiler.start()
        try:
            runner()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()


def main():
    args = parse_args()
    # Keep --help and argument validation usable without the GPU dependencies.
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires a CUDA GPU and CUDA-enabled PyTorch.")
    import triton

    torch.cuda.set_device(args.device)
    if "bf16" in args.dtype and not torch.cuda.is_bf16_supported():
        raise SystemExit("The selected CUDA device does not support BF16.")
    norm = load_kernel("_benchmark_qk_norm", "lightllm/common/basemodel/triton_kernel/norm/qk_norm.py")
    rotary = load_kernel("_benchmark_rotary", "lightllm/models/llama/triton_kernel/rotary_emb.py")
    fused = load_kernel("_benchmark_qk_norm_rope", "lightllm/common/basemodel/triton_kernel/norm/qk_norm_rope.py")
    document = {"metadata": metadata(torch, triton, args), "results": []}
    print(json.dumps({"metadata": document["metadata"]}), flush=True)
    providers = ["separate", "fused"] if args.provider == "both" else [args.provider]
    with torch.inference_mode():
        for dtype_name in args.dtype:
            for head_dim in args.head_dim:
                for tokens in args.tokens:
                    case, q, k, reset, functions = make_case(
                        torch,
                        args,
                        tokens,
                        dtype_name,
                        head_dim,
                        norm.qk_rmsnorm_fused_forward,
                        rotary.rotary_emb_fwd,
                        fused.qk_rmsnorm_rope_forward,
                    )
                    reset()
                    functions["separate"]()
                    expected = (q.clone(), k.clone())
                    reset()
                    returned = functions["fused"]()
                    if returned[0] is not q or returned[1] is not k:
                        raise AssertionError("The fused API must return the original in-place Q/K tensors.")
                    check = check_output(torch, (q, k), expected, dtype_name)
                    for mode in args.mode:
                        runners = {name: functions[name] for name in providers}
                        graph_checks = {}
                        if mode == "graph":
                            runners = {
                                name: capture_runner(torch, reset, function) for name, function in runners.items()
                            }
                            for name, runner in runners.items():
                                reset()
                                runner()
                                graph_checks[name] = check_output(torch, (q, k), expected, dtype_name)
                        result = {**case, "mode": mode, "correctness": check, "graph_correctness": graph_checks}
                        result["timing_method"] = (
                            "graph_internal_external_events" if mode == "graph" else "eager_host_submitted_events"
                        )
                        if mode == "graph":
                            result["graph_event_backend"] = {
                                name: runner.event_backend for name, runner in runners.items()
                            }
                        if args.profile:
                            profile_runner(torch, reset, runners[args.provider], args)
                            result["profile"] = {"provider": args.provider, "iterations": args.profile_iterations}
                        else:
                            timings = time_runners(torch, reset, runners, args)
                            result["latency"] = timings
                            if len(timings) == 2:
                                result["median_speedup"] = (
                                    timings["separate"]["median_us"] / timings["fused"]["median_us"]
                                )
                        document["results"].append(result)
                        print(json.dumps(result), flush=True)
    document["metadata"]["validation"].update(
        gpu_correctness="passed",
        gpu_latency="not_measured_profile_mode" if args.profile else "measured",
    )
    print(json.dumps({"validation": document["metadata"]["validation"]}), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
