"""Measure GLM NVFP4 history staging against another checkout on the same GPU.

Run from the checkout under test with
    python test/benchmark_glm53_kv_staging.py --baseline /path/to/other/lightllm-checkout

The baseline must provide gather_prefill_kv with the same current-row encoding.
The benchmark checks all output bits before timing. It excludes serving, network,
and attention costs. No model weights or distributed workers are needed.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import statistics
import sys

import torch
import triton.testing

from lightllm.common.attention.backend.kernels.sparse_mla import nvfp4_prefill


def baseline_module(root: Path):
    path = root / "lightllm/models/glm5_next/triton_kernel/nvfp4_prefill.py"
    # Load the old implementation under its own package so relative imports
    # resolve in the reference checkout, including the block mapping helpers.
    spec = importlib.util.spec_from_file_location(
        "_reference_kernels", path.parent / "__init__.py", submodule_search_locations=[str(path.parent)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    # The old staging kernel imports this helper by its absolute path.
    # Keep both modules from the same checkout without changing sys.path.
    name = "lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4"
    helper = root / "lightllm/common/basemodel/triton_kernel/kv_copy/nvfp4.py"
    spec = importlib.util.spec_from_file_location(name, helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with patch.dict(sys.modules, {name: module}):
        return importlib.import_module("_reference_kernels.nvfp4_prefill")


def run_case(reference, tokens, chunk, rounds, row_bytes):
    # Place each page at a random offset while keeping the layout within a page.
    page = 16
    physical = torch.randperm((tokens + page - 1) // page, device="cuda", dtype=torch.int32)
    offsets = torch.arange(page, device="cuda", dtype=torch.int32)
    slots = (physical[:, None] * page + offsets).flatten()[:tokens]
    # GLM stores its indexer next to the quantized latent in each physical row.
    packed = torch.randint(256, (physical.numel() * page, 1, row_bytes), device="cuda", dtype=torch.uint8)[..., :288]
    packed[..., 256:].remainder_(127)  # positive finite E4M3 scales
    rows = min(chunk, tokens)
    current = torch.randn((rows, 1, 1024), device="cuda", dtype=torch.bfloat16)[..., 512:]
    if rows:
        slots[-rows:] = ~torch.arange(rows, device="cuda", dtype=torch.int32)
    workspace = torch.empty((tokens, 1, 512), device="cuda", dtype=current.dtype)

    def gather(module):
        return module.gather_prefill_kv(packed, slots, current, workspace)

    expected = gather(reference).clone()
    workspace.fill_(float("nan"))
    actual = gather(nvfp4_prefill)
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)

    times = {"baseline": [], "current": []}
    order = [("baseline", reference), ("current", nvfp4_prefill)]
    for _ in range(rounds):
        for key, module in order:
            ms = triton.testing.do_bench(lambda: gather(module), warmup=10, rep=50, return_mode="median")
            times[key].append(ms * 1000)
        order.reverse()
    baseline, current_us = (statistics.median(values) for values in times.values())
    return dict(
        visible_tokens=tokens,
        current_tokens=rows,
        row_bytes=row_bytes,
        baseline_us=baseline,
        current_us=current_us,
        reduction_pct=100 * (1 - current_us / baseline),
        rounds_us=times,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[8191, 32768, 98311, 262144])
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--row-bytes", type=int, nargs="+", default=[288, 432], help="Physical KV strides in bytes")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if min(args.tokens) < 1 or args.rounds < 1 or args.chunk < 0:
        parser.error("tokens and rounds must be positive and chunk must be nonnegative")
    if min(args.row_bytes) < 288:
        parser.error("each row needs at least 288 bytes for the packed latent")
    torch.manual_seed(483)
    baseline = baseline_module(args.baseline)
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__}))
    for row_bytes in args.row_bytes:
        for count in args.tokens:
            print(json.dumps(run_case(baseline, count, args.chunk, args.rounds, row_bytes)), flush=True)
