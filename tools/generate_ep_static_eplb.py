#!/usr/bin/env python3
"""Generate and validate multi-node EP16/EP32 static Decode EPLB JSON from dumped expert counts.

Example (EP16 full-permutation R=0 on Step927 384-expert 40-layer model):
    python3 tools/generate_ep_static_eplb.py \
        --counts /data/step927-pd-logs/decode_expert_counts_b9.json \
        --output /data/step927-pd-logs/decode_eplb_fullperm_40x16x0_b9.json \
        --world-size 16 --node-world-size 8 --redundant-per-rank 0 \
        --placement-mode full_permutation

Example (EP32 full-permutation R=0):
    python3 tools/generate_ep_static_eplb.py \
        --counts /data/step927-pd-logs/decode_expert_counts_b9.json \
        --output /data/step927-pd-logs/decode_eplb_fullperm_40x32x0_b9.json \
        --world-size 32 --node-world-size 8 --redundant-per-rank 0 \
        --placement-mode full_permutation
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running directly as `python3 tools/generate_ep_static_eplb.py` from repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb import (
    PLACEMENT_MODE_FULL_PERMUTATION,
    VALID_PLACEMENT_MODES,
    load_static_decode_eplb_spec,
    plan_static_decode_eplb_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate and validate multi-node EP16/EP32 static Decode EPLB placement JSON."
    )
    parser.add_argument("--counts", required=True, help="Path to dumped decode expert counts JSON.")
    parser.add_argument("--output", required=True, help="Output path for static Decode EPLB JSON.")
    parser.add_argument("--world-size", type=int, default=16, help="Target EP world size (default: 16).")
    parser.add_argument(
        "--node-world-size",
        type=int,
        default=8,
        help="GPUs per physical node (default: 8).",
    )
    parser.add_argument(
        "--redundant-per-rank",
        type=int,
        default=0,
        help="Redundant experts per rank (default: 0 for full_permutation).",
    )
    parser.add_argument(
        "--placement-mode",
        choices=VALID_PLACEMENT_MODES,
        default=PLACEMENT_MODE_FULL_PERMUTATION,
        help="Placement strategy (default: full_permutation).",
    )
    parser.add_argument(
        "--expert-alignment",
        type=int,
        default=None,
        help="Optional per-expert token alignment.",
    )
    ns = parser.parse_args()

    payload = plan_static_decode_eplb_file(
        ns.counts,
        ns.output,
        num_redundant_experts_per_rank=ns.redundant_per_rank,
        world_size=ns.world_size,
        node_world_size=ns.node_world_size,
        expert_alignment=ns.expert_alignment,
        placement_mode=ns.placement_mode,
    )

    # Round-trip validation through the exact runtime loader used by communication_op.py:348-355.
    mode, redundant, layers = load_static_decode_eplb_spec(
        ns.output,
        num_logical_experts=int(payload["num_logical_experts"]),
        world_size=int(payload["world_size"]),
    )
    metrics = payload["metrics"]
    print(
        f"Validated static Decode EPLB JSON -> {ns.output} "
        f"(mode={mode}, layers={len(layers)}, logical_experts={payload['num_logical_experts']}, "
        f"world_size={payload['world_size']}, node_world_size={payload['node_world_size']}, "
        f"redundant_per_rank={redundant}, "
        f"imbalance={metrics['baseline_imbalance_ratio']:.4f} -> {metrics['planned_imbalance_ratio']:.4f}, "
        f"estimated_gain={metrics['estimated_gain'] * 100:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
