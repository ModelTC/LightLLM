#!/usr/bin/env bash
# Draft Wave 2 SLA_v3 Deployment: 5P + 1xEP16 D (7 healthy nodes; default P=20,28,30,31,32 D=33,34, Master=20)
# Override topology via env vars for 4P+1xEP16D or 3P+2xEP16D:
#   P_NODES=20,28,30,31 D_NODES=33,34 COMMIT=<SHA> bash docs/deepseek41/scripts/slav3_deploy_5p_1xep16d.sh <tag>
#   P_NODES=20,28,30    D_NODES=31,32,33,34 COMMIT=<SHA> bash docs/deepseek41/scripts/slav3_deploy_5p_1xep16d.sh <tag>
#
# Wave 2 Decode Breakthrough Stack:
#   1. Hierarchical Multi-Node dp_sync (intra-node SHM + leader NCCL over 400GbE RoCEv2, <0.15ms vs 12.27ms Gloo)
#      - Fallback/A-B: override via DP_SYNC_BACKEND=gloo (2-leader CPU Gloo, zero GPU stream touch)
#   2. Multi-Node ZOS (--dspark-queue-next): eliminates 24.89ms ipc_send_ms + 10.36ms gpu_bubble_ms
#   3. Strict least_reqs Decode DP balancer (--decode-dp-balancer least_reqs --pd-decode-balancer least_reqs, bs_slack=0)
#   4. 16-rank Static Decode EPLB (40x16x0 full_permutation, imbalance 1.7642 -> 1.1300, -35.95%):
#      Generate once on jump host before first launch:
#        PYTHONPATH=<SRC_DIR> /opt/conda/bin/python tools/generate_ep_static_eplb.py \
#          --counts /data/step927-pd-logs/decode_expert_counts_b9.json \
#          --output /data/step927-pd-logs/decode_eplb_fullperm_40x16x0_b9.json \
#          --world-size 16 --node-world-size 8 --redundant-per-rank 0 --placement-mode full_permutation
#   5. NIC Audit Verified (8x 400GbE CX-7 MT4129 mlx5_10..17, 1:1 PIX to GPU0..7):
#      - DeepEP ElasticBuffer uses NCCL GIN with NCCL_IB_HCA=mlx5_10:1..mlx5_17:1 (auto PIX rail mapping).
#      - EP_NIC_NAME=mlx5_10 is only used by deep_ep/utils/envs.py ibstat rate probe (50 GB/s).
#      - EP_DISABLE_GIN=1 is scoped ONLY to single-node EP8 Prefill (never set on EP16 Decode).
#
# Usage: COMMIT=<MERGED_UPSTREAM_SHA> bash docs/deepseek41/scripts/slav3_deploy_5p_1xep16d.sh <tag> [extra deploy args...]
set -euo pipefail
TAG="$1"; shift
COMMIT="${COMMIT:?ERROR: export COMMIT=<FULL_UPSTREAM_DEEPSEEK41_SHA> before launching}"
P_NODES="${P_NODES:-20,28,30,31,32}"
D_NODES="${D_NODES:-33,34}"
MASTER_NODE="${MASTER_NODE:-20}"
DP_SYNC_BACKEND="${DP_SYNC_BACKEND:-nccl}"
DECODE_EPLB_16="${DECODE_EPLB_16:-/data/step927-pd-logs/decode_eplb_fullperm_40x16x0_b9.json}"
PREFILL_EPLB_8="${PREFILL_EPLB_8:-/data/step927-pd-logs/decode_eplb_fullperm_40x8x0_b9.json}"

DRY_RUN_FLAG=0
for arg in "$@"; do
  if [ "$arg" = "--dry-run" ]; then
    DRY_RUN_FLAG=1
  fi
done
if [ "$DRY_RUN_FLAG" -eq 0 ]; then
  ALL_HYGIENE_NODES=$(printf "%s\n" "${P_NODES//,/ }" "${D_NODES//,/ }" "$MASTER_NODE" | tr ' ' '\n' | sort -nu | tr '\n' ' ')
  NODES="${ALL_HYGIENE_NODES% }" bash /data6/exp_logs/step927-40m-swarm/scripts/slav3_hygiene.sh
fi

bash /data6/llm-bench-tools/deploy_pd_40m.sh \
    --tag "$TAG" \
    --commit "$COMMIT" \
    --p-nodes "$P_NODES" \
    --d-nodes "$D_NODES" \
    --d-ep16 \
    --master-node "$MASTER_NODE" --master-port 18000 \
    --master-workers 24 --master-running-max-req 4096 --rayon-num-threads 4 \
    --decode-http-workers 4 --decode-running-max-req 1024 \
    --no-pd-prefill-first \
    --mtp-step 5 --chunked-prefill-size 8192 \
    --graph-split-batch 2 --graph-grow-step 4 --graph-max-batch-size 96 \
    --prefill-mem-fraction 0.84 --decode-mem-fraction 0.90 \
    --linear-att-cache-size 8192 \
    --cpu-cache-gb 0 --decode-gc-freeze \
    --decode-moe-b128 --decode-static-eplb "$DECODE_EPLB_16" \
    --dspark-dense-b128 --dspark-draft-graph-grow-step 2 \
    --dspark-affine-cost 1 --dspark-dp-max-free-fill 1 \
    --dspark-queue-next \
    --deepep-decode-num-sms 48 \
    --yoco-skip-decoder --yoco-encoder-only-swa --yoco-phase-batching \
    --yoco-max-encoder-streak 2 --yoco-min-encoder-ranks 4 --prefill-deepep-async-dispatch --yoco-max-final-wait-ms 0 \
    --engram-prefetch-max-rows 16384 --engram-numa-local-shm \
    --prefill-swa-1l-scratch --prefill-swa-ring-mtp-zero \
    --decode-dp-balancer least_reqs --pd-decode-balancer least_reqs \
    --pd-selector-strategy cache_aware \
    --cache-aware-uncached-cost --cache-aware-threshold 0.05 --cache-aware-min-matched-tokens 4096 --cache-aware-rel-threshold 8.0 \
    --cache-tree-max-nodes 32000000 --pd-cache-inflight-reserve \
    --prefill-dp-balancer cache_aware \
    --dp-cache-aware-uncached-cost --dp-cache-aware-cache-threshold 0.05 --dp-cache-aware-rel-threshold 8.0 \
    --prefill-queue-strategy cache_srpt --prefill-cont-partial-min 1024 \
    --prefill-static-eplb "$PREFILL_EPLB_8" \
    --prefill-progressive-radix-publish --prefill-enable-overlap --prefill-timelog-every 50 \
    --prefill-sampling-backend flashinfer \
    --prefill-cross-dp-rematch 0 \
    --enable-host-prefix-l2 --host-prefix-l2-budget-gb 80 \
    --host-prefix-l2-min-tokens 16384 --host-prefix-l2-max-spills 4 --host-prefix-l2-max-restores 4 --host-prefix-l2-ring-slots 16 \
    --master-env LIGHTLLM_LOG_LEVEL=info \
    --master-env LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD=1000000 \
    --master-env LIGHTLLM_PD_PREFILL_PROMPT_IDS_TIMEOUT_SECS=180 \
    --master-env LIGHTLLM_PD_CACHE_INFLIGHT_TTL_S=180 \
    --prefill-env EP_DISABLE_GIN=1 \
    --prefill-env LIGHTLLM_PD_KV_WAIT_TIMEOUT_SECS=600 \
    --prefill-env LIGHTLLM_CACHE_SRPT_MAX_WAIT_S=45 \
    --prefill-env LIGHTLLM_CACHE_SRPT_MAX_WAIT_INTERVAL_BATCHES=4.0 \
    --prefill-env LIGHTLLM_DP_CACHE_AWARE_ABS_THRESHOLD=65536 \
    --prefill-env LIGHTLLM_HOST_PREFIX_L2_MAX_WAIT_S=10.0 \
    --prefill-env LIGHTLLM_HOST_PREFIX_L2_MAX_SPILL_PIN_TOKENS=1048576 \
    --prefill-env LIGHTLLM_HOST_PREFIX_L2_SPILL_START_FREE_FRAC=0.35 \
    --prefill-env LIGHTLLM_HOST_PREFIX_L2_COPY_WORKERS=4 \
    --prefill-env LIGHTLLM_DP_CACHE_AWARE_BLOCK_SIZE=512 \
    --prefill-env LIGHTLLM_DP_CACHE_AWARE_MAX_ENTRIES=4000000 \
    --prefill-env LIGHTLLM_YOCO_PB_PACK_FINALS_ON_DECODER=1 \
    --prefill-env LIGHTLLM_YOCO_PB_ENC_VS_DEC_WORK_RATIO=0.65 \
    --prefill-env LIGHTLLM_YOCO_PB_MIN_INTER_FILL_RATIO=0.55 \
    --prefill-env LIGHTLLM_YOCO_PB_TTFT_SLACK_FLUSH_MS=0 \
    --prefill-env LIGHTLLM_ENGRAM_GATHER_SORT=1 \
    --prefill-env LIGHTLLM_HOST_PREFIX_L2_NODE_SHARED=1 \
    --prefill-env LIGHTLLM_HOST_PREFIX_L2_NODE_BUDGET_GB=256 \
    --prefill-env LIGHTLLM_DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD=8.0 \
    --decode-env LIGHTLLM_PD_KV_WAIT_TIMEOUT_SECS=600 \
    --decode-env LIGHTLLM_DSPARK_MOE_B128=1 \
    --decode-env LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB=0.0 \
    --decode-env LIGHTLLM_DSPARK_MIN_BUCKET_SPAN=4 \
    --decode-env LIGHTLLM_MULTINODE_DP_SYNC_BACKEND="${DP_SYNC_BACKEND}" \
    --enable-mps --log-dir-local --log-level info "$@"
