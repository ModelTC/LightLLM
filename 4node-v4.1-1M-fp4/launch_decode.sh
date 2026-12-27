#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 2 ]]; then
    echo "usage: $0 [d_index=0] [local_ip]" >&2
    exit 2
fi
_d_idx="${1:-0}"
if [[ ! "$_d_idx" =~ ^[0-9]+$ ]]; then
    echo "d_index must be a non-negative integer, got: $_d_idx" >&2
    exit 2
fi
export LIGHTLLM_EXPERIMENT_ROLE="D${_d_idx}"
if [[ $# -eq 2 && -n "$2" ]]; then
    export DECODE_HOST="$2"
fi
unset _d_idx
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"
export NCCL_HOST="$DECODE_HOST"
export NODE_RANK=0
export LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET=1
export LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET=1
export LIGHTLLM_DSPARK_ASYNC_OUTPUT="${LIGHTLLM_DSPARK_ASYNC_OUTPUT:-1}"
export LIGHTLLM_D_DECODE_TIMELOG_EVERY="${LIGHTLLM_D_DECODE_TIMELOG_EVERY:-128}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-graph_capture_record_stream_reuse:True}"
export DECODE_CAP="${DECODE_CAP:-384}"
export NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE="${NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE:-$DECODE_CAP}"
export LIGHTLLM_FLASHINFER_MOE_TREE="${DECODE_FLASHINFER_MOE_TREE:-${LIGHTLLM_FLASHINFER_MOE_TREE:-$GIN_ROOT/src-phase/flashinfer}}"
export LIGHTLLM_GIN_TRACE="${LIGHTLLM_GIN_TRACE:-0}"
export LIGHTLLM_DECODE_GC_FREEZE="${LIGHTLLM_DECODE_GC_FREEZE:-1}"
export LIGHTLLM_ASYNC_GRAMMAR_INIT="${LIGHTLLM_ASYNC_GRAMMAR_INIT:-1}"
export LIGHTLLM_DSPARK_PEER_EXTRA_ROWS="${LIGHTLLM_DSPARK_PEER_EXTRA_ROWS:-8}"
export LIGHTLLM_DSPARK_DP_MAX_FREE_FILL="${LIGHTLLM_DSPARK_DP_MAX_FREE_FILL:-1}"
# Phase 4C r05 verified defaults (@scout #59 + @deploy-bench A/B: -0.36ms/rnd wall, 27.22ms GPU active)
export LIGHTLLM_BF16_LOGITS="${LIGHTLLM_BF16_LOGITS:-1}"
export LIGHTLLM_DSPARK_COST_SMOOTH="${LIGHTLLM_DSPARK_COST_SMOOTH:-1}" 
run_lightllm lightllm.server.api_server \
    --model_dir "$MODEL_DIR" \
    --enable_mps \
    --run_mode decode \
    --pd_trans_mode nixl \
    --tp 8 \
    --dp 8 \
    --enable_ep_moe \
    --host 0.0.0.0 \
    --port "${DECODE_PORT:-8121}" \
    --pd_master_ip "$PD_MASTER_IP" \
    --pd_master_port "$PD_MASTER_PORT" \
    --httpserver_workers "$http_workers" \
    --batch_max_tokens "${DECODE_BATCH_MAX_TOKENS:-$DECODE_CAP}" \
    --running_max_req_size "${DECODE_MAX_REQ_SIZE:-512}" \
    --mem_fraction "${DECODE_MEM_FRACTION:-0.775}" \
    --max_req_total_len "$MAX_REQ_TOTAL_LEN" \
    --graph_max_batch_size "${DECODE_GRAPH_MAX_BATCH_SIZE:-64}" \
    --mtp_mode dspark \
    --mtp_draft_model_dir "$MTP_DRAFT_MODEL_DIR" \
    --mtp_step 5 \
    --model_name "$MODEL_NAME" \
    --pd_decode_allocation_policy last_chunk \
    --nnodes 1 \
    --pd_kv_page_size 2048 \
    --pd_kv_page_num 8 \
    --ep_moe_backend deepep_v2 \
    --data_type bfloat16 \
    --disable_audio \
    --node_rank "$NODE_RANK" \
    --nccl_host "$DECODE_HOST" \
    --nccl_port "${DECODE_NCCL_PORT:-28901}" \
    --graph_split_batch_size 16 \
    --graph_grow_step_size 8 \
    --mtp_dynamic_verify \
    --sampling_backend flashinfer
