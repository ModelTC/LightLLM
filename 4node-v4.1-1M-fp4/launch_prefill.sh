#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 2 ]]; then
    echo "usage: $0 [p_index=0] [local_ip]" >&2
    exit 2
fi
_p_idx="${1:-0}"
if [[ ! "$_p_idx" =~ ^[0-9]+$ ]]; then
    echo "p_index must be a non-negative integer, got: $_p_idx" >&2
    exit 2
fi
export LIGHTLLM_EXPERIMENT_ROLE="P${_p_idx}"
if [[ $# -eq 2 && -n "$2" ]]; then
    export PREFILL_HOST="$2"
fi
unset _p_idx
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"
export NODE_RANK=0
export LIGHTLLM_GIN_TRACE="${LIGHTLLM_GIN_TRACE:-1}"
export NCCL_HOST="$PREFILL_HOST"
export LIGHTLLM_FLASHINFER_MOE_TREE="${PREFILL_FLASHINFER_MOE_TREE:-${LIGHTLLM_FLASHINFER_MOE_TREE:-$GIN_ROOT/src-safe-phase/flashinfer}}"
run_lightllm lightllm.server.api_server \
    --model_dir "$MODEL_DIR" \
    --run_mode prefill \
    --pd_trans_mode nixl \
    --tp 8 \
    --dp 8 \
    --dp_balancer cache_aware \
    --enable_ep_moe \
    --enable_dp_prompt_cache_fetch \
    --host 0.0.0.0 \
    --port "${PREFILL_PORT:-8019}" \
    --pd_master_ip "$PD_MASTER_IP" \
    --pd_master_port "$PD_MASTER_PORT" \
    --httpserver_workers "$http_workers" \
    --batch_max_tokens "$prefill_tokens" \
    --chunked_prefill_size "$prefill_tokens" \
    --mem_fraction "${PREFILL_MEM_FRACTION:-0.82}" \
    --max_req_total_len "$MAX_REQ_TOTAL_LEN" \
    --disable_cudagraph \
    --mtp_mode dspark \
    --mtp_draft_model_dir "$MTP_DRAFT_MODEL_DIR" \
    --mtp_step 5 \
    --linear_att_page_block_num 16 \
    --enable_cpu_cache \
    --cpu_cache_storage_size "${CPU_CACHE_SIZE:-${CPU_CACHE_STORAGE_SIZE:-768}}" \
    --enable_disk_cache \
    --disk_cache_storage_size "${DISK_CACHE_STORAGE_SIZE:-5120}" \
    --disk_cache_dir "$DISK_CACHE_DIR" \
    --model_name "$MODEL_NAME" \
    --pd_decode_allocation_policy last_chunk \
    --nnodes 1 \
    --pd_kv_page_size 2048 \
    --pd_kv_page_num 8 \
    --ep_moe_backend deepep_v2 \
    --data_type bfloat16 \
    --disable_audio \
    --cache_capacity "${PREFILL_CACHE_CAPACITY:-4096}" \
    --embed_cache_storage_size "${PREFILL_EMBED_CACHE_GB:-64}" \
    --node_rank "$NODE_RANK" \
    --nccl_host "$NCCL_HOST" \
    --nccl_port "${PREFILL_NCCL_PORT:-28793}" \
    --running_max_req_size "${PREFILL_MAX_REQ_SIZE:-512}" \
    --prefill_queue_strategy cache_srpt \
    --cache_placement_strategy legacy
