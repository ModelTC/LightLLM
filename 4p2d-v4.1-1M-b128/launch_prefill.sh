#!/usr/bin/env bash
set -euo pipefail
[[ ${1:-} =~ ^[01]$ && ${2:-} =~ ^[12]$ ]] || { echo "usage: $0 NODE_RANK (0|1) GROUP (1|2)" >&2; exit 2; }
export LIGHTLLM_EXPERIMENT_ROLE="P$((2 * ($2 - 1) + $1))"
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"
export NODE_RANK=$1
export NCCL_HOST=${PREFILL_HOSTS[$2-1]}
export LIGHTLLM_FLASHINFER_MOE_TREE="$GIN_ROOT/src-safe-phase/flashinfer"
run_lightllm lightllm.server.api_server \
    --model_dir "$MODEL_DIR" \
    --run_mode prefill \
    --pd_trans_mode nixl \
    --tp 16 \
    --dp 16 \
    --dp_balancer cache_aware \
    --enable_ep_moe \
    --enable_dp_prompt_cache_fetch \
    --host 0.0.0.0 \
    --port 8019 \
    --pd_master_ip "$PD_MASTER_IP" \
    --pd_master_port "$PD_MASTER_PORT" \
    --httpserver_workers "$http_workers" \
    --batch_max_tokens "$prefill_tokens" \
    --chunked_prefill_size "$prefill_tokens" \
    --mem_fraction 0.75 \
    --max_req_total_len "$MAX_REQ_TOTAL_LEN" \
    --disable_cudagraph \
    --mtp_mode dspark \
    --mtp_draft_model_dir "$MTP_DRAFT_MODEL_DIR" \
    --mtp_step 5 \
    --linear_att_page_block_num 16 \
    --enable_cpu_cache \
    --cpu_cache_storage_size 512 \
    --enable_disk_cache \
    --disk_cache_storage_size 5120 \
    --disk_cache_dir "$DISK_CACHE_DIR" \
    --model_name DeepSeek-V4.1-Flash-FP8 \
    --pd_decode_allocation_policy last_chunk \
    --nnodes 2 \
    --pd_kv_page_size 2048 \
    --pd_kv_page_num 8 \
    --ep_moe_backend deepep_v2 \
    --data_type bfloat16 \
    --disable_audio \
    --node_rank "$NODE_RANK" \
    --nccl_host "$NCCL_HOST" \
    --nccl_port 28793 \
    --running_max_req_size 512 \
    --prefill_queue_strategy cache_srpt \
    --cache_placement_strategy legacy
