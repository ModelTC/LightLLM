#!/usr/bin/env bash
set -euo pipefail
[[ $# == 0 ]] || { echo "usage: $0" >&2; exit 2; }
export LIGHTLLM_EXPERIMENT_ROLE=M0
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"
export LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS="${LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS:-0}"
export LIGHTLLM_PD_RELEASE_ON_DECODE="${LIGHTLLM_PD_RELEASE_ON_DECODE:-1}"
run_lightllm lightllm.server.api_server \
    --model_dir "$MODEL_DIR" \
    --run_mode pd_master \
    --disable_pd_cache_high_priority \
    --pd_master_mode "$PD_MASTER_MODE" \
    --pd_trans_mode nixl \
    --host 0.0.0.0 \
    --port "$PD_MASTER_PORT" \
    --httpserver_workers "$http_workers" \
    --running_max_req_size "$master_max_reqs" \
    --max_req_total_len "$MAX_REQ_TOTAL_LEN" \
    --model_name "$MODEL_NAME" \
    --pd_decode_allocation_policy last_chunk \
    --cache_capacity "${MASTER_CACHE_CAPACITY:-4096}"
