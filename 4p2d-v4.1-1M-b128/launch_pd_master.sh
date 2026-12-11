#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"
[[ ${1:-} =~ ^[0-3]$ ]] || { echo "usage: $0 INDEX (0..3)" >&2; exit 2; }
port=${PD_MASTER_PORTS[$1]}
export LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS=0
exec python -m lightllm.server.api_server \
    --model_dir "$MODEL_DIR" \
    --run_mode pd_master \
    --disable_pd_cache_high_priority \
    --pd_master_mode "$PD_MASTER_MODE" \
    --pd_trans_mode nixl \
    --host 0.0.0.0 \
    --port "${port:?请设置当前实例端口}" \
    --config_server_host "$CONFIG_SERVER_IP" \
    --config_server_port "$CONFIG_SERVER_PORT" \
    --httpserver_workers 1 \
    --running_max_req_size 512 \
    --max_req_total_len "$MAX_REQ_TOTAL_LEN" \
    --model_name DeepSeek-V4.1-Flash-FP8 \
    --pd_decode_allocation_policy last_chunk
