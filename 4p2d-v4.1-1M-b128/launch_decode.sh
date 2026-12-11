#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/config.txt"
[[ ${1:-} =~ ^[01]$ ]] || { echo "usage: $0 NODE_RANK (0|1)" >&2; exit 2; }
NODE_RANK=$1
export LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET=1
export PYTORCH_CUDA_ALLOC_CONF=graph_capture_record_stream_reuse:True
exec python -m lightllm.server.api_server \
    --model_dir "$MODEL_DIR" \
    --run_mode decode \
    --pd_trans_mode nixl \
    --tp 16 \
    --dp 16 \
    --enable_ep_moe \
    --host 0.0.0.0 \
    --port 8121 \
    --config_server_host "$CONFIG_SERVER_IP" \
    --config_server_port "$CONFIG_SERVER_PORT" \
    --batch_max_tokens 768 \
    --running_max_req_size 1024 \
    --mem_fraction 0.77 \
    --max_req_total_len "$MAX_REQ_TOTAL_LEN" \
    --graph_max_batch_size 128 \
    --mtp_mode dspark \
    --mtp_draft_model_dir "$MTP_DRAFT_MODEL_DIR" \
    --mtp_step 5 \
    --model_name DeepSeek-V4.1-Flash-FP8 \
    --pd_decode_allocation_policy last_chunk \
    --nnodes 2 \
    --httpserver_workers 4 \
    --pd_kv_page_size 2048 \
    --pd_kv_page_num 8 \
    --ep_moe_backend deepep_v2 \
    --data_type bfloat16 \
    --disable_audio \
    --node_rank "$NODE_RANK" \
    --nccl_host "$DECODE_HOST" \
    --nccl_port 28901 \
    --graph_split_batch_size 16 \
    --graph_grow_step_size 8 \
    --mtp_dynamic_verify \
    --sampling_backend flashinfer
