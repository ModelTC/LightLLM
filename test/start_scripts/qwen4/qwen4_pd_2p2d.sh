#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <master_port> <model_dir>" >&2
  exit 2
fi

port=$1
model_dir=$2
IFS=, read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

server_args=(--model_dir "$model_dir" --trust_remote_code --host 0.0.0.0)
worker_args=(
  --tp 2
  --data_type bfloat16
  --page_size 4
  --batch_max_tokens 8192
  --offload_ngram_embedding
  --mtp_mode eagle_with_att
  --mtp_step 3
  --ssm_state_mode replay
  --pd_trans_mode nccl
  --pd_kv_page_size 4096
  --pd_kv_page_num 4
  --pd_master_ip 127.0.0.1
  --pd_master_port "$port"
)

pids=()
cleanup() {
  kill -TERM "${pids[@]}" 2>/dev/null || true
  wait "${pids[@]}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_worker() {
  local role=$1 gpu_pair=$2 offset=$3
  CUDA_VISIBLE_DEVICES="$gpu_pair" python -m lightllm.server.api_server \
    "${server_args[@]}" "${worker_args[@]}" --run_mode "$role" \
    --port "$((port + offset))" --nccl_port "$((port + 100 + offset))" &
  pids+=("$!")
}

start_worker prefill "${gpu_ids[0]},${gpu_ids[1]}" 1
start_worker prefill "${gpu_ids[2]},${gpu_ids[3]}" 2
start_worker decode "${gpu_ids[4]},${gpu_ids[5]}" 3
start_worker decode "${gpu_ids[6]},${gpu_ids[7]}" 4

CUDA_VISIBLE_DEVICES= python -m lightllm.server.api_server \
  "${server_args[@]}" --run_mode pd_master --pd_master_mode 2p2d --port "$port" &
pids+=("$!")

printf 'Qwen4 2P2D is starting at http://127.0.0.1:%s\n' "$port"
wait -n "${pids[@]}"
exit 1
