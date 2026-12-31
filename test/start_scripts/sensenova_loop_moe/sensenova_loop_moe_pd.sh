#!/usr/bin/env bash
# 单机 SenseNova Loop MoE PD 分离。GPU 按 Prefill、Decode 顺序分组。
set -euo pipefail

if [[ $# -lt 3 || ! $1 =~ ^(1p1d|2p2d)$ || ! $2 =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <1p1d|2p2d> <master_port> <model_dir> [--pd_prefill_first] [worker args...]" >&2
  exit 2
fi

mode=$1
port=$2
model_dir=$3
model_name=${MODEL_NAME:-sensenova_loop_moe}
shift 3
replicas=${mode:0:1}
tp=${TP:-2}
if [[ ! $tp =~ ^[124]$ || ! -f "$model_dir/config.json" ]]; then
  echo "Expected TP=1, TP=2 or TP=4 and a local StateLoop checkpoint with config.json" >&2
  exit 2
fi
IFS=, read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
needed=$((2 * replicas * tp))
if (( ${#gpu_ids[@]} < needed )); then
  echo "$mode with TP=$tp requires $needed GPUs" >&2
  exit 2
fi
declare -A used=()
for gpu in "${gpu_ids[@]:0:needed}"; do
  if [[ -z "$gpu" || -n ${used[$gpu]:-} ]]; then
    echo "Expected distinct GPU IDs in CUDA_VISIBLE_DEVICES" >&2
    exit 2
  fi
  used[$gpu]=1
done

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
common=(
  --model_dir "$model_dir" --model_name "$model_name" --trust_remote_code
  --max_req_total_len "${MAX_REQ_TOTAL_LEN:-32768}"
)
worker_args=(
  --tp "$tp" --data_type bfloat16 --page_size 4
  --batch_max_tokens 8192 --ssm_state_mode replay
  --pd_trans_mode "${PD_TRANS_MODE:-nccl}"
  --pd_kv_page_size 4096 --pd_kv_page_num 4
  --pd_master_ip 127.0.0.1 --pd_master_port "$port"
)
master_args=()
for arg in "$@"; do
  if [[ "$arg" == --pd_prefill_first ]]; then
    master_args+=("$arg")
  else
    worker_args+=("$arg")
  fi
done

pids=()
cleanup() {
  if (( ${#pids[@]} )); then
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

CUDA_VISIBLE_DEVICES= python -m lightllm.server.api_server \
  "${common[@]}" "${master_args[@]}" --run_mode pd_master --pd_master_mode "$mode" --host 0.0.0.0 --port "$port" &
pids+=("$!")

# 等 master 监听后再注册 worker。此时 /health 仍会因 P/D 尚未就绪返回 503。
until (true > "/dev/tcp/127.0.0.1/$port") 2>/dev/null; do
  kill -0 "${pids[0]}" 2>/dev/null || exit 1
  sleep 0.5
done

for ((i = 0; i < 2 * replicas; i++)); do
  role=prefill
  if (( i >= replicas )); then role=decode; fi
  group=("${gpu_ids[@]:i*tp:tp}")
  devices=$(IFS=,; echo "${group[*]}")
  CUDA_VISIBLE_DEVICES="$devices" python -m lightllm.server.api_server \
    "${common[@]}" "${worker_args[@]}" --run_mode "$role" --host 0.0.0.0 \
    --port "$((port + i + 1))" --nccl_port "$((port + i + 101))" &
  pids+=("$!")
done

printf '%s %s is starting at http://127.0.0.1:%s\n' "$model_name" "$mode" "$port"
wait -n "${pids[@]}"
exit 1
