#!/usr/bin/env bash
# 单机 SenseNova Loop MoE 多模态 + MTP 1P1D 一键启动脚本（面向大规模评测）。
# GPU 按 Prefill、Decode 顺序分组；默认自动读取模型 config.json 的原生最大上下文。
set -euo pipefail

usage() {
  echo "Usage: $0 <model_dir> <draft_model_dir> [port] [extra worker args...]" >&2
  exit 2
}

if [[ $# -lt 2 ]]; then
  usage
fi

MODEL_DIR=$1
DRAFT_DIR=$2
shift 2

PORT=8000
if [[ $# -gt 0 && $1 =~ ^[0-9]+$ ]]; then
  PORT=$1
  shift
fi

MODEL_NAME=${MODEL_NAME:-sensenova_loop_moe}
TP=${TP:-2}                                        # 1P1D: TP=2用4卡，TP=4用8卡，TP=1用2卡
PREFILL_MEM_FRACTION=${PREFILL_MEM_FRACTION:-0.75} # Prefill同卡跑ViT，留足视觉显存防OOM
DECODE_MEM_FRACTION=${DECODE_MEM_FRACTION:-0.85}   # Decode自动关闭视觉，KV显存给足
RUNNING_MAX_REQ_SIZE=${RUNNING_MAX_REQ_SIZE:-128}  # 单worker最大并发请求数（TP=2显存紧可降到64）
GRAPH_MAX_BATCH_SIZE=${GRAPH_MAX_BATCH_SIZE:-64}   # Decode图捕获最大请求数（mtp_step=3对应最大64*4=256行）
BATCH_MAX_TOKENS=${BATCH_MAX_TOKENS:-16384}        # Prefill单批token上限，适配多图/高分图
EMBED_CACHE_GB=${EMBED_CACHE_GB:-16}               # 多模态embed共享缓存(GB)，默认4G在大规模评测偏小
VISUAL_INFER_BS=${VISUAL_INFER_BS:-$((TP * 4))}    # ViT批大小，必须是visual_dp(=TP)的整数倍
MTP_STEP=${MTP_STEP:-3}                            # MTP步数，设0可关闭MTP
PD_TRANS_MODE=${PD_TRANS_MODE:-nccl}               # nccl 或 nixl
PD_PREFILL_FIRST=${PD_PREFILL_FIRST:-1}            # 1=开启 --pd_prefill_first 防高并发占死 Decode KV
MAX_REQ_TOTAL_LEN=${MAX_REQ_TOTAL_LEN:-}           # 留空=自动读取模型config.json原生最大上下文
MAX_IMAGE_TOKEN_COUNT=${MAX_IMAGE_TOKEN_COUNT:-}   # 可选，单图最大token数

if [[ ! $TP =~ ^[124]$ ]]; then
  echo "Expected TP=1, TP=2 or TP=4, got TP=$TP" >&2
  exit 2
fi

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "Model config.json not found: $MODEL_DIR/config.json" >&2
  exit 2
fi

if [[ ! $MTP_STEP =~ ^[0-9]+$ ]]; then
  echo "Expected non-negative integer MTP_STEP, got $MTP_STEP" >&2
  exit 2
fi

if (( MTP_STEP > 0 )) && [[ ! -f "$DRAFT_DIR/config.json" ]]; then
  echo "Draft model config.json not found: $DRAFT_DIR/config.json (set MTP_STEP=0 to disable MTP)" >&2
  exit 2
fi

if [[ ! $VISUAL_INFER_BS =~ ^[0-9]+$ ]] || (( VISUAL_INFER_BS <= 0 || VISUAL_INFER_BS % TP != 0 )); then
  echo "Expected VISUAL_INFER_BS to be a positive integer multiple of TP=$TP, got $VISUAL_INFER_BS" >&2
  exit 2
fi

if [[ ! $PD_TRANS_MODE =~ ^(nccl|nixl)$ ]]; then
  echo "Expected PD_TRANS_MODE=nccl or nixl, got $PD_TRANS_MODE" >&2
  exit 2
fi

if [[ ! $PD_PREFILL_FIRST =~ ^[01]$ ]]; then
  echo "Expected PD_PREFILL_FIRST=0 or 1, got $PD_PREFILL_FIRST" >&2
  exit 2
fi

IFS=, read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3}"
needed=$((2 * TP))
if (( ${#gpu_ids[@]} < needed )); then
  echo "1P1D with TP=$TP requires $needed GPUs, got ${#gpu_ids[@]}" >&2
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
prefill_gpus=$(IFS=,; echo "${gpu_ids[*]:0:TP}")
decode_gpus=$(IFS=,; echo "${gpu_ids[*]:TP:TP}")

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="${SCRIPT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

common=(
  --model_dir "$MODEL_DIR"
  --model_name "$MODEL_NAME"
  --trust_remote_code
)
if [[ -n "$MAX_REQ_TOTAL_LEN" ]]; then
  common+=(--max_req_total_len "$MAX_REQ_TOTAL_LEN")
fi

master_args=(
  --run_mode pd_master
  --pd_master_mode 1p1d
  --host 0.0.0.0
  --port "$PORT"
)
if (( PD_PREFILL_FIRST == 1 )); then
  master_args+=(--pd_prefill_first)
fi

worker_base=(
  --tp "$TP"
  --data_type bfloat16
  --page_size 4
  --ssm_state_mode replay
  --running_max_req_size "$RUNNING_MAX_REQ_SIZE"
  --graph_max_batch_size "$GRAPH_MAX_BATCH_SIZE"
  --batch_max_tokens "$BATCH_MAX_TOKENS"
  --pd_trans_mode "$PD_TRANS_MODE"
  --pd_kv_page_size 4096
  --pd_kv_page_num 4
  --pd_master_ip 127.0.0.1
  --pd_master_port "$PORT"
)
if (( MTP_STEP > 0 )); then
  worker_base+=(
    --mtp_mode eagle_with_att
    --mtp_draft_model_dir "$DRAFT_DIR"
    --mtp_step "$MTP_STEP"
  )
fi
if [[ $# -gt 0 ]]; then
  worker_base+=("$@")
fi

prefill_extra=(
  --mem_fraction "$PREFILL_MEM_FRACTION"
  --embed_cache_storage_size "$EMBED_CACHE_GB"
  --visual_infer_batch_size "$VISUAL_INFER_BS"
)
if [[ -n "$MAX_IMAGE_TOKEN_COUNT" ]]; then
  prefill_extra+=(--max_image_token_count "$MAX_IMAGE_TOKEN_COUNT")
fi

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

# 1) PD Master（默认开启 --pd_prefill_first 防高并发占死 Decode KV）
CUDA_VISIBLE_DEVICES= python -m lightllm.server.api_server \
  "${common[@]}" "${master_args[@]}" &
pids+=("$!")

# 等 master 监听后再注册 worker。此时 /health 仍会因 P/D 尚未就绪返回 503。
until (true > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
  kill -0 "${pids[0]}" 2>/dev/null || exit 1
  sleep 0.5
done

# 2) Prefill Worker（自动启用多模态 ViT，visual_dp=TP）
CUDA_VISIBLE_DEVICES="$prefill_gpus" python -m lightllm.server.api_server \
  "${common[@]}" "${worker_base[@]}" "${prefill_extra[@]}" \
  --run_mode prefill --host 0.0.0.0 --port "$((PORT + 1))" --nccl_port "$((PORT + 101))" &
pids+=("$!")

# 3) Decode Worker（源码自动关闭 vision/audio）
CUDA_VISIBLE_DEVICES="$decode_gpus" python -m lightllm.server.api_server \
  "${common[@]}" "${worker_base[@]}" --mem_fraction "$DECODE_MEM_FRACTION" \
  --run_mode decode --host 0.0.0.0 --port "$((PORT + 2))" --nccl_port "$((PORT + 102))" &
pids+=("$!")

printf '[1P1D-MM] %s starting at http://127.0.0.1:%s (P=%s mem=%s, D=%s mem=%s, TP=%s, max_req=%s, graph_bs=%s, vit_bs=%s, embed_cache=%sG, mtp=%s, prefill_first=%s, ctx=%s)\n' \
  "$MODEL_NAME" "$PORT" "$prefill_gpus" "$PREFILL_MEM_FRACTION" "$decode_gpus" "$DECODE_MEM_FRACTION" \
  "$TP" "$RUNNING_MAX_REQ_SIZE" "$GRAPH_MAX_BATCH_SIZE" "$VISUAL_INFER_BS" "$EMBED_CACHE_GB" \
  "$MTP_STEP" "$PD_PREFILL_FIRST" "${MAX_REQ_TOTAL_LEN:-auto(model_config)}"
wait -n "${pids[@]}"
exit 1
