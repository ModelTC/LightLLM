#!/usr/bin/env bash
# Run from the clean archive root on each H200 host under exp. See the paired run record.
set -euo pipefail
if [[ $# != 3 || ! -f lightllm/server/api_server.py ]]; then
    echo 'Usage from archive root: bash step927_cp4.sh {pd_master|prefill|decode} HOST_IP MASTER_IP' >&2
    exit 2
fi
# Experimental 5P2D profile from the December 12 overload comparison.
# Set STEP927_CP4_SRPT=1 consistently on the master and all workers.
master_flags=()
worker_slots=256
if [[ ${STEP927_CP4_SRPT:-0} == 1 ]]; then
    ulimit -Sn 262144
    unset LIGHTLLM_PD_CACHE_AWARE_PREFIX_CREDIT
    master_flags+=(--pd_prefill_first)
    worker_slots=512
    if [[ $1 == prefill ]]; then
        export LIGHTLLM_PREFILL_QUEUE_STRATEGY=cache_srpt
        export LIGHTLLM_CACHE_SRPT_MAX_WAIT_S=45 LIGHTLLM_CACHE_SRPT_MAX_WAIT_INTERVAL_BATCHES=4
    fi
fi
role=$1
node=$2
master=$3
model=/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927
export PATH=/opt/conda/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda CC=/usr/bin/gcc CXX=/usr/bin/g++
export LD_LIBRARY_PATH="/opt/conda/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:/opt/lightllm-1017/deps"
export OMP_NUM_THREADS=4 LOADWORKER=8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=4
export LIGHTLLM_LOG_LEVEL=info LIGHTLLM_TOKEN_HASH_LIST_SIZE=4096 LIGHTLLM_USE_UE8M0_SCALES=1
export LIGHTLLM_TRITON_AUTOTUNE_LEVEL=0 LIGHTLLM_MODEL_INFER_RECURSION_LIMIT=5000 LITELLM_LOCAL_MODEL_COST_MAP=True
export NCCL_SOCKET_IFNAME==eth0 GLOO_SOCKET_IFNAME=eth0 EP_DISABLE_GIN=1 EP_NIC_NAME=mlx5_10
export NCCL_IB_GID_INDEX=5 UCX_IB_GID_INDEX=5
export NCCL_IB_HCA=mlx5_10:1,mlx5_11:1,mlx5_12:1,mlx5_13:1,mlx5_14:1,mlx5_15:1,mlx5_16:1,mlx5_17:1
export UCX_NET_DEVICES=$NCCL_IB_HCA UCX_IB_ALLOC=mmap,heap UCX_TLS=rc_x,sm,self,cuda_copy,cuda_ipc LIGHTLLM_NIXL_PIX_HCA_PIN=0
export RAYON_NUM_THREADS=4 LIGHTLLM_JSON_SCHEMA_MAX_LENGTH=65536 LIGHTLLM_GRAMMAR_CONSTRAINT_MAX_LENGTH=65536
export NO_PROXY="${NO_PROXY:-},$master,$node,10.120.0.35,10.120.0.36,10.120.0.42,localhost,127.0.0.1"
export no_proxy=$NO_PROXY
unset LIGHTLLM_CLUSTER_L2_NODES LIGHTLLM_CLUSTER_L2_DECODE_DELTA LIGHTLLM_PD_ELASTIC LIGHTLLM_PD_SWING
export LIGHTLLM_ENABLE_HOST_PREFIX_L2=0 LIGHTLLM_PD_DECODE_BALANCER=least_reqs
export LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT=1 LIGHTLLM_PD_KV_WAIT_TIMEOUT_SECS=600
decode_graph_size=64
if [[ $role == decode && ${STEP927_CP4_WIDE_DECODE:-0} == 1 ]]; then
    worker_slots=768
    decode_graph_size=96
fi
# Each of the eight ranks dispatches a target plus five draft tokens per slot.
export NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE=$((decode_graph_size * 6))
args=(--model_dir "$model" --model_name deepseek-v4.1-flash --max_req_total_len 1048576
      --pd_trans_mode nixl --host "$node" --run_mode "$role")
if [[ $role == pd_master ]]; then
    export CUDA_VISIBLE_DEVICES=
    export LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST=1 LIGHTLLM_PD_CACHE_AWARE_THRESHOLD=0.05
    export LIGHTLLM_PD_CACHE_AWARE_REL_THRESHOLD=2.5 LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS=4096
    export LIGHTLLM_PD_CACHE_INFLIGHT_RESERVE=1 LIGHTLLM_PD_CACHE_TREE_MAX_NODES=32000000
    args+=(--httpserver_workers 8 "${master_flags[@]}" --pd_master_mode elastic --select_p_d_node_strategy cache_aware
           --disable_pd_cache_high_priority --port 18191 --running_max_req_size 512)
else
    args+=(--httpserver_workers 1 --pd_master_ip "$master" --pd_master_port 18191 --pd_kv_page_size 8192
           --pd_kv_page_num 8 --tp 8 --nnodes 1 --node_rank 0 --nccl_host "$node" --nccl_port 29793
           --enable_ep_moe --ep_moe_backend deepep_v2_humming --data_type bfloat16 --port 8129
           --mtp_mode dspark --mtp_step 5 --mtp_draft_model_dir "$model/dpark_drafter" --disable_audio
           --running_max_req_size "$worker_slots" --mem_fraction 0.88 --linear_att_page_block_num 16 --sampling_backend flashinfer)
    case $role in
        prefill)
            export LIGHTLLM_PREFILL_STATIC_EPLB_PATH=/data/step927-pd-logs/decode_eplb_fullperm_40x8x0_b9.json
            echo "7a5bbc267b0d761fab88b5585814baec1a2b0f09ddf1824d96fc347081eb0164  $LIGHTLLM_PREFILL_STATIC_EPLB_PATH" | sha256sum -c -
            export LIGHTLLM_PREFILL_MOE_B128=1 LIGHTLLM_ENABLE_PREFILL_CP=1 NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL=8320
            export LIGHTLLM_PREFILL_ENABLE_OVERLAP=1 LIGHTLLM_PREFILL_PROGRESSIVE_RADIX_PUBLISH=1
            export LIGHTLLM_DP_CACHE_AWARE_UNCACHED_COST=1 LIGHTLLM_DP_CACHE_AWARE_REL_THRESHOLD=2.5
            export LIGHTLLM_DP_CACHE_AWARE_CACHE_THRESHOLD=0.05 LIGHTLLM_PREFILL_INFLIGHT_COALESCE=1
            export LIGHTLLM_HRRN_BASE_CREDIT_TOKENS=16384 LIGHTLLM_HRRN_MAX_WAIT_S=6
            export LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES=1.5 LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS=16384
            export LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER=1 LIGHTLLM_YOCO_PHASE_BATCHING=1
            export LIGHTLLM_YOCO_PHASE_MAX_ENCODER_STREAK=3 LIGHTLLM_YOCO_PHASE_MIN_ENCODER_RANKS=2
            export LIGHTLLM_YOCO_PB_MAX_FINAL_WAIT_MS=800 LIGHTLLM_PREFILL_SWA_1L_SCRATCH=1
            export LIGHTLLM_PREFILL_SWA_RING_MTP_ZERO=1 LIGHTLLM_ENGRAM_NUMA_LOCAL_SHM=1
            export LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS=16384 LIGHTLLM_P_PREFILL_TIMELOG_EVERY=50
            args+=(--dp 2 --enable_prefill_cp --prefill_queue_strategy hrrn_resume --batch_max_tokens 32768
                   --chunked_prefill_size 32768 --disable_cudagraph --linear_att_cache_size 8192 --dp_balancer cache_aware)
            ;;
        decode)
            export LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET=1 LIGHTLLM_DECODE_MOE_B128=1 LIGHTLLM_DSPARK_MOE_B128=1
            export LIGHTLLM_DSPARK_MOE_NATIVE_FP4=0 LIGHTLLM_DSPARK_DENSE_B128=1
            export LIGHTLLM_DSPARK_AFFINE_COST=1 LIGHTLLM_DSPARK_DP_MAX_FREE_FILL=1
            args+=(--dp 8 --batch_max_tokens 8192 --chunked_prefill_size 8192 --graph_max_batch_size "$decode_graph_size"
                   --graph_split_batch_size 2 --graph_grow_step_size 4 --linear_att_cache_size 256 --dp_balancer least_reqs)
            ;;
        *) echo "Unknown role $role" >&2; exit 2 ;;
    esac
fi
exec /opt/conda/bin/python -u -m lightllm.server.api_server "${args[@]}"
