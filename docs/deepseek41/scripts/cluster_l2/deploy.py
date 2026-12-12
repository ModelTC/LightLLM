"""Deploy three EP8 groups on the Step927 development hosts. Run under exp after fetching upstream."""
import concurrent.futures as cf
import hashlib
import re
import secrets
import subprocess as sp
import sys

sha = sys.argv[1]
if not re.fullmatch("[a-f0-9]{40}", sha) or not re.fullmatch("[a-z0-9-]+", sys.argv[2]):
    raise ValueError("Expected full source SHA and lowercase release suffix")
sp.run(["git", "merge-base", "--is-ancestor", sha, "upstream/deepseek41"], check=True)
archive = sp.check_output(["git", "archive", "--format=tar.gz", sha])
digest = hashlib.sha256(archive).hexdigest()
key = secrets.token_hex(32).encode()
root = "/nvme/step927-releases/cluster-" + sha[:12] + "-" + sys.argv[2]
print(root, sha, digest, flush=True)


def run(n, cmd, data=None):
    remote = (
        ["-p", "19009", "root@180.184.148.138"]
        if n == 42
        else ["-J", "root@180.184.148.138:19009", "-p", "8090", f"root@10.120.0.{n}"]
    )
    return sp.run(["ssh", "-o", "BatchMode=yes", *remote, cmd], input=data, check=True)


def stage(n):
    run(
        n,
        f"""set -eu
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>100 {{exit 1}} END {{if(NR!=8)exit 1}}'
mkdir -p /nvme/step927-releases
mkdir {root}
cd {root}
mkdir src
cat > source.tar.gz
echo "{digest}  source.tar.gz" | sha256sum -c -
tar -xzf source.tar.gz -C src
(sha256sum /opt/conda/bin/python
sha256sum /opt/conda/conda-meta/*.json | sha256sum
find /opt/lightllm-1017/deps -type f ! -name '*.pyc' | sort | xargs sha256sum | sha256sum) | tee runtime.sha256""",
        archive,
    )
    run(n, f"umask 077\ncat > {root}/key", key)


common = """#!/bin/bash
set -eu
cd ROOT/src
export PATH=/opt/conda/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda CC=/usr/bin/gcc CXX=/usr/bin/g++
export LD_LIBRARY_PATH="/opt/conda/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="ROOT/src:/opt/lightllm-1017/deps"
export OMP_NUM_THREADS=4 LOADWORKER=8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=4
export LIGHTLLM_LOG_LEVEL=info LIGHTLLM_TOKEN_HASH_LIST_SIZE=4096 LIGHTLLM_USE_UE8M0_SCALES=1 LIGHTLLM_TRITON_AUTOTUNE_LEVEL=0 LIGHTLLM_MODEL_INFER_RECURSION_LIMIT=5000 LITELLM_LOCAL_MODEL_COST_MAP=True
export NCCL_SOCKET_IFNAME==eth0 GLOO_SOCKET_IFNAME=eth0 EP_DISABLE_GIN=1 EP_NIC_NAME=mlx5_10 NCCL_IB_GID_INDEX=5 UCX_IB_GID_INDEX=5
export NCCL_IB_HCA=mlx5_10:1,mlx5_11:1,mlx5_12:1,mlx5_13:1,mlx5_14:1,mlx5_15:1,mlx5_16:1,mlx5_17:1
export UCX_NET_DEVICES=$NCCL_IB_HCA UCX_IB_ALLOC=mmap,heap UCX_TLS=rc_x,sm,self,cuda_copy,cuda_ipc LIGHTLLM_NIXL_PIX_HCA_PIN=0
export NO_PROXY=10.120.0.35,10.120.0.36,10.120.0.42,localhost,127.0.0.1
export no_proxy=$NO_PROXY
export LIGHTLLM_CLUSTER_L2_NODES=10.120.0.42,10.120.0.35,10.120.0.36 LIGHTLLM_CLUSTER_L2_KEY_FILE=ROOT/key LIGHTLLM_CLUSTER_L2_NAMESPACE=step927-SHA
export LIGHTLLM_ENABLE_HOST_PREFIX_L2=1 LIGHTLLM_HOST_PREFIX_L2_NODE_SHARED=1 LIGHTLLM_HOST_PREFIX_L2_NODE_BUDGET_GB=32 LIGHTLLM_HOST_PREFIX_L2_MIN_TOKENS=8192 LIGHTLLM_HOST_PREFIX_L2_RING_SLOTS=8
export LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT=1 LIGHTLLM_PD_KV_WAIT_TIMEOUT_SECS=600 LIGHTLLM_CLUSTER_L2_NODE=10.120.0.NODEID
export LIGHTLLM_PD_DECODE_BALANCER=least_reqs LIGHTLLM_PD_ROLE_COOLDOWN_S=8 LIGHTLLM_PD_D_QUEUE_REQS=1 LIGHTLLM_PD_P_QUEUE_CHARS=15000
export NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE=384
model=/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927
""".replace(
    "ROOT", root
).replace(
    "step927-SHA", "step927-" + sha
)
base = "exec /opt/conda/bin/python -u -m lightllm.server.api_server --model_dir $model --model_name deepseek-v4.1-flash --max_req_total_len 131072 --pd_trans_mode nixl --httpserver_workers 1 --host 10.120.0.NODEID --run_mode "
worker = " --pd_master_ip 10.120.0.42 --pd_master_port 18191 --pd_kv_page_size 8192 --pd_kv_page_num 8 --tp 8 --dp 8 --nnodes 1 --node_rank 0 --nccl_host 10.120.0.NODEID --nccl_port 29793 --enable_ep_moe --ep_moe_backend deepep_v2_humming --data_type bfloat16 --port 8129 --mtp_mode dspark --mtp_step 5 --mtp_draft_model_dir $model/dpark_drafter --disable_audio --running_max_req_size 256 --batch_max_tokens 8192 --chunked_prefill_size 8192 --mem_fraction 0.81 --disable_cudagraph --linear_att_page_block_num 16 --linear_att_cache_size 256 --sampling_backend flashinfer "


def launch(n, role):
    cmd = common
    if role == "master":
        cmd += (
            "export CUDA_VISIBLE_DEVICES= LIGHTLLM_PD_ELASTIC=1\n"
            + base
            + "pd_master --pd_master_mode elastic --select_p_d_node_strategy cache_aware --disable_pd_cache_high_priority --port 18191 --running_max_req_size 512"
        )
    else:
        if role == "swing":
            cmd += "export LIGHTLLM_PD_SWING=1 LIGHTLLM_CLUSTER_L2_DECODE_DELTA=1\n"
        if role == "decode":
            cmd += "export LIGHTLLM_CLUSTER_L2_DECODE_DELTA=1\n"
        cmd += (
            base
            + ("decode" if role == "decode" else "prefill")
            + worker
            + ("--dp_balancer least_reqs" if role == "decode" else "--dp_balancer cache_aware")
        )
    if role == "decode":
        cmd = cmd.replace(
            "--disable_cudagraph", "--graph_max_batch_size 16 --graph_split_batch_size 2 --graph_grow_step_size 4"
        )
    cmd = cmd.replace("NODEID", str(n)) + "\n"
    print(n, role, cmd, flush=True)
    run(
        n,
        f"set -e\ncd {root}\ncat > {role}.sh\nsetsid bash {role}.sh </dev/null > {role}.log 2>&1 &\necho $! > {role}.pid",
        cmd.encode(),
    )


with cf.ThreadPoolExecutor(3) as pool:
    list(pool.map(stage, [42, 35, 36]))
    launch(42, "master")
    list(pool.map(launch, [42, 35, 36], ["prefill", "decode", "swing"]))
