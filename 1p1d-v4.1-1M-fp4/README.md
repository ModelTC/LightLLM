# H100 1P1D · 1M · FP4 DeepSeek-V4.1 (`cykj4s-4k-ack`)

Two 8× NVIDIA H100 80GB HBM3 (SM90) pods running 1M-context DeepSeek-V4.1-Flash with **SM90 EP8 FP4 MegaMoE**, **Hopper VerifyWorkspace sparse indexer**, **DSpark5 dynamic speculative decoding**, **CUDA MPS on Decode**, and the **`cykj4s-4k-ack`** replay-tuned profile as the **active default** (with Cluster L2 disabled since there is only one P node).

## Topology

| Role | Pod IP | GPUs | Ports | Command |
| --- | --- | --- | --- | --- |
| **M0** (`pd_master`) | `10.119.19.229` | CPU only | `60011` (HTTP, 16 workers) | `bash launch_pd_master.sh` |
| **P0** (`prefill`) | `10.119.19.229` | 8× H100 (`tp=8, dp=8, nnodes=1`) | `8019` (HTTP), `28793` (NCCL) | `bash launch_prefill.sh` |
| **D0** (`decode`) | `10.119.19.143` | 8× H100 (`tp=8, dp=8, nnodes=1`, `--enable_mps`) | `8121` (HTTP), `28901` (NCCL) | `bash launch_decode.sh` |

- **Interconnect**: 8× 400Gbps InfiniBand HCAs (`mlx5_0, mlx5_1, mlx5_4..9`, SM lid 501, `nvidia_peermem` + `CAP_IPC_LOCK`) for NIXL/UCX cross-pod KV transfer (`UCX_IB_ALLOC=mmap,heap`, `UCX_NET_DEVICES=eth0,mlx5_0:1,mlx5_1:1,mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_9:1`, `NCCL_SOCKET_IFNAME==eth0`, `GLOO_SOCKET_IFNAME=eth0`).
- **Host Memory**: 2.0 TiB RAM & 928 GiB `/dev/shm` per pod (fits 202.8 GiB CPU UVA Engram + 512 GiB CPU KV cache cleanly).
- **Local Cache (Cluster L2 Disabled)**: P0 retains `--enable_cpu_cache --cpu_cache_storage_size 512` and `--enable_disk_cache --disk_cache_storage_size 5120` (47 TiB free on `/root/.cache`). All `LIGHTLLM_CLUSTER_L2_*` vars are explicitly unset. Set `CPU_CACHE_SIZE=32` during rapid bring-up/smoke iteration to avoid the ~6–7 min 512 GiB CUDA unpin teardown on SIGTERM.

## Active Profile: `V41_4P2D_PROFILE=cykj4s-4k-ack` (Default)

| Parameter / Env Var | Role | Value |
| --- | --- | --- |
| `--httpserver_workers` | M0 / P0 / D0 | `16` |
| `--running_max_req_size` | M0 / P0 / D0 | `128` (2048 total) / `512` / `1024` |
| `--batch_max_tokens` / `--chunked_prefill_size` | P0 | `4096` / `4096` |
| `LIGHTLLM_PD_TEXT_ACK` | M0 | `1` |
| `LIGHTLLM_PD_RELEASE_ON_DECODE` | M0 | `1` |
| `LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS` | M0 | `0` |
| `LIGHTLLM_PD_PREFER_FIT` / `LIGHTLLM_PD_CHUNK_COST` | P0 | `1` / `1` |
| `LIGHTLLM_PD_STAGED_KV_TOKENS` | P0 | `524288` |
| `LIGHTLLM_PD_BOUNDED_BACKFILL` / `LIGHTLLM_PD_BACKFILL_CHUNKS` | P0 | `short8` / `4` |
| `LIGHTLLM_PD_COALESCE_PREFILL` | P0 | `1` |
| `--prefill_queue_strategy` | P0 | `cache_srpt` |
| `--mtp_mode` / `--mtp_step` / `--mtp_dynamic_verify` | P0 / D0 | `dspark` / `5` / enabled on D0 |
| `--enable_mps` + `DP_MAX_FREE_FILL=1` + `ASYNC_OUTPUT=1` | D0 | enabled |
| `LIGHTLLM_FLASHINFER_GIN_FP4` (`@megamoe` hook) | P0 / D0 | `mxfp4` (overrideable) |
| `LIGHTLLM_DSV41_INDEXER_WORKSPACE` (`@indexer-opt` hook) | P0 / D0 | `1` (overrideable) |

## Model Selection

Default (`V41_MODEL_PRESET=v56`, apples-to-apples vs `fe1c2bf9`):
- `MODEL_DIR=/mnt/vqa/hongjiawei/delivery/sensenova-flash-763b-v56-all-step927-fp8-b128`
- `MTP_DRAFT_MODEL_DIR=/mnt/openrouter/model-weights/DeepSeek-V4.1-Flash-1017-FP8`

Switch to **v62-step871**:
```bash
export V41_MODEL_PRESET=v62
# Sets MODEL_DIR=/mnt/openrouter/model-weights/sensenova-flash-763b-v62-step871-fp8-b128
# and  MTP_DRAFT_MODEL_DIR=.../sensenova-flash-763b-v62-step871-fp8-b128/draft
```
Explicit `MODEL_DIR` and `MTP_DRAFT_MODEL_DIR` env vars always take precedence over `V41_MODEL_PRESET`.

## Dry-Run Verification (`LIGHTLLM_PRINT_ARGV=1`)

```bash
cd /mnt/openrouter/wanzihao/lightllm-1p1d-fp4/1p1d-v4.1-1M-fp4
LIGHTLLM_PRINT_ARGV=1 LIGHTLLM_PRINT_ENV=1 bash launch_pd_master.sh | tr "\0" "\n"
LIGHTLLM_PRINT_ARGV=1 LIGHTLLM_PRINT_ENV=1 bash launch_prefill.sh   | tr "\0" "\n"
LIGHTLLM_PRINT_ARGV=1 LIGHTLLM_PRINT_ENV=1 bash launch_decode.sh    | tr "\0" "\n"
```

## Launch, Health Check, Eval & Replay (Phase 2)

```bash
# 1. Start M0 on 10.119.19.229, wait for :60011/v1/models, then start P0 (.229) & D0 (.143):
export LIGHTLLM_RUN_ID=v41-1p1d-fp4-r01
bash 1p1d-v4.1-1M-fp4/launch_pd_master.sh
bash 1p1d-v4.1-1M-fp4/launch_prefill.sh
bash 1p1d-v4.1-1M-fp4/launch_decode.sh

# 2. Verify all 16 master workers + 1P + 1D registration:
bash scripts/health_check_1p1d.sh http://10.119.19.229 60011 16

# 3. Accuracy, streaming/tool, 64K-128K long-context, and GSM8K + truncation gate:
/opt/conda/bin/python scripts/eval_sanity_gsm8k.py \
  --base-url http://10.119.19.229:60011/v1 \
  --model DeepSeek-V4.1-Flash-FP8 \
  --suite all --num-gsm8k 50 --longctx-lengths 65536,131072

# 4. Benchmark platform 0.2x replay (dry-run by default; pass --submit to launch):
python3 scripts/submit_replay.py --mode smoke --factor 0.2
python3 scripts/submit_replay.py --mode smoke --factor 0.2 --submit --watch
python3 scripts/submit_replay.py --mode full  --factor 0.2 --submit --watch
```
