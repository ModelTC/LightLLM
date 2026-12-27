# H100 Multi-Topology (`3P1D` / `2P1D` / `2P2D` / `4P1D` / `1P1D`) 1M MXFP4 DeepSeek-V4.1 Launch Suite

Active default profile: **`V41_4P2D_PROFILE=cykj4s-4k-ack`**
Active default topology: **`PD_MASTER_MODE=3p1d`** (`4× 8×H100 80GB`, **Cluster L2 auto-enabled**)
Full benchmark, accuracy, and roofline report: [replay-report-20261227.md](replay-report-20261227.md)

## Supported Topologies & Role Placement
Pass explicit `PREFILL_HOSTS_CSV`, `DECODE_HOSTS_CSV`, `PD_MASTER_IP`, and a fresh `LIGHTLLM_RUN_ID` when deploying on new pods (do not rely on fallback `.19.*` IPs in `config.txt`).

| Mode | Nodes | M0 (Co-located on P0 w/ NUMA `taskset`) | Prefill (`P*`) | Decode (`D*`) | Cluster L2 | Recommended Use |
| --- | ---: | --- | --- | --- | --- | --- |
| **`2p1d`** | 3 | `P0:60011` (`taskset -c 84-95,116-127`) | `P0, P1` | `D0` (dedicated MPS) | **Auto-ON** (`2` peers) | High-cache multi-turn (`2d8cf33b`: `87.34M/node` SS) |
| **`3p1d`** *(default)* | 4 | `P0:60011` (`taskset -c 84-95,116-127`) | `P0, P1, P2` | `D0` (dedicated MPS) | **Auto-ON** (`3` peers) | Unfiltered / single-turn heavy (`da4331f2`) |
| **`2p2d` / `3p2d` / `4p1d`** | 4–5 | `P0:60011` (`taskset -c 84-95,116-127`) | `P0..P(N-1)` | `D0..D(M-1)` | **Auto-ON** | Custom P:D scaling (`manager.py` parses `xPyD` natively) |
| **`1p1d`** | 2 | `P0:60011` | `P0` | `D0` (dedicated MPS) | **Auto-OFF** | Accuracy evaluation (Damocles) & bring-up |

> **Critical Placement Rule**: Never co-locate `M0` on `D0`. When co-locating `M0` on `P0` (128-core host), isolate CPUs via `taskset -c 84-95,116-127` for `M0` and `taskset -c 0-83,96-115` for `P0`.

## Production Optimization Defaults (`r05` + `cykj4s-4k-ack`)
- **PD Profile (`cykj4s-4k-ack`)**: `16` HTTP workers, `prefill_tokens=4096`, `LIGHTLLM_PD_TEXT_ACK=1`, `LIGHTLLM_PD_BACKFILL_CHUNKS=4`, `LIGHTLLM_PD_STAGED_KV_TOKENS=524288`, `LIGHTLLM_PD_BOUNDED_BACKFILL=short8`, `LIGHTLLM_PD_ADAPTIVE_STAGE=1`, `LIGHTLLM_PD_COALESCE_PREFILL=1`, `cache_srpt`, `LIGHTLLM_PD_RELEASE_ON_DECODE=1`.
- **SM90 EP8 MXFP4 MegaMoE**: `LIGHTLLM_FLASHINFER_GIN=1`, `LIGHTLLM_FLASHINFER_GIN_FP4=mxfp4`, `h100_ep8_mxfp4.json`, `LIGHTLLM_FI_GIN_SYMM_ARENA_MB=368` (P) / `128` (D), `LIGHTLLM_DSV4_FP8_WO_A=1`.
- **`r04` Decode + `r05` 4K Prefill Kernels**: `LIGHTLLM_DSV41_INDEXER_WORKSPACE=1`, `LIGHTLLM_DSV41_INDEXER_DEEPGEMM_NEXTN2=1`, `LIGHTLLM_DSV41_INDEXER_DENSE_GROUPED=1`, `LIGHTLLM_MHC_ASYNC_PROJ=1`, `LIGHTLLM_ENGRAM_PREFILL_PREFETCH=1`, `LIGHTLLM_MHC_PREFILL_FUSE=1`, `LIGHTLLM_DSV41_INDEXER_PREFILL_OPT=1`, `LIGHTLLM_DSV41_PREFILL_LOGITS_BUDGET_MB=512`.
- **Memory & Multimodal Safety**:
  - Prefill: `PREFILL_MEM_FRACTION=0.82`, `CPU_CACHE_SIZE=768`, `--cache_capacity 4096 --embed_cache_storage_size 64` (prevents multimodal `429` deadlock on 168-image requests), `LIGHTLLM_CLUSTER_L2_MAX_PAGES=64` (512K prefix), `LIGHTLLM_CLUSTER_L2_WINDOWS=8`.
  - Decode: `DECODE_MEM_FRACTION=0.775` (or `0.79` override), `--enable_mps`, `--running_max_req_size 512`, DSpark `mtp_step=5` + `--mtp_dynamic_verify`.
  - Master: `--cache_capacity 4096`; default `MASTER_MAX_REQS=128` (`2,048` slots), bump to **`MASTER_MAX_REQS=192`** (`3,072` slots) for `3P1D`/`4P1D` or unfiltered traces with long-output singletons.
- **Teardown Safety**: Always run `./cleanup_node.sh` when stopping/restarting nodes so detached SysV shared-memory segments (`ipcs -m` with `nattch=0`) are cleaned up before relaunch.

## Launch Commands (`3p1d` Example)
```bash
export LIGHTLLM_RUN_ID=v41-3p1d-fp4-r01
export PD_MASTER_MODE=3p1d
export PD_MASTER_IP=<P0_IP>
export PREFILL_HOSTS_CSV=<P0_IP>,<P1_IP>,<P2_IP>
export DECODE_HOSTS_CSV=<D0_IP>
export MASTER_MAX_REQS=192
export PREFILL_MEM_FRACTION=0.82

# On P0 (M0 + P0 with NUMA isolation):
taskset -c 84-95,116-127 bash launch_pd_master.sh
taskset -c 0-83,96-115   bash launch_prefill.sh 0

# On P1, P2:
bash launch_prefill.sh 1
bash launch_prefill.sh 2

# On D0 (dedicated Decode node):
bash launch_decode.sh 0
```
