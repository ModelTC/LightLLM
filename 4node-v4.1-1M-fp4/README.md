# H100 Multi-Topology (`3P1D` / `2P1D` / `2P2D` / `1P1D`) 1M MXFP4 DeepSeek-V4.1 Launch Suite

Active default profile: **`V41_4P2D_PROFILE=cykj4s-4k-ack`**
Active default topology: **`PD_MASTER_MODE=3p1d`** (`4× 8×H100 80GB`, **Cluster L2 auto-enabled**)

## Default Node Assignments
| Mode | Nodes | M0 (Master) | Prefill (`P*`) | Decode (`D*`) | Cluster L2 |
| --- | ---: | --- | --- | --- | --- |
| **`3p1d`** (default) | 4 | `.229:60011` | `P0=.229`, `P1=.182`, `P2=.166` | `D0=.143` | **Auto-ON** (`P0,P1,P2`) |
| **`2p1d`** | 3 | `.229:60011` | `P0=.229`, `P1=.182` | `D0=.143` | **Auto-ON** (`P0,P1`) |
| **`2p2d`** | 4 | `.229:60011` | `P0=.229`, `P1=.182` | `D0=.143`, `D1=.166` | **Auto-ON** (`P0,P1`) |
| **`1p1d`** | 2 | `.229:60011` | `P0=.229` | `D0=.143` | **Auto-OFF** |

## Optimization Defaults Enabled
- **Profile**: `cykj4s-4k-ack` (16 HTTP workers, `master_max_reqs=128`, `prefill_tokens=4096`, `LIGHTLLM_PD_TEXT_ACK=1`, `LIGHTLLM_PD_BACKFILL_CHUNKS=4`, `LIGHTLLM_PD_STAGED_KV_TOKENS=524288`, `LIGHTLLM_PD_BOUNDED_BACKFILL=short8`, `LIGHTLLM_PD_COALESCE_PREFILL=1`, `cache_srpt`, `LIGHTLLM_PD_RELEASE_ON_DECODE=1`).
- **MXFP4 MegaMoE**: `LIGHTLLM_FLASHINFER_GIN=1`, `LIGHTLLM_FLASHINFER_GIN_FP4=mxfp4`, optional `FLASHINFER_MOE_EP_KNOB_CACHE` & `LIGHTLLM_FI_GIN_SYMM_ARENA_MB`.
- **SM90 Indexer + 4K Chunked Prefill Opts**: `LIGHTLLM_DSV41_INDEXER_WORKSPACE=1`, `LIGHTLLM_DSV41_INDEXER_DEEPGEMM_NEXTN2=1`, `LIGHTLLM_DSV41_PREFILL_LOGITS_BUDGET_MB=512` (overridable to `1024`).
- **Memory Tuning**: `PREFILL_MEM_FRACTION=0.85`, `DECODE_MEM_FRACTION=0.79` (`--enable_mps`, DSpark `mtp_step=5`, `--mtp_dynamic_verify`).
- **Cluster L2**: Auto-ON when `NUM_P_NODES >= 2` (override `CLUSTER_L2_ENABLE=0` for ablations). Requires identical `/root/.lightllm/cluster_l2.key` and shared fresh `LIGHTLLM_RUN_ID` across M0 + all P nodes.

## Launch Commands (`3p1d` Example)
```bash
export LIGHTLLM_RUN_ID=v41-3p1d-fp4-r01
export PD_MASTER_MODE=3p1d
# On 10.119.19.229 (M0 + P0):
./launch_pd_master.sh
./launch_prefill.sh 0
# On 10.119.19.182 (P1):
./launch_prefill.sh 1
# On 10.119.19.166 (P2):
./launch_prefill.sh 2
# On 10.119.19.143 (D0):
./launch_decode.sh 0
```
