# Step927 H200 Overnight PD Certification Run Record (`6P1D` / `5P1D` / `3P1D`, 2026-12-09)

- **Source branch:** `upstream/deepseek41`
- **Source commit (final certified stack):** `5100c1da6503c6f322f5483bc8624a0e4d9721ec`
  - Prior milestone commits in the same overnight ladder: `42f5b63ed5cbc97fc3d532ba17c4825b546c6354`, `55c441c0b57ac09aa3fa4abd8191f6935dc3c383`, `a958d7663ddbeed29fb027399175a6dddfb7c923`
- **Image / `git archive` workflow (H200 development containers, per `AGENTS.md`):**
  - Clean `git archive` export of `5100c1da6503c6f322f5483bc8624a0e4d9721ec`:
    - `archive_sha256`: `c9fede8c727ef772bb62d0ea1bfd4d465a5e521b56b4982ad2fe1cb8e69da7b9`
  - Runtime environment (identical across all H200 nodes):
    - Python: `/opt/conda/bin/python` (`Python 3.10.20`)
    - `/opt/conda/conda-meta` checksum (`conda_meta_sha256`): `08d489b26d69cfae0677274e2539e4d1e1b4ba0b65e645a84246268398176dd3`
    - `/opt/lightllm-1017/deps` checksum (`deps_sha256`): `6960593825dcf63f59dea1c835a4d666eb1c6eb865380c9efec19ae155d5652c`
    - Zero local edits, zero source overlays.

## Headline Result & Chosen Topology

- **Winning Topology:** **`6P1D` (7 nodes / 56x H200 GPUs: `node20,28,29,30,31,32` Prefill + `node33` Decode; `node34` idle)**
  - **Best Certified Steady (`3–30m`) `OFFICIAL_SLA_v2 = PASS`:** **`r30` (`0.5357%/GPU`)** — **8/8 PASS** with large margins (`turn-0 = 267.0ms`, `net_dispatch = 279.6ms`, `TTFT S/M/L = 3.37 / 7.25 / 17.86s`, `TPOT p90 = 25.735ms`, `Rel (excl >1M) = 99.968%`, `Tool calls = 20,490/20,490`, `0` new Xids, `[DIAG] 108.87M` total TPM / `15.55M` TPM/node, `cache_hit = 69.12%`).
  - **Best Certified Full (`0–30m`, 0-cache cold start) + Steady (`3–30m`) `OFFICIAL_SLA_v2 = PASS`:** **`r27` (`0.4821%/GPU`, task `f8d2cfec`)** — **DUAL 8/8 PASS** on BOTH `0–30m` full cold start (`turn-0 = 204.1ms`, `net_dispatch = 209.2ms`, `TTFT S/M/L = 3.11 / 7.81 / 25.62s`, `TPOT = 23.635ms`, `Rel = 99.967%`, `Tool calls = 20,135/20,135`, `[DIAG] 96.77M` TPM / `13.82M` TPM/node) AND `3–30m` steady (`turn-0 = 199.0ms`, `TTFT S/M/L = 2.91 / 6.20 / 15.18s`, `TPOT = 24.111ms`, `Rel = 99.964%`, `[DIAG] 97.39M` TPM / `13.91M` TPM/node), **`0` Xids across all 7 nodes**!
  - **Why `6P1D` beat `3P1D` and `5P1D`:** After eliminating all Decode host/GC/XGrammar stalls, a single 8x H200 Decode node holds `TPOT p90 <= 28.0ms` serving up to **6 Prefill nodes** (`~65` active reqs/rank, `step_period = 47.8ms`, `gpu_bubble = 0.9ms`, `accept_len = 2.8`). Shifting the PD ratio from `3P1D` (75% P GPUs) -> `5P1D` (83.3% P GPUs) -> `6P1D` (85.7% P GPUs) converted unused Decode TPOT headroom directly into `+14.3%` higher Prefill GPU share and `+100%` cluster RadixCache capacity.

## Exact Commands

### Clean `git archive` Build & `6P1D` Deployment

```bash
EXP_ROOT=/data6/exp_logs/step927-p4-laneA exp -m "Phase6 7-Node 6P1D 5100c1da65 clean deploy" -- \
  bash /data6/llm-bench-tools/deploy_pd.sh \
    --tag p6-6p1d-5100c1-debug-p4-r30-30m \
    --commit 5100c1da6503c6f322f5483bc8624a0e4d9721ec \
    --p-nodes 20,28,29,30,31,32 \
    --d-nodes 33 \
    --master-node 20 --master-port 18000 --master-workers 8 \
    --no-pd-prefill-first \
    --mtp-step 5 --chunked-prefill-size 8192 \
    --prefill-mem-fraction 0.89 --decode-mem-fraction 0.88 \
    --cpu-cache-gb 0 --decode-gc-freeze \
    --decode-moe-b128 --decode-static-eplb /data/step927-pd-logs/decode_eplb_fullperm_40x8x0_b9.json \
    --dspark-dense-b128 --dspark-queue-next --dspark-draft-graph-grow-step 8 \
    --deepep-decode-num-sms 48 --yoco-skip-decoder --yoco-encoder-only-swa \
    --decode-dp-balancer dualpath --pd-decode-balancer dualpath \
    --pd-selector-strategy cache_aware \
    --cache-aware-uncached-cost --cache-aware-threshold 0.25 --cache-aware-rel-threshold 2.5 \
    --cache-tree-max-nodes 24000000 --pd-cache-inflight-reserve \
    --prefill-dp-balancer tiered_cache_aware --dp-cache-aware-uncached-cost \
    --dp-cache-aware-cache-threshold 0.25 --dp-cache-aware-rel-threshold 2.5 \
    --prefill-queue-strategy hrrn_resume \
    --hrrn-base-credit-tokens 4096 --hrrn-max-wait-s 6 --hrrn-max-wait-interval 1.5 \
    --enable-prefill-eplb --eplb-step-interval 200 --eplb-gain-threshold 0.10 \
    --prefill-inflight-coalesce --prefill-enable-overlap --prefill-timelog-every 100 \
    --enable-mps --log-level debug
```

### Official LLM Bench Platform Test & `SLA_v2` Grading

```bash
# Official platform 30m replay (TEST env, sh-02-ecs2, dataset ee9aefac..., clean 0-cache cold start):
#   session_ratio=30, duration_minutes=30, proc=4, vus=1000 (API clamps vus<=1000)
# Graded with /data6/llm-bench-tools/sla_check.py (both 0-30m full and --warmup-minutes 3 steady):
python3 /data6/llm-bench-tools/sla_check.py \
  --csv /data6/exp_logs/step927-p4-laneA/cert_6p1d_5100c1_debug_p4_r30_30m/requests.csv \
  --nodes 7 --ratio 30 --official-platform
python3 /data6/llm-bench-tools/sla_check.py \
  --csv /data6/exp_logs/step927-p4-laneA/cert_6p1d_5100c1_debug_p4_r30_30m/requests.csv \
  --nodes 7 --ratio 30 --warmup-minutes 3 --official-platform
```

## Official 30-Minute `SLA_v2` Certification Matrix (`3P1D` vs `5P1D` vs `6P1D`)

Every run below was executed on the **OFFICIAL LLM Bench platform (`TEST` env, `sh-02-ecs2`, dataset `ee9aefac...`, 30 minutes)** after a **clean 0-cache cold-start restart** of all cluster nodes (`0` new Xids, `0` IMA/OOM/CUBLAS/Runtime across all runs).

| Topology (GPUs) | Commit | Ratio (`ratio/GPU`) | Window | `SLA_v2` | Turn-0 / Net p99 (`<=5s`) | TTFT S/M/L p90 (`<=5/10/30s`) | TPOT p90 (`<=30ms`) | Rel excl `>1M` (`>=99.9%`) | `excl >1M` / `hung>60s` | Cache Hit | `[DIAG]` Total / Per-Node TPM | Task ID |
|---|---|---:|---|---|---|---|---:|---:|---|---:|---:|---|
| `3P1D` (32) | `a958d766` | `r22` (`0.6875%`) | `0–30m` / `3–30m` | FAIL / FAIL | `201.2s` / `201.3s` | `60.7/84.6/156.1s` / `63.9/86.6/153.3s` | `20.78` / `21.09ms` | `98.026%` / `98.025%` | `21/361` / `18/356` | `67.0%` / `71.0%` | `57.8M` / `14.5M` | `e5a6a778` |
| `3P1D` (32) | `55c441c0` | `r18` (`0.5625%`) | `0–30m` / `3–30m` | FAIL / FAIL | `286.8` / `288.0ms` | `12.8/47.2/124.9s` / `12.8/46.0/115.5s` | `17.60` / `17.79ms` | `99.629%` / `99.651%` | `21/69` / `18/64` | `60.9%` / `64.1%` | `60.5M` / `15.1M` | `23cc7293` |
| `3P1D` (32) | `42f5b63e` | `r15` (`0.4688%`) | `0–30m` / `3–30m` | FAIL (6/8) / FAIL (6/8) | `256.6` / `252.5ms` | `4.03/17.70/51.31s` / `3.76/11.27/32.38s` | `16.64` / `16.80ms` | `99.966%` / `99.963%` | `19/54` / `16/51` | `59.4%` / `62.4%` | `52.5M` / `13.1M` | `df44cf86` |
| `5P1D` (48) | `42f5b63e` | `r28` (`0.5833%`) | `0–30m` / `3–30m` | FAIL (5/8) / FAIL (6/8) | `442.6` / `450.1ms` | `5.26/22.45/63.08s` / `4.80/13.26/32.85s` | `24.50` / `25.05ms` | `99.950%` / `99.958%` | `31/159` / `27/153` | `64.7%` / `68.0%` | `100.7M` / `16.8M` | `35127750` |
| `5P1D` (48) | `42f5b63e` | `r25` (`0.5208%`) | `0–30m` / **`3–30m`** | FAIL (6/8) / **`8/8 PASS`** | `361.5` / **`363.6ms`** | `3.69/12.27/41.42s` / **`3.37/8.11/20.90s`** | `23.04` / **`23.48ms`** | `99.964%` / **`99.961%`** | `29/154` / `25/149` | `63.5%` / `66.9%` | `89.0M` / `14.8M` | `9c42aa2f` |
| `6P1D` (56) | `5100c1da` | `r32` (`0.5714%`, `p2`) | `0–30m` / `3–30m` | FAIL / FAIL (drift only) | `7.69s` / `7.75s` | `3.82/14.14/42.56s` / `3.57/8.18/20.08s` | `27.96` / `28.62ms` | `99.972%` / `99.969%` | `35/208` / `31/200` | `66.2%` / `69.6%` | `115.2M` / `16.5M` | `5a47f56b` |
| `6P1D` (56) | `5100c1da` | `r32` (`0.5714%`, `p4`) | `0–30m` / `3–30m` | FAIL / FAIL (drift only) | `6.19s` / `6.44s` | `3.78/13.64/43.18s` / `3.53/8.09/20.56s` | `27.24` / `27.95ms` | `99.970%` / `99.969%` | `35/202` / `31/195` | `65.9%` / `69.2%` | `115.3M` / `16.5M` | `5eec0830` |
| **`6P1D` (56)** | **`5100c1da`** | **`r30` (`0.5357%`, `p4`)** | `0–30m` / **`3–30m`** | FAIL (6/8) / **`8/8 PASS`** | `265.1` / **`267.0ms`** | `3.58/10.23/34.41s` / **`3.37/7.25/17.86s`** | `25.16` / **`25.74ms`** | `99.970%` / **`99.968%`** | `34/173` / `30/168` | `65.8%` / `69.1%` | `108.9M` / `15.6M` | **`33681473`** |
| `6P1D` (56) | `5100c1da` | `r28` (`0.5000%`, `p4`) | `0–30m` / **`3–30m`** | FAIL (7/8, `-217ms` L) / **`8/8 PASS`** | `239.2` / **`238.6ms`** | `3.34/8.82/30.22s` / **`3.09/6.50/15.67s`** | `23.93` / **`24.44ms`** | `99.968%` / **`99.965%`** | `31/167` / `27/161` | `65.3%` / `68.8%` | `101.1M` / `14.4M` | `61bf88d1` |
| **`6P1D` (56)** | **`5100c1da`** | **`r27` (`0.4821%`, `p4`)** | **`0–30m` / `3–30m`** | **`8/8 PASS` / `8/8 PASS`** | **`204.1` / `199.0ms`** | **`3.11/7.81/25.62s` / `2.91/6.20/15.18s`** | **`23.64` / `24.11ms`** | **`99.967%` / `99.964%`** | `31/164` / `27/156` | `65.5%` / `68.9%` | `97.4M` / `13.9M` | **`f8d2cfec`** |

## Landed Code Stack (`upstream/deepseek41`: `cb94a8bd2b^..5100c1da65`, 16 Commits)

1. `cb94a8bd2b` — SM90 B128 PSUM + fused SwiGLU-FP8 Prefill MoE (`-13.8ms/40L`) & next-step runnable-chunk cold DP filling.
2. `7af7ed4dc9` — Defer PD Decode `first_gen_token` publication until all KV transfer tasks succeed (fixes out-of-order `att_state` premature token).
3. `3e5fcda646` — Gate Prefill cross-DP `kv_trans` GPU sync and NCCL barriers on node-wide Gloo vote.
4. `54eef2e399` — vLLM-style post-init Python GC freeze + `untracked_list()` + Gen-2 pause logger across all 5 hot-path processes (`decode gc_pause_ms max = 0.0ms`).
5. `ad85828264` — Decode/Detok/PD-KV noise cleanup + zero-sync `DEBUG` `decode_slow_step` & `pd_decode_slow_handoff` traces.
6. `b2eef5df5b` — Clean `DEBUG` logging overhaul (`clamp_third_party_loggers`, >80% noise deleted) + zero-sync `req_slow_trace` & `prefill_slow_step` traces.
7. `1b00b90918` — PD Master `selection_lock` FIFO convoy fix (`prefetch_prompt_cache` & `reserve_prompt_cache` moved outside lock, `DEFAULT_MAX_EVICT_PER_INSERT 2048 -> 256`; cut `select_ms p90` from `1,925ms -> 20–63ms`).
8. `73f4b70953` — **P0 SHM late-attach lock/buffer clobber & `AtomicShmLock.__exit__` livelock fix** (eliminated `node28` 98%-CPU startup wedge).
9. `5313a620ba` — Zero-copy `wo_a` BF16 BMM output layout (`-6.86ms/40L`, bit-exact) + checked-in Step927 `hidden=5120/K=20480` H200 mHC Triton configs.
10. `d594f13a29` — Disable Hypercorn `--access-logfile -` CLI overrides so health/readiness polls stay silent.
11. `d2ae348f71` — Safe numpy scalar JSON serialization & `try/except` guards in `profiler.py` `DEBUG` traces.
12. `10d8ff1ea5` — Restore `(FileNotFoundError, ValueError)` smart-mode recreation in `shm_utils.py` for dynamic SHM growth.
13. `a958d7663d` — Replace 50ms-polling `filelock.FileLock` with kernel-blocking `fcntl.flock` (`LOCK_SH`/`LOCK_EX`), cutting Prefill `init_reqs_ms` `83ms -> 9ms` (**+35% Prefill goodput**, `eff_unc_tok_s` up to `134.5K tok/s/node`).
14. `55c441c0b5` — **Async GIL-free XGrammar deserialization** (`ThreadPoolExecutor` + `_DigestGrammarCache` + PD `first_gen_token` grammar gate), cutting `t1_to_t2 p99` `15×` (`5,309ms -> 353ms`) and eliminating `2.3s–17.7s` whole-node freezes.
15. `42f5b63ed5` — `pd_master` default Gen-2 GC threshold `(50000, 20, 20)` (`658×` pauses -> `0`) + 1/10 sampled `PrefillTimeLog` Gloo `all_gather` (halved `dp_barrier_ms` `11.7ms -> 5.9ms`).
16. `5100c1da65` — Split `RemotePromptCacheTreeClient` into dedicated read and write RPyC channels.

## Experiment Records & Artifacts

- **Dual `0–30m` + `3–30m` `8/8 PASS` Record (`6P1D 30m r27`, `f8d2cfec`):**
  - Exp record: `/data6/exp_logs/step927-p4-laneA/runs/261209-075919-bash-nvme-sufubao-m39-home-gemini-antigravity-cl`
  - CSV / SLA: `/data6/exp_logs/step927-p4-laneA/cert_6p1d_5100c1_debug_p4_r27_30m/requests.csv`
  - Cluster `DEBUG` logs (`node20`): `/data/step927-pd-logs/p6-6p1d-5100c1-debug-p4-r27-30m/`
- **#1 Certified Steady Record (`6P1D 30m r30`, `33681473`):**
  - Exp record: `/data6/exp_logs/step927-p4-laneA/runs/261209-063317-bash-nvme-sufubao-m39-home-gemini-antigravity-cl`
  - CSV / SLA: `/data6/exp_logs/step927-p4-laneA/cert_6p1d_5100c1_debug_p4_r30_30m/requests.csv`
  - Cluster `DEBUG` logs (`node20`): `/data/step927-pd-logs/p6-6p1d-5100c1-debug-p4-r30-30m/`
- **`6P1D 30m r28` (`61bf88d1`):**
  - Exp record: `/data6/exp_logs/step927-p4-laneA/runs/261209-071624-bash-nvme-sufubao-m39-home-gemini-antigravity-cl`
  - CSV / SLA: `/data6/exp_logs/step927-p4-laneA/cert_6p1d_5100c1_debug_p4_r28_30m/requests.csv`
  - Cluster `DEBUG` logs (`node20`): `/data/step927-pd-logs/p6-6p1d-5100c1-debug-p4-r28-30m/`
- **`5P1D 30m r25` (`9c42aa2f`, first `8/8` steady PASS):**
  - Exp record: `/data6/exp_logs/step927-p4-laneA/runs/261209-042250-bash-nvme-sufubao-m39-home-gemini-antigravity-cl`
  - CSV / SLA: `/data6/exp_logs/step927-p4-laneA/cert_5p1d_42f5b6_debug_p2_r25_30m/requests.csv`
  - Cluster `DEBUG` logs (`node20`): `/data/step927-pd-logs/p6-5p1d-42f5b6-debug-r25-30m/`
- **Bottleneck log parser:** `/data6/llm-bench-tools/parse_bottleneck_logs.py` (synced to `node20:/data/step927-replay/parse_bottleneck_logs.py`, `29/29` self-tests PASS).
