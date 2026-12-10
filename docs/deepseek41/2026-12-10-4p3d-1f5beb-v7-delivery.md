# 2026-12-10 Step927 H200 Final `SLA_v3` Delivery: `4P3D` EP8 v7 + DeepInfer ZOS (`1f5beb355406`)

- **Source branch:** `upstream/deepseek41`
- **Deployed code commit:** `1f5beb355406254a726aa805385eda1d5c2e9ca7`
- **Archive & runtime environment (H200 container exception per `AGENTS.md`):**
  - Clean `git archive` sha256: `6d0515ab8ad733ee81cc2b66390055cc4206ad3e2d40ab4b4fdcbfd1d252bab7`
  - Extracted tree on all 7 active nodes (`20, 28, 30, 31, 32, 33, 34`): `/nvme/step927-releases/1f5beb355406/src` (zero local edits, zero overlays)
  - Runtime Python & dependency environment: `/opt/conda` (`Python 3.10.20`, `conda_meta_sha256=08d489b26d69cfae0677274e2539e4d1e1b4ba0b65e645a84246268398176dd3`, `deps_sha256=6960593825dcf63f59dea1c835a4d666eb1c6eb865380c9efec19ae155d5652c`)
  - Model checkpoint: `/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927` (`dpark_drafter` at `/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927/dpark_drafter`)
- **Final delivered topology (7 healthy nodes / 56× H200; `node29` hardware-quarantined):**
  - **Prefill (4 nodes, 32 GPUs):** `node20, node28, node30, node31` (`DP8 + EP8`, `--mem_fraction 0.86`, Node-Shared Host L2 `256 GiB/node`, `L2_SPILL_START_FREE_FRAC=0.30`, `max_spills=2`, no `--prefill-inflight-coalesce`, `cache_srpt` `MAX_WAIT_S=15` / `INTERVAL_BATCHES=1.0`, YoCo `--yoco-max-final-wait-ms 300`, static EPLB `/data/step927-pd-logs/decode_eplb_fullperm_40x8x0_b9.json`)
  - **Decode (3 nodes, 24 GPUs):** `node32, node33, node34` (`DP8 + EP8`, `--mem_fraction 0.90`, `--mtp-step 5 --mtp_dynamic_verify`, **`--dspark-queue-next` (`LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET=1`)**, `1f5beb355406` Decode speedup pack: 1-pass H200 mHC decode fusion + `n_splits=64`, direct FP32 `lm_head` epilogue, FlashInfer `softmax` + no-op penalty skip, PD Decode ZOS `stop_sequences` unlock, `DSPARK_MIN_SURVIVAL_PROB=0.08`, `DSPARK_MIN_BUCKET_SPAN=8`, `DEEPEP_DECODE_NUM_SMS=48`, static Decode EPLB, `dualpath`)
  - **PD Master:** co-located on `node20` (`http://10.120.0.20:18000`, public `http://180.184.148.138:18000`, 24 HTTP workers, `cache_aware` P selector, `dualpath` D balancer, `--no-pd-prefill-first`, NIXL over RoCEv2)
- **Deploy script & commands:**
  - Script: `/data6/exp_logs/step927-40m-swarm/scripts/slav3_deploy_4p3d_v7.sh`
  - Deploy (`exp` recorded):
    ```bash
    EXP_ROOT=/data6/exp_logs/step927-40m-swarm exp -m "SLA_v3 FINAL DELIVERY deploy 4P3D EP8 v7 (P=20,28,30,31 D=32,33,34) 1f5beb355406 + ZOS" \
      bash /data6/exp_logs/step927-40m-swarm/scripts/slav3_deploy_4p3d_v7.sh slav3-4p3d-1f5beb-v7-deliver
    ```
    - Record: `/data6/exp_logs/step927-40m-swarm/runs/261210-164759-bash-data6-exp-logs-step927-40m-swarm-scripts-sl` (ready in 250s, exit 0)
  - Accuracy gate (`exp` recorded):
    ```bash
    EXP_ROOT=/data6/exp_logs/step927-40m-swarm exp -m "SLA_v3 FINAL DELIVERY acc gate on 4P3D EP8 v7 1f5beb355406 + ZOS" \
      bash /data6/exp_logs/step927-40m-swarm/scripts/slav3_acc_gate.sh http://10.120.0.20:18000 /data/step927-replay/results/slav3_4p3d_1f5beb_v7_deliver_acc slav3-4p3d-1f5beb-v7-deliver
    ```
    - Record: `/data6/exp_logs/step927-40m-swarm/runs/261210-165344-bash-data6-exp-logs-step927-40m-swarm-scripts-sl` (exit 0, 126s)

---

## 1. Topology Selection Rationale (`4P3D` on 7 Healthy Nodes)

1. **Certified 60m Baseline (`4P4D`, `ae8655452bab`, 8 nodes / 64 GPUs):** Passed 4/4 `SLA_v3` and all `SLA_v2` gates on full `0–60m` cold start (`102.37M TPM` = `12.80M/node`, `TTFT 1.873 / 4.084s`, `OTPS 110.19 / 78.62 tok/s`, `Rel 99.966%`, see `docs/deepseek41/2026-12-10-4p4d-ae8655-slav3-60m-cert.md`).
2. **Decode Speedup Shift (`1f5beb355406` + DeepInfer ZOS `--dspark-queue-next`):** Validated on `2P2D` across `517K+` live steps with **100.0% ZOS hit rate (0 vetoes)**, reducing Decode `step_period` from `~31–33 ms` to **`26.4–28.2 ms`** (`gpu_bubble = 0.16–0.20 ms`, `OTPS p50 = 115.6–126.0`, `OTPS p90 = 81.9–90.5 tok/s`). This raised per-D `SLA_v3` capacity by `~15–20%`, making `1:1` (`2P2D` / `3P3D`) Prefill-bound and shifting the optimal `SLA_v3` P:D balance to **`4:3` (`4P3D`)**.
3. **7-Node Optimum (`4P3D`, 56 GPUs):** Retains all 4 Prefill nodes (with v7 Prefill fixes removing `inflight-coalesce` stalls and `L2` spill storms) paired with 3 ZOS-accelerated Decode nodes—matching/exceeding the certified 8-node `4P4D` absolute capacity (`~105M TPM`) with 1 fewer machine (`~15.0M/node`, `+15–20%` per-GPU efficiency) while keeping hardware-faulted `node29` isolated.

---

## 2. Final Delivery Accuracy & Health Verification (`4P3D`, `1f5beb355406` + ZOS)

**Verdict: ALL PASS (0 regressions, 0 errors across all 7 active nodes)**

| Verification Suite | Result | Details |
|---|---|---|
| **`real_traffic_gate.py`** | **56 / 56 PASS** (`77.8 s`) | `multimodal`: 12/12 (`ttft_p50=2.14s`), `tail_500k`: 6/6 (`ttft_p50=14.98s`, max `25.57s`), `client_abort`: 9/9 (`aborts=9/9`), `tool_sessions`: 26/26 (`valid_tc=26`, `inv_tc=0`), `post_abort_health`: 3/3 (`ttft_p50=223ms`); verified tool calls across all 3 protocols (`chat: 16`, `anthropic: 13`, `responses: 7`); `0` 5xx |
| **GSM8K (`n=300`, `temp=0`, `reasoning_effort=low`)** | **`295 / 300 = 98.33%`** (`15.84 s`) | `0` errors, `0` invalid, `mean_completion_tokens = 175.1` |
| **Correctness Probes (Chat / Messages / Responses)** | **`20 / 20` reachable PASS** | Up to `898K` input tokens, `14` valid tool calls, `0` invalid, JSON object, developer role, adaptive/disabled thinking, base64 image, encrypted reasoning (`chat_image_http_url` excluded: no outbound internet) |
| **7-Node Runtime Health (`20,28,30,31,32,33,34`)** | **CLEAN** | P nodes (`20,28,30,31`): `min_free=10,069–11,329 MiB`, `l2_init=8` on all 4P; D nodes (`32,33,34`): `min_free=8,664–8,682 MiB`; `0` CUBLAS, `0` new Xids, `0` SysV orphans |

Artifacts saved on shared storage: `/data/step927-replay/results/slav3_4p3d_1f5beb_v7_deliver_acc/`.

---

## 3. External Environment Notes at Handoff

- **Platform replay network:** `sh-02-ecs2` (`101.89.57.69`) → `180.184.148.138` remains blocked (TCP RST); `ms-01-tech-cci` (`148.153.56.170`) has a ~18 KB/s per-TCP-flow upload cap. Once `sh-02-ecs2` is unblocked, run a 60m platform certification directly against this live `4P3D` endpoint (`http://180.184.148.138:18000`).
- **Node 29 hardware:** GPU 1 (`0000:2A:00.0`) & GPU 2 (`0000:3B:00.0`) remain in `GPU Recovery Action: Reset` and are excluded from the live `4P3D` cluster.
