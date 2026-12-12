# Step927 H200 prefill optimization, 2026-12-12

Use [the CP4 profile](scripts/step927_cp4.sh) for this **24-H200, 2P1D** workload. Start at **6%** of sessions (0.25 percentage points per GPU, 4.91–5.20 requests/s across the group). It passed local [SLA v2](SLA.md) on two disjoint samples. The original profile failed both at 6%. Its highest passing 446-second sample was 4%, or 0.1667 points per GPU. The 6% tier is 50% higher. The optimized profile passed 8% once (0.3333 points per GPU) but missed reliability on an independent repeat. We did not locate either saturation point or run a 60-minute platform certification.

| Traffic | Original / optimized v2 | TTFT p90 (s) | Output tok/s/GPU within latency limits | Change |
| --- | --- | --- | --- | --- |
| 4% | PASS / PASS | 11.00 / 2.26 | 119.90 / 131.00 | +9.3% |
| 6% | FAIL / PASS | 40.39 / 3.25 | 96.63 / 186.21 | +92.7% |
| 6% repeat | FAIL / PASS | 14.13 / 3.54 | 154.30 / 181.87 | +17.9% |
| 8% | FAIL / PASS | 39.28 / 3.95 | 143.39 / 253.64 | +76.9% |
| 8% repeat | FAIL / FAIL | 41.03 / 4.77 | 132.24 / 230.52 | +74.3% |

All rows use 446 seconds of arrivals. Initial runs allow 120 seconds of drain. Repeats allow 610 seconds, beyond the 600-second request timeout. Each pair receives the same session sample from the trace. Different tiers and repeats use disjoint session hashes on warmed servers. The diagnostic output rate credits only successful responses **completed during arrivals** that met both their individual input-length TTFT limit and 30 ms TPOT limit. Divide their output tokens by 446 × 24. This differs from the SLA, which grades percentiles over completed requests including the drain. The ordinary output rate during arrivals at 8% rose from 230.65 to 253.68 tok/s/GPU (+10.0%). Most of the increase in qualified output came from returning the first token sooner.

In `full6`, the local grader excluded eight in-flight requests on B. In `confirm6` there were **zero** unfinished requests on either side. B achieved 2,319/2,321 (99.914%), including one HTTP 400 and one timeout after 34,915 streaming chunks. The timeout violates the handoff's separate zero-timeout target. A had the same HTTP 400 and no timeout, but medium and long p90 TTFT exceeded their limits by 5.22 s and 9.22 s. Raw output throughput on B was 2.4% lower in this repeat. Still, 2,242 of 2,246 responses completed in the arrival window met both individual latency limits, compared with 1,899 of 2,233 on A.

At 8% the optimized group sent 2,963 requests in 446 s (6.64 requests/s). All 1,499 tool-call payloads counted by the grader parsed. Three HTTP 400s exceeded context. The local grader also excluded 16 requests still generating after drain, all with first tokens. Counting all 16 as failures would lower reliability from 100% to 99.46%, below target. The original had three additional HTTP 429s and 17 unfinished requests. The 8% repeat below allows every request to reach its client timeout.

In `confirm8`, all sent requests reached a terminal state. After the original cutoff, 9 additional responses on B completed successfully and 2 timed out. Those same two requests (6404 and 10093) timed out on A too. Both returned more than 23,000 streaming chunks on B before timeout. With two other counted HTTP 400s, B had 3,017 successes out of 3,021 eligible requests (99.868%, 0.032 percentage points below target). A had five timeouts, two HTTP 429s and the same two counted HTTP 400s. The repeat has different sessions, so these timeouts cannot be projected onto the unfinished requests from `full8`.

Among the 2,919 matching successful requests in the first 8% run, 95.82% returned the first token sooner on B. Paired p90 fell from 39.303 to 3.967 s. Even the 1,616 pairs with zero **reported** cached tokens on both sides went from 53.328 to 4.407 s. Missing cache usage defaults to zero in the driver. Aggregate cache hit rate was lower on B. Host placement was fixed and natural output lengths varied, so the results measure the deployment as a whole. They do not isolate any one option.

## What changed

| Component | A, original | B, optimized |
| --- | --- | --- |
| Prefill on each host | 8 independent ranks, 8,192-token chunks | Two groups of four ranks split long inputs, 32,768-token chunks, overlapping work and resuming interrupted prompts with `hrrn_resume` |
| Expert execution on Prefill | Default Humming path | B128 with a fixed EP8 expert permutation |
| Routing and scheduling | One Master worker, cache-aware routing | Eight Master workers, account for uncached tokens and outstanding work, coalesce matching requests, batch YOCO phases |
| Prefix storage | Node-shared 256 GiB host L2, 4,096 linear attention cache entries | GPU cache, 8,192 entries, progressive radix publication, host L2 disabled |
| Prefill memory fraction | 0.81 | 0.88 |

Both already skip intermediate YOCO decoder work. Both use fixed roles, no cluster L2, and the same DP8 Decode configuration. Neither arm exercises the cluster miss optimization in this commit. The [previous replay](2026-12-12-cluster-l2-replay.md) found no exported pages. The first iteration below also failed to justify keeping cluster L2 enabled.

## Reproduction

After pushing and fetching `upstream/deepseek41`, the controller resolved `f8912968782a9cbdfa2e99fe996d4daa8e87539b`. Each launch used `git archive --format=tar.gz f8912968782a9cbdfa2e99fe996d4daa8e87539b` with SHA-256 `56f4ec3d97bd4f88fa8802c3a6cd010f9038e9e3b394fb19df2ecaf87806f30d` checked on the six H200 hosts under the container exception in AGENTS.md. No overlay. `v2`, `cp4` and `fast` are separate deployments from this commit. The runtime is `/opt/conda`, and `PYTHONPATH=/nvme/step927-releases/cluster-f8912968782a-<suffix>/src:/opt/lightllm-1017/deps`. See the [runtime hashing commands and checksums](2026-12-12-cluster-l2-1244eb44b.md#reproduction-inputs). Per-host manifests and actual launch commands are in `$EXP_ROOT/evidence-f8912968782a-<suffix>/<node>.tar.gz`.

Each arm has two Prefill hosts and one Decode host, H200 GPUs 0–7 on each. The model is `/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927` with `dpark_drafter`, DSpark step 5 and context 1,048,576. A uses 10.120.0.37 as Master and Prefill, .40 for Prefill and .39 for Decode. B uses .42, .36 and .35 respectively. A retains the [original local configuration](2026-12-12-cluster-l2-replay.md), with cluster sharing off, so the new negative lookup hint is inactive. B tests the entire deployment recipe. The host placement stays fixed within each run.

Client .41 uses the [same trace and driver](2026-12-12-cluster-l2-replay.md#setup) and two concurrent processes. Each uses 2,000 VUs, seed `Fk927`, factor 1, all three streaming protocols, unmodified natural output limits and the same session hashes. Each wrapper takes a run name, percent of sessions, arrival seconds, hash offset and drain seconds. The output directories under `evidence-f8912968782a-<suffix>/<name>/` contain the driver, exact commands, progress, per-request JSONL and both SLA grades with margins (`37.txt` and `42.txt`). The copy on the cluster is under `/data/step927-replay/results/cluster-f8912968782a-<suffix>/`. The independent experiment records under `$EXP_ROOT/runs` are listed by ID. The local v2 grader excludes in-flight cancellations from reliability. The local score is the passing session ratio divided by 24. These short windows cannot establish a production ceiling.

## First iteration with cluster L2

The patch propagates a complete negative Master lookup for the initial segment. This skips a second network probe while preserving the local restore. Incomplete snapshots and timeouts leave the worker probe enabled. B used fixed roles, eight Master workers, DP8, cache SRPT, YOCO phase batching, cluster L2 and Decode delta. A and B used the same release. 98 local checks passed across the cluster, wire, sampling and logprobs tests.

```bash
export EXP_ROOT=/data6/exp_logs/step927-cluster-l2
scripts=$EXP_ROOT/scripts
sha=f8912968782a9cbdfa2e99fe996d4daa8e87539b
exp -m '261212-144459 V2 paired launch' python3 "$scripts/v2_deploy.py" "$sha" v2
exp -m '261212-145300 prime' python3 "$scripts/v2_replay.py" prime 2 60 0.65 45
exp -m '261212-145504 fresh 4%' python3 "$scripts/v2_replay.py" test4 4 120 0.10 90
exp -m '261212-145916 collect' python3 "$scripts/v2_collect.py"
exp -m '261212-145933 stop' python3 "$scripts/v2_stop.py"
```

The 89-request primer produced no HTTP failures. A passed, B missed the medium TTFT gate. The disjoint 4% screen failed on both arms. A and B achieved 55.12 and 36.27 latency-qualified output tok/s/GPU inside the 120-second window, respectively. The comparison changes several settings at once and cannot isolate the hint's cost.

## CP4 prototype

```bash
exp -m '261212-150057 CP4 paired launch' python3 "$scripts/cp_deploy.py" "$sha" cp4
exp -m '261212-150741 restart the two CP4 workers without static placement' python3 "$scripts/cp_retry.py"
exp -m '261212-151134 prime' python3 "$scripts/cp_replay.py" prime 2 60 0.65 45
exp -m '261212-151346 short screen' python3 "$scripts/cp_replay.py" test4 4 120 0.10 90
exp -m '261212-151745 full window' python3 "$scripts/cp_replay.py" full4 4 446 0.17 120
exp -m '261212-152850 collect' python3 "$scripts/cp_collect.py"
exp -m '261212-152909 stop' python3 "$scripts/cp_stop.py"
```

The two CP4 workers initially failed to start because Humming repacked experts did not support the static placement. The retry removed `LIGHTLLM_PREFILL_STATIC_EPLB_PATH` in the launch environment. With CP4, medium TTFT p90 improved from 15.635 to 11.339 s in the short screen but still missed 10 s. In `full4` the optimized arm passed the latency gates. Both arms returned HTTP 500 for replay indices 26371, 30087 and 36050 at the default 2,048 schema limit. Reliability fell to 99.796%.

## Final comparison

The `fast` release restores `LIGHTLLM_JSON_SCHEMA_MAX_LENGTH=65536` and `LIGHTLLM_GRAMMAR_CONSTRAINT_MAX_LENGTH=65536` **on both arms and all roles**. The three failing requests now return HTTP 200 on both sides. B also selects `LIGHTLLM_PREFILL_MOE_B128=1` and the static placement on both Prefill hosts. Only the `fast` comparisons above count toward the reported tiers.

```bash
exp -m '261212-153014 B128 CP4 vs DP8 paired launch' python3 "$scripts/fast_deploy.py" "$sha" fast
exp -m '261212-153514 prime' python3 "$scripts/fast_replay.py" prime 2 60 0.65 45
exp -m '261212-153719 short screen' python3 "$scripts/fast_replay.py" test4 4 120 0.10 90
exp -m '261212-154109 full 4%' python3 "$scripts/fast_replay.py" full4 4 446 0.17 120
exp -m '261212-155116 full 6%' python3 "$scripts/fast_replay.py" full6 6 446 0.25 120
exp -m '261212-160219 full 8%' python3 "$scripts/fast_replay.py" full8 8 446 0.34 120
exp -m '261212-161211 fresh 8% extended drain' python3 "$scripts/fast_replay.py" confirm8 8 446 0.45 610
exp -m '261212-162842 fresh 6% extended drain' python3 "$scripts/fast_replay.py" confirm6 6 446 0.54 610
python3 "$scripts/fast_metrics.py" full8 446
python3 "$scripts/fast_metrics.py" confirm8 446
python3 "$scripts/fast_metrics.py" confirm6 446
python3 "$scripts/report_tables.py"
```

The `exp` notes above identify the original `runs/261212-*` directories. The original notes and commands are in `$EXP_ROOT/index.jsonl`. The deployment and replay tools use exclusive release and result paths. Use fresh directories for another run. Reuse the same seed and offsets for these session samples. Multi-turn sessions stop at the first error or when the arrival window ends. This can change the number sent by each client. Session offsets repeat across deployments but do not overlap within the final comparison.

### Running the selected profile separately

The [role launcher](scripts/step927_cp4.sh) captures the B configuration. Its generated arguments and environment were compared to the actual launches. The measured runs used `fast_deploy.py`. Supply the launcher outside the clean model server source tree when reproducing the measured commit. Copy `decode_eplb_fullperm_40x8x0_b9.json` from `$EXP_ROOT/evidence-f8912968782a-fast/` to `/data/step927-pd-logs/` on each Prefill host. The launcher checks SHA-256 `7a5bbc267b0d761fab88b5585814baec1a2b0f09ddf1824d96fc347081eb0164`. These addresses and NIC settings are for this H200 allocation.

Start the Master first. Run each command from the extracted source directory on the host given as its first IP, with `profile` pointing at the absolute launcher path. Use independent shells for each process under the experiment controller.

```bash
exp -m 'Step927 f8912968782a 2P1D CP4 Master' bash "$profile" pd_master 10.120.0.42 10.120.0.42
exp -m 'Step927 f8912968782a CP4 B128 first P' bash "$profile" prefill 10.120.0.42 10.120.0.42
exp -m 'Step927 f8912968782a CP4 B128 second P' bash "$profile" prefill 10.120.0.36 10.120.0.42
exp -m 'Step927 f8912968782a DP8 DSpark5 D' bash "$profile" decode 10.120.0.35 10.120.0.42
```

## Accuracy and cleanup

```bash
exp -m '261212-164335 paired GSM8K and CP4 real traffic gate' bash "$scripts/fast_accuracy.sh"
exp -m '261212-164519 collect launch and runtime receipts' python3 "$scripts/fast_collect.py"
exp -m '261212-164556 stop the verified experiment process groups' python3 "$scripts/fast_stop.py"
python3 "$scripts/ab_check.py" f8912968782a-fast 'nvidia-smi --query-gpu=memory.used --format=csv,noheader | sort | uniq -c'
```

After the replay, `fast_accuracy.sh` ran the project's Step927 `run_gsm8k` Chat test on the first 300 cached examples, temperature 0, low reasoning, maximum 2,048 tokens, concurrency 32 per arm. A scored 293/300 and B scored 294/300, with zero invalid responses or request errors. This is a smoke test. B also passed 56/56 in `real_traffic_gate.py` with no token cap override. There were 36 verified tool-call responses, 6 inputs above 500K tokens, 9 intentional disconnects and 3/3 successful post-disconnect health checks.

See `$EXP_ROOT/evidence-f8912968782a-fast/accuracy/` for the summaries and local request artifacts. Client input hashes on .42 under `/data` are SHA-256.

| Path | SHA-256 |
| --- | --- |
| `step927-decode-bench/func_acc_df14527c/run_part_c_accuracy_parity.py` | `c7af8521571f475e5b7a1ffdc031b27ada090507d56e0b021091d5c520363c45` |
| `step927-replay/probes/gsm8k_test.jsonl` | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| `step927-replay/real_traffic_gate.py` | `0d108255912aef964cf9fa69e932026176af14ef464969aa2028cb232e7dc9ae` |

All 18 host manifests across the three deployments matched. The final Decode logs showed transient Master connection errors during startup before replay. The final server logs contained no CUDA, cuBLAS, NCCL or out-of-memory error signatures. After shutdown all six hosts reported 0 MiB used on all 48 GPUs.

## Measurements by deployment and session window

Each pair compares A (original) and B (candidate). TTFT is measured across successful responses. Rates use output tokens from requests completed by the end of the indicated arrival window. `prime` uses 60 s, `test4` uses 120 s and all other rows use 446 s. Stopped requests are neither successes nor HTTP failures.

| Run | Sent / OK / failed / stopped | Cache hit | TTFT p50 / p90 (s) | OK in window | Output tok/s/GPU | Qualified tok/s/GPU | Local v2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2/prime A | 89/88/0/1 | 15.44% | 1.41 / 8.67 | 79 | 34.75 | 34.75 | PASS |
| v2/prime B | 89/87/0/2 | 18.94% | 2.45 / 16.77 | 77 | 30.72 | 27.40 | FAIL |
| v2/test4 A | 362/361/0/1 | 26.02% | 3.53 / 17.18 | 318 | 67.82 | 55.12 | FAIL |
| v2/test4 B | 357/351/0/6 | 26.93% | 10.66 / 54.27 | 261 | 58.80 | 36.27 | FAIL |
| cp4/prime A | 89/88/0/1 | 13.72% | 1.27 / 8.46 | 78 | 32.41 | 32.41 | PASS |
| cp4/prime B | 89/88/0/1 | 17.50% | 1.12 / 5.96 | 77 | 31.47 | 31.47 | PASS |
| cp4/test4 A | 363/362/0/1 | 24.92% | 3.92 / 16.76 | 324 | 71.51 | 56.21 | FAIL |
| cp4/test4 B | 363/362/0/1 | 27.67% | 2.86 / 11.81 | 334 | 82.37 | 72.02 | FAIL |
| cp4/full4 A | 1475/1471/3/1 | 39.24% | 2.86 / 15.47 | 1429 | 129.71 | 105.83 | FAIL |
| cp4/full4 B | 1476/1470/3/3 | 43.64% | 1.49 / 8.02 | 1436 | 124.17 | 114.90 | FAIL |
| fast/prime A | 89/89/0/0 | 17.63% | 1.13 / 8.65 | 78 | 34.58 | 34.57 | PASS |
| fast/prime B | 89/88/0/1 | 18.36% | 0.60 / 2.52 | 79 | 35.24 | 35.24 | PASS |
| fast/test4 A | 361/359/0/2 | 21.17% | 4.17 / 17.47 | 308 | 68.14 | 52.57 | FAIL |
| fast/test4 B | 364/363/0/1 | 25.44% | 0.71 / 2.72 | 340 | 81.39 | 81.33 | PASS |
| fast/full4 A | 1476/1471/0/5 | 40.37% | 2.28 / 11.00 | 1427 | 126.10 | 119.90 | PASS |
| fast/full4 B | 1476/1473/0/3 | 44.35% | 0.65 / 2.26 | 1443 | 132.61 | 131.00 | PASS |
| fast/full6 A | 2179/2169/3/7 | 49.30% | 4.47 / 40.39 | 2069 | 171.85 | 96.63 | FAIL |
| fast/full6 B | 2189/2179/2/8 | 50.32% | 0.80 / 3.25 | 2121 | 187.11 | 186.21 | PASS |
| fast/full8 A | 2951/2928/6/17 | 54.47% | 4.43 / 39.28 | 2758 | 230.65 | 143.39 | FAIL |
| fast/full8 B | 2963/2944/3/16 | 48.77% | 1.04 / 3.95 | 2866 | 253.68 | 253.64 | PASS |
| fast/confirm8 A | 2994/2983/11/0 | 54.49% | 4.56 / 41.03 | 2784 | 217.53 | 132.24 | FAIL |
| fast/confirm8 B | 3023/3017/6/0 | 48.85% | 1.24 / 4.77 | 2922 | 236.29 | 230.52 | FAIL |
| fast/confirm6 A | 2320/2319/1/0 | 53.94% | 2.78 / 14.13 | 2233 | 186.51 | 154.30 | FAIL |
| fast/confirm6 B | 2321/2319/2/0 | 44.70% | 0.90 / 3.54 | 2246 | 182.08 | 181.87 | PASS |

The drift limits are 5,000 ms for both first and net dispatch. Raw drift also includes waiting for the previous turn and is diagnostic. TTFT limits are 5 / 10 / 30 s, TPOT is capped at 30 ms and reliability must be at least 99.9% with all counted tool calls valid. The per-criterion margins and status are recorded in each run's `37.json` and `42.json` under `criteria`.

| Run | Raw drift p99 (ms) | First / net p99 (ms) | Short / medium / long TTFT p90 (s) | TPOT p90 (ms) | Reliability (over-limit excluded) | Valid tools |
| --- | --- | --- | --- | --- | --- | --- |
| v2/prime A | 486.3 | 186.6 / 186.6 | 1.650 / 5.548 / 19.032 | 7.145 | 100.000% (0) | 52/52 |
| v2/prime B | 18390.1 | 184.8 / 184.8 | 4.521 / 16.774 / 28.491 | 6.463 | 100.000% (0) | 52/52 |
| v2/test4 A | 16857.1 | 98.3 / 98.3 | 5.643 / 18.237 / 28.680 | 11.463 | 100.000% (0) | 172/172 |
| v2/test4 B | 23172.2 | 99.4 / 99.4 | 25.552 / 88.138 / 105.985 | 9.109 | 100.000% (0) | 165/165 |
| cp4/prime A | 160.4 | 160.4 / 160.4 | 1.503 / 4.899 / 18.993 | 7.280 | 100.000% (0) | 52/52 |
| cp4/prime B | 1513.2 | 161.6 / 161.6 | 2.220 / 5.268 / 11.049 | 6.623 | 100.000% (0) | 51/51 |
| cp4/test4 A | 16499.2 | 94.7 / 94.7 | 6.133 / 15.635 / 30.754 | 11.678 | 100.000% (0) | 172/172 |
| cp4/test4 B | 10256.5 | 95.4 / 95.4 | 4.926 / 11.339 / 24.964 | 10.069 | 100.000% (0) | 174/174 |
| cp4/full4 A | 12940.1 | 68.5 / 66.0 | 5.737 / 16.230 / 40.442 | 13.348 | 99.796% (0) | 709/709 |
| cp4/full4 B | 2620.4 | 65.0 / 64.0 | 4.685 / 7.404 / 16.841 | 10.979 | 99.796% (0) | 715/715 |
| fast/prime A | 1068.7 | 186.7 / 186.7 | 1.485 / 4.978 / 19.205 | 7.364 | 100.000% (0) | 52/52 |
| fast/prime B | 183.1 | 183.1 / 183.1 | 0.708 / 1.800 / 6.860 | 6.779 | 100.000% (0) | 52/52 |
| fast/test4 A | 10191.6 | 102.0 / 102.0 | 8.077 / 16.583 / 30.622 | 12.548 | 100.000% (0) | 168/168 |
| fast/test4 B | 13038.6 | 98.8 / 98.8 | 0.907 / 2.644 / 6.310 | 9.680 | 100.000% (0) | 172/172 |
| fast/full4 A | 6440.8 | 58.9 / 60.0 | 3.486 / 9.634 / 29.565 | 13.491 | 100.000% (0) | 710/710 |
| fast/full4 B | 484.0 | 58.8 / 59.2 | 0.873 / 1.892 / 5.709 | 10.880 | 100.000% (0) | 708/708 |
| fast/full6 A | 108481.0 | 108.0 / 105.7 | 8.920 / 42.239 / 103.181 | 13.363 | 99.908% (1) | 1122/1122 |
| fast/full6 B | 4829.7 | 107.4 / 116.1 | 1.288 / 2.851 / 8.810 | 11.426 | 99.954% (1) | 1127/1127 |
| fast/full8 A | 49831.8 | 83.4 / 85.0 | 9.700 / 49.817 / 120.049 | 15.862 | 99.898% (3) | 1477/1477 |
| fast/full8 B | 6855.2 | 81.9 / 88.9 | 1.858 / 4.332 / 9.412 | 12.770 | 100.000% (3) | 1499/1499 |
| fast/confirm8 A | 65737.8 | 86.7 / 86.6 | 10.536 / 43.265 / 128.629 | 15.775 | 99.699% (2) | 1562/1562 |
| fast/confirm8 B | 9990.7 | 80.7 / 87.0 | 2.277 / 4.796 / 13.358 | 12.458 | 99.868% (2) | 1584/1584 |
| fast/confirm6 A | 14614.4 | 108.9 / 116.7 | 4.332 / 15.220 / 39.216 | 14.021 | 99.957% (0) | 1198/1198 |
| fast/confirm6 B | 2792.1 | 107.9 / 130.2 | 1.433 / 3.163 / 9.423 | 11.845 | 99.914% (0) | 1207/1207 |
