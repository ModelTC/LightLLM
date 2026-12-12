# Step927 paired production replay on H200, 2026-12-12

For the subsequent 24-GPU deployment recommendation, see the [CP4 comparison](2026-12-12-prefill-optimization.md). This earlier test compares local and cluster L2 on DP8.

The 446-second paired replay at 3% passed local SLA v2 on A and failed on B. Keep the local configuration for this workload. Medium and long prompts missed the first-token targets on B, even though the token-weighted cache hit rate was higher. Across all runs the three exporters reported zero cumulative pages and the Master recorded no role transition. This measures the cost and behavior of enabling the bundle on this topology. It leaves the speed of the remote transfer path under sustained demand unresolved.

## Setup

Two independent 24-GPU deployments used `upstream/deepseek41` at `f7e04289cae73bdc42a45bf2e5c4c80ecb5758fd` after `git fetch upstream deepseek41`. The H200 container exception in AGENTS.md applies. The launch script generated `git archive --format=tar.gz f7e04289cae73bdc42a45bf2e5c4c80ecb5758fd` and verified SHA-256 `b8fecd27686cf026dda9221e99905632978ab750a134d05d81577063831f3e41` on each machine. No source overlay. Release `/nvme/step927-releases/cluster-f7e04289cae7-ab1`. `PYTHONPATH=<release>/src:/opt/lightllm-1017/deps`. All six nodes used the [same runtime checksums and hashing commands](2026-12-12-cluster-l2-1244eb44b.md#reproduction-inputs) for `/opt/conda/bin/python`, `/opt/conda/conda-meta/*.json` and `/opt/lightllm-1017/deps`. Node receipts are in `runtime.sha256`.

| Arm | Master and P | Second P | D | Feature set |
| --- | --- | --- | --- | --- |
| A | 10.120.0.37 | .40 | .39 | Node-local shared host L2, fixed roles |
| B | 10.120.0.42 | .36 | .35 | Same host L2 plus cluster routing and RDMA, session leases, Decode delta and elastic PD on .36 with default thresholds |

GPUs 0–7 on each worker. `/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927` with `dpark_drafter`, DSpark step 5, EP8 per host, 1,048,576 context, YOCO intermediate decoder skip on P, node-shared 256 GiB budget with 16,384 minimum, NIXL 8 × 8192 pages, graph max batch 64 on D, one HTTP worker on each Master. This tests the bundle on separate hosts, so host differences and sampling noise may affect deltas.

The separate client on .41 read `dsv41-flash-tokenhub-20261124-15h-17h.first446s.jsonl` in `/data/step927-replay` from the [SLA dataset](SLA.md). The index contains 36,830 requests with SHA-256 `52f096831dbd923d170612caf60a879f51c78c21c671e70b3a9ac763c81b7de5`. `ab_replay.py` adds a hashed session ID header and monotonic start and end offsets to `local_replay.py` (SHA-256 `b1a6ce1756d4c4401603104078307c1d9b451b2dcd66fc3e2f792fd43762958d`). Both clients preserve all three streaming protocols, natural generation, session order and arrival times at factor 1. Seed `Fk927`, 2,000 VUs per arm. `sla_check.py` SHA-256 `3f05df77360ec1c8a29af1c579829b8d9d313bee0d4ea5d408d4e47eb9d21dbb` grades each arm with `--require-all-buckets --nodes 3`. Local measurements only.

## Commands and artifacts

Deployment experiment `runs/261212-134802-python3-data6-exp-logs-step927-cluster-l2-script` under `$EXP_ROOT`. All commands below use the controller checkout. The release suffix and replay names must be fresh if rerunning on the same hosts.

```bash
export EXP_ROOT=/data6/exp_logs/step927-cluster-l2
scripts=$EXP_ROOT/scripts
exp -m 'Step927 EP8 2P1D x2 H200 1M DSpark5 local vs cluster L2 and elastic' python3 "$scripts/ab_deploy.py" f7e04289cae73bdc42a45bf2e5c4c80ecb5758fd ab1
```

The command arguments after the wrapper are run name, session percentage, arrival window in seconds, starting fraction in the deterministic session hash space, and maximum drain seconds. The arms run concurrently and use the same selected sessions. The service stays up across experiments in the order shown. Separate hash windows avoid replaying identical sessions between fresh runs. They can still share common prefixes. The two explicit repeats measure warm reuse.

```bash
exp -m 'Step927 paired cold 10%' python3 "$scripts/ab_replay.py" cold10 10 120 0 60
exp -m 'Step927 paired disjoint 4%' python3 "$scripts/ab_replay.py" fresh4 4 120 0.10 60
exp -m 'Step927 paired second pass 4%' python3 "$scripts/ab_replay.py" warm4 4 120 0.10 60
exp -m 'Step927 paired third pass 4%' python3 "$scripts/ab_replay.py" repeat4 4 120 0.10 60
exp -m 'Step927 paired disjoint 1%' python3 "$scripts/ab_replay.py" fresh1 1 120 0.14 60
exp -m 'Step927 controlled Chat 3x speed' python3 "$scripts/ab_fixed.py" fixed 4 40 0.10 90
exp -m 'Step927 paired disjoint 2%' python3 "$scripts/ab_replay.py" fresh2 2 120 0.15 60
exp -m 'Step927 disjoint 3% full trace slice' python3 "$scripts/ab_replay.py" full3 3 446 0.17 120
exp -m 'Step927 export and role counters' bash "$scripts/ab_probe.sh"
python3 "$scripts/ab_table.py" cold10 fresh4 warm4 repeat4 fresh1 fresh2 full3
python3 "$scripts/ab_metrics.py" full3 446
python3 "$scripts/ab_matched.py" fixed
```

The exact `exp` notes, driver invocations, preflight checks and status output are in `$EXP_ROOT/index.jsonl` and `$EXP_ROOT/runs/` by ID below. The controller stores `$EXP_ROOT/evidence-f7e04289cae7-ab1/<name>/` with `runner.py`, `driver.py`, `37` and `42` request records (`.jsonl`), replay progress (`.log`), and detailed grade and margins (`.txt`, `.json`). The cluster path is `/data/step927-replay/results/cluster-f7e04289cae7-ab1/<name>/`. The driver digest is `8a6f5141f4918c832d2d576fbe243c66c321f0a4287793c19e10499105f0cb94` for all natural runs and `dab709eb31a0e13bd24b1c575ca8c8eb3ce3ba4f9f2677df77f160c85f510ee2` for the Chat diagnostic.

| Run | exp ID | Planned requests per arm |
| --- | --- | ---: |
| cold10 | 261212-135712 | 965 |
| fresh4 | 261212-140035 | 366 |
| warm4 | 261212-140400 | 366 |
| repeat4 | 261212-140726 | 366 |
| fresh1 | 261212-141044 | 110 |
| fixed | 261212-141359 | 316 |
| fresh2 | 261212-141553 | 178 |
| full3 | 261212-141917 | 1,113 |

## Paired results

A is local and B enables the new options. The counts include all requests sent by the client. The client waits for a session's previous response, so some planned requests never started. The grader excludes unfinished requests from reliability. Counting all three unfinished requests in each full3 arm as failures would reduce both to 99.64%. Each arm sent the same 1,112 requests, including 988 Chat, 93 Responses and 31 Messages requests. The shared failure was a Chat HTTP 500 on replay index 30087. Both Masters raised `AssertionError: Guided json schema is too long.` at `lightllm/server/core/objs/sampling_params.py:185`.

The last two rate columns count output tokens from successful responses that finished inside the arrival window, divided by the window seconds and 24 GPUs. The second rate additionally requires each response to meet its bucket's TTFT limit and TPOT ≤ 30 ms with both reported. This diagnostic excludes all tokens from requests still running at the cutoff. It is sensitive to output length and differs from both the run-level SLA grade and any published GB300 goodput metric. Latencies include successful responses during drain. Cache hit is cached input tokens divided by reported inputs for successful requests.

| Run | Sent / OK / failed / unfinished | Cache hit | TTFT p50 / p90 (s) | OK inside window | Output tok/s/GPU | Within latency limits | Local v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cold10 A | 814/202/433/179 | 5.54% | 42.81 / 78.98 | 85 | 6.57 | 0.00 | FAIL |
| cold10 B | 815/214/430/171 | 4.93% | 42.57 / 80.02 | 73 | 6.36 | 0.00 | FAIL |
| fresh4 A | 346/307/1/38 | 26.13% | 14.18 / 84.49 | 213 | 49.42 | 9.33 | FAIL |
| fresh4 B | 345/323/4/18 | 21.69% | 11.97 / 76.01 | 225 | 50.53 | 15.68 | FAIL |
| warm4 A | 356/353/0/3 | 45.01% | 5.47 / 24.56 | 291 | 61.47 | 51.43 | FAIL |
| warm4 B | 363/362/0/1 | 63.21% | 1.21 / 7.02 | 322 | 73.02 | 72.58 | PASS |
| repeat4 A | 363/361/0/2 | 78.69% | 0.76 / 2.75 | 329 | 71.99 | 71.99 | PASS |
| repeat4 B | 364/363/0/1 | 73.93% | 0.97 / 4.86 | 335 | 79.30 | 78.39 | PASS |
| fresh1 A | 109/109/0/0 | 21.25% | 0.92 / 7.34 | 103 | 28.01 | 27.88 | PASS |
| fresh1 B | 109/109/0/0 | 23.79% | 0.93 / 7.40 | 103 | 26.47 | 26.47 | PASS |
| fresh2 A | 174/172/0/2 | 21.75% | 1.27 / 6.91 | 160 | 42.12 | 42.11 | PASS |
| fresh2 B | 175/173/0/2 | 23.08% | 1.33 / 7.81 | 161 | 41.18 | 41.02 | PASS |
| full3 A | 1112/1108/1/3 | 40.28% | 1.73 / 7.97 | 1083 | 95.09 | 93.45 | PASS |
| full3 B | 1112/1108/1/3 | 42.47% | 2.14 / 12.67 | 1078 | 93.88 | 84.90 | FAIL |

| Run | Raw p99 drift ms | First / net p99 drift ms | Short / medium / long TTFT p90 s | TPOT p90 ms | Reliability (excluded) | Tool calls valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold10 A | 72.5 | 61.7 / 61.7 | 74.229 / 123.708 / n/a | 552.773 | 31.861% (1) | 36/36 |
| cold10 B | 76.9 | 49.7 / 49.7 | 70.668 / 116.257 / 106.654 | 570.389 | 33.282% (1) | 47/47 |
| fresh4 A | 40208.0 | 111.3 / 111.3 | 26.523 / 106.497 / 131.024 | 11.288 | 99.675% (0) | 124/124 |
| fresh4 B | 27604.3 | 110.8 / 110.8 | 21.134 / 97.200 / 120.313 | 11.543 | 98.777% (0) | 140/140 |
| warm4 A | 9152.2 | 97.9 / 122.6 | 11.405 / 24.724 / 60.935 | 11.624 | 100.000% (0) | 164/164 |
| warm4 B | 2569.0 | 97.2 / 117.7 | 2.724 / 6.694 / 15.609 | 12.243 | 100.000% (0) | 171/171 |
| repeat4 A | 3162.6 | 106.2 / 106.2 | 1.256 / 3.266 / 8.362 | 11.607 | 100.000% (0) | 171/171 |
| repeat4 B | 6008.4 | 102.7 / 102.7 | 3.856 / 4.876 / 8.682 | 11.924 | 100.000% (0) | 173/173 |
| fresh1 A | 234.8 | 234.8 / 49.1 | 1.266 / 4.872 / 22.926 | 8.737 | 100.000% (0) | 57/57 |
| fresh1 B | 11677.6 | 232.5 / 68.8 | 1.161 / 4.794 / 21.823 | 9.921 | 100.000% (0) | 58/58 |
| fresh2 A | 8200.1 | 102.8 / 126.9 | 1.833 / 4.803 / 21.741 | 8.580 | 100.000% (0) | 80/80 |
| fresh2 B | 131.5 | 103.4 / 131.1 | 1.817 / 5.099 / 21.601 | 9.557 | 100.000% (0) | 80/80 |
| full3 A | 4081.8 | 79.6 / 75.0 | 2.477 / 6.694 / 24.700 | 12.555 | 99.910% (0) | 526/526 |
| full3 B | 6941.9 | 88.7 / 73.8 | 3.910 / 15.121 / 30.493 | 13.041 | 99.910% (0) | 522/522 |

The strongest direct comparison is full3. Of 1,105 common successes, the median paired increase on B was 187 ms TTFT and 0.17 ms TPOT. A completed 1,045 requests within both latency limits during the arrival window (1,000,255 output tokens), B completed 942 (908,802 tokens, down 9.14%). Medium TTFT on B exceeded the 10 s target by 5.121 s and long TTFT exceeded 30 s by 0.493 s. The 3% session ratio amounts to 0.125 percentage points per GPU and 2.49 requests sent per second for A. B passed a shorter 2% slice at 0.0833 percentage points per GPU and 1.46 requests sent per second. These are the highest passing disjoint samples observed. Different hash windows, durations, and the single placement of A and B limit capacity inference. Neither arm met the handoff's stricter overall p90 TTFT and zero HTTP 5xx requirements on full3.

Cold10 had 431 and 428 HTTP 429 responses on A and B. Both logged rejection after waiting 20 s for admission during startup. Survivorship bias is severe. Fresh4 recorded one and four HTTP 429s, respectively. When the same sessions repeated, the unequal priming affected results. The large B latency advantage on warm4 reversed on repeat4. Warm results overstate how easily the system can handle new sessions.

## Controlled Chat diagnostic

The separate fixed run used the Chat subset from the 4% session window, at 3× speed for 40 s plus up to 90 s drain, `temperature=0`, `do_sample=false`, `ignore_eos=true` and a 256 output token target. A sent and completed 303, B sent and completed 297. The clients reported exactly 256 tokens on 286 and 279 responses. Among 295 common requests, 276 had matching input counts and exactly 256 output tokens on both sides (18,262,657 input tokens each). A completed 217 of those within 40 s, B completed 188. Their TTFT p90 was 11.527 and 19.893 s, TPOT p90 8.358 and 9.439 ms, end-to-end latency p90 13.354 and 21.486 s. Selection on completed lengths and slightly different surrounding traffic limit causal attribution. This run is excluded from capacity scoring.

## Evidence and cleanup

The first diagnostic probe timed out (261212-135949). Only the diagnostic timeout was extended to 5 s. Successful reads at 261212-140045, 261212-140238, 261212-140606, 261212-142251 and 261212-142910 all showed zero committed exports on all three hosts. No Master drain or role change was logged. The controller saved `evidence-f7e04289cae7-ab1/<node>.tar.gz` containing server logs, launch scripts, PID files and environment receipts. All six runtime manifests matched. The controller stopped only verified process groups belonging to this release. All 48 GPUs returned to 0 MiB.

```bash
# 261212-142922 and 261212-142936
exp -m 'Collect EP8 pair receipts' python3 "$scripts/ab_collect.py"
exp -m 'Stop this release only' python3 "$scripts/ab_stop.py"
python3 "$scripts/ab_check.py" f7e04289cae7-ab1 'nvidia-smi --query-gpu=memory.used --format=csv,noheader | sort | uniq -c'
```
