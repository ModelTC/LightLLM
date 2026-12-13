# Step927 production prefill headroom, December 13

Keep the static expert placement from the [40-GPU candidate](2026-12-13-step927-h200-replay.md). Online balancing improved the longest synthetic batch but delivered less latency-qualified output on both mixed screens. None passed. All times below are `261213-HHMMSS` experiment prefixes in `EXP_ROOT=/data6/exp_logs/step927-double-261212`. Set `s=$EXP_ROOT/resume`. Use `exp -m 'description'` before every command. The linked record gives the checkpoint, runtime checksums, client, dataset and metric definitions.

## Demand and service rate

`110936` ran `python3 "$s/exact.py" 40000` offline on .41 with the tokenizer and chat template from `df954bf839f08786b3e890484b729cc20165ba22`. Among 15,060 chat inputs at 46.67% over 446 seconds, cumulative 2,048-token prefix hashes matched 704,198,656 of 1,034,617,790 tokens against prior arrivals. The first 120 seconds left 137,650,938 of 274,610,938 tokens unmatched, or 1.147M/s for chat alone. This estimate assumes immediate unlimited reuse, ignores other protocols and can differ from actual rendered inputs. On the initial 26% cohort 7,715 successful chat rows agreed in length and 587 differed. Of 444,542,517 tokens on matched rows, 257,579,008 were reported hits. Prior arrivals could add 22,913,536 hits (12.3% of misses), while 2,449,920 actual hits were absent from the estimate.

`111133` ran `python3 "$s/rate.py"` over 50-step rank-zero windows after the first, at least 95% full. The two 26% arms averaged 199,095 and 208,664 uncached tokens/s per node. The overloaded 46.67% arm averaged 210,283 (about 841k/s for four workers). The 5P2D 34% arm averaged 203,007. Forward execution accounted for 97.2–97.6% of the interval. `111206` and `111227` ran `textconfig.py` and `skew.py` to inspect model dimensions and synthetic rank imbalance. These diagnostics motivate profiling actual traffic.

## Expert placement

Clean `8ba76e0dd46e31be62861abc82a1d6c7eba519de`, archive SHA256 `d70669518e3959b9fe901677237e7c6f85f89f4c3c41d7287dbca5293d69b788`. Each pair uses 8 H200s for CP4 dense prefill and 8 for DSpark5 decode with master on the prefill host. The static pair .42/.39 uses the full permutation. The .36/.37 pair clears the static file and adds `--enable_prefill_eplb --eplb_num_redundant_experts_per_rank 2`. The .40/.41 pair clears the file alone. Exact profiles, runtime receipts and commands are in `servers/<arm>/` and `data/<arm>/<trial>/command.sh`.

```bash
arms=(a-row-cp4-static b-row-cp4-online c-row-cp4-native)
bash "$s/ep/eval.sh"  # includes exp for deployment, readiness, sweep and collection
exp -m 'Step927 placement GSM8K' python3 "$s/ep/quality.py" "${arms[@]}"
exp -m 'Stage identical client on .35' python3 "$s/ep/client.py"
exp -m 'Mixed 10 percent after GSM8K' python3 "$s/ep/traffic.py" mixed10 10 0 120 90 0 0 "${arms[@]}"
exp -m 'Collect placement logs' python3 "$s/ep/cluster.py" collect "${arms[@]}"
exp -m 'Mixed 7 percent on same workers' python3 "$s/ep/traffic.py" mixed7 7 0.5 120 90 0 0 "${arms[@]}"
exp -m 'Placement margins' python3 "$s/ep/grade.py"
exp -m 'Stop placement pairs' python3 "$s/ep/cluster.py" stop "${arms[@]}"
```

`111329`, `111340`, `111811` deployed, checked readiness and timed eight simultaneous synthetic prompts per length. Excluding initialization, median 165k time fell from 7.95 s static to 6.06 s online. `111949` scored 295, 295 and 296 correct of 300 GSM8K respectively with no invalid answers or errors. `112052` prepared .35. `112102`, `112521`, `112548`, `112959` cover mixed traffic and grading. Both screens used all protocols, natural output, 1,000 VUs, 600 s timeout and 90 s drain. Incomplete runs have survivor bias. Times in ms with signed margins, counts in order successful, failed, in flight, unsent and over context. Qualified output in tokens/s/GPU. `113007` and `113017` stopped the pairs and verified idle GPUs.

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-row-cp4-static | mixed10 | 926 2 24 3 1 | 74900.1 | 3.716 (+4996.284) | 3.654 (+4996.346) | 3785.085 (+1214.915) | 9605.491 (+394.509) | 122236.882 (-92236.882) | 11.869 (+18.131) | 99.892 (-0.008) | 0.000 (+0.000) | 262.79 |
| a-row-cp4-static | mixed7 | 669 0 4 0 0 | 18665.2 | 3.500 (+4996.500) | 3.403 (+4996.597) | 3482.065 (+1517.935) | 7671.891 (+2328.109) | 74203.471 (-44203.471) | 10.372 (+19.628) | 100.000 (+0.100) | 0.000 (+0.000) | 193.49 |
| b-row-cp4-online | mixed10 | 926 2 25 2 1 | 74978.9 | 2.487 (+4997.513) | 2.477 (+4997.523) | 3930.863 (+1069.137) | 9668.616 (+331.384) | 115368.559 (-85368.559) | 12.005 (+17.995) | 99.892 (-0.008) | 0.000 (+0.000) | 242.77 |
| b-row-cp4-online | mixed7 | 670 1 2 0 0 | 14487.8 | 2.465 (+4997.535) | 2.387 (+4997.613) | 3306.725 (+1693.275) | 8022.708 (+1977.292) | 79087.924 (-49087.924) | 10.395 (+19.605) | 99.851 (-0.049) | 0.000 (+0.000) | 171.88 |
| c-row-cp4-native | mixed10 | 924 1 27 3 1 | 60106.1 | 3.230 (+4996.770) | 3.205 (+4996.795) | 4057.781 (+942.219) | 10339.142 (-339.142) | 116937.933 (-86937.933) | 11.805 (+18.195) | 100.000 (+0.100) | 0.000 (+0.000) | 228.12 |
| c-row-cp4-native | mixed7 | 669 0 4 0 0 | 8850.7 | 2.615 (+4997.385) | 2.540 (+4997.460) | 3602.658 (+1397.342) | 9164.085 (+835.915) | 79041.583 (-49041.583) | 10.292 (+19.708) | 100.000 (+0.100) | 0.000 (+0.000) | 187.08 |

## Production trace and disjoint warm screen

`113326` confirmed idle GPUs by direct SSH to .42, .35, .36, .37, .39, .40 and .41. Node .38 remained excluded. Use the 40-GPU configuration in the linked run record, `df954bf839f08786b3e890484b729cc20165ba22`, clean archive SHA256 `4cc4b8b3093af4e387dcf94d755d0b9030327c01a81435dcc1c76160118ecea7`. `a-pad-cp4-real` adds `--enable_profiling torch_profiler` on prefill workers. Profile SHA256 `e44944d299d734668950b45287d53556f456374dfc98684bef47e8fdfedbee9d`. Commands and runtime receipts are in `servers/a-pad-cp4-real`, with `prewarm/` for the first log set.

```bash
arm=a-pad-cp4-real
exp -m 'Step927 production trace' python3 "$s/real/cluster.py" deploy "$arm"
exp -m 'Generation readiness' python3 "$s/real/ready.py" "$arm"
bash "$s/real/screen.sh" # runs exp for replay, trace and collection
exp -m 'Summarize GPU timeline' python3 "$s/real/account.py"
CACHE=warm exp -m 'Disjoint 46.67 percent' python3 "$s/real/traffic.py" warm46extended 46.67 0.5 120 90 0 0 "$arm"
exp -m 'Compare samples and SLA' python3 "$s/real/grade.py"
exp -m 'Collect warm logs' python3 "$s/real/cluster.py" collect "$arm"
exp -m 'Stop trace group' python3 "$s/real/cluster.py" stop "$arm"
exp -m 'Verify idle' python3 "$s/real/free.py"
exp -m 'Identify streaming errors' python3 "$s/real/errors.py"
```

Deployment `113336`, readiness `113348`, cold replay `113734`, capture `113829`, transfer `113841`, analysis `113855`, collection `114134`. Both screens used all protocols, 1,000 VUs, 120 seconds of arrivals, 1,800 s request timeout and 90 s drain. `screen.sh` runs `python3 "$s/real/traffic.py" profile36extended 36 0 120 90 0 0 "$arm"` and after 55 seconds runs `probe.py`, issuing GET `/profiler_start` and `/profiler_stop` 1.6 seconds apart on .42 port 8129. `trace.py` stores the eight traces in `$s/real/trace`. On a 1,685 ms GPU timeline the union of kernel and memory events occupied 1,622–1,631 ms per rank. On rank zero, assigning overlap to the first event to start, DeepEP combine and dispatch accounted for 16.0% and 8.6% of busy time. The two main routed GEMMs accounted for 19.2% and packed sparse FlashMLA for 15.2%. This attribution includes collective waits and cannot predict the benefit of removing a kernel. The backend uses `flash_mla_with_kvcache` with FP8 packed pages and sparse lengths even in prefill. The model explicitly rejects microbatch overlap.

Warm replay `114150`, grading `114608`, collection `114617`, stop `114627`, idle `114636`, failure analysis `114715` and `114820`. The warm sample had 3,682 sessions, disjoint from 2,844 in the profiled run. Caches persisted across the two runs. Both failed and both had unfinished requests. The 46.67% arm had 141,629,323 uncached input tokens among successes alone, equivalent to 295,061 tokens/s per prefill host if processed during arrivals. Three empty streams, three HTTP 400s and 86 stream errors accounted for the failures. Decode recorded exactly 86 shared request slot allocation timeouts at 20 seconds, with matching busy reports to the master. Counts and units follow the preceding table.

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-pad-cp4-real | profile36extended | 3296 5 78 5 1 | 64867.4 | 21.559 (+4978.441) | 21.364 (+4978.636) | 3733.522 (+1266.478) | 8853.743 (+1146.257) | 104789.224 (-74789.224) | 20.923 (+9.077) | 99.879 (-0.021) | 0.000 (+0.000) | 266.57 |
| a-pad-cp4-real | warm46extended | 4088 92 78 21 2 | 60119.6 | 307.661 (+4692.339) | 295.863 (+4704.137) | 5579.241 (-579.241) | 9932.952 (+67.048) | 89925.691 (-59925.691) | 32.586 (-2.586) | 97.846 (-2.054) | 0.000 (+0.000) | 300.24 |

## Decode capacity

In the same clean `df954bf839f08786b3e890484b729cc20165ba22` 4P1D deployment, remove the profiler and repeat both traffic commands. The first attempt `a-pad-cp4-slots` assigned `worker_slots=768` after building the argument array. The live server used 512 and clamped the graph to 64 despite a 576-token dispatch limit. Exclude it from 768-slot results. The corrected `a-pad-cp4-wide` assigns 768 **before** assembling arguments on decode alone and sets `NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE=576` and `--graph_max_batch_size 96`. Its live startup receipt confirmed 768 global slots, 96 per GPU, graph size 96 and 576 decode tokens. Profile hashes are `046658a9f617371182fbf41fe4aeb39d79f3c406a511da43e1dffc5f9a4c0f03` and `0a3d82731bb6a95d028bda43a24c8805b645a924a67d4d1c986a7f852ed2bfc7` respectively.

Use `bash "$s/slots/test.sh"` or `bash "$s/wide/test.sh"`. Each script uses `exp` to deploy, check readiness, run both replays and collect. The corrected script checks effective capacity with `verify.py` before replay. Run `grade.py`, `errors.py` and `cluster.py stop <arm>` through `exp` in the corresponding controller directory. The initial arm recorded 83 slot allocation timeouts. The corrected arm recorded zero. Seven HTTP 200 streams were empty and three requests returned HTTP 400, two over context. Long TTFT and reliability still missed. These screens all failed and have unfinished requests.

| Arm | Deploy / ready / verify | Cold / warm / collect | Grade / errors / stop / idle |
|---|---|---|---|
| slots | 114843 / 114855 / absent | 115227 / 115627 / 120033 | 120050 / 120100 / 120110 / 120120 |
| wide | 120231 / 120244 / 120625 | 120635 / 121036 / 121442 | 121500 / 121510 / 121520 / 121530 |

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-pad-cp4-slots | profile36extended | 3308 4 68 4 1 | 65322.6 | 23.390 (+4976.610) | 20.655 (+4979.345) | 3947.405 (+1052.595) | 8360.257 (+1639.743) | 107162.397 (-77162.397) | 20.815 (+9.185) | 99.909 (+0.009) | 0.000 (+0.000) | 276.34 |
| a-pad-cp4-slots | warm46extended | 4073 94 90 22 2 | 50752.2 | 171.413 (+4828.587) | 105.044 (+4894.956) | 5290.949 (-290.949) | 9499.112 (+500.888) | 78691.778 (-48691.778) | 37.852 (-7.852) | 97.791 (-2.109) | 0.000 (+0.000) | 307.44 |
| a-pad-cp4-wide | profile36extended | 3308 2 71 3 1 | 76146.2 | 12.627 (+4987.373) | 12.199 (+4987.801) | 3819.593 (+1180.407) | 8438.716 (+1561.284) | 111622.827 (-81622.827) | 20.902 (+9.098) | 99.970 (+0.070) | 0.000 (+0.000) | 274.01 |
| a-pad-cp4-wide | warm46extended | 4174 10 90 5 2 | 61425.3 | 24.798 (+4975.202) | 24.257 (+4975.743) | 4046.720 (+953.280) | 7633.084 (+2366.916) | 78922.136 (-48922.136) | 25.977 (+4.023) | 99.809 (-0.091) | 0.000 (+0.000) | 331.48 |

## Full cold replays with wider decode

Set `STEP927_CP4_WIDE_DECODE=1` alongside `STEP927_CP4_SRPT=1` to reproduce the wide profile with the [launcher](scripts/step927_cp4.sh). `125925` compared rendered arguments and dispatch limits for all three roles in the original, SRPT and wide modes against the archived profiles. The GPU trials use the external launch configuration with the same clean `df954bf839f08786b3e890484b729cc20165ba22` archive as above. These are 446-second local replays at offset 0 with a 1,810 s drain. All protocols, 1,000 VUs, timeout 1,800 s, natural completions. Each controller uses `exp` for each operation and stores commands under `servers/<arm>` and `data/<arm>/<trial>`.

`bash "$s/wfive/test.sh"` adds .41 to the four prefill workers, serving the same 11,728 requests as the earlier 5P1D 32% run. Deployment `121734`, readiness `121747`, effective settings `122128`, traffic `122139`, collection `125643`, `grade.py` `125704`, `errors.py` `125714`, stop `125724`, idle `125734`. No decode slot timeouts. Compared with 512 slots, token latency fell from 50.015 to 28.946 ms and unsent requests fell from 229 to zero. Reliability was the only failing gate, with 15 eligible failures (nine empty streams, two HTTP 400s and four timeouts), four above the allowance. `122815` checked earlier empty streams. Most reported one token. They remain failures.

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-pad-cp4-wfive | load32extended | 11704 24 0 0 9 | 57873.4 | 16.746 (+4983.254) | 9.943 (+4990.057) | 3335.714 (+1664.286) | 6337.780 (+3662.220) | 24337.106 (+5662.894) | 28.946 (+1.054) | 99.872 (-0.028) | 0.000 (+0.000) | 353.75 |
