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
