# Step927 compact sparse prefill on 40 H200s

This experiment targets the packed sparse attention kernel that took 15.23% of rank zero's GPU time in the [production prefill investigation](2026-12-13-step927-prefill-headroom.md). The first cold 27% local replay passed. Doubling the historical 28% on 48 H200s requires 46.67% on 40 GPUs.

## Source and mechanism

The Shanghai build used fetched `upstream/deepseek41` commit `5708d6e92572d21380c2057632114c05ff81de19`. Set `LIGHTLLM_CP_SPARSE_PREFILL=1` on prefill. The model uses the dedicated FlashMLA sparse prefill kernel on SM90 with CP, at least 4,096 local query rows, 64 heads and compression ratio two. It expands selected compressed pages from the actual FP8 cache to BF16 once per group of six encoder layers. Each layer refreshes its sliding window. The BF16 scratch limit is 1 GiB. Page compaction synchronizes once per group. Decode and disabled configurations retain the old path. The reduction order changes, so output equivalence is numerical.

Experiments are in the [local index](file:///data6/exp_logs/step927-double-261212/index.jsonl), prefix `261214-`, UTC+8. `100455` compared packed and predecoded synthetic attention on Shanghai .42 GPU 0. `100655` included page remapping and conversion over six layers with 128-row simulated extra pages. For 8,192 rows and 131,072 extra tokens the medians were 2.502 and 1.613 ms per layer. The deployed implementation uses 64-row extra pages and 128-row sliding-window pages. Development checks `100946` and `101044` covered both page sizes, nonunit scales, masking, changing sliding windows, compressed cache reuse, output ownership and gating.

## Reproduction

```bash
export EXP_ROOT=/data6/exp_logs/step927-double-261212
s=$EXP_ROOT/resume
exp -m 'FlashMLA synthetic kernel comparison' bash "$s/new/mla.sh" mla
exp -m 'Six layers including conversion' bash "$s/new/mla2.sh" convert
git fetch upstream deepseek41
git merge-base --is-ancestor 5708d6e92572d21380c2057632114c05ff81de19 upstream/deepseek41
exp -m 'Clean compact source and image' bash "$s/compact/build.sh"
exp -m 'Clean test compatibility image' bash "$s/compact/rebuild.sh"
exp -m 'Compact release checks' docker run --rm --gpus '"device=4,5,6,7"' --shm-size=2g --network none --entrypoint /opt/conda/bin/python -e PYTHONPATH=/lightllm:/opt/lightllm-1017/deps:/pytest -v "$EXP_ROOT/pytest:/pytest:ro" local/step927:127336804 -m pytest -p no:cacheprovider -q -rs unit_tests/common/basemodel/attention/test_compact_prefill.py unit_tests/common/basemodel/attention/test_dsv4_flashmla{,_out_compat}.py unit_tests/test_deepseek_v41_prefill_cp.py unit_tests/models/deepseek_v41/test_attn_indexer_mhc_opts.py unit_tests/server/test_pd_cache_aware_uncached_cost.py --tb=short
bash "$s/compact/run.sh"
exp -m 'Compare 27 percent arms' bash -c 'python3 "$1/paired.py"; python3 "$1/demand.py"' bash "$s/compact"
bash "$s/compact/rep.sh"
exp -m 'Check session overlap and drain' python3 "$s/compact/check.py"
```

The controller scripts use `exp` for each stage. Run with fresh arm names when repeating. Both image scripts run `git archive --format=tar.gz "$sha"` into `source.tar.gz` followed by `docker build --network=none -t local/step927:<short-sha> <build-directory>`. Build directories are `$s/compactbuild` and `$s/compacttests`.

| Run | Commit | Archive SHA256 | Image ID |
|---|---|---|---|
| 101214 | 5708d6e92572d21380c2057632114c05ff81de19 | dc22529969b26f3b6a76ada70a00a7e0fdd144811e4f8c4b0d38ee02b8b05727 | sha256:4d34b27d9405dc99282a9e62a2714af9769f8bbca1213d31a615fbf7ae737c65 |
| 101859 | 1273368049658d826edf2fe73d6327f16ed091a8 | 4e7d33255dec1daa65cb87a0c6350e7a271c480a56681c0bb991c725f994e624 | sha256:35512160dbfc2fc60603db3b4a75f2a20a5c9baa4ea6941902f71dfd2c7b9cde |

`101236` reported 158 passes and 18 failures. The same 18 tests failed on the parent `ce75a820b` in `101713`. They assumed the installed FlashMLA could write to `out=`. The test now verifies buffer ownership for both API versions and still checks the numerical reference. `101754` passed 21 focused checks. Only the test changed in `127336804`. The clean image passed 179 checks with 15 warnings in `101913` on m39 H200s 4–7.

## Local serving results

Clean archive on .42 (master plus prefill), .36, .37 and .40 (prefill), .39 (decode). All eight H200s per worker. Client on .41. The launch profile `docs/deepseek41/scripts/step927_cp4.sh` had SHA256 `f14a94ad0d61a56b6c4915b184e7e35d9ab47d0789ff35b29328ea635291b94e`. Use `STEP927_CP4_SRPT=1 STEP927_CP4_WIDE_DECODE=1` on all roles and `LIGHTLLM_CP_DENSE_INDEXER=1 LIGHTLLM_CP_SPARSE_PREFILL=1` on prefill. Exact per-role commands, archive and runtime checksums for `/opt/conda` and `/opt/lightllm-1017/deps` are in `$EXP_ROOT/servers/<arm>/{*.cmd,*.receipt,source.json}`. Replay commands and metrics are in `$EXP_ROOT/data/<arm>/<trial>/`. Each cold run used the first 446 seconds, all three protocols, natural output limits, 1,000 VUs, 1,800 s timeout and 1,810 s drain.

Counts give successful, failed, in flight, unsent and excluded over-context requests. Times are milliseconds. Parentheses give signed margins against the [SLA](SLA.md). Raw drift is diagnostic. Qualified throughput is output tokens/s/GPU.

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-wide-cp4-compact | sparse27extended | 9823 17 0 0 8 | 32503.9 | 10.824 (+4989.176) | 6.537 (+4993.463) | 3246.075 (+1753.925) | 6007.305 (+3992.695) | 22547.624 (+7452.376) | 23.229 (+6.771) | 99.908 (+0.008) | 0.000 (+0.000) | 396.64 |
| a-wide-cp4-rep | rep27extended | 10086 16 0 0 6 | 35597.3 | 6.073 (+4993.927) | 5.523 (+4994.477) | 3311.301 (+1688.699) | 5976.142 (+4023.858) | 26955.108 (+3044.892) | 23.561 (+6.439) | 99.901 (+0.001) | 0.000 (+0.000) | 390.04 |

Both 27% trials passed all gates. The repeated local score is 0.675 percentage points per GPU. Each trial had exactly the allowed count of eligible failures, nine and ten respectively. `112924` verified zero overlap between the 7,780 and 7,839 sessions and complete drain. Client SHA256 `dac56ccd7203729682e19b3e8ed7aeef125490e9fe21fcfadeca85de9eaa138d`. The two GSM8K runs yielded 295/300 and 296/300 with zero errors or invalid answers. These checks used the same service after replay. They do not isolate long-context quality.

| Arm | Offset | Idle / deploy / ready / slots | Replay / collect / grade | Quality / stop / idle |
|---|---|---|---|---|
| compact | 0 | 101202 / 101225 / 101247 / 101611 | 101624 / 104928 / 104941 | 104953 / 105023 / 105035 |
| rep | 0.5 | 105209 / 105222 / 105238 / 105612 | 105625 / 112812 / 112825 | 112838 / 112905 / 112918 |

`101828` found eight activation messages per prefill host during initialization. `105146` confirmed identical planned rows against `a-pad-cp4-w27/load27extended`. On the 1,601 matched long requests, p90 first token fell from 30.036 to 22.548 s. Late long requests fell from 161 to 110. Rank-zero windows after the first, at least 95% full, averaged 214,286 uncached tokens/s per worker over 32 windows versus 202,962 over 29 windows. The 5.6% difference is a comparison of individual runs. Different windows and protocols limit comparison with the historical reference.

## Direct doubled-load screen

`bash "$s/compact/target.sh"` ran the same deployment with 120 s arrivals at 46.67%, offset zero and a 90 s drain. IDs for idle, deploy, readiness, capacity, replay, collection, grading, stop and idle were `113028`, `113042`, `113057`, `113432`, `113445`, `113856`, `113909`, `113922`, `113936` respectively.

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-wide-cp4-sparse46 | sparse46extended | 4192 6 207 16 2 | 81233.9 | 3074.448 (+1925.552) | 3054.430 (+1945.570) | 3761.043 (+1238.957) | 9357.268 (+642.732) | 118748.604 (-88748.604) | 24.498 (+5.502) | 99.905 (+0.005) | 0.000 (+0.000) | 302.04 |

The target failed long first-token latency with 207 requests still running and 16 unsent. `exp -m 'Compare target' python3 "$s/compact/paired46.py"` (`114142`) confirmed the same 4,421 scheduled rows as the earlier wide-decode screen. Among 594 length-matched long requests successful in both runs, p90 declined from 126.923 s to 116.854 s. The incomplete screen cannot certify capacity. All seven healthy hosts were idle after cleanup.

## Upper bracket at 28%

`bash "$s/compact/rise.sh"` and `bash "$s/compact/riseb.sh"` used the same settings and release as the 27% runs with the session fraction increased to 28%. `exp -m 'Verify both 28 percent cohorts' python3 "$s/compact/check28.py"` (`125837`) confirmed zero common sessions between 8,053 and 8,114 sessions. Both trials drained. The second missed only the long TTFT gate. Keep 27% as the best repeated local result, up from 26% on this topology. This is a 3.85% increase in demonstrated session capacity per GPU.

| Arm | Trial | Counts | Raw p99 | Turn 0 p99 | Net p99 | Short p90 | Medium p90 | Long p90 | TPOT p90 | Reliability % | Invalid tools | Qualified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a-wide-cp4-rise | sparse28extended | 10211 14 0 0 9 | 35611.9 | 14.440 (+4985.560) | 11.944 (+4988.056) | 3455.375 (+1544.625) | 6375.571 (+3624.429) | 29455.710 (+544.290) | 23.914 (+6.086) | 99.951 (+0.051) | 0.000 (+0.000) | 393.22 |
| a-wide-cp4-riseb | rep28extended | 10434 13 0 0 6 | 53074.8 | 5.565 (+4994.435) | 5.147 (+4994.853) | 3474.050 (+1525.950) | 6374.928 (+3625.072) | 37848.680 (-7848.680) | 25.008 (+4.992) | 99.933 (+0.033) | 0.000 (+0.000) | 388.26 |

| Arm | Offset | Idle / deploy / ready / slots | Replay / collect / grade | Quality / stop / idle | GSM8K |
|---|---|---|---|---|---|
| rise | 0 | 114234 / 114248 / 114303 / 114638 | 114652 / 122028 / 122042 | 122055 / 122125 / 122138 | 294/300 |
| riseb | 0.5 | 122259 / 122313 / 122329 / 122705 | 122718 / 125616 / 125630 | 125643 / 125715 / 125729 | 293/300 |

`114212` verified the initial 27% candidate package. The extended package includes the two 28% trials and the doubled-load screen alongside the 27% pair. Build it with `exp -m 'Package compact prefill' python3 "$s/compact/release.py"`.

`125911` verified `$EXP_ROOT/step927-5708d6e92-4p1d-compact-rc2.tar.gz` with SHA256 `eb33990511e9bcb539a336809aa7d9e700655ea934fedf2f1cd264af5009de84`, including archive equality, image revision and all extracted checksums.
