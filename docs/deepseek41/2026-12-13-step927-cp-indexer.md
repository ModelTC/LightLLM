# Step927 mixed prefill indexer candidate

**Hold for replay.** The reference platform task `c0de6a4f-5759-4ea2-91e0-e45b017788e1` served 28% on 48 H200s. Double that score is 1.1667 percentage points per GPU. The [last 56-GPU run](2026-12-12-step927-prefix-credit.md) failed at 65.34% on the first 446 seconds of cold traffic. This image has no measured serving capacity. Keep the current serving configuration unchanged.

## Why change prefill

The previous 5P2D screen improved short requests by reserving decode slots later and prioritizing short work. Long TTFT p90 reached 222.92 s despite TPOT p90 of 23.35 ms. Among successful requests alone, 605,284,714 input tokens missed cache. The five prefill nodes would have needed to process 271,428 uncached tokens/s each over the arrival window and 330,868 each during the first 120 seconds. First turns over 131,072 input tokens contributed 320,902,010 of the misses. Of the 1,077 long requests missing their TTFT bound, 983 were first turns. These are lower bounds on demand, excluding failures. See `261212-235507` and `$EXP_ROOT/scripts/bounds.py`.

The CP4 profile gives each rank up to 8,192 query rows. For large mixed batches the new path gathers compressed keys once per request and keeps each four-query DeepGEMM tile within a single request. It discards extra rows after selection. Padded HOLD rows keep a valid length of zero. The existing key storage limit and chunking still apply. Layers 2, 8 and 14 are eligible. Candidate construction, sparse layers and decode are unchanged.

On prefill only, `LIGHTLLM_CP_DENSE_INDEXER=1` enables the candidate. `paged` keeps paged scoring with the same deterministic FlashInfer selector for controlled comparisons. Unset the variable for the production default. Both experimental modes require the pinned FlashInfer API and incur first-use compilation. Short batches and highly skewed two-request contexts lost time to packing in development (`261213-000434`, `000753`). The implementation uses host-side size estimates to filter them. Those estimates cannot identify every skewed batch.

## Correctness history

An earlier image at `dac75df3efba98c77b72f1e203edd6622664a8a9` differed in two selected slots at 262,144 tokens (`001245`). Switching off vLLM prefill top-k passed once (`001455`) and failed on repeat (`001546`). The old paged route also changed across identical calls in a separate C1 diagnostic (`000851`). Valid C2 scores were identical over 20 randomized 1M comparisons (`001836`). Rescoring the selected keys in a separate 60-batch diagnostic showed two differing rows with small nonzero score differences (`001909`). The exact cause in the native selector remains unproven. The candidate uses deterministic FlashInfer ragged top-k for both experimental arms. Parity between these arms does not establish equivalence to the default selector or model quality.

## Build and verification

The clean archive SHA-256 is `f545b8e4fe3b62376e7302a8cd61137f6004cceea8865a7f6dcdc1fd7e60b047`. The pinned Dockerfile is under `$EXP_ROOT/stable`. Raw samples and command receipts live under `$EXP_ROOT/runs/261213-002422-docker-build*`, `261213-002426-docker-run-rm-gpus-device-6-*` and `261213-002426-docker-run-rm-gpus-device-4-*`. The only test mount supplies pytest dependencies. No model weights or source mounts are needed for the synthetic benchmark.

```bash
export EXP_ROOT=/data6/exp_logs/step927-double-261212
sha=d04248418de80d2b71c8f891240b476be39832df
git fetch upstream deepseek41
git merge-base --is-ancestor "$sha" upstream/deepseek41
git archive --format=tar.gz "$sha" > "$EXP_ROOT/stable/source.tar.gz"
exp -m "Step927 deterministic C2 build $sha" docker build --network=none -t local/step927:d04248418 "$EXP_ROOT/stable"
image=sha256:0a8aae7ef7b65fd972955bbb40d9810f37bc5261b0198950ad12a1fcebe15de4
exp -m "Step927 $sha H200 GPU6 clean CP4 deterministic parity and timing twice" docker run --rm --gpus device=6 --network none --entrypoint bash -e PYTHONPATH=/lightllm:/opt/lightllm-1017/deps "$image" -ec 'for trial in 1 2; do /opt/conda/bin/python -u docs/deepseek41/scripts/bench_cp_indexer.py; done'
exp -m 'Step927 d04248418 H200 m39 GPU4-7 clean image CP NCCL, indexer, attention, PD routing tests' docker run --rm --gpus '"device=4,5,6,7"' --shm-size=2g --network none --entrypoint /opt/conda/bin/python -e PYTHONPATH=/lightllm:/opt/lightllm-1017/deps:/pytest -v "$EXP_ROOT/pytest:/pytest:ro" "$image" -m pytest -p no:cacheprovider -q -rs unit_tests/test_deepseek_v41_prefill_cp.py unit_tests/models/deepseek_v41/test_attn_indexer_mhc_opts.py unit_tests/server/test_pd_cache_aware_uncached_cost.py --tb=short
```

## Results on m39

125 tests passed, including NCCL CP2 and CP4 on GPUs 4–7. The two fresh benchmark processes on GPU 6 used seed 96. All 20 comparisons matched exactly on selected slots and lengths, including HOLD rows. The benchmark simulates one CP4 rank with two requests, scrambled page placement and random positive scales. Each measurement includes metadata construction, packing, scoring, selection and restoration. It excludes query projection, model loading, distributed serving and compilation. Each number is the median of 13 CUDA event samples after four warmups, in milliseconds. The GPU tests ended during first-use compilation before the measured benchmark rows.

| Local rows | Maximum context | Paged 1 / dense 1 | Paged 2 / dense 2 | Speedup range |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 65536 | 3.394 / 2.757 | 3.389 / 2.749 | 1.23–1.23× |
| 8192 | 131072 | 6.741 / 5.211 | 6.741 / 5.205 | 1.29–1.30× |
| 8192 | 262144 | 14.145 / 10.105 | 14.143 / 10.264 | 1.38–1.40× |
| 4096 | 262144 | 7.238 / 5.499 | 7.198 / 5.975 | 1.21–1.32× |
| 8192 | 524288 | 29.257 / 20.407 | 30.024 / 20.495 | 1.43–1.47× |
| 8192 | 1048576 | 64.643 / 40.036 | 68.009 / 40.721 | 1.61–1.67× |

Both arms kept the existing path for the two small cases, the 8:1 context skew and layer 20. The skew control ran 3.742 / 4.372 ms and 3.771 / 3.966 ms. The 17% elapsed-time difference on identical paths limits interpretation of small deltas. Both trials ran paged first. The code leaves the production default off.

## Release gate

The Shanghai allocation ended on December 12 Beijing time under the documented schedule. The local host has four free H200s and lacks a full accessible Step927 checkpoint. A new allocation with the checkpoint and working LLM Bench connectivity is required. Verify model accuracy and tool calls first. Compare default, deterministic paged and deterministic dense on identical cold all-protocol sessions, count eligible batches and measure prefill time. Benchmark the largest passing ratio with the [serving SLA](SLA.md) and repeat the final platform run with the same window and cache state as the reference. The 2× target remains open.

## How large a gain does the full service need?

The [446-second overload run](2026-12-12-step927-prefix-credit.md) used five CP4 prefill nodes. To estimate busy throughput, discard each node's first 50 steps and keep 50-step windows averaging at least 95% of the 32,768-token limit per DP group. Multiply the mean tokens by two groups per node and divide by elapsed step time. The CP ranks replicate these counts. Multiplying by eight would overstate throughput by 4×.

| Node | Busy windows | Input tokens/s | Forward time / step time |
| --- | ---: | ---: | ---: |
| 36 | 26 | 191,021 | 96.85% |
| 37 | 19 | 199,157 | 96.50% |
| 40 | 27 | 193,865 | 96.73% |
| 41 | 25 | 195,157 | 95.95% |
| 42 | 25 | 190,881 | 95.52% |

The sum of those rates is 970,081 tokens/s. The windows can occur at different times. Use this as an estimate of compute capacity under the recorded mix. It includes no allowance for spikes, queueing, failed requests or the long-prompt TTFT deadline.

| Cold arrival interval | Successful uncached demand/s | Required rate multiplier at the same hit rate | Observed token cache hit | Hit rate needed at unchanged speed |
| --- | ---: | ---: | ---: | ---: |
| 0–120 s | 1,654,340 | 1.71× | 42.37% | 66.21% |
| 0–446 s | 1,357,141 | 1.40× | 56.28% | 68.75% |

The estimates assume all work from each interval completes within that interval. A server can carry some work past the boundary. For the full trace, requests over 32K with zero reported prefix hits accounted for 71.00% of uncached work. Those over 512K including partial cache hits accounted for only 9.40%. Optimizing just the very longest context lengths would leave most of the gap. Measure repeated prefixes in the 32K–512K range before taking on extra distributed cache transfers. Distinguish truly unique prefixes from avoidable misses and duplicate in-flight work. Matching token counts alone cannot establish prefix identity.

Experiment `261213-003047` read the archived worker logs and request results on the controller. It used `$EXP_ROOT/scripts/service_bound.py` (SHA-256 `77752119290fd86d415ba9b729d62f360ec2ff054c2816e8661ebaa4e76717a0`).

```bash
exp -m 'Step927 435f59436 56 H200 446s full65 offline estimate from 5 P busy windows and successful cold traffic, no deployment' python3 "$EXP_ROOT/scripts/service_bound.py"
```

## Larger mixed batches

Experiment `261213-003130` used the same immutable image and m39 GPU 6. The driver `$EXP_ROOT/kernels/more.py` (SHA-256 `d5082b58ef806d2535a1cb35fd19ce1c4b94b9d05f685406104e364653c18d47`) extends the synthetic two-request case to four and eight requests with uneven boundaries, a final HOLD row and 8,192 local queries. The first request has nearly the maximum context and the others have approximately half that length. All eight cases matched every selected slot and length between the deterministic arms. Each cell gives median paged / dense milliseconds over 13 samples. The comparison covers selection only and runs paged first.

| Requests | 65,536 | 131,072 | 262,144 | 524,288 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 3.092 / 2.518 | 6.078 / 4.668 | 12.075 / 8.824 | 24.508 / 17.380 |
| 8 | 2.978 / 2.440 | 5.703 / 4.255 | 11.125 / 8.157 | 22.527 / 16.185 |

```bash
exp -m 'Step927 d04248418 m39 H200 GPU6 4-8 request dense CP4 mixed stress at 64-512K with actual checkpoint head dimensions' docker run --rm -i --gpus device=6 --network none --entrypoint /opt/conda/bin/python -e PYTHONPATH=/lightllm:/opt/lightllm-1017/deps "$image" -u - < "$EXP_ROOT/kernels/more.py"
```
