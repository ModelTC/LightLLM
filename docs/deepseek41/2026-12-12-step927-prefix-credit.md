# Step927 H200 prefill routing at the 2× target

The comparison uses the [branch SLA](SLA.md). Task `c0de6a4f-5759-4ea2-91e0-e45b017788e1` passed at 28% on 48 GPUs. The target on 56 GPUs is 65.34%, rounded upward. These 120-second cold screens can reject configurations for further development. They cannot certify capacity.

## Inputs

| Revision | `git archive --format=tar.gz` SHA-256 |
| --- | --- |
| `f8cf951cb1bc6826eae004aa2d5adacfabd072ca` | `179b6e214db585bad06db64f885c5a60776c105c88135e3afbf7a06a612300a4` |
| `435f5943638345e5bc3706f3fe3ae7bfb9540e18` | `87c2885201f47701e121f60230ac46614015d95f9502eb1b2ff46e7a1ff125c2` |

Each worker runs GPUs 0–7. Five CP4 prefill workers on 10.120.0.{42,36,37,40,41} feed two EP8 Decode workers on .35 and .39. Master on .42, client on .41. The H200 archive exception applies. Each extracted tree uses `/opt/conda/bin/python` (`9adc1e908b51227334b14b15076ad55636ec03534be6c388943775266cb9c34d`), `/opt/conda/conda-meta/*.json` list hash `08d489b26d69cfae0677274e2539e4d1e1b4ba0b65e645a84246268398176dd3`, and `/opt/lightllm-1017/deps` sorted non-pyc checksum list hash `1fcd68b3748e9eba949c6c7f6f5415b166c8c883490e0658430500bc739b2c36`. The [CP4 profile](scripts/step927_cp4.sh) selects the native FP8 Step927 checkpoint and DSpark 5. Candidate master additionally exports `LIGHTLLM_PD_CACHE_AWARE_PREFIX_CREDIT=1.25`. This subtracts 1.25 times the reusable prefix from queued work when ranking each worker. It leaves 25% slack for avoiding duplicate computation. The multiplier is experimental.

## Reproduction

Run from the controller checkout. Use fresh arm names when repeating. The controller records node launch commands, runtime receipts, profile and worker logs in `servers/<arm>`. `data/<arm>/<trial>` contains the exact client invocation, manifest, plan, requests, summary and report. The frozen client on .41 uses `/nvme/step927-bench-261212-tb3`, dataset `first446s.jsonl` SHA-256 `6e4ecbc066e4bbee963103c3a15fd37ae7ab45883cd7538ee95a0a1bdc428871`, seed Fk927, offset 0, all protocols, natural completions, 2,000 VUs and original arrival times. Each cold start includes one short readiness generation. The 90-second drain is shorter than the 600-second request timeout. Report unfinished and unsent requests separately.

```bash
export EXP_ROOT=/data6/exp_logs/step927-double-261212
s=$EXP_ROOT/scripts
git fetch upstream deepseek41
git archive --format=tar.gz 435f5943638345e5bc3706f3fe3ae7bfb9540e18 > "$EXP_ROOT/image/source.tar.gz"
exp -m 'Step927 435f59436 neutral image with credit configured by launch profile only' docker build --network=none -t local/step927:435f59436 "$EXP_ROOT/image"
exp -m 'Verify all 13 routing cases in clean candidate runtime' docker run --rm --entrypoint /opt/conda/bin/python local/step927:435f59436 -m unittest unit_tests.server.test_pd_cache_aware_uncached_cost
exp -m 'Step927 f8cf951cb 5P2D CP4 H200 56 GPUs 42 36 37 40 41 and 35 39, control corrected nofile 262144' python3 "$s/cluster.py" deploy a-now-cp4-fd
exp -m 'Step927 control corrected nofile generation' python3 "$s/ready.py" a-now-cp4-fd
exp -m 'Step927 control f8cf951cb 5P2D 56 H200 CPU FD 262144 all protocols cold 65.34% 120s 90s drain' python3 "$s/traffic.py" fd65 65.34 0 120 90 0 0 a-now-cp4-fd
bash "$s/stopfd.sh"
# Wait for GPUs to be free before deploying the next arm.
bash "$s/start_rc.sh"
```

The local image ID is `sha256:3ab9a5d09689ce41e63765533dd48b6f2220c5d1d3124222e49e505a9a2666f7`. Build `261212-220612` and test `261212-220614` passed. The two-file selector suite had the same 20 failures on both revisions (control `261212-220153`, candidate `261212-220123`). See [experiment index](file:///data6/exp_logs/step927-double-261212/index.jsonl) for command receipts.

## Diagnostics

- Platform probe `9e5d8794-323d-4301-9c3f-cd5850928853` (`261212-220825`) had 52 connection errors in 52 attempts. The public endpoint responded from the controller. No official performance score was obtained.
- Initial local replay `261212-221052` encountered file descriptor exhaustion on .41 and .42. Both comparison arms use `ulimit -Sn 262144` in the launching shells. Control `261212-221629` / `261212-221634` / `261212-222017` had zero such errors across the seven worker archives. Of 2,611 failures, 2,603 were HTTP 429.

## Cold comparison at 65.34%

All 120-second arms use the same 6,178 planned requests (plan `c28d48df7faa5c9a1d393ba4acf15f94f0fa21260e5864e8ce32d801122cd7e5`). The table reports successful requests, terminal failures, unfinished requests, unsent requests, first-token p90 by SLA bucket in seconds, decode p90 in milliseconds and output tokens/s/GPU completed within individual latency limits during arrivals. Every arm failed. Differences in successful request populations affect the percentiles.

| Arm | OK | Failed | In flight | Unsent | Short | Medium | Long | TPOT | Qualified output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5P2D control | 2955 | 2611 | 75 | 537 | 22.83 | 40.32 | 112.47 | 13.31 | 94.37 |
| 5P2D prefix credit | 3011 | 2537 | 101 | 529 | 20.33 | 37.75 | 101.64 | 13.63 | 87.20 |
| 6P1D | 1836 | 3587 | 46 | 709 | 21.48 | 24.65 | 35.77 | 15.58 | 82.65 |
| 5P2D delayed allocation | 5516 | 55 | 516 | 91 | 13.29 | 58.12 | 124.30 | 22.98 | 185.22 |
| 5P2D delayed, 512 slots | 5639 | 11 | 460 | 68 | 11.19 | 50.99 | 128.48 | 17.83 | 179.46 |
| 5P2D delayed, 512 slots, cache SRPT | 5671 | 6 | 440 | 61 | 4.85 | 12.28 | 134.36 | 18.09 | 314.65 |

The corrected control logged 2,575 decode request slot timeouts, 6P1D logged 3,579. `--pd_prefill_first` on the master delays reservation until the last prefill chunk. Raising `--running_max_req_size` to 512 on workers removed the remaining 429s in the 512-slot screen. Prioritizing prompts with the shortest remaining processing time (`cache_srpt`) improved short TTFT at the expense of long requests. The 3.33× ratio in the last column measures a deployment change under overload. It does not establish a sustainable capacity gain. Prefix credit was off except in its named row.

The controller wrappers below run deployment, readiness, generation and replay via `exp`. Stop each arm with `exp -m 'Stop completed arm' python3 "$EXP_ROOT/<directory>/cluster.py" stop <arm>` after collecting its logs with `collect` and check for empty GPUs before continuing. The 6P1D deployment uses .35 for prefill and .39 for decode. Run IDs below omit the common `261212-` prefix.

| Command under `$EXP_ROOT` | Arm | Deploy / ready / replay |
| --- | --- | --- |
| `bash scripts/start_rc.sh` | `a-rc-credit-2` | 222552 / 222557 / 222941 |
| `bash six/launch.sh` | `a-rc-cp4-six` | 223504 / 223509 / 224603 |
| `bash late/launch.sh` | `a-rc-late-five` | 225222 / 225227 / 225611 |
| `bash wide/launch.sh` | `a-rc-wide-five` | 230146 / 230151 / 230536 |
| `bash srpt/launch.sh` | `a-rc-srpt-five` | 231110 / 231122 / 231957 |
| `bash srpt/full.sh` | `a-rc-srpt-full` | 232527 / 232533 / 232908 |

Node .40 encountered `EADDRINUSE` during the short SRPT launch. `exp -m 'Recover only .40 in CP4 5P2D cache_srpt after TCPStore EADDRINUSE on 57411, identical launch' python3 "$EXP_ROOT/srpt/recover.py"` (`231610`) relaunched the affected node before readiness. The full screen uses fresh processes on all nodes. The SRPT profile hash is `1d3f2addbc242c6f95de3d30956988ceecd52259308774c75928dcc7609820fa`.

## 446-second cold replay, full local trace

**Release decision — fail.** The 5P2D SRPT configuration offered 65.34% and saturated 2,000 VUs. The client recorded 24,276 planned, 23,927 sent, 23,328 successful, 598 failed, one in flight after a 610-second drain and 349 unsent due to a failed earlier turn. Failures comprised 500 HTTP 429s, 59 timeouts, 14 empty streams and 25 HTTP 400s. Seventeen over-context requests were excluded. The raw drift p99 was 250.78 s. Turn-zero and net drift p99 were 50.40 and 50.37 s, both above 5 s. The latency measurements below describe overload.

| Gate | Observed | Threshold |
| --- | ---: | ---: |
| Short TTFT p90 | 5.05 s | ≤5 s |
| Medium TTFT p90 | 9.89 s | ≤10 s |
| Long TTFT p90 | 222.92 s | ≤30 s |
| TPOT p90 | 23.35 ms | ≤30 ms |
| Eligible success | 97.57% | ≥99.9% |
| Invalid tool calls counted | 0 | 0 |

The run delivered 41.38 successful requests/s during arrivals and 507.09 output tokens/s/GPU within individual latency limits. No matched 446-second control was run. The post-load GSM8K diagnostic scored 293/300 with no invalid answers or request errors. The post-load generation probe completed and all seven machines were released. The current production profile should remain unchanged.

```bash
exp -m 'Step927 435f59436 collect 56 H200 long replay logs' python3 "$EXP_ROOT/srpt/cluster.py" collect a-rc-srpt-full
exp -m 'Step927 435f59436 56 H200 cache_srpt delayed allocation post-load GSM8K first 300 concurrency 32' python3 "$EXP_ROOT/srpt/quality.py" a-rc-srpt-full
exp -m 'Step927 435f59436 post-stress readiness and real generation' python3 "$EXP_ROOT/srpt/ready.py" a-rc-srpt-full
exp -m 'Step927 release 56 GPUs after 446s and quality test' python3 "$EXP_ROOT/srpt/cluster.py" stop a-rc-srpt-full
python3 "$EXP_ROOT/srpt/free.py"
```

See `234911`, `234914`, `234957`, `235000` and `data/a-rc-srpt-full/full65/`. For reproduction, the launcher now accepts `STEP927_CP4_SRPT=1` on all roles. The original default remains intact. `235238` compared rendered arguments and LightLLM variables for all roles in both modes against the two archived scripts. The later wrapper itself was checked locally. The GPU runs used the exact source archives listed above.

## Experimental package

After the GPU runs, `46f67780dbf58ebdb32f7469ef9375107d9f8ca8` added the opt-in launcher and this record. The application code is identical to `435f5943638345e5bc3706f3fe3ae7bfb9540e18`. The clean archive SHA-256 is `7b17e2f870744113ec2f7138f14b7d6c2e98c2eb03a22d959deff184cb29bc37`. The local image ID is `sha256:7119c18900a167891eddfc97526f0628f546846ca3d0ebf6d0791f4a7906cfc5`. Build `235339` and check `235343` verified the launcher SHA-256 `157028b38d05d2161c8c0f14816f40524f4bcb746f663e7245dadf816e676d66`, shell syntax and 13 routing tests. The image remains local.

```bash
git archive --format=tar.gz 46f67780dbf58ebdb32f7469ef9375107d9f8ca8 > "$EXP_ROOT/package/source.tar.gz"
exp -m 'Package experimental Step927 CP4 SRPT launcher 46f67780d immutable source' docker build --network=none -t local/step927:46f67780d "$EXP_ROOT/package"
exp -m 'Verify in-image profile syntax, revision and routing' docker run --rm --entrypoint bash local/step927:46f67780d -c 'bash -n docs/deepseek41/scripts/step927_cp4.sh && sha256sum docs/deepseek41/scripts/step927_cp4.sh && /opt/conda/bin/python -m unittest unit_tests.server.test_pd_cache_aware_uncached_cost'
```
