# DeepSeek V4.1 serving SLA and optimization goal

Agreed on 2026-12-07 for the Step927 H200 deployment (`/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927`) and revised on 2026-12-08 (see [Revision history](#revision-history)). The thresholds below are an engineering starting point, not a business contract; revise this file if a product SLA is provided.

## Workload

Production traffic replay on the LLM Bench platform:

- Region `sh-02-ecs2`, space `token-plan`.
- Replay every protocol in the dataset as recorded: OpenAI Chat Completions (about 86%), OpenAI Responses (about 9%) and Anthropic Messages (about 5%). Apply no `infer_type` filter. The platform sends every request streamed.
- Dataset `replay_cn-sh-01b_aoss_tokenhub_sh01b_deepseek-v4.1-flash_2026-11-24_15h-17h.jsonl` (id `ee9aefac-e9ed-45a1-a141-23276899c493`): 3 hours of real DeepSeek V4.1 Flash traffic, 946,411 requests, about 88 requests/s on average.
- Input tokens p50 10.7K, p90 136K, p99 506K, max 962K. Output tokens p50 278, mean 790. Thinking is enabled. Most traffic comes from coding agents, and 91% of sessions are single-turn.

## SLA

Every criterion is computed from the platform's per-request records (`/api/tasks/{id}/requests/page`, or the CSV/JSONL export). A run passes only if all criteria hold.

| Dimension | Metric | Threshold |
| --- | --- | --- |
| Keeps up with traffic, first turns | `schedule_drift_ms` p99 over turn-0 requests | ≤ 5 s |
| Keeps up with traffic, net dispatch | (`schedule_drift_ms` − `session_wait_ms`) p99 over all requests | ≤ 5 s |
| First token, short input (`input_tokens` ≤ 32,768) | `ttft_ms` p90 | ≤ 5 s |
| First token, medium input (32,768 < `input_tokens` ≤ 131,072) | `ttft_ms` p90 | ≤ 10 s |
| First token, long input (`input_tokens` > 131,072) | `ttft_ms` p90 | ≤ 30 s |
| Decode speed | `tpot_ms` p90 | ≤ 30 ms |
| Reliability | `success` rate over all protocols, excluding requests whose input exceeds the model's context limit | ≥ 99.9% |
| Tool calls | requests that end with `finish_reason=tool_calls` | parse as valid tool calls |

Notes:

- **Raw drift is a diagnostic.** Report raw `schedule_drift_ms` p99 with every run, but it is not a pass criterion. On a multi-turn session the platform sends turn N only after turn N−1 ends, so `session_wait_ms` mostly measures how much slower each turn is than on the original production server, not whether the deployment keeps up with the arrival rate.
- **Over-limit inputs.** Requests whose input exceeds the model's context limit (1M tokens) fail with HTTP 400 here and also failed on the original production system. Exclude them from the success rate and report how many were excluded.
- **Schedule drift comes first.** The platform caps concurrency at its VU count. When the server falls behind, requests queue on the client before they are sent, so `ttft_ms` and `tpot_ms` look healthy while users actually wait much longer. Example: in Shanghai 3P1D task `ebe3507b-b8f8-40c7-99c0-40102dc5e81c`, one request had a TTFT of 0.88 s but was sent 4,638 s late. If either drift criterion fails, the run is overloaded and its latency numbers are not valid SLA evidence.
- **Streaming.** The platform streams every replayed request, so the TTFT and TPOT criteria apply to all requests. TTFT includes uploading the request body over the public link (measured p99 about 1.9 s for large bodies); the 5 s short-input threshold leaves room for it.
- **TTFT definition.** `ttft_ms` is the time to the first streamed token, including reasoning tokens. It is not the time to the first answer token.
- **Length buckets.** Prefill time scales with uncached input length, so a single TTFT threshold would be dominated by the few requests with several hundred thousand tokens.

## Optimization goal

Maximize the sustainable traffic fraction per GPU: the largest replay session ratio at which every SLA criterion still passes, divided by the number of GPUs used. Dividing by GPUs makes results comparable across deployment sizes, for example against the 32-GPU Shanghai 3P1D. The topology — the PD ratio and how many of the eight debug machines it spans — is chosen to maximize this per-GPU score, not fixed in advance; a smaller topology that scores best per GPU is the preferred answer. Also report the absolute sustainable capacity of the chosen topology, since that measures what the whole deployment can serve.

The replay ratio is an output of this process, not an input:

1. Keep the SLA fixed.
2. Binary-search the session ratio (for example 10% → 20% → 15% …) with local replay of the same dataset. The largest passing ratio is the score.
3. Repeat the search after each optimization and record the change in the run record.
4. Run on the platform only at milestones: the baseline, after the topology is chosen, and the final delivery.

Record each SLA evaluation in a run record under this directory, with the platform task ID or local replay artifact, the session ratio, and the pass or fail result and margin for each criterion. Refer to platform API keys only by environment variable name.

## Revision history

- 2026-12-07: initial version. Drift gate was raw `schedule_drift_ms` p99 ≤ 5 s; short-input TTFT p90 ≤ 3 s; success rate counted every request.
- 2026-12-08: relaxed at the user's request after platform runs on the 4-node 3P1D (for example `exp 261208-085419`) failed raw drift at every load (15–22 s, almost all `session_wait_ms`) and short-input TTFT at 3.7–4.3 s. Drift gate changed to turn-0 and net dispatch drift p99 ≤ 5 s, with raw drift kept as a diagnostic; short-input TTFT raised to ≤ 5 s; inputs over the context limit excluded from the success rate. Results graded under the earlier version must say so.
