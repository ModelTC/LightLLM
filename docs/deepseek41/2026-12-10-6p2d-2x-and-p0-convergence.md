# 2026-12-10 Step927 H200 `3P1D` / `6P2D 2x` Throughput Runs & P0 Convergence Record

- Source branch: `upstream/deepseek41`
- Converged source commit (all Wave-3/Wave-4 opts + P0 runtime/PD/gateway/security fixes + local 16+5 audit fixes): `e39ce5b8f01039897b12361a62681c3299c9ad33`
- Official 60m benchmark commits evaluated via clean `git archive`:
  - `6f25d1af0341` (`3P1D 1x`, `e4f5a631-6557-4544-84b7-78d1d619bfb5`)
  - `dc0989a994c02387b10a3310ed5b896ecbb9fed4` (`6P2D 2x` `vus=1000`, `47bfde41-6f89-4688-ad54-4f09e0733c76`, `archive_sha256=94451b52a288ce6741a24081bbef23a2d201ba49b5a9002138ec08fd4630a96e`)
  - `2c0c098c8e1039434f3f6b635e4c081fbd521262` (`6P2D 2x` `vus=3000`, `fa521537-2fb9-4cc1-831b-ff47be1d979a`, `archive_sha256=15113dc27076ab0ef1b54119ec4af6aa5676200a5aaaf60b34318e0e8c424ac6`)
- Runtime environment (H200 development containers, no nested container runtime — `git archive` workflow per `AGENTS.md`):
  - Model checkpoint: `/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927` (runtime B128 DeepGEMM FP8 on both Prefill and Decode)
  - Python / dependencies: `/opt/conda` (`triton 3.6.0`, `deep_gemm` with `tf32_hc_prenorm_gemm`) + `/opt/lightllm-1017/deps`
  - Verification container image IDs on local H200 host: `a2d8731f42b9` (GPU/triton 3.6.0), `3949cb9b8d07` (native HAProxy 2.8.25)

## Official 60-Minute Platform Replay Results (`--ratio 100`, all 3 protocols unfiltered, dataset `ee9aefac-e9ed-45a1-a141-23276899c493`)

| Run / `task_id` | Topology | Commit | Replay Args | Window | Avg TPM (Per-Node) | Peak TPM (`60s` Peak) | Cache Hit (Peak) | Success Rate | QPS | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e4f5a631` | `3P1D` (32 GPUs) | `6f25d1af0341` | `1x`, `p4 v1000` | `0–60m` cold | `113.13M` (`28.28M`) | `148.64M` | `74.27%` (`81.93%`) | `99.51%` | `28.44` | `4.19 s / 15.20 s` | `17.66 ms / 26.67 ms` |
| `47bfde41` | `6P2D` (64 GPUs) | `dc0989a994c0` | `2x`, `p4 v1000` | `0–60m` cold | `190.86M` (`23.86M`) | `224.74M` | `80.38%` (`86.30%`) | `99.89%` | `47.13` | `1.80 s / 4.20 s` | `14.48 ms / 20.89 ms` |
| `fa521537` | `6P2D` (64 GPUs) | `2c0c098c8e10` | `2x`, `p3 v3000` | `0–60m` cold | `277.31M` (`34.66M`) | `328.68M` (`342.35M`) | `79.95%` (`86.02%`) | `98.56%` | `70.17` | `4.80 s / 16.67 s` | `20.09 ms / 33.44 ms` |
| `fa521537` | `6P2D` (64 GPUs) | `2c0c098c8e10` | `2x`, `p3 v3000` | `15–42m` warm | `307.00M` (`38.38M`) | `342.35M` (`42.79M`) | `82.35%` | `99.59%` | `76.21` | `4.25 s / 11.55 s` | `21.08 ms / 34.77 ms` |

## Accuracy & Gate Verification

- `6f25d1af0341`: GSM8K `n=300` (`temp=0`) = `98.00%` (`294/300`, `0` errors); `step927_correctness_probes.jsonl` `20/20` reachable PASS; long-context cold vs warm/L2 greedy parity (`42K/85K/128K/171K`) `4/4` exact match.
- `dc0989a994c0`: `real_traffic_gate.py` `56/56` PASS; GSM8K `n=100` (`temp=0`) = `98.00%` (`98/100`).
- `f810f9fa5138`: `real_traffic_gate.py` `56/56` PASS (`73.7 s`); GSM8K `n=100` (`temp=0`) = `98.00%` (`98/100`).
- `2c0c098c8e10`: `real_traffic_gate.py` `56/56` PASS (`85.6 s`); GSM8K `n=100` (`temp=0`) = `98.00%` (`98/100`).

## Converged Code Changes Landed on `upstream/deepseek41` (`dc0989a994..e39ce5b8f0`)

1. **Wave-3 / Wave-4 Performance (`5568d8c2ebdc`):**
   - Decode 2x load (`601d893419`): DSparkPlanner 8-step affine sampling fix, compacted pinned H2D constraint bitmask pool (`2.0–2.7x`), NIXL initial device offset, 0.5s timeout scan throttle.
   - Host L2 & 6P routing (`c768e3ae82`): Leaf-only `SortedDict` Host L2 eviction, `>=95%` intra-P DP owner filter, burst L2 restore deferral, opt-in `LIGHTLLM_{PD,DP}_CACHE_AWARE_ABS_THRESHOLD`.
   - Prefill Attention / Indexer / CacheTree (`a06f6cd5a3`): Wave-aligned Prefill Indexer chunking (`-15%` to `-44%` across 124K–1024K), fused Prefill shifted mHC + 3 H200 Triton-3.6.0 JSONs (`-2.60 ms/step`), micro-batched `PromptCacheTree` RPyC reads (`3.1–3.7x` QPS).
   - Prefill inter-step gap (`085bd49b38`): Two-phase cross-DP `_init_reqs` (`4.8–5.3x`), queued `TokenHashList` caching (`-9.83 ms/step`), SHM `PrefillTimeLog`, `silu_and_mul_fwd:v1` H200 Triton-3.6.0 JSON (`-1.84 ms/step`).
   - Decode kernel roofline (`5a2f92cbec`): Adaptive SM90 MoE `expert_alignment=64`, Decode split shared-expert overlap with async DeepEP, Triton Hopper-PDL EPLB Top-K (`3.4–4.5x`), H200 mHC Decode JSONs (`-1.84` to `-2.32 ms/round`).
2. **P0 Production Risk Remediations + High-Priority P1 (`206404c6b5`, `fe60441f2f`):**
   - Runtime/PD (`206404c6b5`): YoCo SWA 128-token tail protection (`P0-MOD-01`), `copy_kv_index_to_req.py` `tl.int64` casts (`P0-MOD-02`), ephemeral `/dev/shm` unlink + 64-bit PID-liveness `AtomicShmLock` + overlap `pause_reqs` guard (`P0-MEM-01`), Decode `100s` vs `66s` transfer timeout + fail-closed NIXL quarantine + two-sided NCCL reset (`P0-PD-01`), lock-safe `NixlKVTransporter` with `inflight_xfers` refcounts (`P0-PD-02`), non-CP `BLOCK_Q=4` guard (`P1-KERN-01`).
   - Gateway/Security/CacheTree (`fe60441f2f`): HAProxy `track` + `retries 1` + single-char prompt routing (`P0-GW-01`), heartbeat `total_token_usage_rate` sync + `aclosing` (`P0-GW-02`), `file://` LFI removal + error redaction (`P0-SEC-02`), DNS-pinning SSRF guard + decompression cap + `UrlResourcePool` byte/TTL budget (`P0-SEC-03`), optional `--api_key` + internal bind addresses + hardened PD wire codec & config/visual RPyC auth (`P0-SEC-04`), `xxh3_64`/BLAKE2b `PromptCacheTree` block hashing (`0.340 ms` at 500K nodes) + S1 refcount + bounded incremental drain (`P1-CACHE-01`).
3. **Local 16+5 Audit Bugfix Integration (`e39ce5b8f010`):**
   - Reconciled all 16 source files + 5 test files (`anyio.CancelScope(shield=True)` + `_track_bg_task` ordered finalizers in `manager.py` and `pd_pf_master.py`, visual worker exception recovery + `_ImageCompletionEvent`, MTP `out_token_len`, `naive_memory_cache`, `api_responses`, `watchdog_utils`, etc.).
   - Clean `git archive` verification: `374/374` (`42` skipped) in `a2d8731f42b9` (H200 GPU 5) + `87/87` in `3949cb9b8d07` (native HAProxy 2.8.25).

## Operational Findings & Next-Run Checklist

- **Orphaned SysV SHM purge required before launch:** All 6 P-nodes accumulated `516–524 GiB` of orphaned `nattch=0` SysV SHM segments across runs (`ipcs -m`), causing late cgroup OOM kills at `1,840 GiB` in `fa521537` (`m42–m60`). Purge `nattch=0` SysV SHM (`ipcrm -m`), reset `node20` CUDA MPS daemon, and set `--host-prefix-l2-budget-gb 80` before the next run.
- **Anti-starvation tuning for `cache_srpt`:** Default `LIGHTLLM_CACHE_SRPT_MAX_WAIT_S=90` and `INTERVAL_BATCHES=2.0` caused `>256K` uncached TTFT p50/p90 of `66–127 s / 296–356 s` and `317` cold-ramp `480 s` client header timeouts (`m05–m25`, `0` after `m25`). Set `LIGHTLLM_CACHE_SRPT_MAX_WAIT_S=15` and `LIGHTLLM_CACHE_SRPT_MAX_WAIT_INTERVAL_BATCHES=1.0` on future runs.
- **Prefill VRAM headroom:** Keep Prefill `--mem_fraction 0.88` (at `0.92`, `visual_model_infer` hit `CUBLAS_STATUS_ALLOC_FAILED`; at `0.88` under warmed `vus=3000` load, peak P GPUs dropped to `367–1,843 MiB` free with `0` cuBLAS errors).

## Artifacts

- `3P1D` Run #2 (`e4f5a631`): `/data6/exp_logs/step927-40m-swarm/platform/p150m_3p1d_6f25d1_dp8_optstack_r100_60m/`
- `6P2D 2x` `vus=1000` (`47bfde41`): `/data6/exp_logs/step927-40m-swarm/platform/p300m_6p2d_dc0989_dp8_optstack_r100_f2x_60m/`
- `6P2D 2x` `vus=3000` (`fa521537`): `/data6/exp_logs/step927-40m-swarm/platform/p300m_6p2d_2c0c09_dp8_optstack_r100_f2x_p3v3000_60m/`
