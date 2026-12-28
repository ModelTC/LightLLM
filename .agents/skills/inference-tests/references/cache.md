# Cache and scheduler verification

English | [简体中文](cache_zh.md)

## Pause and resume

For changes to KV allocation, cache layout, hybrid state, or MTP, use a normal server that exercises the affected path. Set `LIGHTLLM_LOG_LEVEL=debug` and reduce KV capacity. Keep the model's hybrid or MTP features enabled. Normal mode with MTP requires CUDA Graphs. The following two-GPU example exercises the Qwen3.5-0.8B text path with the [shared launch procedure](../SKILL.md).

```bash
export LIGHTLLM_LOG_LEVEL=debug
TP=2
EXTRA=(--disable_vision --disable_cudagraph --page_size 16
       --max_total_token_num 4096 --max_req_total_len 3072 --running_max_req_size 8
       --batch_max_tokens 1024 --chunked_prefill_size 257 --router_token_ratio 1.0
       --linear_att_cache_size 8 --linear_att_hash_page_size 128 --linear_att_page_block_num 2)
```

After warmup, run the [pause and resume test](../../../../test/acc/test_request_pause_resume.py).

```bash
python test/acc/test_request_pause_resume.py --url "$BASE_URL" --model-dir "$MODEL_DIR" \
  --server-log "$LOG_DIR/server.log" --input-tokens 257 --output-tokens 512 \
  --concurrency 8 --output "$LOG_DIR/pause-resume.json"
```

The test records sequential outputs, issues short requests to adjust the scheduler estimate, and then submits concurrent requests. Map each `X-Request-Id` to the internal ID. Verify that the same request logs `infer paused req id` followed by `infer recover paused req id`. All requests must finish with token IDs matching the sequential run. If no request pauses, adjust capacity or load and rerun. Keep any mismatched samples.

## Full paged KV regression

For changes to the shared paged KV implementation, run `python -m pytest unit_tests -ra` first, then the full accuracy scenarios for each model in the entry table. Use `--page_size 16` for normal runs and `--page_size 128` with CPU or disk cache. Follow any explicit page size required for a controlled comparison, such as GLM BF16 versus FP8. Preserve the specified run counts. CPU pages, hybrid `linear_att_hash_page_size`, and P/D `pd_kv_page_size` must be multiples of the physical page size.

## CPU reload after GPU prefix eviction

Start a separate server for each row with `--tp 2 --enable_cpu_cache --cpu_cache_storage_size 16 --enable_prompt_logprobs --max_total_token_num 32768 --max_req_total_len 16384 --chunked_prefill_size 257`. To ensure there is a CPU copy before eviction, you can add `--cache_placement_strategy legacy`. When testing adaptive placement, keep that strategy and verify the actual placement.

| Model | page_size | CPU page size | Additional arguments |
| --- | --- | --- | --- |
| Qwen3-8B | 16 | 128 | `--cpu_cache_token_page_size 128` |
| Qwen3-8B | 128 | 128 | `--cpu_cache_token_page_size 128 --llm_kv_type int8kv` |
| Qwen3.5-0.8B | 128 | 512 | `--linear_att_cache_size 10 --linear_att_hash_page_size 256 --linear_att_page_block_num 2` |

On a normal hybrid server, CPU page size equals the hash page size times the block count. A chunk size of 257 crosses page boundaries.

1. With a fixed prompt and greedy decoding, record 32 output token IDs and logprobs while the prefix is resident on the GPU.
2. Fill GPU KV with other prompts while preserving the target's CPU copy. Resubmit the target and verify `cpu_prompt_cache_len > 0` in its completion log. Also test a partial GPU prefix hit.
3. Keep the same prefill starting point in the reference and reload runs to avoid shape-dependent BF16 rounding differences. All 32 token IDs must match, with a maximum absolute logprob difference of 0.02.
4. Request prompt logprobs and check that all input positions are present with cache reuse disabled. Document any gaps. Two accuracy runs and mocked transfers alone cannot establish that a real reload occurred.
