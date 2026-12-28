# GLM-5.3 Flash dynamic FP8 KV

English | [简体中文](glm53_zh.md)

Use this procedure for `glm5_next` and `glm5_next_text` with `kv_lora_rank=512`. Use BF16 compute on Hopper. Dynamic `fp8kv_dsa` needs no static calibration. Follow the [shared setup](../SKILL.md) with `MODEL_NAME=glm53`, `LOADWORKER=8`, `TP=4`, and `BATCH_SIZE=16`. Set `export LIGHTLLM_LOG_LEVEL=debug`.

## Four GSM8K runs

Run a matched pair in normal mode and another with native MTP. Within each pair, compare `KV_TYPE=None` (BF16 KV) with `KV_TYPE=fp8kv_dsa`. Keep weights, GPU type, software versions, TP, cache capacity, page size, chunk size, and graph settings identical. Choose an available `NCCL_PORT` for each service.

```bash
BASE=(--disable_vision --nccl_port "$NCCL_PORT" --data_type bfloat16
      --llm_kv_type "$KV_TYPE" --page_size 16 --linear_att_cache_size 8)
MTP=(--mtp_mode eagle_with_att --mtp_step 2 --mtp_draft_model_dir "$MODEL_DIR")
EXTRA=("${BASE[@]}" --max_total_token_num 65536 --max_req_total_len 8192
       --running_max_req_size 32 --batch_max_tokens 4096 --chunked_prefill_size 512
       --graph_max_batch_size 32 --graph_max_len_in_batch 8192 --linear_att_hash_page_size 512)
MODEL_ARGS="{\"model\":\"glm53\",\"base_url\":\"$BASE_URL/v1/completions\",\"tokenizer_backend\":null,\"eos_string\":\"<|endoftext|>\",\"num_concurrent\":16,\"max_gen_toks\":512,\"max_retries\":3,\"timeout\":600}"
```

Only for the two MTP runs, append `EXTRA+=("${MTP[@]}" --enable_prefill_cudagraph --prefill_cudagraph_max_handle_token 1024)` before launch. Check verification steps and accepted token counts in the server logs.

- Use the same dataset version, 5-shot examples, seed, greedy decoding parameters, output limit, stop conditions, and concurrency across full GSM8K runs. Verify these settings and the original artifacts before reusing a baseline.
- Pair samples by `(doc_id, filter)`. Check inputs, answers, and hashes. Recompute each score and mean from the raw responses for both extraction methods. Record truncations and failures.
- Report correct counts, accuracy, the difference in percentage points, and counts correct on only one side for each pair. If no tolerance was specified, report the observed differences without assigning a pass threshold.

## Sparse prefix reuse

Run the [cache test](../../../../test/acc/test_glm53_fp8kv.py) on both normal FP8 and FP8 MTP. Input lengths of 2304 through 2307 tokens cover the four K-pool tail lengths beyond `index_topk=2048`. Cold and warm outputs must have identical token IDs. The warm request must hit at least 2048 tokens.

```bash
python test/acc/test_glm53_fp8kv.py --url "$BASE_URL" --model-dir "$MODEL_DIR" \
  --output "$LOG_DIR/cache.json"
```

## Pause, resume, and CPU reload

Start a low-capacity FP8 MTP server. Make sure `BASE` was built with `KV_TYPE` set to `fp8kv_dsa`. Reuse `MTP` above and leave prefill CUDA Graphs disabled. After warmup, run the client command from [pause and resume](cache.md).

```bash
EXTRA=("${BASE[@]}" "${MTP[@]}" --max_total_token_num 4096 --max_req_total_len 3072
       --running_max_req_size 8 --graph_max_batch_size 8 --batch_max_tokens 1024
       --chunked_prefill_size 257 --linear_att_hash_page_size 128
       --linear_att_page_block_num 2 --router_token_ratio 1.0)
```

For CPU reload, start another run with `EXTRA+=(--enable_cpu_cache --cpu_cache_storage_size 16 --cache_placement_strategy legacy)`. Eviction requests should exceed GPU capacity in total while fitting in CPU capacity. Verify `cpu_prompt_cache_len > 0` for the reloaded request and compare its output with the warm request.

```bash
python test/acc/test_glm53_fp8kv.py --url "$BASE_URL" --model-dir "$MODEL_DIR" \
  --cpu-cache --server-log "$LOG_DIR/server.log" --output "$LOG_DIR/cpu-cache.json"
```

## P/D transfer

Use the NCCL configuration in the [1P1D launch script](../../../../test/start_scripts/glm53/glm53_pd_1p1d.sh) as a reference. The script hardcodes GPU IDs 0 through 7 and uses different defaults from the comparisons above. Select free GPUs for TP4 on each side and save separate master, prefill, and decode logs.

- Set `LLM_KV_TYPE=fp8kv_dsa` so both nodes use `--llm_kv_type fp8kv_dsa`. Use `--pd_kv_page_size 32768` to fit the full hybrid state. Advertise reachable network addresses for both nodes.
- Use the same `--max_req_total_len` on all three processes. Match the physical page size, compute dtype, and MTP settings of the normal FP8 reference on both nodes.
- Run the sparse prefix test against the master with `--reference "$NORMAL_LOG_DIR/cache.json"`. Compare input and output token IDs and verify transfers in the logs.
