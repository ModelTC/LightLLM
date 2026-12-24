# Qwen single-server GSM8K

English | [简体中文](qwen_zh.md)

Use the [shared procedure](../SKILL.md) with `TP=2` and default `PORT=8089`. Point `MODEL_DIR` at the appropriate local weights. Run the selected rows in order, starting a fresh server for each row. Assign the entire parenthesized value to `EXTRA`, for example `EXTRA=(--quant_type fp8w8a8)`. Each row is independent.

## Qwen3-8B

Set `MODEL_NAME=Qwen/Qwen3-8B` and `BATCH_SIZE=500`. Rows 5 through 7 use these cache arguments.

```bash
CACHE=(--dp 2 --max_total_token_num 200000 --enable_cpu_cache --cpu_cache_token_page_size 128)
```

| Scenario | EXTRA | Runs |
| --- | --- | --- |
| 1 Baseline | `()` | 1 |
| 2 Weight quantization | `(--quant_type fp8w8a8)` | 1 |
| 3 TP-SP | `(--enable_tpsp_mix_mode)` | 1 |
| 4 TP-SP + DP2 | `(--enable_tpsp_mix_mode --dp 2)` | 1 |
| 5 CPU | `("${CACHE[@]}" --cpu_cache_storage_size 128)` | 2 |
| 6 CPU + INT8 KV | `("${CACHE[@]}" --cpu_cache_storage_size 128 --llm_kv_type int8kv)` | 2 |
| 7 Disk | `("${CACHE[@]}" --cpu_cache_storage_size 64 --enable_disk_cache --disk_cache_storage_size 256 --disk_cache_dir "$DISK_CACHE_DIR")` | 2 |

## Qwen3.5-0.8B

Set `MODEL_NAME=Qwen/Qwen3.5-0.8B` and `BATCH_SIZE=500`. You can add `--disable_vision` for text-only runs. Rows 3 through 5 use these hybrid settings.

```bash
HYBRID=(--linear_att_hash_page_size 256 --max_total_token_num 270000)
```

| Scenario | EXTRA | Runs |
| --- | --- | --- |
| 1 Baseline | `()` | 1 |
| 2 Prefill CUDA Graph | `(--enable_prefill_cudagraph)` | 1 |
| 3 Linear attention | `("${HYBRID[@]}" --linear_att_cache_size 10 --linear_att_page_block_num 2)` | 1 |
| 4 CPU | `("${HYBRID[@]}" --linear_att_cache_size 10 --linear_att_page_block_num 2 --enable_cpu_cache --cpu_cache_storage_size 128)` | 2 |
| 5 Disk | `("${HYBRID[@]}" --linear_att_cache_size 128 --linear_att_page_block_num 32 --enable_cpu_cache --cpu_cache_storage_size 32 --enable_disk_cache --disk_cache_storage_size 512 --disk_cache_dir "$DISK_CACHE_DIR")` | 2 |

For both models, set a dedicated writable `DISK_CACHE_DIR` and check free space before building `EXTRA` for a disk cache run. Set `export LIGHTLLM_DISK_CACHE_PROMPT_LIMIT_LENGTH=128` only for that run, before launch.

## Qwen2.5-14B-Instruct

Set `MODEL_NAME=Qwen/Qwen2.5-14B-Instruct` and `BATCH_SIZE=64`. Launch from the repository root. Run each calibration once, pairing each KV type with its corresponding JSON file.

| Calibration | EXTRA |
| --- | --- |
| per-head | `(--llm_kv_type fp8kv_sph --kv_quant_calibration_config_path test/advanced_config/fp8_calibration_per_head/test_kv_cache_calib_per_head_qwen2.5_14b.json)` |
| per-tensor | `(--llm_kv_type fp8kv_spt --kv_quant_calibration_config_path test/advanced_config/fp8_calibration_per_tensor/test_kv_cache_calib_per_tensor_qwen2.5_14b.json)` |
