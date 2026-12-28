# Qwen 单服务 GSM8K

[English](qwen.md) | 简体中文

按 [公共流程](../SKILL_ZH.md) 运行。`TP=2`，默认 `PORT=8089`。`MODEL_DIR` 指向对应的本机权重。每行是独立服务配置，按表中顺序执行选定场景。把表中括号连同参数一起赋给 `EXTRA`，例如 `EXTRA=(--quant_type fp8w8a8)`。各行不继承上一行的参数。

## Qwen3-8B

`MODEL_NAME=Qwen/Qwen3-8B`，`BATCH_SIZE=500`。第 5 至 7 行复用下面的缓存参数。

```bash
CACHE=(--dp 2 --max_total_token_num 200000 --enable_cpu_cache --cpu_cache_token_page_size 128)
```

| 场景 | EXTRA | 轮数 |
| --- | --- | --- |
| 1 基线 | `()` | 1 |
| 2 权重量化 | `(--quant_type fp8w8a8)` | 1 |
| 3 TP-SP | `(--enable_tpsp_mix_mode)` | 1 |
| 4 TP-SP + DP2 | `(--enable_tpsp_mix_mode --dp 2)` | 1 |
| 5 CPU | `("${CACHE[@]}" --cpu_cache_storage_size 128)` | 2 |
| 6 CPU + INT8 KV | `("${CACHE[@]}" --cpu_cache_storage_size 128 --llm_kv_type int8kv)` | 2 |
| 7 磁盘 | `("${CACHE[@]}" --cpu_cache_storage_size 64 --enable_disk_cache --disk_cache_storage_size 256 --disk_cache_dir "$DISK_CACHE_DIR")` | 2 |

## Qwen3.5-0.8B

`MODEL_NAME=Qwen/Qwen3.5-0.8B`，`BATCH_SIZE=500`。只验证文本推理时可追加 `--disable_vision`。第 3 至 5 行复用下面的 hybrid 配置。

```bash
HYBRID=(--linear_att_hash_page_size 256 --max_total_token_num 270000)
```

| 场景 | EXTRA | 轮数 |
| --- | --- | --- |
| 1 基线 | `()` | 1 |
| 2 Prefill CUDA Graph | `(--enable_prefill_cudagraph)` | 1 |
| 3 线性注意力 | `("${HYBRID[@]}" --linear_att_cache_size 10 --linear_att_page_block_num 2)` | 1 |
| 4 CPU | `("${HYBRID[@]}" --linear_att_cache_size 10 --linear_att_page_block_num 2 --enable_cpu_cache --cpu_cache_storage_size 128)` | 2 |
| 5 磁盘 | `("${HYBRID[@]}" --linear_att_cache_size 128 --linear_att_page_block_num 32 --enable_cpu_cache --cpu_cache_storage_size 32 --enable_disk_cache --disk_cache_storage_size 512 --disk_cache_dir "$DISK_CACHE_DIR")` | 2 |

两个模型的磁盘场景都要在构造 `EXTRA` 前设置独立可写的 `DISK_CACHE_DIR`，检查可用容量。仅该场景启动前设置 `export LIGHTLLM_DISK_CACHE_PROMPT_LIMIT_LENGTH=128`。

## Qwen2.5-14B-Instruct

`MODEL_NAME=Qwen/Qwen2.5-14B-Instruct`，`BATCH_SIZE=64`。从仓库根目录启动。两种标定各跑一轮，KV 类型和 JSON 必须成对切换。

| 标定 | EXTRA |
| --- | --- |
| per-head | `(--llm_kv_type fp8kv_sph --kv_quant_calibration_config_path test/advanced_config/fp8_calibration_per_head/test_kv_cache_calib_per_head_qwen2.5_14b.json)` |
| per-tensor | `(--llm_kv_type fp8kv_spt --kv_quant_calibration_config_path test/advanced_config/fp8_calibration_per_tensor/test_kv_cache_calib_per_tensor_qwen2.5_14b.json)` |
