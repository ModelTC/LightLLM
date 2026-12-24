# 缓存与调度验证

[English](cache.md) | 简体中文

## 暂停与恢复

改动 KV 分配、缓存布局、hybrid 状态或 MTP 时，在能覆盖改动的 normal 服务上执行。开启 `LIGHTLLM_LOG_LEVEL=debug`，压低 KV 容量。保留目标模型的 hybrid 或 MTP 特性。normal 服务启用 MTP 时必须保留 CUDA Graph。下面是 Qwen3.5-0.8B 文本路径的两卡示例，配合 [公共启动流程](../SKILL_ZH.md) 使用。

```bash
export LIGHTLLM_LOG_LEVEL=debug
TP=2
EXTRA=(--disable_vision --disable_cudagraph --page_size 16
       --max_total_token_num 4096 --max_req_total_len 3072 --running_max_req_size 8
       --batch_max_tokens 1024 --chunked_prefill_size 257 --router_token_ratio 1.0
       --linear_att_cache_size 8 --linear_att_hash_page_size 128 --linear_att_page_block_num 2)
```

服务预热后运行 [暂停恢复用例](../../../../test/acc/test_request_pause_resume.py)。

```bash
python test/acc/test_request_pause_resume.py --url "$BASE_URL" --model-dir "$MODEL_DIR" \
  --server-log "$LOG_DIR/server.log" --input-tokens 257 --output-tokens 512 \
  --concurrency 8 --output "$LOG_DIR/pause-resume.json"
```

脚本先记录串行输出，再用短请求调整调度器估计，最后并发施压。按 `X-Request-Id` 映射内部 ID，确认同一请求依次出现 `infer paused req id` 和 `infer recover paused req id`，所有请求完成且 token IDs 与串行一致。没有触发暂停就调整容量或压力重测。保留不一致样本。

## 分页 KV 全量回归

分页 KV 的公共实现发生变化时，先运行 `python -m pytest unit_tests -ra`，再跑入口表中各模型的全量精度场景。普通服务用 `--page_size 16`，CPU/disk cache 用 `--page_size 128`。若专项对照已指定页大小（如 GLM 的 BF16/FP8 对照），优先遵循对应文档。保留各场景规定的评测轮次。确认 CPU 页、hybrid 的 `linear_att_hash_page_size` 和 P/D 的 `pd_kv_page_size` 均为物理页大小的整数倍。

## GPU 前缀逐出后从 CPU 回载

下列三组各起独立服务，使用 `--tp 2 --enable_cpu_cache --cpu_cache_storage_size 16 --enable_prompt_logprobs --max_total_token_num 32768 --max_req_total_len 16384 --chunked_prefill_size 257`。为明确验证逐出前有 CPU 副本，可加 `--cache_placement_strategy legacy`。验证 adaptive 策略时保留该策略并确认实际放置位置。

| 模型 | page_size | CPU 页 | 其他参数 |
| --- | --- | --- | --- |
| Qwen3-8B | 16 | 128 | `--cpu_cache_token_page_size 128` |
| Qwen3-8B | 128 | 128 | `--cpu_cache_token_page_size 128 --llm_kv_type int8kv` |
| Qwen3.5-0.8B | 128 | 512 | `--linear_att_cache_size 10 --linear_att_hash_page_size 256 --linear_att_page_block_num 2` |

Hybrid normal 服务的 CPU 页由 hash 页大小乘 block 数决定。257 让 chunk 跨越页边界。

1. 固定 prompt 和 greedy 采样，保存 GPU 常驻时的 32 个输出 token IDs 与 logprobs。
2. 用不同 prompt 填满 GPU KV，保留目标的 CPU 副本。重新发送目标请求，从对应请求的日志确认 `cpu_prompt_cache_len > 0`。另测 GPU 仍命中部分前缀的情况。
3. 保持参考与回载的 prefill 起点一致，避免形状差异造成 BF16 舍入偏差。32 个 token IDs 须相同，logprob 最大绝对差不超过 0.02。
4. 请求 prompt logprobs，确认禁用缓存复用后所有输入位置的结果完整。记录缺失的验证。两轮精度和模拟传输单测都不能证明真实回载。
