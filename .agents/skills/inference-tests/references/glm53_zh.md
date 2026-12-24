# GLM-5.3 Flash 动态 FP8 KV

[English](glm53.md) | 简体中文

适用于 `glm5_next` 和 `glm5_next_text`，`kv_lora_rank=512`。在 Hopper 上使用 BF16 计算，动态 `fp8kv_dsa` 无需静态标定。按 [公共流程](../SKILL_ZH.md) 准备环境，设 `MODEL_NAME=glm53`、`LOADWORKER=8`、`TP=4`、`BATCH_SIZE=16`，开启 `export LIGHTLLM_LOG_LEVEL=debug`。

## 四组 GSM8K 对照

普通与原生 MTP 各跑一对。每对分别设置 `KV_TYPE=None`（BF16 KV）和 `KV_TYPE=fp8kv_dsa`，两次使用相同权重、GPU 型号、软件版本、TP、缓存容量、page、chunk 和 graph 参数。单独设置空闲的 `NCCL_PORT`。

```bash
BASE=(--disable_vision --nccl_port "$NCCL_PORT" --data_type bfloat16
      --llm_kv_type "$KV_TYPE" --page_size 16 --linear_att_cache_size 8)
MTP=(--mtp_mode eagle_with_att --mtp_step 2 --mtp_draft_model_dir "$MODEL_DIR")
EXTRA=("${BASE[@]}" --max_total_token_num 65536 --max_req_total_len 8192
       --running_max_req_size 32 --batch_max_tokens 4096 --chunked_prefill_size 512
       --graph_max_batch_size 32 --graph_max_len_in_batch 8192 --linear_att_hash_page_size 512)
MODEL_ARGS="{\"model\":\"glm53\",\"base_url\":\"$BASE_URL/v1/completions\",\"tokenizer_backend\":null,\"eos_string\":\"<|endoftext|>\",\"num_concurrent\":16,\"max_gen_toks\":512,\"max_retries\":3,\"timeout\":600}"
```

仅 MTP 两组在启动前追加 `EXTRA+=("${MTP[@]}" --enable_prefill_cudagraph --prefill_cudagraph_max_handle_token 1024)`，并核对服务端验证步数和接受 token 日志。

- 完整 GSM8K 使用相同数据集版本、5-shot 示例、随机种子、贪心参数、输出上限、停止条件和并发。复用基线时核对这些条件与原始产物。
- 用 `(doc_id, filter)` 配对 samples，核对输入、答案和 hash，从原始响应复核两种提取方式的得分和均值。记录截断与失败样本。
- 分别报告普通和 MTP 两对的正确数、准确率、差值（百分点）和仅一方正确的题数。没有指定容差时只报告实测差异。

## 稀疏前缀复用

在普通 FP8 和 FP8 MTP 上分别执行 [缓存用例](../../../../test/acc/test_glm53_fp8kv.py)。输入 2304 至 2307 tokens，覆盖 `index_topk=2048` 后的四种 K-pool 尾部长度。要求冷、热输出 token IDs 相同，热请求至少命中 2048 tokens。

```bash
python test/acc/test_glm53_fp8kv.py --url "$BASE_URL" --model-dir "$MODEL_DIR" \
  --output "$LOG_DIR/cache.json"
```

## 暂停恢复与 CPU 回载

另起小容量 FP8 MTP 服务。确认 `BASE` 中的 `KV_TYPE` 为 `fp8kv_dsa`，沿用上面的 `MTP`，不追加 Prefill CUDA Graph。服务预热后执行[暂停恢复](cache_zh.md)中的客户端命令。

```bash
EXTRA=("${BASE[@]}" "${MTP[@]}" --max_total_token_num 4096 --max_req_total_len 3072
       --running_max_req_size 8 --graph_max_batch_size 8 --batch_max_tokens 1024
       --chunked_prefill_size 257 --linear_att_hash_page_size 128
       --linear_att_page_block_num 2 --router_token_ratio 1.0)
```

CPU 回载另起一轮，追加 `EXTRA+=(--enable_cpu_cache --cpu_cache_storage_size 16 --cache_placement_strategy legacy)`。逐出请求总长度应超过 GPU 容量且小于 CPU 容量。确认对应请求日志有 `cpu_prompt_cache_len > 0`，回载输出与热请求一致。

```bash
python test/acc/test_glm53_fp8kv.py --url "$BASE_URL" --model-dir "$MODEL_DIR" \
  --cpu-cache --server-log "$LOG_DIR/server.log" --output "$LOG_DIR/cpu-cache.json"
```

## P/D 传输

参照 [1P1D 启动脚本](../../../../test/start_scripts/glm53/glm53_pd_1p1d.sh) 的 NCCL 配置。脚本固定使用 0 至 7 号卡，默认参数与上述对照不同。按实际空闲卡各分配 TP4，分别保存 master、P、D 日志。

- 两端设置 `LLM_KV_TYPE=fp8kv_dsa` 对应的 `--llm_kv_type fp8kv_dsa`，传输页 `--pd_kv_page_size 32768` 才能容纳完整 hybrid 状态。P、D 使用可达网卡地址。
- 三方统一 `--max_req_total_len`。P、D 的物理页大小、计算 dtype 和 MTP 设置与用作参考的 normal FP8 服务相同。
- 通过 master 执行稀疏前缀用例，追加 `--reference "$NORMAL_LOG_DIR/cache.json"`。核对输入、输出 token IDs 及真实传输日志。
