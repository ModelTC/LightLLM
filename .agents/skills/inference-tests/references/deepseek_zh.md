# DeepSeek 单服务 GSM8K

[English](deepseek.md) | 简体中文

各场景使用 8 张 GPU，`TP=8`。按 [公共流程](../SKILL_ZH.md) 分别启动，每组一次完整评测。

## DeepSeek-R1

`MODEL_NAME=deepseek-ai/DeepSeek-R1`，`PORT=8089`。基线无需草稿模型。MTP 测试先确认 `MTP_DRAFT_DIR` 指向匹配的 DeepSeek-R1-NextN 权重，评测的 tokenizer 仍用主模型。

```bash
MTP=(--batch_max_tokens 6000 --mtp_mode eagle_with_att --mtp_step 2
     --mtp_draft_model_dir "${MTP_DRAFT_DIR:?}")
EP=("${MTP[@]}" --enable_ep_moe --dp 8 --graph_max_batch_size 16
    --max_total_token_num 60000 --max_req_total_len 56000)
```

EP 场景沿用 [DeepEP 的容量计算](../../../../lightllm/utils/envs_utils.py)，按 prefill 和 decode 各自的实际需求分配缓冲区。

| 场景 | EXTRA | BATCH_SIZE |
| --- | --- | --- |
| TP 基线 | `(--batch_max_tokens 6000)` | 500 |
| MTP + TP | `("${MTP[@]}" --mem_fraction 0.65)` | 500 |
| MTP + EP | `("${EP[@]}")` | 32 |
| MTP + EP + TP-SP | `("${EP[@]}" --enable_tpsp_mix_mode)` | 32 |
| MTP + EP + overlap | `("${EP[@]}" --enable_prefill_microbatch_overlap --enable_decode_microbatch_overlap)` | 32 |

## DeepSeek-V3.2 EP

准备公共环境前设 `MODEL_NAME=deepseek-ai/DeepSeek-V3.2`、`PORT=8000`、`LOADWORKER=14` 和 `BATCH_SIZE=500`。使用服务端分词，跳过本地 tokenizer 初始化。`tokenizer_backend` 取 JSON 的 `null`，保留 EOS 的全角竖线。

```bash
EXTRA=(--dp 8 --enable_ep_moe --graph_max_batch_size 32 --mem_fraction 0.8
       --tool_call_parser deepseekv32 --reasoning_parser deepseek-v3)
MODEL_ARGS="{\"model\":\"$MODEL_NAME\",\"base_url\":\"$BASE_URL/v1/completions\",\"tokenizer_backend\":null,\"eos_string\":\"<｜end▁of▁sentence｜>\"}"
```
