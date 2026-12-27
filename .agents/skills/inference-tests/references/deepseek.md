# DeepSeek single-server GSM8K

English | [简体中文](deepseek_zh.md)

Each scenario uses 8 GPUs and `TP=8`. Start a separate service for each [full evaluation](../SKILL.md).

## DeepSeek-R1

Set `MODEL_NAME=deepseek-ai/DeepSeek-R1` and `PORT=8089`. The baseline needs no draft model. For MTP, verify that `MTP_DRAFT_DIR` points to matching DeepSeek-R1-NextN weights. Keep the main model's tokenizer for evaluation.

```bash
MTP=(--batch_max_tokens 6000 --mtp_mode eagle_with_att --mtp_step 2
     --mtp_draft_model_dir "${MTP_DRAFT_DIR:?}")
EP=("${MTP[@]}" --enable_ep_moe --dp 8 --graph_max_batch_size 16
    --max_total_token_num 60000 --max_req_total_len 56000)
```

For EP, use the [DeepEP buffer sizing logic](../../../../lightllm/utils/envs_utils.py), which accounts for the separate requirements of prefill and decode.

| Scenario | EXTRA | BATCH_SIZE |
| --- | --- | --- |
| TP Baseline | `(--batch_max_tokens 6000)` | 500 |
| MTP + TP | `("${MTP[@]}" --mem_fraction 0.65)` | 500 |
| MTP + EP | `("${EP[@]}")` | 32 |
| MTP + EP + TP-SP | `("${EP[@]}" --enable_tpsp_mix_mode)` | 32 |
| MTP + EP + overlap | `("${EP[@]}" --enable_prefill_microbatch_overlap --enable_decode_microbatch_overlap)` | 32 |

## DeepSeek-V3.2 EP

Before the shared setup, set `MODEL_NAME=deepseek-ai/DeepSeek-V3.2`, `PORT=8000`, `LOADWORKER=14`, and `BATCH_SIZE=500`. Use server-side tokenization and skip local tokenizer initialization. Pass JSON `null` for `tokenizer_backend` and preserve the full-width vertical bars in the EOS string.

```bash
EXTRA=(--dp 8 --enable_ep_moe --graph_max_batch_size 32 --mem_fraction 0.8
       --tool_call_parser deepseekv32 --reasoning_parser deepseek-v3)
MODEL_ARGS="{\"model\":\"$MODEL_NAME\",\"base_url\":\"$BASE_URL/v1/completions\",\"tokenizer_backend\":null,\"eos_string\":\"<｜end▁of▁sentence｜>\"}"
```
