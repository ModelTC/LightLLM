# Qwen prefill and decode over NIXL

English | [简体中文](pd-nixl_zh.md)

Choose the model, then follow the [shared procedure](../SKILL.md). Set `HOST` to a master address reachable from both nodes and `PORT=8089`. In this single-host 1P1D example, assign disjoint sets of `TP` GPUs to `PREFILL_CUDA_DEVICES` and `DECODE_CUDA_DEVICES`.

| MODEL_NAME | TP | Transfer page settings PAGES |
| --- | --- | --- |
| Qwen/Qwen3-8B | 2 | `()` |
| Qwen/Qwen3.5-0.8B | 1 or 2 | `(--pd_kv_page_size 2048 --pd_kv_page_num 16)` |

Qwen3.5 also transfers Conv/SSM state, which may exceed a 1024-token transfer page. Configure transfer pages separately from physical `--page_size` and keep both settings consistent across nodes.

## Before launch

- Select network devices on each node using `ibv_devinfo` and GPU topology, for example `export UCX_NET_DEVICES=mlx5_0:1`. Record UCX settings and NVIDIA MPS status and keep them consistent for performance comparisons.
- For IB environments that require `nvidia_peermem`, run the [module check](../scripts/check_nvidia_peermem.sh). If it fails, check drivers and RDMA configuration before starting. Rerun it with the log directory to check UCX detection messages.

```bash
export UCX_TLS=rc,cuda,gdr_copy UCX_LOG_LEVEL=info LIGHTLLM_LOG_LEVEL=debug
bash .agents/skills/inference-tests/scripts/check_nvidia_peermem.sh >> "$LOG_DIR/summary.txt" 2>&1
```

## Launch in order

Use the same model and `--max_req_total_len` for all three processes. Wait for the master's TCP port to listen before launching the prefill and decode nodes. Waiting for HTTP 200 at this point can block startup because `/health` may return 503 until registration. On separate hosts, give each worker its own network address for `--host`.

```bash
COMMON=(--model_dir "$MODEL_DIR" --model_name "$MODEL_NAME" --max_req_total_len 16384)
python -m lightllm.server.api_server "${COMMON[@]}" --run_mode pd_master \
  --host "$HOST" --port "$PORT" > "$LOG_DIR/pd_master.log" 2>&1 &
MASTER_PID=$!
```

```bash
WORKER=("${COMMON[@]}" --pd_master_ip "$HOST" --pd_master_port "$PORT"
        --pd_trans_mode nixl --tp "$TP" --dp 1 "${PAGES[@]}")
CUDA_VISIBLE_DEVICES="${PREFILL_CUDA_DEVICES:?}" python -m lightllm.server.api_server \
  "${WORKER[@]}" --run_mode prefill --host "$HOST" --port 8001 --disable_cudagraph \
  > "$LOG_DIR/prefill.log" 2>&1 &
PREFILL_PID=$!
CUDA_VISIBLE_DEVICES="${DECODE_CUDA_DEVICES:?}" python -m lightllm.server.api_server \
  "${WORKER[@]}" --run_mode decode --host "$HOST" --port 8002 > "$LOG_DIR/decode.log" 2>&1 &
DECODE_PID=$!
```

## Warmup and verification

1. Verify that both `mode: prefill` and `mode: decode` appear with `registed` in the master log. You can also check `registered_prefill_nodes`, `registered_decode_nodes`, and `pd_nodes_ready` at `/health`.
2. Send warmup and GSM8K requests only to the master, using text inputs. Run one evaluation with the settings below. For a separate Qwen3-8B stress test, you can increase the batch size to 500. Record both concurrency and batch size.
3. For each transfer, correlate `start WRITE to decode node` on prefill with `recv WRITE request from prefill` on decode and the transfer completion logs. Record latency and investigate `NIXL_ERR_BACKEND`, `can not find waiting WRITE task`, or `has_error=True`.

```bash
BATCH_SIZE=64
MODEL_ARGS="model=$MODEL_NAME,base_url=$BASE_URL/v1/completions,tokenized_requests=False,tokenizer=$MODEL_DIR,num_concurrent=64,max_retries=3,max_length=16384"
```

To check decode-only caching on Qwen3.5, send identical prompts twice to the same running service. Test lengths at the `linear_att_hash_page_size` boundary and one token beyond it. Compare `gpu_prompt_cache_len` separately on prefill and decode. Count a decode-only hit only if decode covers all but at most the last token and the repeat request triggers no corresponding WRITE.
