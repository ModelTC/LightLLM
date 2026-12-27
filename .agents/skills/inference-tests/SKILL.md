---
name: inference-tests
description: Run LightLLM inference and end-to-end regression tests for Qwen, DeepSeek, or GLM. Select GSM8K, MMMU, TP/DP/EP, MTP, paged KV, pause and resume, NIXL P/D, or separate ViT deployment scenarios.
---

# LightLLM inference tests

English | [简体中文](SKILL_ZH.md)

Identify the model, attention backend, cache layout, and scheduling path. Read only the relevant scenarios. Distinguish smoke tests, targeted behavior checks, and full accuracy runs. Use a benchmark client to measure throughput.

| What to verify | Configuration and acceptance criteria |
| --- | --- |
| Quantization, caching, and parallelism on Qwen3-8B, Qwen3.5-0.8B, and Qwen2.5-14B | [Qwen single-server tests](references/qwen.md) |
| DeepSeek-R1 baseline, MTP, EP, overlap, and V3.2 EP | [DeepSeek single-server tests](references/deepseek.md) |
| NIXL transfers for Qwen3-8B and Qwen3.5-0.8B | [Disaggregated prefill and decode](references/pd-nixl.md) |
| Qwen3-VL-8B with an integrated or separate ViT | [MMMU validation](references/vision.md) |
| GLM-5.3 Flash dynamic FP8 KV, MTP, and P/D | [GLM comparisons](references/glm53.md) |
| KV allocation, cache layout, hybrid state, and MTP | [Pause, resume, and CPU reload](references/cache.md), including full paged KV regression coverage |

## Prepare each scenario separately

Use Bash from the repository root. Check weights, tokenizer, evaluation tools, and cached datasets. Use `nvidia-smi` to select idle GPUs. Check ports, shared memory, and disk capacity. Before changing configurations, stop the previous service and start a fresh shell or clear scenario-specific variables such as `MODEL_ARGS` and cache options.

Set `MODEL_DIR`, `MODEL_NAME`, `PORT`, and `HOST` for the scenario. The host defaults to loopback. For P/D, use the master address. Share these settings and the same `LOG_DIR` between client and server. For per-request evidence of cache hits, pause and resume, MTP, or transfers, set `export LIGHTLLM_LOG_LEVEL=debug` before starting the server.

For `/generate_stream`, send a unique `X-Request-Id` and look up `gpu_prompt_cache_len` and `cpu_prompt_cache_len` in its completion log. The streamed token omits these fields even on a hit.

```bash
export HOST="${HOST:-127.0.0.1}" PORT="${PORT:-8089}"
export BASE_URL="http://$HOST:$PORT"
export LOG_DIR="$(mktemp -d /tmp/lightllm-test.XXXXXXXX)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export no_proxy="localhost,127.0.0.1,::1,$HOST"
export NO_PROXY="$no_proxy"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
test -r "$MODEL_DIR/config.json"
```

Use local caches in offline mode by default. If data is missing, restore the required proxy and online settings only for the download. Record the actual mode in the evaluation log.

## Start and warm up the service

For a single server, set `CUDA_VISIBLE_DEVICES`, `TP`, and the Bash array `EXTRA` in the same shell. Use `EXTRA=()` when there are no additional arguments. For multiple processes, follow the launch sequence in the scenario guide.

```bash
LOADWORKER="${LOADWORKER:-18}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" \
python -m lightllm.server.api_server --model_dir "$MODEL_DIR" --model_name "$MODEL_NAME" \
  --host "$HOST" --port "$PORT" --tp "$TP" "${EXTRA[@]}" > "$LOG_DIR/server.log" 2>&1 &
SERVER_PID=$!
```

Check that the process is alive, the port is listening, the logs show no fatal errors, and any required nodes have registered. Send a request to the evaluation endpoint. Check the logs before proceeding if the request fails or returns an empty response.

```bash
curl -fsS --max-time 120 "$BASE_URL/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}" \
  -o "$LOG_DIR/warmup.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1]))["choices"][0]["text"].strip()' "$LOG_DIR/warmup.json"
```

## GSM8K

Set `BATCH_SIZE` from the scenario and start with `RUN=1`. Use the same `MODEL_DIR` for local tokenization. For P/D, DeepSeek-V3.2, and GLM, set `MODEL_ARGS` from the scenario guide first. Other scenarios use the default below.

```bash
MODEL_ARGS="${MODEL_ARGS:-model=$MODEL_NAME,base_url=$BASE_URL/v1/completions,max_length=16384,tokenizer=$MODEL_DIR}"
lm_eval --model local-completions --model_args "$MODEL_ARGS" --tasks gsm8k \
  --batch_size "$BATCH_SIZE" --log_samples --output_path "$LOG_DIR/gsm8k-${RUN:?}" \
  > "$LOG_DIR/eval-$RUN.log" 2>&1
```

For a full run, verify 1,319 unique `doc_id` values. Check for missing or duplicate samples, empty responses, and server errors. Record exact_match for strict-match and flexible-extract. When two runs are required, keep the same service alive, change only `RUN=2`, and compare accuracy, elapsed time, and cache hits. Reserve `--limit` for smoke tests.

## Finish the run

Write the commands, model and environment versions, GPUs, readiness evidence, sample counts, errors, metrics, and untested cases to `$LOG_DIR/summary.txt`. Keep results, samples, and process logs. Stop only the PIDs recorded for this run, in reverse dependency order. Confirm ports and GPUs are free.
