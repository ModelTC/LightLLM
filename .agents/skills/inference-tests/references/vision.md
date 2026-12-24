# Qwen3-VL-8B-Instruct on MMMU

English | [简体中文](vision_zh.md)

Use the [shared environment](../SKILL.md) with `MODEL_NAME="$MODEL_DIR"` and `PORT=8089`. Run the same MMMU evaluation below once each topology is ready.

## Single server

Choose two GPUs, set `TP=2` and `EXTRA=()`, then use the shared single-server launch command.

## Separate ViT service

This example uses `HOST=127.0.0.1` on one machine. Assign one GPU to `VISUAL_CUDA_DEVICES` and two different GPUs to `LLM_CUDA_DEVICES`. Both services must use the same weights, capacity, and dedicated writable `AFS_IMAGE_EMBED_DIR`. Across hosts, use a reachable configuration service address, each node's bind address, and a shared directory.

1. Start config_server. Wait until both port 8090 and the embedded Redis port 6000 are listening.

```bash
CONFIG=(--config_server_host "$HOST" --config_server_port 8090 --config_server_visual_redis_port 6000)
python -m lightllm.server.api_server --run_mode config_server "${CONFIG[@]}" > "$LOG_DIR/config.log" 2>&1 &
CONFIG_PID=$!
```

2. Start visual_only. Wait for RPyC port 8091 to listen and check the registration logs.

```bash
VISION=("${CONFIG[@]}" --model_dir "$MODEL_DIR" --host "$HOST" --visual_dp 1
        --afs_image_embed_dir "${AFS_IMAGE_EMBED_DIR:?}" --afs_embed_capacity 250000)
CUDA_VISIBLE_DEVICES="${VISUAL_CUDA_DEVICES:?}" python -m lightllm.server.api_server \
  --run_mode visual_only "${VISION[@]}" --visual_tp 1 --visual_rpyc_port 8091 \
  > "$LOG_DIR/visual.log" 2>&1 &
VISUAL_PID=$!
```

3. Start normal. Send all evaluation requests to this process.

```bash
CUDA_VISIBLE_DEVICES="${LLM_CUDA_DEVICES:?}" python -m lightllm.server.api_server \
  --run_mode normal "${VISION[@]}" --model_name "$MODEL_NAME" --tp 2 --port "$PORT" \
  --visual_use_proxy_mode > "$LOG_DIR/server.log" 2>&1 &
SERVER_PID=$!
```

## Shared evaluation

Complete the common warmup. Send an actual image-and-text request to exercise the vision encoder. For a separate deployment, check that visual_only receives the task. The client uses a placeholder key for the local service.

```bash
export OPENAI_API_BASE="$BASE_URL/v1" OPENAI_API_KEY=local
timeout 3600 python -m lmms_eval --model openai_compatible \
  --model_args "model_version=$MODEL_DIR,tp=1" --tasks mmmu_val --batch_size 900 \
  --log_samples --log_samples_suffix openai_compatible --output_path "$LOG_DIR/mmmu" \
  > "$LOG_DIR/eval-mmmu.log" 2>&1
```

Verify that `*_samples_mmmu_val.jsonl` covers 900 samples with no empty responses. Record `results.mmmu_val["mmmu_acc,none"]` from `*_results.json`. Mark a timed-out or incomplete run as unfinished. In separate mode, stop normal, visual_only, and config_server in order and verify that Redis also exits.
