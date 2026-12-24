# Qwen3-VL-8B-Instruct 与 MMMU

[English](vision.md) | 简体中文

使用 [公共环境](../SKILL_ZH.md)，设 `MODEL_NAME="$MODEL_DIR"`、`PORT=8089`。两种拓扑各自在服务就绪后执行下方同一份 MMMU 评测。

## 单服务

选择两张卡，设 `TP=2`、`EXTRA=()`，使用公共单服务启动命令。

## ViT 分离

单机示例使用 `HOST=127.0.0.1`。`VISUAL_CUDA_DEVICES` 选 1 张卡，`LLM_CUDA_DEVICES` 另选 2 张。两边使用同一权重、相同容量和同一个专用可写的 `AFS_IMAGE_EMBED_DIR`。跨节点时改用可达的配置服务地址、各自的绑定地址和共享目录。

1. 启动 config_server，等待 8090 和内置 Redis 端口 6000 监听。

```bash
CONFIG=(--config_server_host "$HOST" --config_server_port 8090 --config_server_visual_redis_port 6000)
python -m lightllm.server.api_server --run_mode config_server "${CONFIG[@]}" > "$LOG_DIR/config.log" 2>&1 &
CONFIG_PID=$!
```

2. 启动 visual_only，等待 RPyC 端口 8091 监听并检查注册日志。

```bash
VISION=("${CONFIG[@]}" --model_dir "$MODEL_DIR" --host "$HOST" --visual_dp 1
        --afs_image_embed_dir "${AFS_IMAGE_EMBED_DIR:?}" --afs_embed_capacity 250000)
CUDA_VISIBLE_DEVICES="${VISUAL_CUDA_DEVICES:?}" python -m lightllm.server.api_server \
  --run_mode visual_only "${VISION[@]}" --visual_tp 1 --visual_rpyc_port 8091 \
  > "$LOG_DIR/visual.log" 2>&1 &
VISUAL_PID=$!
```

3. 启动 normal，所有评测请求发往该进程。

```bash
CUDA_VISIBLE_DEVICES="${LLM_CUDA_DEVICES:?}" python -m lightllm.server.api_server \
  --run_mode normal "${VISION[@]}" --model_name "$MODEL_NAME" --tp 2 --port "$PORT" \
  --visual_use_proxy_mode > "$LOG_DIR/server.log" 2>&1 &
SERVER_PID=$!
```

## 共享评测

完成公共预热。先用一条真实图文请求确认视觉编码路径，分离部署核对 visual_only 收到任务。评测客户端使用本地服务的占位密钥。

```bash
export OPENAI_API_BASE="$BASE_URL/v1" OPENAI_API_KEY=local
timeout 3600 python -m lmms_eval --model openai_compatible \
  --model_args "model_version=$MODEL_DIR,tp=1" --tasks mmmu_val --batch_size 900 \
  --log_samples --log_samples_suffix openai_compatible --output_path "$LOG_DIR/mmmu" \
  > "$LOG_DIR/eval-mmmu.log" 2>&1
```

核对 `*_samples_mmmu_val.jsonl` 覆盖 900 条且无空响应，记录 `*_results.json` 的 `results.mmmu_val["mmmu_acc,none"]`。超时或缺少样本需标为未完成。分离模式按 normal、visual_only、config_server 顺序关闭，确认 Redis 一同退出。
