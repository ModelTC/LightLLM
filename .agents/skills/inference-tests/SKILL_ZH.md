---
name: inference-tests
description: 验证 LightLLM 模型推理与端到端回归。按改动选择 Qwen、DeepSeek、GLM 的 GSM8K、MMMU、TP/DP/EP、MTP、分页缓存、暂停恢复、NIXL P/D 或 ViT 分离场景。
---

# LightLLM 推理测试

[English](SKILL.md) | 简体中文

先确定模型、注意力后端、缓存布局和调度路径。只读所需的场景表。区分冒烟、专项行为和全量精度，吞吐测试使用 benchmark client。

| 要验证的路径 | 配置与验收 |
| --- | --- |
| Qwen3-8B、Qwen3.5-0.8B、Qwen2.5-14B 的量化、缓存和并行组合 | [Qwen 单服务](references/qwen_zh.md) |
| DeepSeek-R1 基线、MTP、EP、overlap 以及 V3.2 EP | [DeepSeek 单服务](references/deepseek_zh.md) |
| Qwen3-8B、Qwen3.5-0.8B 的 NIXL 传输 | [P/D 分离](references/pd-nixl_zh.md) |
| Qwen3-VL-8B 的常规部署和独立 ViT | [MMMU 验证](references/vision_zh.md) |
| GLM-5.3 Flash 动态 FP8 KV、MTP 和 P/D | [GLM 对照实验](references/glm53_zh.md) |
| KV 分配、缓存布局、hybrid 状态、MTP | [暂停恢复与 CPU 回载](references/cache_zh.md)。分页 KV 的全量回归范围也在这里。 |

## 每个场景独立准备

在仓库根目录使用 Bash。先核实权重、tokenizer、评测工具和数据集缓存。用 `nvidia-smi` 选择空闲 GPU，核对端口、共享内存和磁盘容量。每次更换配置先停上轮服务，使用新 shell 或清除上轮的 `MODEL_ARGS`、缓存开关等专用变量。

按场景设好 `MODEL_DIR`、`MODEL_NAME`、`PORT` 和 `HOST`（默认本机，P/D 用 master 地址）。客户端和服务端共用这些设置和同一个 `LOG_DIR`。需要按请求核对缓存命中、暂停恢复、MTP 或传输时，在服务启动前设置 `export LIGHTLLM_LOG_LEVEL=debug`。

使用 `/generate_stream` 时，为每个请求设置唯一的 `X-Request-Id`，按该 ID 从请求完成日志读取 `gpu_prompt_cache_len` 和 `cpu_prompt_cache_len`。流式 token 即使命中缓存也不返回这两个字段。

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

默认离线使用本地缓存。需要联网补齐时，只在下载步骤恢复相应代理和在线选项。评测日志记录实际模式。

## 启动和预热

单服务先按表设置 `CUDA_VISIBLE_DEVICES`、`TP` 和 Bash 数组 `EXTRA`（无附加参数时用 `EXTRA=()`），在同一个 shell 执行。多进程拓扑改用对应文档的启动块。

```bash
LOADWORKER="${LOADWORKER:-18}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" \
python -m lightllm.server.api_server --model_dir "$MODEL_DIR" --model_name "$MODEL_NAME" \
  --host "$HOST" --port "$PORT" --tp "$TP" "${EXTRA[@]}" > "$LOG_DIR/server.log" 2>&1 &
SERVER_PID=$!
```

核对进程仍存活、端口监听、日志无致命错误及场景要求的节点注册。向实际评测入口发请求，失败或空响应时先排查日志。

```bash
curl -fsS --max-time 120 "$BASE_URL/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}" \
  -o "$LOG_DIR/warmup.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1]))["choices"][0]["text"].strip()' "$LOG_DIR/warmup.json"
```

## GSM8K

按表设置 `BATCH_SIZE` 和评测轮次 `RUN=1`。本地 tokenizer 使用相同的 `MODEL_DIR`。P/D、DeepSeek-V3.2 和 GLM 先按对应文档设置 `MODEL_ARGS`，其余场景使用默认值。

```bash
MODEL_ARGS="${MODEL_ARGS:-model=$MODEL_NAME,base_url=$BASE_URL/v1/completions,max_length=16384,tokenizer=$MODEL_DIR}"
lm_eval --model local-completions --model_args "$MODEL_ARGS" --tasks gsm8k \
  --batch_size "$BATCH_SIZE" --log_samples --output_path "$LOG_DIR/gsm8k-${RUN:?}" \
  > "$LOG_DIR/eval-$RUN.log" 2>&1
```

全量核对 1319 个唯一 `doc_id`，检查缺失、重复、空响应和服务错误，记录 strict-match 与 flexible-extract 的 exact_match。要求跑两轮的场景保持同一服务，第二轮只改 `RUN=2`，对比精度、耗时和缓存命中。`--limit` 仅用于冒烟。

## 收尾

把实际命令、模型和环境版本、GPU、就绪证据、样本数、异常、指标及未测项写入 `$LOG_DIR/summary.txt`，保留 results、samples 与进程日志。只停止本轮记录的 PID，逆序关闭依赖，等待端口和 GPU 释放。
