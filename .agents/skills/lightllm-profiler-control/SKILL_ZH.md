---
name: lightllm-profiler-control
description: 为 LightLLM 推理服务启用 torch_profiler 或 NVTX，通过 HTTP 控制采集区间并核对 trace 或 Nsight Systems 标记。
---

# 采集推理性能数据

[English](SKILL.md) | 简体中文

启动服务时选择一种 `--enable_profiling` 模式，保留待测模型的其他启动参数。

- `torch_profiler` 将 trace 写到 `./trace`。要隔离多轮结果，在启动前将 `LIGHTLLM_TRACE_DIR` 设为本轮可写目录。
- `nvtx` 提供 `LIGHTLLM_PROFILE` 范围。用 Nsight Systems 等外部工具采集。

```bash
python -m lightllm.server.api_server --model_dir "$MODEL_DIR" --port "$PORT" \
  --enable_profiling torch_profiler
```

在客户端设置同一 `PORT`，确认正常推理并预热后再开始采集。等待目标请求完成后停止采集，负载失败时也要停止已开启的采集。

```bash
curl -fsS "http://127.0.0.1:$PORT/profiler_start"
# 在这里执行待测请求并等待完成
curl -fsS "http://127.0.0.1:$PORT/profiler_stop"
```

两次 GET 均应返回 `{"status":"ok"}`。HTTP 400 且提示 `Profiling support not enabled` 时核对服务的启动参数。

- `torch_profiler` 的 `/profiler_stop` 会在文件写完前返回。等各采集进程完成写盘后再停服务或开始下一轮。解压本轮新增的 `*.pt.trace.json.gz`，确认 JSON 可解析且包含 CPU 和 CUDA kernel 事件。记录缺失的 trace 和采集错误。
- `nvtx` 在外部采集结果中检查 `LIGHTLLM_PROFILE` 范围。两种模式都要报告采集区间和产物位置。
