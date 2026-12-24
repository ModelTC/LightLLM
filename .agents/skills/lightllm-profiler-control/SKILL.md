---
name: lightllm-profiler-control
description: Enable torch_profiler or NVTX on a LightLLM server, control the profiling window over HTTP, and verify traces or Nsight Systems markers.
---

# Profile LightLLM inference

English | [简体中文](SKILL_ZH.md)

Choose one `--enable_profiling` mode when starting the server. Keep the other launch arguments for the model under test.

- `torch_profiler` writes traces to `./trace`. For separate runs, set `LIGHTLLM_TRACE_DIR` to a writable directory for the run before launching the server.
- `nvtx` marks the `LIGHTLLM_PROFILE` range. Capture it with an external tool such as Nsight Systems.

```bash
python -m lightllm.server.api_server --model_dir "$MODEL_DIR" --port "$PORT" \
  --enable_profiling torch_profiler
```

On the client, set the same `PORT`, confirm inference works, and warm up the server. Start profiling, run the workload, then stop profiling once the requests finish. Stop the profiler even if the workload fails.

```bash
curl -fsS "http://127.0.0.1:$PORT/profiler_start"
# Run the target requests here and wait for completion.
curl -fsS "http://127.0.0.1:$PORT/profiler_stop"
```

Both GET requests should return `{"status":"ok"}`. HTTP 400 with `Profiling support not enabled` means the server needs the launch flag.

- For `torch_profiler`, `/profiler_stop` acknowledges the request before trace export finishes. Wait for each profiled worker to finish saving before shutting down or starting another capture. Check the new `*.pt.trace.json.gz` files for readable JSON and CPU and CUDA kernel events. Report missing traces and profiler errors.
- For `nvtx`, check the `LIGHTLLM_PROFILE` range in the external capture. Report the profiling window and output location for either mode.
