# Qwen NIXL P/D 分离

[English](pd-nixl.md) | 简体中文

先选模型。按 [公共流程](../SKILL_ZH.md) 设置 `HOST` 为节点可达的 master 网卡地址，`PORT=8089`。以下是单机 1P1D 示例。P、D 各自使用 `TP` 张互不重叠的 GPU，分别设置 `PREFILL_CUDA_DEVICES`、`DECODE_CUDA_DEVICES`。

| MODEL_NAME | TP | 传输页参数 PAGES |
| --- | --- | --- |
| Qwen/Qwen3-8B | 2 | `()` |
| Qwen/Qwen3.5-0.8B | 1 或 2 | `(--pd_kv_page_size 2048 --pd_kv_page_num 16)` |

Qwen3.5 同时传输 Conv/SSM 状态，1024 token 的传输页可能装不下。传输页大小与物理 `--page_size` 分开设置，两端保持一致。

## 启动前

- 在各节点根据 `ibv_devinfo` 和 GPU 拓扑设置网卡，例如 `export UCX_NET_DEVICES=mlx5_0:1`。记录 UCX 配置和 NVIDIA MPS 是否开启，性能对比要保持一致。
- 对依赖 `nvidia_peermem` 的 IB 环境，执行[模块检查](../scripts/check_nvidia_peermem.sh)。失败时先确认驱动和 RDMA 环境，再启动服务。带日志目录重跑可检查 UCX 探测结果。

```bash
export UCX_TLS=rc,cuda,gdr_copy UCX_LOG_LEVEL=info LIGHTLLM_LOG_LEVEL=debug
bash .agents/skills/inference-tests/scripts/check_nvidia_peermem.sh >> "$LOG_DIR/summary.txt" 2>&1
```

## 依次启动

三方使用相同的模型和 `--max_req_total_len`。先等 master 的 TCP 端口监听，再分别启动 P 和 D。节点注册前 `/health` 可能返回 503，此时等待 HTTP 200 会阻塞启动。跨节点时把两个工作进程的 `--host` 换成各自的实际网卡地址。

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

## 预热与验证

1. 检查 master 日志中 `mode: prefill` 和 `mode: decode` 均已 `registed`。也可查 `/health` 的 `registered_prefill_nodes`、`registered_decode_nodes` 和 `pd_nodes_ready`。
2. 只向 master 发公共预热和 GSM8K 请求，保持文本输入。按下方参数执行一轮公共评测。单独用 Qwen3-8B 压测时可将 batch 提到 500，分别记录并发和 batch。
3. 按请求核对 P 端 `start WRITE to decode node`、D 端 `recv WRITE request from prefill` 和传输完成日志。记录耗时，排查 `NIXL_ERR_BACKEND`、`can not find waiting WRITE task` 或 `has_error=True`。

```bash
BATCH_SIZE=64
MODEL_ARGS="model=$MODEL_NAME,base_url=$BASE_URL/v1/completions,tokenized_requests=False,tokenizer=$MODEL_DIR,num_concurrent=64,max_retries=3,max_length=16384"
```

排查 Qwen3.5 的 decode-only 缓存时，用同一生命周期内的相同 prompt 连续请求两次，覆盖 `linear_att_hash_page_size` 边界及其后一 token。区分 P 和 D 的 `gpu_prompt_cache_len`。只有 D 侧已覆盖除至多最后一个 token 外的前缀，且这次不再发生对应的 WRITE，才判为 decode-only 命中。
