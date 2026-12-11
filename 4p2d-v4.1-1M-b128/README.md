# 4P2D · 1M · FP8 B128

六台 H100，每台 8 卡。两组 Prefill（P）各跨两台，一组 Decode（D）跨两台，各组 TP16、DP16。上下文上限为 1,048,576 tokens。默认使用 v56 step927 主模型、1017 draft、动态 DSpark5 和 `last_chunk`。

## 启动

每个进程单独在前台运行。在容器内进入本目录，默认使用上一级的 LightLLM 源码和 `/opt/conda/bin/python`。只挂载脚本到镜像时，先设 `export SOURCE_DIR=/lightllm`。可通过 `DEPS_DIR` 指定额外依赖。

1. 在 P0 启动 `bash launch_config_server.sh`。确认 `curl -fsS http://10.119.26.73:60088/health` 成功。
2. 在四个终端分别执行下表中的 Master 命令。每个 Master 使用一个 HTTP worker 和 512 个请求槽，总计 2048 个槽。Master 和 P/D 都连接同一个 Config Server。各组 NCCL 仍由组内 rank 0 初始化。
3. 按表启动六台 P/D。每组的两个 rank 需同时在线。P 的第二个参数是组号。
4. 将业务网关指向四个 Master。若四个 Master 同机，可在该机执行 `bash launch_gateway.sh`，用镜像内的 HAProxy 按最少连接数分发请求，继续使用 `http://10.119.26.73:60011`。已有网关可跳过此脚本。Config Server 只负责内部协调，不接收推理流量。

| 角色 | 默认地址 | 命令 |
|---|---|---|
| Config Server | 10.119.26.73:60088 | `bash launch_config_server.sh` |
| Master 0 | 10.119.26.73:62211 | `bash launch_pd_master.sh 0` |
| Master 1 | 10.119.26.73:62212 | `bash launch_pd_master.sh 1` |
| Master 2 | 10.119.26.73:62213 | `bash launch_pd_master.sh 2` |
| Master 3 | 10.119.26.73:62214 | `bash launch_pd_master.sh 3` |
| P0 | 10.119.26.73 | `bash launch_prefill.sh 0 1` |
| P1 | 10.119.26.69 | `bash launch_prefill.sh 1 1` |
| P2 | 10.119.26.50 | `bash launch_prefill.sh 0 2` |
| P3 | 10.119.26.63 | `bash launch_prefill.sh 1 2` |
| D0 | 10.119.26.58 | `bash launch_decode.sh 0` |
| D1 | 10.119.26.66 | `bash launch_decode.sh 1` |

换机器时同步调整 `config.txt` 中的 Config Server 地址及各组 NCCL 地址。若使用代理，将集群 IP 加入 NO_PROXY。每个 Master 注册的 IP 和端口都要能从六台机器访问。只在内部网络开放注册和节点通信端口。

发流前逐一检查四个 Master。每个响应都应为 HTTP 200，且 `registered_prefill_nodes=4`、`registered_decode_nodes=2`。网关会跳过不健康的后端，单查网关无法确认全部就绪。

```bash
for port in 62211 62212 62213 62214; do
    curl -fsS "http://10.119.26.73:$port/health" || exit 1
    echo
done
```

当前模板在 Master 上显式设置 `LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS=0`。P/D 返回繁忙时，Master 直接向客户端返回错误。此前 1.1× 动态 DSpark5 回放使用 120 秒重试窗口。Master 本地 512 个槽已满时，两种设置均直接拒绝。

下方历史回放使用单入口的多 worker Master。切换到 Config Server 后的性能需单独对照。

## 复现条件

- Master、P、D 使用 `last_chunk`，P/D 使用 DSpark 5 步。P 使用 8192-token chunk、512 请求槽、`mem_fraction=0.75`、512 GiB CPU 缓存与 4608 GiB 磁盘缓存。D 使用 1024 请求槽、768 batch tokens、最大 graph batch 128、动态验证和 `mem_fraction=0.77`。
- 每轮重启都在四台 P 的旧进程退出后确认该实例的磁盘前缀缓存已清空，再启动服务。磁盘缓存功能在回放期间保持开启。模型权重和算子编译缓存保留。
- 1017 主模型和所有轮次的 draft 均使用 `/mnt/openrouter/model-weights/DeepSeek-V4.1-Flash-1017-FP8`。v56 主模型使用 `/mnt/vqa/hongjiawei/delivery/sensenova-flash-763b-v56-all-step927-fp8-b128`。模板可分别覆盖 `MODEL_DIR` 和 `MTP_DRAFT_MODEL_DIR`，复现 1017 主模型时只需覆盖 `MODEL_DIR`。回放 API 的模型名保持 `DeepSeek-V4.1-Flash-FP8`。
- LLM Bench 使用 [SenseNova 数据集](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/data/datasets/368b6c48-4a8b-413a-ba54-11de96133d3a?tab=all&region=ms-01-tech-cci)，全量 211,050 行、90,944 个会话，seed `w75jN`，发送端生效并发上限 2048。平台按 2h 限时发流；全量指选中全部数据，到时仍未发送的行不计入成功请求。
- 表中为实测提交号。`de590651` 包含 prompt 线程池及心跳保护，`103d13dd` 只保留心跳保护。本分支的 `a61e15186` 与 `103d13dd` 的心跳补丁 patch-id 相同，但两者完整源码树不同。LightMem `5900baf` 是原版，`9501f98` 是移植 PR #6 的 P 端磁盘缓存工作线程版本。

## LLM Bench 实测报告（2026-12-08 至 12-09）

每行链接打开该轮原始报告。平均总 TPM 按发流窗口内成功完成请求的输入与输出 token 之和除以分钟数，输入包含缓存命中的 token。TTFT 使用秒，OTPS 使用输出 tokens/s；P50、P90 及成功、失败计数取平台最终报告。

| 轮次 / 报告 | 主模型 | LightLLM | LightMem | 倍率 | 平均总 TPM（万） | TTFT P50 / P90（秒） | OTPS P50 / P90 | 成功 / 失败 |
|---|---|---|---|---:|---:|---:|---:|---:|
| [第 1 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=ae0d4390-67cc-485f-a5eb-28a82ed7447d) | 1017 | `ded6f288` | `5900baf` | 1.3× | 11,257.17 | 3.59 / 6.30 | 77.88 / 50.17 | 180,922 / 3,665 |
| [第 2 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=202da00f-969f-4670-a240-0dc86c3a80c9) | 1017 | `de590651` | `5900baf` | 1.3× | 11,259.68 | 4.06 / 7.30 | 78.53 / 50.08 | 180,924 / 3,671 |
| [第 3 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=9084ca1e-a2d5-44ee-98c3-4c817487d4d5) | 1017 | `ded6f288` | `9501f98` | 1.3× | 11,254.55 | 3.03 / 5.51 | 76.67 / 50.23 | 180,897 / 3,666 |
| [第 4 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=7d694945-6495-42f1-80ef-e8378a5f2df9) | v56 | `de590651` | `5900baf` | 1.3× | 11,259.33 | 3.90 / 6.68 | 74.47 / 48.68 | 180,926 / 3,674 |
| [第 5 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=93c9fa0d-5168-49cc-bf04-5daa6b689b35) | v56 | `ded6f288` | `9501f98` | 1.3× | 11,261.76 | 3.05 / 5.59 | 73.00 / 48.57 | 180,969 / 3,671 |
| [第 6 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=ae58d3e2-bda0-437d-b96b-d34e79b0889e) | v56 | `103d13dd` | `9501f98` | 1.3× | 11,252.22 | 3.12 / 5.78 | 72.32 / 47.99 | 180,871 / 3,669 |
| [第 7 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=dc397c41-e890-4438-854e-8677938fc4a4) | v56 | `103d13dd` | `9501f98` | 1.4× | 运行中 | — | — | — |

第七轮沿用第六轮代码、模型、draft 和 LightMem，只将倍率从 1.3× 调到 1.4×。提交本文时该轮尚在发流，最终结果见同一报告链接。

### 前 30 分钟的冷启动窗口

按各轮发流开始后的前 1,800 秒统计，可和完整 2h 指标分开比较。

| 轮次 | 平均总 TPM（万） | TTFT P50 / P90（秒） | 成功请求 |
|---|---:|---:|---:|
| 第 1 轮 | 10,781.59 | 3.897 / 8.374 | 43,473 |
| 第 2 轮 | 10,713.78 | 4.891 / 9.685 | 43,269 |
| 第 3 轮 | 10,803.71 | 3.307 / 7.751 | 43,516 |
| 第 4 轮 | 10,787.10 | 4.178 / 8.578 | 43,490 |
| 第 5 轮 | 10,770.08 | 3.290 / 7.679 | 43,446 |
| 第 6 轮 | 10,765.43 | 3.309 / 7.772 | 43,440 |

### 其他对照报告

- [历史 1.3× 回放](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=79b14580-1a0e-4cce-b26c-7c500d31aa47) 使用旧提交 `e3c4fd173`，是本组回放参数的来源。
- [新六台机器的首次回放](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=b9c35cfb-a636-4975-9664-8e6474d23246) 提前结束，不计入完整 2h 对照。
