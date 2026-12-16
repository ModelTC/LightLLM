# 4P2D · 1M · FP8 B128

六台 H100，每台八卡。两组 Prefill 各跨两台，一组 Decode 跨两台。每组 TP16、DP16，最大上下文 1,048,576 tokens。**P 和 D 的主模型路由专家默认开启 FlashInfer CuTeDSL MegaMoE（NCCL GIN）**。D 端的 DSpark Draft 也使用 GIN，P 端仅提交 Draft KV。D 端默认启用动态 DSpark5 提前提交和异步输出。[本轮 1.7× 回放结果](#decode-otps-20261216)

## 启动

在各机器的容器内进入本目录，每条命令单独在前台运行。先在 10.119.26.73 启动一次 Master，再启动六个 P/D 进程。同组两个 rank 需要同时在线。P 的参数依次是节点 rank 和组号。单 Master 内部启动四个 HTTP worker，共用入口 `60011`。

| 角色 | 机器 IP | NCCL 主机 | 启动命令 |
|---|---|---|---|
| PD Master | 10.119.26.73 | — | `bash launch_pd_master.sh` |
| P0 | 10.119.26.73 | 10.119.26.73 | `bash launch_prefill.sh 0 1` |
| P1 | 10.119.26.69 | 10.119.26.73 | `bash launch_prefill.sh 1 1` |
| P2 | 10.119.26.50 | 10.119.26.50 | `bash launch_prefill.sh 0 2` |
| P3 | 10.119.26.63 | 10.119.26.50 | `bash launch_prefill.sh 1 2` |
| D0 | 10.119.26.58 | 10.119.26.58 | `bash launch_decode.sh 0` |
| D1 | 10.119.26.66 | 10.119.26.58 | `bash launch_decode.sh 1` |

公共变量见 [config.txt](config.txt)，完整命令见 [Master](launch_pd_master.sh)、[Prefill](launch_prefill.sh) 和 [Decode](launch_decode.sh)。更换机器时同步修改 `PD_MASTER_IP`、`PREFILL_HOSTS` 和 `DECODE_HOST`。

### 复现版本与运行环境

默认从本目录上一级加载 LightLLM。六台机器部署包含本次异步输出改动的同一份源码。若容器内脚本和源码分开挂载，设置 `SOURCE_DIR` 指向包含 `lightllm/` 的仓库根目录。以下为脚本和源码一起部署时的设置。

```bash
unset SOURCE_DIR
export LIGHTLLM_RUN_ID=4p2d-v41-1m-b128-async01
```

各节点使用同一个新运行名。重启前等旧进程退出并清理该实例的 P 磁盘前缀缓存。脚本按运行名和角色隔离缓存目录，不会自动删除旧目录。保留模型权重与共享 Triton 编译缓存。

| 位置 | 实测配置 |
|---|---|
| 模型 | `v56-all-step927-fp8-b128` 主模型，`DeepSeek-V4.1-Flash-1017-FP8` Draft，动态 DSpark5，thinking effort 为 high |
| Master | `--httpserver_workers 4`，`--running_max_req_size 512`，忙重试为 0，`LIGHTLLM_PD_RELEASE_ON_DECODE=1` |
| P | `cache_srpt`，每次最多 8192 tokens，512 请求槽，显存比例 0.75。每台 512 GiB CPU 缓存和 5120 GiB 磁盘缓存，`legacy` 放置策略 |
| D | `--batch_max_tokens 768`，1024 请求槽，显存比例 0.77，graph batch 上限 128，`--mtp_dynamic_verify`，异步输出，FlashInfer 采样 |
| P 和 D | `last_chunk`，NIXL，`--ep_moe_backend deepep_v2` 与 `LIGHTLLM_FLASHINFER_GIN=1` 同时设置，固定工作区 P 8192、D 768，`FLASHINFER_MOE_EP_GIN_NODE_DEDUP=off` |

使用实测的 `GIN_ROOT=/root/lightllm-swarm/fi-gin-1215`，依赖 NCCL GIN、CuTeDSL 和对应的 FlashInfer 代码。P 用 `src-safe-phase/flashinfer`，D 用 `src-phase/flashinfer`。两种目录分别安装在相应的节点上。`DEPS_DIR` 默认为 `/root/wz-4p2d-1m-ded6f288-1208/deps`。换镜像或换机器时需要同时部署上述依赖。`LIGHTLLM_GIN_TRACE=1` 在各角色的 `RUN_DIR` 写入进度文件。

### 上线前检查

从 P 和 D 检查公共入口和所有动态 worker 端口。四个 worker 都应返回 HTTP 200，注册数均为 4P、2D。客户端用 `http://10.119.26.73:60011`。只开放入口而无法访问内部端口时，P/D 可能无法注册。

```bash
base=http://10.119.26.73
curl --noproxy '*' -fsS "$base:60011/health"
ports=$(curl --noproxy '*' -fsS "$base:60011/get_server_info" | python -c 'import json, sys; p=json.load(sys.stdin)["pd_master_multi_ports"]; assert len(p) == len(set(p)) == 4; print(*p)') || exit 1
for port in $ports; do
    curl --noproxy '*' -fsS "$base:$port/health" || exit 1
    echo
done
```

检查 `FI_GIN ready`、`FI_GIN launched` 和 `knobs=cache`。双机 H100 EP16 固定容量版保持 `--ep_moe_backend deepep_v2`，开启 GIN 后主模型和 D 端 Draft 都走 GIN，跳过 DeepEP 缓冲区和工作区。调优配置从 `lightllm/common/all_kernel_configs/flashinfer_gin/h100_ep16_b128.json` 自动加载。

<a id="decode-otps-20261216"></a>

## 12 月 16 日 Decode 异步输出与 1.7× 回放

两台 D 执行上表中的 `launch_decode.sh` 即可。脚本已设置下列变量。验证结束后，D 用独立 CUDA 流回拷 token 和概率，与下一轮 Draft 计算重叠。首 token 仍由 Master 在 D 接管后发布。

```bash
export LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET=1
export LIGHTLLM_DSPARK_ASYNC_OUTPUT=1
export LIGHTLLM_D_DECODE_TIMELOG_EVERY=128
```

对照基线时，在两台 D 启动前都设置 `export LIGHTLLM_DSPARK_ASYNC_OUTPUT=0`。动态验证读取 `LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET`，固定验证的 `LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET` 不控制该路径。

实验保持 M/P 为 `47b0f15ab`，D 为带对照开关和打点的 `95a216e81`，每次空闲切换后核对全部 16 个 D rank。本目录移植了 `049c942` 的异步输出，未引入实验切换逻辑、分层同步和调度校准。下表是实验版本的 LLM Bench 实测，移植后的精简版未另跑 GPU 回放。

1M 上下文，1.7×，100% 会话，种子 `w75jN`，按消息前缀分组，调度精度 50 ms，实际 VU 上限 2,048。每轮 900 秒，隔离缓存前缀，轮间不重启。总 TPM 包含输入和输出。OTPS 慢侧 P90 取速度第 10 百分位。

| 版本与 LLM Bench 报告 | 总 TPM（万） | TTFT P50 / P90 / P99（秒） | OTPS P50 / 慢侧 P90 | 缓存命中率 | 成功 / 失败 / 截止时在途 |
|---|---:|---:|---:|---:|---:|
| [同版基线](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=1d86adbf-018c-4b32-9d52-cbc0e4c62721) | 13,769.91 | 2.81 / 7.28 / 135.52 | 71.32 / 50.34 | 81.78% | 27,579 / 34 / 515 |
| [实测步耗时调度](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=c7332303-4b42-4cd2-906b-35e240758354) | 13,771.03 | 2.80 / 6.78 / 132.63 | 70.28 / 50.02 | 82.44% | 27,611 / 34 / 509 |
| [逐位置置信度校准](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=49e1632f-b9d1-4b45-b0b0-8bc827bba9b9) | 13,750.13 | 2.86 / 6.86 / 154.13 | 71.61 / 50.63 | 82.43% | 27,600 / 34 / 483 |
| [异步输出（当前默认）](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=e343ea1f-0f21-4be1-985a-6422d00a02bf) | 13,836.28 | 2.77 / 6.45 / 114.63 | 72.03 / 50.95 | 82.95% | 27,674 / 34 / 486 |
| [双机分层同步](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=2187fb6c-3b4a-406f-b8ff-0b30024e33d6) | 13,820.50 | 2.75 / 6.19 / 117.81 | 71.80 / 51.04 | 83.12% | 27,656 / 34 / 475 |
| [异步输出 + 分层同步](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=ca2bc341-7243-470c-a994-f0eaeade40f0) | 13,773.32 | 2.87 / 6.76 / 147.94 | 72.10 / 51.10 | 82.88% | 27,618 / 34 / 486 |

- 异步输出的总 TPM 最高。叠加分层同步只多 0.07 OTPS，TTFT P99 从 114.63 秒升至 147.94 秒。本目录只启用异步输出。
- 对齐原始请求、前缀长度差和缓存命中量，要求两轮输出均不少于 512 tokens 且长度差不超过基线的 5%。异步输出与基线共 1,425 对，52.98% 生成更快，逐对 OTPS 差值中位数为 +0.53，端到端耗时差值中位数为 −0.195 秒。
- 六轮失败均为同一批 34 条 HTTP 400，健康检查每轮 60 次全部正常。每项只测一次，缓存命中率和完成样本有变化，小幅改善仍需复测。

## 1.7× 版本对照（2026-12-09 至 12-16，前 15 分钟）

各轮都使用 `--pd_decode_allocation_policy last_chunk`，在 P 调度最后一块时申请 D 资源。**D 接管发首字**单独控制首 token 的返回时机。Master 设置 `LIGHTLLM_PD_RELEASE_ON_DECODE=1` 后，收到 D 确认的首 token 且计量信息有效时即可返回，信息缺失时仍等 P 的最终消息。P 调度列对应 `--prefill_queue_strategy`。

| 版本与 LLM Bench 报告 | 提交 | P 调度 | D 接管发首字 | 主模型 MoE | 总 TPM（万） | TTFT P50 / P90（秒） | OTPS P50 / P90（token/s） | 成功 / 失败 |
|---|---|---|:---:|---|---:|---:|---:|---:|
| [12 月 9 日第 10 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=fe999d10-d4e1-4b47-b1bf-1cd5ff584f92) | `103d13dd` | `hrrn_resume` | 关 | DeepEP V2 | 12,207.98 | 6.09 / 39.17 | 75.76 / 48.17 | 25,632 / 590 |
| [12 月 15 日基线](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=38c9d0e0-acce-41f1-9aad-64ee71e62c55) | `3fbcc27ae` | `hrrn_resume` | 关 | DeepEP V2 | 12,796.73 | 5.88 / 34.03 | 71.54 / 45.40 | 26,245 / 35 |
| [启用短补算优先](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=c9645192-b89c-4661-8a26-5c5785367f7e) | `14a66ffdc` | `cache_srpt` | 关 | DeepEP V2 | 12,580.82 | 5.45 / 13.84 | 74.24 / 45.61 | 26,203 / 61 |
| [再启用 D 接管发首字](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=efc2972b-3af6-4fb0-95a8-84a7ca4174b0) | `5711e5d41` | `cache_srpt` | 开 | DeepEP V2 | 12,867.24 | 3.93 / 11.74 | 57.59 / 38.97 | 26,464 / 45 |
| [换用 MegaMoE](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=345e77f1-b06b-4499-b672-b51453ea519a) | `33cfffedf` | `cache_srpt` | 开 | MegaMoE | 12,998.82 | 5.60 / 11.74 | 66.95 / 45.88 | 26,574 / 34 |
| [再加四项 Master 优化](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=ded41ab8-3158-47a7-9d09-7245a318e604) | `bdae72eb3` | `cache_srpt` | 开 | MegaMoE | 13,303.54 | 3.69 / 10.04 | 64.60 / 43.51 | 27,051 / 37 |
| [四项 Master 优化，关闭 MegaMoE](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=98ef5a31-7977-43ba-9761-61a09997e513) | `bdae72eb3` | `cache_srpt` | 开 | DeepEP V2 + DeepGEMM | 13,124.87 | 3.52 / 10.93 | 60.38 / 40.83 | 26,812 / 44 |
| [四项版开启 MegaMoE 后追加七项](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=71134c3b-d176-41f0-8c7f-8d41dbc91643) | `a3b6a6a01` | `cache_srpt` | 开 | MegaMoE | 13,417.92 | 3.38 / 8.36 | 63.25 / 43.39 | 27,162 / 34 |
| [固定容量，Draft 也走 GIN](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=93718698-8460-4133-8b7f-8f8a5ad5f129) | `47b0f15ab` | `cache_srpt` | 开 | MegaMoE | 13,455.05 | 3.12 / 7.83 | 62.39 / 42.93 | 27,163 / 34 |
| [按实际 token 数分档](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=812401ed-7516-4f2b-805e-ccbde1fb19bd) | `7805d16ff` | `cache_srpt` | 开 | MegaMoE | 10,753.29 | 4.23 / 9.33 | 22.79 / 14.87 | 23,384 / 35 |
| [固定容量 + 动态提前提交](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=b48aa071-1ad2-4a53-889a-0f31202a98c0) | D `29e632c79`，其余 `47b0f15ab` | `cache_srpt` | 开 | MegaMoE | 13,681.65 | 3.17 / 9.08 | 70.85 / 49.27 | 27,463 / 34 |

### 测试条件和统计口径

- 主模型为 SenseNova Flash 763B v56 step927 FP8 B128，权重路径 `/mnt/vqa/hongjiawei/delivery/sensenova-flash-763b-v56-all-step927-fp8-b128`。接口模型名为 `DeepSeek-V4.1-Flash-FP8`。
- Draft 路径为 `/mnt/openrouter/model-weights/DeepSeek-V4.1-Flash-1017-FP8`，使用动态 DSpark5。前四轮主模型使用 DeepEP V2 + DeepGEMM B128。标记为 MegaMoE 的各轮使用 FlashInfer CuTeDSL GIN，自固定容量版起，D 端 Draft 从 DeepEP V2 切换到 GIN。除分档实验外，主模型容量始终为 P 8192、D 768。
- 六台 H100，4P2D，1M 上下文，单 Master 直连、4 个 HTTP worker。同一份 SenseNova 数据集，1.7×、100% 会话、seed `w75jN`、VU 上限 2,048、调度间隔 50 ms，按任务隔离缓存前缀。
- 报告链接指向原任务。首轮为 2 小时任务，随后三轮各 20 分钟，其余各 15 分钟。表内按实际发流后 900 秒内完成的请求重算，停流时仍在途的请求单列在原报告中。总 TPM 为成功请求的全部输入（含缓存命中）与输出 token 之和除以 15。延迟和速度取成功样本，OTPS P90 按平台慢侧口径取速度的第 10 百分位。
- 首轮 P 磁盘缓存为每台 4,608 GiB，忙重试超时 120 秒。其余各轮为每台 5,120 GiB，忙重试超时 0 秒。首轮仅作历史参照。
- 本节表内 12 月 16 日的补测与四项版使用相同的 5 分钟隔离前缀预热和 15 分钟正式回放。P 每次重启均清理旧磁盘前缀缓存，正式回放另换前缀。动态提前提交轮只替换 D。短窗口结果不代表 2 小时稳态。

### 各阶段观察

- `cache_srpt` 优先安排剩余补算量小的请求。相对 12 月 15 日基线，TTFT P90 从 34.03 秒降至 13.84 秒，响应头超时从 0 条增至 27 条。
- 继续启用 D 接管发首字后，TTFT P50 从 5.45 秒降至 3.93 秒，OTPS P50 从 74.24 降至 57.59，响应头超时降至 11 条。首字返回时机会影响 OTPS 的计时区间。
- 换用 MegaMoE 后，OTPS P50 从 57.59 升至 66.95，TTFT P50 从 3.93 秒升至 5.60 秒。两轮之间还有运行库差异，无法单独确定算子收益。
- 第 5 和第 6 轮的调度、首字策略和 MegaMoE 工作区相同。四项 Master 优化包括关闭 WebSocket 压缩（`3efecdbd6`）、在选点锁外查询前缀（`e6d6fb30e`）、前缀树 RPC 读写分离（`e721af883`）和共享内存负载统计（`bdae72eb3`）。四项一起启用后总 TPM 提升 2.34%，TTFT P50 从 5.60 秒降至 3.69 秒，OTPS P50 从 66.95 降至 64.60。每种配置只计分一次。

### 同一提交切换 MegaMoE

- 第 6 和第 7 轮只切换 P/D 的 LIGHTLLM_FLASHINFER_GIN。打开后总 TPM 高 1.36%，OTPS P50 高 6.99%，TTFT P90 低 8.14%，但 TTFT P50 高 0.164 秒。两轮都没有 429。开启时响应头超时 1 条，关闭时 10 条。单次吞吐差距较小，保留开启主要看生成速度和长请求表现。
- 校正隔离前缀引入的 1 token 偏差，对齐原请求和缓存命中量，共有 25,141 条成功请求。补算不超过 8,192 tokens 的 20,857 条请求里，开启时 TTFT P50 为 3.34 秒，关闭为 3.19 秒。补算更多的 4,284 条请求里，开启时 P50 / P90 为 8.91 / 84.71 秒，关闭为 10.00 / 115.29 秒。
- 进一步限制两边都输出至少 128 tokens 且输出长度相差不超过 10%，可比请求 5,140 条。开启时 OTPS P50 为 69.29，关闭时为 64.75。64.67% 的配对请求在开启时生成更快。

### 12 月 16 日移植的七项优化（a3b6a6a01）

- Master 和 P 复用纯文本分词结果，并行处理符合条件的长文本 BPE。
- 异步写前缀路由提示，合并已排队的前缀树读取请求，减少 LRU 更新次数并分批淘汰。
- 合并尚未被读取的 KV 传输回执，错开各 Decode DP 组的首个传输设备。
- 七项合并版与同样开启 MegaMoE 的四项版相比，总 TPM +0.86%，TTFT P50 从 3.69 到 3.38 秒，P90 从 10.04 到 8.36 秒，OTPS P50 从 64.60 到 63.25。合并测试只能反映七项的整体效果。

**七项合并后，改善主要体现在首字延迟。** 与四项版比较，TTFT P50 降低 8.40%，P90 降低 16.71%，OTPS P50 降低 2.09%。首字 P50 在按完成时间划分的三个五分钟窗口都更低。总 TPM 变化小，且缓存命中率从 81.68% 上升到 82.00%，单轮数据不足以说明吞吐提升可以稳定复现。

| 四项版 → 七项版 | 可比请求数 | TTFT P50（秒） | TTFT P90（秒） | 七项版更快的比例 |
|---|---:|---:|---:|---:|
| 全部 | 25,276 | 3.628 → 3.326 | 8.208 → 7.119 | 58.11% |
| 补算 ≤ 8192 | 20,970 | 3.349 → 3.057 | 5.379 → 4.852 | 58.05% |
| 补算 > 8192 | 4,306 | 8.873 → 7.928 | 87.632 → 74.806 | 58.36% |

仅配对同一数据行、轮次、前驱、协议、输入长度和缓存命中量都对齐且有首字记录的成功请求。补算量为输入减去命中 token 数。配对样本不同于整轮平台报告。

补算 ≤ 8192 的服务端记录中，Master 到 P 平均 0.363 → 0.299 秒，P 到 D 平均 2.034 → 1.769 秒，D 到 Master 记录首字平均 0.862 → 0.906 秒。P 到 D 阶段降幅最大，包含计算、排队和交接。阶段时间戳只有秒级精度，这里仅比较群体均值，不用来判断某一个算子的耗时。

七项版 60 次健康检查全部正常。48 个 rank 均有 FI_GIN 启动和执行记录，四个 Master worker 都记录了纯文本分词复用，未发现路由提示队列溢出。平台记录 34 个 HTTP 400、0 个 429、0 个响应头超时，截止时另有 595 条在途。预热和计分期间监测的 Triton 编译缓存文件没有新增或改写。

### 12 月 16 日固定容量与分档对照

保留固定容量。相对七项版，主模型按 5120/2304 调优，P 和 D 省去 DeepEP 分配，D 端 Draft 的 128 专家 Top-3 也使用 GIN。P / D 的 mem_fraction 保持 0.75 / 0.77。四项一起测试，总 TPM 增加 0.28%，TTFT P50 / P90 降低 7.52% / 6.43%，OTPS P50 降低 1.36%。按来源、输入长度和命中量对齐后，25,196 条成功请求的 TTFT P50 从 3.32 秒降到 3.07 秒。

调优选出的三个配置与默认一致。单层耗时（微秒）P 8192 为 6387.59 → 6383.61，D 768 为 915.31 → 910.25，Draft 768 为 583.29 → 580.74。没有明确的单算子加速。另一次保持 768 有效行、仅将 D 主模型容量从 768 增到 1024 时，耗时从 911.49 增至 1003.35 微秒。

分档实验使用 P 256/1024/8192、D 128/256/512/768、Draft 160/320/768。相对固定容量，总 TPM 下降 20.08%。校正前缀长度差后，21,748 条同源同命中请求的 OTPS P50 从 63.11 降至 22.85。输出长度相同且至少 128 tokens 的 447 对全部变慢。分档同时影响图填充和调度，尚未隔离具体原因。未将分档代码移入发布分支。

固定容量和分档的 P / D 最低采样空闲显存分别为 4243 / 7300 MiB 和 1843 / 4422 MiB。固定容量首次启动时 D0 rank 6 在 CUDA Graph 捕获期间报告一次非法显存访问，同版重启后通过 60 次健康检查。异步报错的根因未确认。固定容量计分窗口内有 34 个 HTTP 400，结束时在途 592 条。分档有 34 个 HTTP 400 和 1 个 SSE 错误，在途 1399 条。

### 12 月 16 日 OTPS 候选版（D 端 29e632c79）

跳过分档实验，以固定容量版为父提交。H200-34 本地分支 `codex/haxx-gin-otps-1216` 包含动态 DSpark 提前提交、空批次的历史状态修复和结构化输出检查点保护。GPU 可在 CPU 处理本轮结果期间开始下一轮主模型验证。保留动态 DSpark5、last_chunk 和 D 接管发首字。分层同步未启用。

下列是该轮历史环境变量。当前脚本已经包含动态提前提交和计时采样，复现历史版本时再指定旧源码路径。

```bash
export SOURCE_DIR=/root/lightllm-swarm/releases/29e632c793722e231177b6e9cc1362d5100f8c87-gin-otps
export LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET=1
export LIGHTLLM_D_DECODE_TIMELOG_EVERY=128
```

对照固定容量版，OTPS P50 提升 13.56%，慢侧 P90 提升 14.77%，总 TPM 提升 1.68%。TTFT P50 增加 49.9 毫秒，P90 增加 1.250 秒。每 5 分钟 OTPS P50 依次为 71.64 → 79.96、59.31 → 68.02、58.71 → 67.03。两版各 34 个 HTTP 400，均无 429。计分结束在途 592 → 529。候选版 60 次健康检查全部正常。

校正输入前缀相差的 1 个 token，按来源、输入长度和缓存命中量匹配到 25,294 对。补算不超过 8192 的 20,972 对 TTFT P50 为 2.84 → 2.88 秒。补算更多的 4,322 对从 7.12 升到 8.36 秒。按两侧输出至少 512 tokens 且长度差不超过基线 5% 筛选，1,453 对的 OTPS P50 从 63.22 升到 72.84，79.42% 端到端更快，逐对用时差的中位数为 −2.24 秒。输出 2–127 tokens 的 1,235 对端到端用时差中位数为 +0.015 秒。

本轮仅重启两台 D，P 和 Master 沿用刚恢复的固定容量实例，回放均使用独立前缀。两次计分各一次，缓存命中率 81.76% → 82.07%，不能从本次对比直接推断长期表现。动态提前提交已通过 `f6fec5028` 移植到 `support_ds4_v41`。

## 历史回放条件（12 月 8 日至 9 日）

- Master、P、D 使用 `last_chunk`，P/D 使用 DSpark 5 步。P 使用 8192-token chunk、512 请求槽、`mem_fraction=0.75`、512 GiB CPU 缓存与 4608 GiB 磁盘缓存。D 使用 1024 请求槽、768 batch tokens、最大 graph batch 128、动态验证和 `mem_fraction=0.77`。
- 每轮重启都在四台 P 的旧进程退出后确认该实例的磁盘前缀缓存已清空，再启动服务。磁盘缓存功能在回放期间保持开启。模型权重和算子编译缓存保留。
- 1017 主模型和所有轮次的 draft 均使用 `/mnt/openrouter/model-weights/DeepSeek-V4.1-Flash-1017-FP8`。v56 主模型使用 `/mnt/vqa/hongjiawei/delivery/sensenova-flash-763b-v56-all-step927-fp8-b128`。当时的模板可分别覆盖 `MODEL_DIR` 和 `MTP_DRAFT_MODEL_DIR`，复现 1017 主模型时只需覆盖 `MODEL_DIR`。回放 API 的模型名保持 `DeepSeek-V4.1-Flash-FP8`。
- LLM Bench 使用 [SenseNova 数据集](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/data/datasets/368b6c48-4a8b-413a-ba54-11de96133d3a?tab=all&region=ms-01-tech-cci)，全量 211,050 行、90,944 个会话，seed `w75jN`，发送端生效并发上限 2048。第 1～8、10 轮设为 2h，第 9 轮设为 30 分钟；全量指选中全部数据，到时仍未发送的行不计入成功请求。
- 第 1～7 轮重启并清理旧磁盘前缀缓存。第 8～10 轮沿用同一服务，在 LLM Bench 的回放配置中开启 `replay.isolate_cache_prefix=true`，每轮为发送的首条文本加一个固定前缀，同轮内仍可复用缓存。此方式不清理已占用的磁盘空间。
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
| [第 7 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=dc397c41-e890-4438-854e-8677938fc4a4)（45:18 手动停止） | v56 | `103d13dd` | `9501f98` | 1.4× | 11,411.19 | 3.45 / 7.35 | 72.78 / 47.98 | 72,058 / 1,650 |
| [第 8 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=f790568b-01d9-4cb1-b04d-d6cdbd548b2d)（30:01 手动停止） | v56 | `103d13dd` | `9501f98` | 1.5× | 11,959.33 | 3.80 / 8.17 | 71.62 / 47.66 | 48,702 / 1,158 |
| [第 9 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=3ef6f7cd-443c-4d21-bf4c-7a9fc381d478)（30 分钟限时） | v56 | `103d13dd` | `9501f98` | 1.6× | 13,120.41 | 4.45 / 10.96 | 70.30 / 46.16 | 53,862 / 1,248 |
| [第 10 轮](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=fe999d10-d4e1-4b47-b1bf-1cd5ff584f92)（2h，全量完成） | v56 | `103d13dd` | `9501f98` | 1.7× | 12,921.65 | 4.45 / 8.98 | 67.38 / 44.08 | 207,048 / 4,002 |

第 7～10 轮的主模型、draft、服务代码和并发上限相同。上表按平台记录的窗口计算总 TPM，手动停止的轮次按实际经过的时间计算。成功与失败使用平台最终分类，另列为停止时在途的请求分别有 524、597、581、0 条。OTPS P90 沿用 LLM Bench 报告的字段，与对请求 OTPS 从小到大直接取第 90 百分位的口径不同。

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

### v56 倍率对照

按请求完成时间截取窗口。1.5× 的最后一条请求记录在第 29 分 00.93 秒，与 1.4× 对齐前 29 分钟。1.6× 和 1.7× 均覆盖完整前 30 分钟。缓存命中率按输入 token 加权。

| 倍率 | 比较窗口 | 平均总 TPM（万） | TTFT P50 / P90（秒） | 缓存命中率 | 成功请求 |
|---|---|---:|---:|---:|---:|
| 1.4× | 前 29 分钟 | 11,542.52 | 3.65 / 8.79 | 83.54% | 45,216 |
| 1.5× | 前 29 分钟 | 12,372.04 | 3.80 / 8.17 | 83.82% | 48,670 |
| 1.6× | 前 29 分钟 | 13,095.07 | 4.47 / 11.13 | 83.89% | 51,862 |
| 1.6× | 前 30 分钟 | 13,120.41 | 4.45 / 10.96 | 83.95% | 53,862 |
| 1.7× | 前 30 分钟 | 13,697.34 | 5.62 / 17.08 | 84.07% | 56,865 |

- 1.4× → 1.5× 的总 TPM 提升 7.19%，TTFT P90 从 8.79 秒降至 8.17 秒。两轮的缓存起始条件不同，1.4× 重启清盘，1.5× 使用回放前缀隔离。
- 1.5× → 1.6× 的前 29 分钟总 TPM 提升 5.84%，TTFT P90 从 8.17 秒升至 11.13 秒。
- 1.6× → 1.7× 的总 TPM 提升 4.40%，TTFT P90 从 10.96 秒升至 17.08 秒。两轮均开启前缀隔离，命中率仅相差 0.12 个百分点。前半小时均无 HTTP 429，响应头超时由 0 条增至 7 条。

### 1.7× 全程与首 token 瓶颈

平台设置 2 小时。211,050 条请求在 1 小时 57 分 07 秒内全部发出并结束，无在途请求被截断。按 120 分钟计算，总 TPM 为 **12,921.65 万**；按实际回放时长计算为 **13,240.50 万**。成功 207,048 条，另有 HTTP 400 共 3,989 条、响应头超时 7 条、流式响应错误 6 条。全程 TTFT P50 / P90 为 4.45 / 8.98 秒，平均缓存命中率为 86.50%。

在高压时段，按请求 ID 对齐了 1,327 条已完成请求。下表取其中未命中输入较短和较长的两组。跨进程日志的时间戳精度为秒，表中的阶段时长为近似值。

| 未命中的输入 token | 样本数 | P 缓存进程收到请求 → D 收到请求，P50 / P90 | D 收到请求 → 首 token，P50 / P90 |
|---|---:|---:|---:|
| ≤2,048 | 763 | 1 / 2 秒 | 1.52 / 2.25 秒 |
| ≥16,384 | 167 | 16 / 37 秒 | 1.54 / 2.52 秒 |

长输入的首 token 延迟主要增加在 P 收到请求到 D 接手之间。增加未命中输入后，这段的 P90 从 2 秒升至 37 秒，而 D 接手后的 P90 仅从 2.25 秒升至 2.52 秒。若要进一步降低高压下的 TTFT，应优先拆测 P 侧缓存读取、等候调度、各 prefill chunk 的计算时间；本次日志无法给出三者各自占比。

### 其他对照报告

- [历史 1.3× 回放](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=79b14580-1a0e-4cce-b26c-7c500d31aa47) 使用旧提交 `e3c4fd173`，是本组回放参数的来源。
- [新六台机器的首次回放](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=b9c35cfb-a636-4975-9664-8e6474d23246) 提前结束，不计入完整 2h 对照。
