# 4P2D 1M · 4096 合批、多块绕行与纯文本确认

## 启动

使用 [4P2D 启动说明](README.md) 中的六台 H100、模型目录、MPS 和依赖环境。各角色进入本目录并设定同一个新运行名。示例运行名只使用一次。四台 P 需要同一份 Cluster L2 密钥，按[原部署说明](replay-prefill-20261220.md)配置。换机器时需更新主机地址。

```bash
export V41_4P2D_PROFILE=cykj4s-4k-ack
export LIGHTLLM_RUN_ID=v41-4p2d-4k-ack-r01

# 仅四台 P 设置，路径指向容器内已挂载的密钥
export LIGHTLLM_CLUSTER_L2_KEY_FILE=/run/secrets/lightllm-cluster-l2.key
```

各角色在对应容器中执行一条命令。先启动 Master，同组两个 rank 并行启动。

| 角色 | 命令 |
| --- | --- |
| M0 | `bash launch_pd_master.sh` |
| P0、P1 | `bash launch_prefill.sh 0 1`、`bash launch_prefill.sh 1 1` |
| P2、P3 | `bash launch_prefill.sh 0 2`、`bash launch_prefill.sh 1 2` |
| D0、D1 | `bash launch_decode.sh 0`、`bash launch_decode.sh 1` |

新配置继承 `cykjs-4k` 的 16 HTTP worker、4096 分块与批次预算、P 合批、512 Ki token 分阶段预留、四窗口 Cluster L2 和 Master 位置提示。默认启动方式、`cykjs-4k` 和 `cykjs-8k` 保留。需要切回旧策略时，在干净环境选择旧配置并重启对应进程。

- P 设置 `LIGHTLLM_PD_BACKFILL_CHUNKS=4`。优先检查单块请求，再按未命中长度检查最多需要四块的候选。每个受阻队首最多被两个多块请求绕过，计入原有的总上限八次。所有候选均检查 KV 和请求槽。
- M0 设置 `LIGHTLLM_PD_TEXT_ACK=1`。只在 P 支持且纯文本请求满足条件时确认已有 Token ID。多模态、截断或内容变化等情况沿用完整回传路径。
- 采样可单独开启。启动前在每个角色的环境中将 `LIGHTLLM_TTFT_PROBE_DIR` 指向该角色独立、已创建且可写的目录。默认不采样。部署时不需要动态切换实验参数的文件。

## 历史回放

以下两次 105 分钟回放使用 4fc5fcae 的 OpenAI Chat、100% 会话、0.7× 和独立缓存前缀，覆盖相同的前 73.5 分钟源数据。成功率和 429 占比按实发请求计算，TTFT 仅统计成功请求，命中率按输入 token 加权。TPM 包括成功请求的输入和输出，按请求发出时间归桶。

| 指标 | [基线](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=27a14a13-5f09-4a74-b2b4-40b7235fb3cf) | [多块绕行与纯文本确认](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=fe1c2bf9-b2c0-4a55-8c16-a2395fc0cb75) |
| --- | ---: | ---: |
| 成功 / 实发 | 139,042 / 154,527 | 141,699 / 154,543 |
| 成功率 | 89.98% | 91.69% |
| TTFT P50 / P90 / P99 秒 | 3.820 / 22.739 / 244.756 | 2.944 / 20.584 / 238.108 |
| 429 | 11,870 (7.68%) | 9,360 (6.06%) |
| 平均 / 整分峰值 TPM，百万 | 106.29 / 138.51 | 111.07 / 143.80 |
| 缓存命中率 | 83.77% | 84.13% |
| 四台 P 合计平均排队请求数 | 122.10 | 75.04 |

按源请求序号对齐，两轮共同成功 134,304 条，P50 从 3.620 秒降至 2.817 秒。原始组合的 15 分钟短测中，单开多块绕行为 3.108 秒，叠加纯文本确认后为 3.086 秒，后者两次复验为 3.029 和 3.081 秒。这些结果不足以单独归因于纯文本确认。

## 验证边界

历史优化回放基于 `d55e906c6` 加实验切换代码。该分支采用等效的静态开关，已比对七个角色的启动参数并检查策略环境变量。没有使用这份静态启动配置重新跑 105 分钟。后续 V2 数据集 `f342914b` 使用 100% 会话、1.2×、80 分钟上限，需单独建立基线。
