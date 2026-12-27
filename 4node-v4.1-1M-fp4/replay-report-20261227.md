# H100 80GB SM90 MXFP4 (`r04` + `r05`) DeepSeek-V4.1-Flash 1M 优化、压测与精度认证报告

- **日期**: 2026-12-27
- **分支 / 基线**: `support_ds4_v41`（基于 `dff510b03` + `421e7a84f`）
- **硬件平台**: NVIDIA H100 80GB HBM3 (SM90)，8× 400Gbps IB (`mlx5_0,1,4..9`)，NIXL/UCX 跨机 KV 传输，Cluster L2 共享前缀缓存
- **模型权重**: `sensenova-flash-763b-v56-all-step927-fp8-b128`（SM90 MXFP4 MegaMoE 在线量化）+ Draft `DeepSeek-V4.1-Flash-1017-FP8`（DSpark `mtp_step=5`）
- **双 SLA 目标**: 稳态（`30–60m`）**`TTFT P50 < 3.0 s`** 且 **`OTPS P50 > 80 tok/s`**，最大化单节点平均 TPM（总 TPM ÷ 节点数），且 0 OOM / 0 精度损失

---

## 一、核心优化项与 SM90 Roofline 拆解

### 1. SM90 MXFP4 MegaMoE 与 `r04` Decode 优化
相比初版 FP4 `r03`，Decode 单轮延迟由 **`34.15 ms → 30.73 ms`（`-3.42 ms/round`，`+11.2%` 提速**，GPU active `27.22 ms`），Decode GPU KV 池扩大 **`+35.9%`**：
- **SM90 EP8 MXFP4 MegaMoE**: `flashinfer_fp4_moe.py` + `flashinfer_gin.py` + `h100_ep8_mxfp4.json`（经 21-tactic Prefill `T=4096` 与 28-tactic 高并发 Decode `T=160..256` 全局扫描验证，确认 `N32` 在真实路由均衡度下全局最优）；
- **`LIGHTLLM_DSV4_FP8_WO_A=1`**: 原生 FP8-B128 分组 `wo_a`，节省 `1.44 GiB/GPU` 显存并降低 `-0.25 ms/round`；
- **`LIGHTLLM_MHC_ASYNC_PROJ=1` & `LIGHTLLM_DSV41_INDEXER_DENSE_GROUPED=1` & `VerifyWorkspace`**: 4 层 Indexer 共享 VerifyWorkspace，减少碎片与掩码开销；
- **采样与规划加速**: Triton 单遍 Gumbel-Max / FlashInfer softmax / 仅活跃请求 XGrammar、`LIGHTLLM_BF16_LOGITS=1`（`-0.126 ms/round`，`max_diff=0.0`，`-100 MiB/GPU`）、`LIGHTLLM_DSPARK_COST_SMOOTH=1`（偏斜场景 OTPS `+14.9%`）。

### 2. `r05` 4K Chunked Prefill 优化与 SM90 Roofline 验证
单台 8×H100 Prefill 在 `8×128K` 实测达到 **`141.6K tok/s`（`8.50M tok/min`）**，`16×32K` 实测 **`158.2K tok/s`（`9.49M tok/min`）**：
- **`LIGHTLLM_ENGRAM_PREFILL_PREFETCH=1`**: 8-CTA multi-warp UVA 异步预取（提前 2 层触发），隐藏 **`84.9%`** PCIe 访存停顿（`-8.27 ms/chunk`，L14 隐藏 `99.2%`）；
- **`LIGHTLLM_MHC_PREFILL_FUSE=1`**: mHC Prefill 融合（`-1.93 ms/chunk`）；
- **`LIGHTLLM_DSV41_INDEXER_PREFILL_OPT=1`**: 均衡 `[2048, 2048]` 分块 + 自适应两阶段 BlockMax；
- **SM90 Roofline 剖析（`128K` 纯 `T=4096` chunk，总墙钟 `191.42 ms`，GPU active `187.75 ms` = `98.1%`）**：
  - `MegaMoE 40L`：`106.67 ms`（**`56.8%`**）
  - `Dense FP8 GEMMs`：`27.32 ms`（**`14.6%`**）
  - `FlashMLA_Sparse`：`23.89 ms`（**`12.7%`**）
  - `mHC`：`9.61 ms`（`5.1%`） / `Indexer 8L`：`9.13 ms`（`4.9%`） / `FP8 Quant`：`5.34 ms`（`2.8%`） / `Engram 暴露`：`2.91 ms`（`1.6%`） / 其余：`2.90 ms`（`1.5%`）
  - 前三项硬件算子合计占 **`84.1%`**，已贴近 SM90 物理上限（无 `>=5%` 无损单核收益残留）。

### 3. 集群稳定性与 API 协议关键修复
- **多模态 `429` 死锁根治**: 12-24 真实流量含 `18%–29%` 多模态请求（单请求最高 `168` 张图），打爆默认 `--cache_capacity 200 --embed_cache_storage_size 4`；在 P 与 M0 放开至 **`--cache_capacity 4096 --embed_cache_storage_size 64`** 后，稳态 `429` 归零；
- **长上下文缓存与 OOM 护栏**: `LIGHTLLM_CLUSTER_L2_MAX_PAGES=64`（512K 前缀跨机共享，单轮最高导入 `2.71 亿 tokens` 且 `0 at_cap`）、`CPU_CACHE_SIZE=768`、`PREFILL_MEM_FRACTION=0.82` + `LIGHTLLM_PD_ADAPTIVE_STAGE=1`，以及 `cleanup_node.sh` 清理遗留 SysV 共享内存段（防 `516 GiB` 宿主内存泄漏）；
- **合入 `support_ds4_v41` 6 项稳定性修复 (`681432a61..dff510b03`)**: `120s` keep-alive、HAProxy `12/16` 就绪隔离、`node_gloo_group` 分片 warmup、FlashInfer sampling & V4 checkpoint SHM warmup；
- **修复 `api_models.py` 丢弃 `"thinking": {"type": "disabled"}` 协议 Bug**: `da4331f2` 中 `28.3%` 单轮请求（含 `100%` 的 `393,216`-token 死循环请求）显式传入顶层 `"thinking": {"type": "disabled"}`，原 `ChatCompletionRequest` 未声明该字段导致 Pydantic 静默丢弃并强制开启高思考模式触发贪心死循环。补齐 `thinking: Optional[Union[bool, Dict[str, Any]]]` 映射后（含 7 项单元测试 `unit_tests/server/test_api_models_thinking.py`），Decode `429` 由 **`6,179 → 4`（`-99.94%`）**，输出分布与线上生产日志对齐（`1.15×` 输出均值，`51.4%` vs `49.6%` reasoning 占比）。

---

## 二、数据集 `2d8cf33b`（12-24 去单 turn）60 分钟 `2P1D` 官方认证

- **数据集**: `replay_cn-sh-01b_aoss_nova_sh01b_sensenova-6.9-flash_2026-12-24_1500-1600_multi_prefix_2plus.jsonl`（`2d8cf33b-9032-4227-a4a6-44b73dc53617`，`100%` session sample，`session_seed=w75jN`，`isolate_cache_prefix=true`）
- **集群拓扑**: **`2P1D`**（3 台 8×H100：`P0+M0`, `P1`, `D0`，`PREFILL_MEM_FRACTION=0.82`，`r05` + `cykj4s-4k-ack`）
- **稳定性**: 连续 3 轮 60 分钟正式回放（累计 **`334,000+` 请求**）**`0` OOM、`0` HTTP `500`、`0` 内存漂移**

| 倍率 | 正式 60m 报告 | **`30–60m` 稳态单机 TPM (`÷3`)** | 相对 4P2D FP8 基线 (`18.51M/node`) | `30–60m` 总 TPM / **单机峰值** | `30–60m` 成功率 / `429` | **`30–60m` TTFT P50 / OTPS P50** | `30–60m` Cache Hit | `0–60m` 全程单机 TPM (`成功率`, `TTFT`, `OTPS`) | 双 SLA |
|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`0.55×`** | [0ecddece](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=0ecddece-dc85-463e-bd1a-1bd8faa2e854) | **`62.43M`** | `3.37×` | `187.28M` / `80.92M` | **`100.00%`** / `0` | **`1.214s`** / **`116.66`** *(P90 TTFT `2.53s`)* | `94.68%` | `60.85M` (`99.15%`, `1.391s`, `118.65`) | **PASS** |
| **`0.70×`** *(高可靠甜点)* | [f4a098c4](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=f4a098c4-a9ca-450b-a763-43ddf1c76e52) | **`82.21M`** | `4.44×` | `246.64M` / `93.59M` | **`99.74%`** / `0` | **`1.895s`** / **`110.94`** *(P90s OTPS `80.07`)* | `95.24%` | `72.77M` (`97.17%`, `2.063s`, `114.20`) | **PASS** |
| **`0.80×`** *(极限收敛冠军)* | [2c79eb66](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=2c79eb66-145f-40d3-84f9-b5339b8143cf) | **`87.34M`** | **`4.72×`** | **`262.02M`** / **`96.29M`** | **`99.64%`** / `0` | **`2.059s`** / **`108.70`** | **`95.64%`** | **`74.78M`** (`94.96%`, `2.371s`, `112.40`) | **PASS** |

- **边际拐点实证**: 从 `0.70× → 0.80×`（`+14.3%` 发压），全程 TPM 仅增 `+2.8%`（`72.77 → 74.78M/node`），稳态增 `+6.2%`（`82.21 → 87.34M/node`），而 `0–15m` 冷启 `429` 从 `1,732` 升至 `3,098`、`15–30m` TTFT P50 抵近 `2.953s`；`0.80×` 为 `2P1D` 极限收敛点，`0.70×` 为高可靠甜点。
- **参考 FP8 基线**: `4p2d-v4.1-1M-b128` `cykj4s-4k-ack`（[fe1c2bf9](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=fe1c2bf9-b2c0-4a55-8c16-a2395fc0cb75)，`4fc5fcae` `0.7×` 6 机 `111.07M / 6 = 18.51M/node`，注：数据集不同，仅供历史横向参考）。

---

## 三、数据集 `da4331f2`（12-24 含单 turn 全量）`2P1D` → `3P1D` 压测与瓶颈诊断

- **数据集**: `replay_cn-sh-01b_aoss_nova_sh01b_sensenova-6.9-flash_2026-12-24_1500-1600.jsonl`（`da4331f2-0d10-4df7-be7d-3527f6609768`，`196,490` 条 `openai_chat_completion`，`56,846` sessions，`avg_turns=3.46`）
- **1.0× 负载对比 (`30–60m`)**: 相比 `2d8cf33b`，Total TPM `405.78M`（`1.25×`）、会话内理想 Uncached `60.10M`（`2.47×`，经跨会话 Radix 缓存实测降至 `~38–40M` / `~90.4%` 命中）、Output `3.09M`（`1.87×`，且单轮 `turn_index=0` 贡献 `37.2%` 输出、`ct P99 = 32,768`）。

### 1. 摸底与 60 分钟正式对比（`100%` sample，`w75jN`，`isolate_cache_prefix=true`）

| 阶段 / 配置 | 报告 | 窗口 | 成功率 (`429` P/D) | **TTFT P50 / P90 (s)** | **OTPS P50 (D0 服务端)** | 总 TPM / **单机 TPM** | Unc/P | Out/D (CSV / D0 Gross) | Cache% | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2P1D 0.55×` (15m, 修复前) | [eaa976ff](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=eaa976ff-baf7-42a2-a72e-0d670b1f77e0) | `10–15m` | `85.9%` (`915`/0) | `4.737 / 21.74` | `80.70` (`~84`) | `110.59M / 36.86M` | `6.82M` | `1.475M / ~2.08M` | `87.51%` | 2P 过载 |
| `2P1D 0.40×` (15m, 修复前) | [78fb0b12](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=78fb0b12-8c20-49ff-a135-1d24575e142a) | `10–15m` | `90.6%` (`556`/0) | `4.348 / 20.33` | `88.57` | `117.34M / 39.11M` | `6.89M` | `1.484M / ~1.98M` | `88.11%` | 2P 仍满载 → 扩 3P1D |
| `3P1D 0.55×` (15m, 修复前) | [6c01c24d](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=6c01c24d-257c-407b-93f6-4301dc03f8f6) | `10–15m` | `99.5%` (`0`/0) | `1.961 / 6.53` | `81.10` (`~86`) | `187.79M / 46.95M` | `7.62M` | `1.579M / 1.99M` | `87.72%` | 15m 双 SLA PASS |
| `3P1D 0.60×` (15m, 修复前) | [396d5651](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=396d5651-462e-45e2-acbb-4c37c49b6345) | `10–15m` | `99.5%` (`0`/0) | `1.856 / 5.07` | `80.60` (`86.4–89.5`) | `184.98M / 46.25M` | `7.53M` | `1.536M / 2.14M` | `87.69%` | 暴露 Locust 瓶颈 |
| `3P1D 0.55×` (60m, **修复前**) | [aa80eba2](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=aa80eba2-9f4b-4303-8724-c2f6398a334d) | `30–60m` | `82.5%` (0/**`6,179`**) | `5.360 / 19.22` | `76.80` (`~88`) | `123.88M / 30.97M` | `3.89M` | `1.771M / 2.40M` | `90.44%` | `393K` 死循环撑爆 D0 |
| **`3P1D 0.55×`** (60m, **修复后**) | [b65e34fa](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=b65e34fa-8e63-47aa-a601-fd2974eff3e6) | `0–60m` | **`98.6%`** (`717`/`4`) | **`1.883 / 8.05`** | **`84.79`** | **`174.27M / 43.57M`** | `6.56M` | `1.597M / ~1.91M` | `88.61%` | **全程 PASS** *(峰值 `57.34M/node`)* |
| `3P1D 0.55×` (60m, 修复后) | [b65e34fa](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=b65e34fa-8e63-47aa-a601-fd2974eff3e6) | `30–60m` | **`99.8%`** (`0`/`4`) | **`1.869 / 5.47`** | `79.20` (**`88.7`**) | `171.16M / 42.79M` | `5.52M` | `1.673M / 2.12M` | `90.24%` | Locust 卡 `0.435×` |
| **`3P1D 0.47×`** (60m, **修复后**) | [34905abd](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=34905abd-93de-4020-8d2b-fad1eaa3d553) | `0–60m` | **`99.28%`** (`201`/`0`) | **`1.732 / 5.86`** | **`86.18`** | **`173.45M / 43.36M`** | `6.48M` | `1.606M / ~1.91M` | `88.69%` | **全程 PASS** (`0` D0 429) |
| `3P1D 0.47×` (60m, 修复后) | [34905abd](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=34905abd-93de-4020-8d2b-fad1eaa3d553) | `30–60m` | **`99.84%`** (`0`/`0`) | **`1.699 / 4.27`** | `79.89` (**`91.0`**) | `171.69M / 42.92M` | `5.43M` | `1.716M / 2.07M` | `90.42%` | 有效成功率 `100%`；Locust 卡 `0.428×` |

- **验证边界与当前瓶颈**: `b65e34fa` 与 `34905abd` 在 `3P1D`（4 节点，累计 `285K+` 请求 `0` OOM / `0` 5xx）上均证明 **`P` 节点（`5.43M/P`，`TTFT 1.70s`）与 `D0` 服务端（`est_OTPS = 91.0 tok/s`）均有显著余量**，唯一卡点为 `llm-bench`（`10.119.31.145`，112 核主机）默认以**单进程单核 Locust**解析 `~35K` SSE chunks/sec，导致 `30–60m` 有效发压被锁死在 `~0.428×` 且客户端 OTPS 被拖低 `-11.1 tok/s`。正在解除压测端 Locust 瓶颈后补跑无 drift 正式 60 分钟认证并追加更新。

---

## 四、Damocles 前沿编码 Agent 精度评测（H100 MXFP4 `r05` `1P1D` vs 官方 FP8）

- **被测集群**: 独立 `1P1D`（2 台 8×H100，`r05` MXFP4），通过 `H100-msw:10066` 30× 比特无损 SSE 合并代理暴露至 Damocles（根治跨网 15–20% 丢包导致的 `nl2repo` `IncompleteRead`）

| Benchmark | 官方 FP8 基线 ([65a875ff](http://10.210.9.14:54337/batches/65a875ff734a4c81af96dae493758939)) | **H100 MXFP4 `r05` (`1P1D`)** | 精度差值 | 生成速度 (`tok/s`) | 评测批次 |
| :--- | ---: | ---: | :---: | ---: | :--- |
| **`terminal-bench-2.1` (89 题)** | `76.40% ± 4.53%` | **`76.40% ± 4.53%`** (`89/89`) | **`0.00%`** | `55.1 → 85.1` (**`1.54×`**) | [f06b4cbc](http://10.210.9.14:54337/batches/f06b4cbc86844bc1850b96fa61168b65) |
| **`deepswe` (113 题)** | `71.68%` (`95.92%` diag) | **`71.68%`** (`113/113`, `99.54%` diag) | **`0.00%`** | `19.4 → 48.9` (**`2.52×`**) | [f06b4cbc](http://10.210.9.14:54337/batches/f06b4cbc86844bc1850b96fa61168b65) |
| **`nl2repo` (104 题)** | `67.25%` | **`68.83%`** (`104/104`, `0` gen/transport err) | **`+1.58%`** | `18.1 → 66.2` (**`3.66×`**) | [8fbdbecb](http://10.210.9.14:54337/batches/8fbdbecb7b87479f8b929c38b76c05a7) |
| **三项均值** | **`71.78%`** | **`72.30%`** | **`+0.53%`** | **`1.54× – 3.66×`** | — |

---

## 五、关键调研与负结论留档（排除项）

1. **PR #1978 NVFP4 KV Cache（Hopper 实测淘汰）**: 在 `H200-34`（SM90，`sgl_kernel==0.4.5`，V4.1 真实 shape `H=64, D=512, SWA=128, topK=512`）实测，PR #1978 的 `packed_sparse_attention`（Triton 解包至 HBM BF16 + `FA3 only_qv`）全面慢于现有 `FlashMLA FP8 Sparse` **`8.70× – 29.22×`**（Decode SWA `22.2 → 395.0 us` `17.80×`；Decode Sparse `K=112` `43.5 → 508.5 us` `11.69×`；Decode Sparse `K=192` `84.5 → 734.9 us` `8.70×`；Prefill CED-tail `44.8 → 496.1 us` `11.07×`；Prefill SWA `T=4096` `399.1 → 11,662.5 us` `29.22×`；Prefill Sparse `T=4096` `1,275.4 → 15,142.8 us` `11.87×`），且 V4.1 单 token 总槽位仅省 `-28.3%`（`1,800 → 1,290 B/tok`），Hopper 上不合入。
2. **Prefill Chunk `8192` vs `4096` A/B（保持 `4096`）**: 实测 `8192` 需额外 `+1.71 GiB/GPU` MegaMoE 工作空间（砍掉 `-22.6%` KV 池），使 `16×32K` TTFT P50 劣化 `+23.5%`（`2.533s → 3.129s`，破 3s SLA）、缓存续写慢 `-3.7%`，仅换来 `8×128K` `+6.6%` 吞吐，综合为负收益。
3. **单节点混部 `--run_mode normal`（排除）**: 实测 `397f6ff6` 仅 `OTPS 0.36 tok/s`、`TTFT 82.2s`，1M 长上下文下 PD 分离为硬性前提。
4. **单台 `D0` Decode 物理饱和拐点标定**: 85.3K 上下文纯 Decode 扫压证实 **`48–50 reqs/rk` (`B=384–400`)** 为精确物理拐点（`48 → 54 reqs/rk` 总吞吐仅 `+0.2%` 而单用户 OTPS 掉 `-12.5%`）；真实 `da4331f2` (`acc=3.28`) 下单台 `D0` 稳态上限为 `~1.85–1.95M/min`（`OTPS >= 85`）至 `~2.00–2.08M/min`（`OTPS >= 80`）。
