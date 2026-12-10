# 256K · 2P2D · DeepSeek-V4.1-Flash-1017-FP8

这套服务需要四台各有 8 张 H100 的节点。两台组成一个 16-rank 的 Prefill 组，两台组成一个 16-rank 的 Decode 组。PD master 与 P0 同机。客户端访问 P0 的 60011 端口。

| 节点 | 运行进程 | 组内 node rank | 服务端口 |
| --- | --- | --- | --- |
| P0 | PD master 和 Prefill | P rank 0 | 60011、8019 |
| P1 | Prefill | P rank 1 | 8019 |
| D0 | Decode | D rank 0 | 8121 |
| D1 | Decode | D rank 1 | 8121 |

## 默认启动配置（对应 2026-12-08 09:25 的 1000 VU 实测）

[LLM Bench 原生报告（北京时间 12 月 8 日 09:25）](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=23fcb40f-4da2-42ed-a888-96e51005029a) 使用 `ded6f2888`、256K 2P2D 和 `last_chunk`。发压机实际 VU 上限为 1000，会话采样 80%，seed 为 `6XzQ8`，1× 回放 30 分钟，未添加跨轮随机前缀。总 TPM 为 **8,687.73 万/分钟**，TTFT P50/P90 为 **6.90/18.22 秒**，OTPS P50/P90 为 **84.99/49.59 tok/s**。

本目录沿用实测服务参数，四台地址和本地运行、磁盘缓存目录按当前集群填写。原报告使用另一组机器，Master 地址为 `10.119.18.206:60011`。

| 角色 | 节点 IP | 关键配置 |
| --- | --- | --- |
| PD Master | `10.119.26.73` | 4 个 HTTP worker，每个最多 512 个活跃请求，合计 2048 |
| P0 / P1 | `10.119.26.73` / `10.119.26.69` | 每节点 512 个请求槽，`mem_fraction=0.75` |
| D0 / D1 | `10.119.26.58` / `10.119.26.66` | 每节点 768 个请求槽，`mem_fraction=0.75`，batch token 上限 1024，graph batch 上限 96 |

三端均使用 `last_chunk` 和 262144 上下文。P、D 使用 DeepEP V2、NIXL 和 DSpark 固定 4 步。P 使用 `hrrn_resume`、8192-token chunk、512 GiB CPU 前缀缓存和 5120 GiB 磁盘前缀缓存，开启跨 DP 获取与 `cache_aware` 路由。

实测使用原版 Master，无普通与低补算 prefill 分组限额。服务端 2048 个活跃名额和 LLM Bench 的 1000 VU 上限分别配置。Master 收到节点 busy 后的重试窗口为 120 秒。

## 对应报告和其他回放对照

第一行对应本目录的默认启动配置。后续各行是另一组机器上的历史实验；其中 4096 VU 的 8-worker 分组实验使用了 `b8ccbfcc4`。复查当时的启动脚本可查看 `940528afc`。

各行使用同一数据集、会话 seed `6XzQ8`、1× 和 30 分钟统计窗口。**总 TPM = 成功请求的输入与输出 token 总和 ÷ 30**，含命中的输入 token。TTFT 单位为秒，OTPS 单位为 token/s，分位数沿用平台字段。失败数不包含截止时仍在途的请求。点回放名称可打开 LLM Bench 原生报告。

| 回放 | VU 上限 | 采样 | 总 TPM（万/分钟） | TTFT P50 / P90（秒） | OTPS P50 / P90 | 成功 | 失败 | 截止在途 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [本目录对应实测（12/08 09:25，原机器）](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=23fcb40f-4da2-42ed-a888-96e51005029a) | 1000 | 80% | 8,687.73 | 6.90 / 18.22 | 84.99 / 49.59 | 50,785 | 169 | 998 |
| [同组机器 1000 对照（调整前）](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=ca774f12-f270-41bd-8a49-4d3a275d64dd) | 1000 | 80% | 7,741.21 | 9.01 / 28.10 | 99.03 / 54.94 | 45,503 | 287 | 1,000 |
| [P/D 1024 槽，调整前](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=f1c78830-7861-4327-9b26-d2b9d3605733) | 4096 | 60% | 6,042.24 | 26.03 / 74.84 | 117.92 / 57.60 | 44,101 | 899 | 2,016 |
| [4096 分组配置，8 workers × 48](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=b867f170-42e8-409c-a214-edd784e8d60b) | 4096 | 60% | 8,755.19 | 6.11 / 25.47 | 86.78 / 52.98 | 51,416 | 215 | 816 |
| [4096 分组配置复测，自动换前缀](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=5d33d2da-b6ed-4e36-911a-86c9e7dd3f5a) | 4096 | 60% | 8,697.50 | 6.14 / 26.03 | 87.15 / 52.96 | 51,337 | 213 | 835 |
| [P/D 1024 槽，调整前](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=8119b7db-0bd4-4af1-bb09-bfce53a2b1c4) | 4096 | 80% | 4,375.02 | 34.76 / 116.32 | 158.75 / 65.24 | 38,563 | 20,450 | 2,068 |
| [4 workers，已隔离路由前缀](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=1404d130-38ac-488f-8c0b-5ad967e84524) | 4096 | 80% | 7,255.84 | 38.41 / 76.37 | 89.70 / 49.15 | 54,533 | 754 | 3,857 |
| [4096 分组配置，8 workers × 48](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=cdd44a46-90b7-4e28-a489-b2970a16c2db) | 4096 | 80% | 8,728.40 | 7.01 / 35.69 | 79.73 / 48.12 | 57,641 | 1,003 | 1,788 |
| [4096 分组配置复测](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=e7ccc648-2488-49bd-b7fc-e0d1ac2ecdc1) | 4096 | 80% | 8,399.48 | 7.58 / 34.44 | 81.00 / 48.02 | 58,240 | 1,199 | 2,299 |
| [普通 prefill 上限 56（已回撤）](http://10.9.66.47:5174/spaces/default/env/v41-256k-lastchunk-1207-validation/reports?region=ms-01-tech-cci&taskId=b6e11d2b-e707-4269-b6cf-9f53216887e8) | 4096 | 80% | 8,084.77 | 7.64 / 37.40 | 82.66 / 49.16 | 57,295 | 1,374 | 2,107 |

- **同为 4096、60% 采样**，4096 分组配置两次总 TPM 为 8,697.50～8,755.19 万，比调整前高约 44%～45%。TTFT P90 从 74.84 秒降至 25.47～26.03 秒。这个收益涵盖整套配置调整。
- **对齐到 80% 采样**，4096 分组配置两轮分别比历史 1000 VU 的总 TPM 高 0.47%、低 3.32%，TTFT P90 均高于历史的 18.22 秒。两轮总 TPM 均超过同组机器调整前的 1000 VU。历史与当前的机器、配置及起始缓存状态有差异，60% 和 80% 的请求集合也不同，因此不能把差值都归因于 VU 上限。
- 80% 下把每个 worker 的普通 prefill 上限从 48 提到 56 后，总 TPM 降到 8,084.77 万，TTFT P90 升到 37.40 秒，当时的 4096 分组实验选用 48。
- 在已安装回放前缀功能的 LLM Bench 发压机上，同服务换轮可设 `clear_cache_before_run=false`、`replay.isolate_cache_prefix=true` 和 `replay.cache_prefix_pad_chars="auto"`。轮内共享前缀，换轮自动更换，无需因回放而重启服务或删除磁盘缓存。此设置不释放已有缓存空间。

## 11 月历史配置与早期实验

如需取回旧启动脚本，可在本仓库用 `git show ec15f62bd:2p2d-v4.1-256K-b128/launch_prefill.sh` 查看，对应版本的其余文件也在同一目录。

11 月 23 日归档配置对应下述 256K 报告。P0（兼 master）、P1、D0、D1 的地址分别为 `10.119.21.142`、`10.119.29.200`、`10.119.20.61`、`10.119.20.128`。三端上下文均为 262144，P/D 使用 DSpark 固定 4 步、DeepEP V2 和 NIXL。P 使用 HRRN resume、8192-token chunk。D 使用 FlashInfer 采样、768 个请求槽、1024 batch tokens、最大 graph batch 96，P/D 的显存比例均为 0.75。按该报告保留旧版 KV 分配时机，不传 `last_chunk`，也不启用动态验证。该回放为 80%、seed `6XzQ8`、30 分钟，P50 OTPS 为 61.2 tok/s。[256K 2P2D 基线报告](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=dbb0f907-01e5-438a-a8a4-2ca10f388ec7)

复现旧报告需同时使用对应的归档 D 源码，其中包含提前提交下一轮 target、FlashMLA planner 等优化。H200-34 上的运行清单位于 `/mnt/vqa/wanzihao/v41-1017-fp8-1x32-20261112/humming/b128-optimization-20261119/expert-routing-diagnosis-20261121/dspark4-fixed-flashinfer-reset-p-20261123/source-manifest.json`。

### 旧版本的分配时机对照

在当时的代码版本下，这份 Flash-Lite 回放使用提前分配 D 端 KV 的结果更好。在同一版 `e3c4fd173`、同四台机器、DSpark 固定 4 步下，只切换 KV 分配时机。两轮均使用 80% 数据、seed `6XzQ8`、1× 回放速率、1000 VU，统计前 30 分钟内成功完成的请求。

| 256K 2P2D | 总 TPM（输入＋输出） | 输出 TPM | 完成请求数 | TTFT P90 | OTPS P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `early` | 80,595,217 | 1,523,080 | 46,835 | 15.72 s | 48.18 tok/s |
| `last_chunk` | 56,472,194 | 1,127,545 | 32,937 | 55.79 s | 85.97 tok/s |

等到最后一个 prefill chunk 再分配 D 端 KV，**总 TPM 下降 29.9%，输出 TPM 下降 26.0%**。虽然单请求 OTPS P50 上升，同一时间内成功完成的请求减少了 29.7%。表中 TPM 按成功请求的 token 总数除以 30 分钟计算。H200-34 上两轮的原始记录分别位于 `/mnt/vqa/wanzihao/v41-1017-fp8-1x32-20261112/20261126-2p2d-e3c4fd173-256k-lastchunk/aligned-original/result.json` 和 `../ab-only-lastchunk/result.json`（相对前一文件所在目录）。

1M 报告采用 4P2D、SenseNova Chat 和 `last_chunk`，拓扑、数据集和回放速率都与上表不同。复现时使用各自目录的配置。[1M 4P2D 报告](http://10.9.66.47:5174/spaces/default/env/v41-58e80-msw/reports?region=ms-01-tech-cci&taskId=8c8a4f2f-cc59-474c-85ab-d38e6b767857)

## 1. 准备机器、模型和运行环境

- 配置四个 SSH 别名 `v41-p0`、`v41-p1`、`v41-d0`、`v41-d1`，分别指向四台实际运行服务的环境。可在 SSH 配置里指定用户、端口和跳板。另记下四台服务网卡的内网 IP，供节点相互连接。
- 四台使用相同的已验证 V4.1 H100 运行环境。launcher 调用 `/opt/conda/bin/python`，依赖包括匹配的 CUDA、NCCL、NVSHMEM、DeepEP V2、DeepGEMM、NIXL、Humming、FlashInfer 和 P 的 `light_mem`。如已验证环境另有 `deps/` 覆盖包，也要按相同版本部署到相应节点。模型权重和源码归档需要单独准备。
- 在四台的相同绝对路径挂载转换好的 **1017-FP8 b128** checkpoint，主模型和 DSpark 草稿均从该目录读取。保留 tokenizer、encoding、视觉配置和完整权重分片。
- 四台之间需具备可用的 NCCL、DeepEP 和 NIXL 网络。除表中 HTTP 端口外，P 组用 28793、D 组用 28901 建组；PD master 的多个 HTTP worker 还会发布各自的连接端口。容器网络须能让对端直连这些地址。
- 每台 P 的 CPU KV 配额是 **512 GiB**，另需给模型加载、Engram、进程和系统留内存。每台 P 的磁盘缓存配额是 **5120 GiB**。将 `--disk_cache_dir` 放在有足够可用空间的本地盘；新部署使用独立、可写的缓存目录。

## 2. 在控制机准备一份部署副本

当前四台节点共用相同的运行目录布局。每台的 `$RUN_DIR/source` 放实测版本的 LightLLM，`$RUN_DIR/deps` 放对应的依赖。P0 上的 Master 和 P0 的 Prefill 共用这份源码。H200-34 保留了实测源码工作树，可从以下位置导出到新部署的 `source/`。复现实测时请确认 `source/` 对应下方提交，`deps/` 与该运行环境匹配。

```bash
# 在 H200-34 上从实测提交导出。将压缩包分发至新节点后解压到 $RUN_DIR/source。
SRC=/mnt/vqa/wanzihao/v41-1017-fp8-1x32-20261112/20261207-v41-last-chunk-four/fixed-source
git -C "$SRC" archive --format=tar.gz --output=/tmp/lightllm-256k-ded6f2888.tar.gz ded6f2888
```

在控制机从本目录准备配置副本。

```bash
DEPLOY=$(mktemp -d)
cp config.txt launch_pd_master.sh launch_prefill.sh launch_decode.sh "$DEPLOY/"
```

编辑 **`$DEPLOY/config.txt`**。下表中的 P0、P1、D0、D1 都替换成服务内网 IP，SSH 别名只用于登录。

| 配置 | 新集群填写值 |
| --- | --- |
| `PD_MASTER_IP`、`PREFILL_NCCL_HOST` | P0 IP |
| `DECODE_NCCL_HOST` | D0 IP |
| `LIGHTLLM_FIXED_DECODE_HOSTS` | `D0_IP,D1_IP`，用逗号分隔 |
| `NO_PROXY` | 将旧四机 IP 替换成新四机 IP，保留 localhost、127.0.0.1 和原有代理例外 |
| `MODEL_DIR` | 四机均可读的 checkpoint 绝对路径；`MTP_DRAFT_MODEL_DIR` 继续引用它 |
| `RUN_DIR` | 当前四台均为 `/root/wz-2p2d-256k-ded6f288-4096-1209`。下文新集群示例统一使用 `/srv/lightllm-v41`，若照示例部署请同步修改此值 |
| `SOURCE_DIR`、`LOG_DIR` | 分别使用现有的 `$RUN_DIR/source`、`$RUN_DIR/service` |

在 **`$DEPLOY/launch_prefill.sh`** 中设置新机实际的 `--disk_cache_dir`。确认运行账号能写 `/srv/lightllm-v41`、缓存及编译目录。若使用可选的 HAProxy 入口，也要同步修改 `haproxy.cfg` 的后端地址。

## 3. 分发文件并做启动前检查

将各角色的源码及依赖放入上表配置的 `$RUN_DIR/source` 和 `$RUN_DIR/deps`。在新集群的控制机上分发配置和启动脚本。

```bash
cd "$DEPLOY"
for host in v41-p0 v41-p1 v41-d0 v41-d1; do
    ssh "$host" 'mkdir -p /srv/lightllm-v41/{launch,service}'
    scp config.txt launch_*.sh "$host:/srv/lightllm-v41/launch/"
done
```

在每台节点上运行下面的预检。P0/P1 设 `ROLE=prefill`，D0/D1 设 `ROLE=decode`。在 P 上还要对实际磁盘缓存挂载点执行 `df -h`。检查 GPU 没有旧服务占用、相关端口空闲、内存限额及剩余量足够；共享内存段先确认归属和 attachment。

```bash
set -euo pipefail
ROLE=prefill  # D0、D1 改为 decode
source /srv/lightllm-v41/launch/config.txt "$ROLE"
ulimit -Sn 1048576
nvidia-smi
ss -lnt
free -h
cat /proc/sysvipc/shm
if test -r /sys/fs/cgroup/memory.max; then
    cat /sys/fs/cgroup/memory.{current,max,events}
fi
/opt/conda/bin/python - "$ROLE" <<'PY'
import json, os, sys
from pathlib import Path
import lightllm, torch, deep_ep, deep_gemm
from nixl._api import nixl_agent

source = Path(os.environ["SOURCE_DIR"]).resolve()
assert Path(lightllm.__file__).resolve().parent.parent == source
assert torch.cuda.device_count() == 8 and callable(deep_ep.ElasticBuffer)
if sys.argv[1] == "prefill":
    import humming
    from light_mem import PyLocalCacheService
else:
    import flashinfer
    assert callable(flashinfer.sampling.top_k_top_p_sampling_from_probs)
model = Path(os.environ["MODEL_DIR"])
cfg = json.loads((model / "config.json").read_text())
text = cfg.get("text_config") or cfg
assert text["max_position_embeddings"] >= int(os.environ["MAX_REQ_TOTAL_LEN"])
assert text["dspark_block_size"] >= 5
index = json.loads((model / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
for name in [*shards, "tokenizer.json", "encoding/encoding.py"]:
    with (model / name).open("rb") as f:
        assert f.read(1), name
print("OK", source, model, len(shards), "shards")
PY
```

## 4. 先启动 master，再并发启动四个 P/D 节点

在控制机执行。先让 P0 的 master 提供 `/get_server_info`；完整的 `/health` 要等 P/D 都注册。各角色日志独立，路径在各自机器的 `/srv/lightllm-v41/service/`。

```bash
ssh v41-p0 'cd /srv/lightllm-v41 && (nohup setsid bash launch/launch_pd_master.sh </dev/null >service/master.log 2>&1 &)'
ssh v41-p0 'for i in {1..60}; do
    curl --noproxy "*" -fsS -m 2 http://127.0.0.1:60011/get_server_info >/dev/null && exit 0
    sleep 2
done
tail -n 40 /srv/lightllm-v41/service/master.log
exit 1'

pids=()
for spec in 'v41-p0 prefill 0' 'v41-p1 prefill 1' 'v41-d0 decode 0' 'v41-d1 decode 1'; do
    read -r host role rank <<< "$spec"
    ssh "$host" "cd /srv/lightllm-v41 && (nohup setsid bash launch/launch_${role}.sh $rank </dev/null >service/${role}${rank}.log 2>&1 &)" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
```

SSH 命令返回表示启动命令已发出。可以用 `ssh v41-d0 'tail -f /srv/lightllm-v41/service/decode0.log'` 看 D 的权重加载、autotune 和 CUDA Graph 预热；P0 对应 `prefill0.log`。若某个 rank 提前退出，先看该节点最早的错误和 cgroup 的 `oom_kill` 计数。

## 5. 验收节点和实际请求

在控制机检查四个本地 HTTP 服务，再看 master 的拓扑。预期各节点都返回 HTTP 200，master 的 `registered_prefill_nodes` 和 `registered_decode_nodes` 均为 2，`pd_nodes_ready`、`pd_nodes_healthy`、`inference_healthy` 均为 true。

```bash
for host in v41-p0 v41-p1; do ssh "$host" 'curl --noproxy "*" -fsS http://127.0.0.1:8019/health'; done
for host in v41-d0 v41-d1; do ssh "$host" 'curl --noproxy "*" -fsS http://127.0.0.1:8121/health'; done
ssh v41-p0 'curl --noproxy "*" -fsS http://127.0.0.1:60011/health'
```

在 P0 执行一次真实对话。确认返回了多个生成 token，并检查同一时间的 P/D 和 master 日志，确认 KV/state 交接与后续 decode 成功。若提供视觉服务，再用一个已知内容的小图片测试真实 `image_url` 请求；如另有对外代理，通过客户实际访问的地址重复验收。

```bash
curl --noproxy '*' -fsS --max-time 120 http://127.0.0.1:60011/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"DeepSeek-V4.1-Flash-FP8","messages":[{"role":"user","content":"请依次写出从一到十。"}],"max_tokens":64,"stream":false}'
```

交付前核对每台长期运行的 API、router、detokenizer 和 KV 传输进程。用 `ps -eo pid,ppid,args` 定位 PID，从 `/proc/<PID>/limits` 查看 `Max open files`（soft 应为 1048576），用 `ls /proc/<PID>/fd | wc -l` 查看当前使用数。若出现 HTTP 500、缺失 WRITE 任务、CUDA/NCCL/NIXL 错误或 OOM，保留本次日志并检查对应节点。
