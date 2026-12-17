# Step927 2P2D FP8 DeepGEMM DSML 泄漏防御发布记录

2026-12-17 上海时间。部署步骤见 [2p2d_1217.md](../../2p2d_1217.md)。构建和推送前均校验了 `upstream/deepseek41` 远端 SHA。和上一个 [286f3b8b7260](2026-12-15-step927-2p2d-toolcalls.md) 镜像相比，源码改动仅限于 4 个文件：`lightllm/server/function_call_parser.py`、`lightllm/server/reasoning_parser.py`、`lightllm/server/api_openai.py`、`unit_tests/server/test_empty_toolcall_args.py`。正式镜像完全基于 `git archive` 干净构建，未叠加任何本地源码或未提交修改。

| 项目 | 值 |
|---|---|
| 提交 | `c46c0f1bd4af40e7c10107d2721a90327618d2a4` |
| `git archive` SHA-256 | `815f5dbe9452b23016d4e58cb94f195b7ccfe63f60034d06b90b4a4f6fa7c585` |
| 依赖镜像 ID | `sha256:79d83d945a4d5b0d1e154f53bb9dc1ceea3d1b21cb8073b55ff4caa8a4ad5d6c` |
| 交付镜像 ID | `sha256:7dc2609a545045ded5e0f7b819d42744b2e2beab3fea57f4e1875802537b7d76` |
| 镜像（不可变 digest） | `registry.cn-sh-02.sensecore.cn/ccr-ams-public/crafted/lightllm@sha256:a2c9930674fae162510e02f387ac8a88b60a384b5cd9c3e8b499e2213c5f4245` |
| 同仓库 tag | `dsv41-h200-2p2d-ep8-fp8-deepgemm-20261217-c46c0f1bd4af` |

## 变更摘要

1. **有 `tools` 场景防漏检（`DeepSeekV41Detector` & `DeepSeekV4ReasoningDetector`）**：
   - 行首、非代码块内的普通 BPE `<｜DSML｜ calls>` 在紧跟已注册 `<｜DSML｜ invoke name="X">` 时自动提升为工具调用，同时保留正文/代码块/未知工具/合法参数体内的防误触保护。
   - 容错空格与标签变体（`<｜DSML｜calls>`、`<｜DSML｜  calls>`、`<｜DSML｜ tool_calls>`、可选 `string=` 属性），并在非流式路径复用流式 + EOS 兜底恢复。
   - `DeepSeekV4ReasoningDetector` 补充对 `<｜DSML｜calls>` 与 `<｜DSML｜ tool_calls>` 的思考退出识别。
2. **无 `tools` / `tool_choice="none"` 场景防 DSML 原文泄漏（`NoToolsDsmlLeakGuard`）**：
   - 在 Chat Completions、Responses API 与 Anthropic Messages API 的流式/非流式输出路径默认启用 `LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS=1`，拦截模型自发吐出的 `<｜DSML｜ ...>` 块并记录告警；若整条响应仅含被拦截的 DSML 块，返回中性兜底提示（可通过 `LIGHTLLM_NO_TOOLS_DSML_FALLBACK_TEXT` 配置）。
   - 经 8×H200 实机 A/B 验证，`<｜DSML｜ calls>` 分词为 `[30('<'), 128825('｜DSML｜'), 10699(' calls'), 32('>')]`，采样层封禁 `128825` 会在 `<` 已采样后把模型顶歪成残缺伪 XML（`<workspace_shell">`），因此 `LIGHTLLM_BAN_DSML_WITHOUT_TOOLS` 默认设为 `0`（仅保留为可选开关）。

## 实验与审计记录

实验目录：`/data6/exp_logs/dsv41-b128-dsml-261217`。每项记录的完整命令与输出位于对应 `runs/261217-<编号>*/meta.json` 和 `output.log`。

| 编号 | 验证内容与结果 |
|---|---|
| `171433` | `m33` 8×H200 真机 A 组（`BAN=1 + GUARD=1`）：验证出 `128825` 采样封禁会在 `<` 后顶歪生成 `<workspace_shell">` 伪 XML |
| `172151` | `m33` 8×H200 真机 B 组（`BAN=0 + GUARD=1`）：19/19 探针 0 失败（叠加 `/v1/messages` 流式/非流式共 21/21 PASS），服务端命中 12 条 `Suppressed raw DSML` 告警、0 ERROR/Traceback |
| `172639`、`172641` | 拉取并归档 `upstream/deepseek41` (`c46c0f1bd4af40e7c10107d2721a90327618d2a4`)，基于 `local/dsv41:deps-261215` 干净构建 83 层镜像（ID `7dc2609a5450`） |
| `172719` | 镜像内归档校验（2,523 个文件与 `source.tar.gz` 字节级一致）、0 个 LightLLM `.git`、15 组 2P2D 启动预览与 5 角色 `StartArgs` 解析全通过 |
| `172725` | 镜像内运行 9 个解析器/协议测试文件（只读挂载 pytest runner，无源码覆盖）：**192 passed, 0 failed** |
| `172734` | 镜像内验证 `LIGHTLLM_ENABLE_TOOL_NAME_CHECK` 默认 / `0` / `1` 三模式 `switch.py` 全部通过 |
| `172753` | 导出镜像 tar 扫描全部 83 层：LightLLM `.git` 数为 0，第三方依赖 `.git` 12 处与上版一致 |
| `174912` | 经直连 Registry v2 上传 3 个差异层（79/80/82）+ config + SchemaV2 manifest（绕开宿主机 `dockerd` 代理缺失 OSS `NO_PROXY` 导致的 TLS 超时），`docker buildx imagetools inspect` 回读校验远端 digest、config ID 与 83 层数全部精确匹配 |
