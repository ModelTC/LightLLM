# LightLLM 技能

[English](README.md) | 简体中文

在仓库里用 `$技能名` 指定任务，也可以直接打开下表中的中文入口。命令从仓库根目录执行。每个技能只用 `SKILL.md` 作为自动发现入口，`SKILL_ZH.md` 提供中文版。

| 任务 | 入口 | 调用示例 |
| --- | --- | --- |
| 写代码、修改推理后端或服务 | [contribute-code](skills/contribute-code/SKILL_ZH.md) | `$contribute-code 为新 attention backend 补充 decode 实现` |
| 审查 PR、提交、分支或工作区 | [ai-code-review](skills/ai-code-review/SKILL_ZH.md) | `$ai-code-review 审查 origin/main...HEAD，只读，跳过模型测试` |
| 模型精度、缓存与分离部署回归 | [inference-tests](skills/inference-tests/SKILL_ZH.md) | `$inference-tests 验证 Qwen3.5-0.8B 的暂停恢复` |
| 采集推理性能数据 | [lightllm-profiler-control](skills/lightllm-profiler-control/SKILL_ZH.md) | `$lightllm-profiler-control 在预热后采集一批请求的 PyTorch trace` |

## 代码审查

[六步审查流程](skills/ai-code-review/SKILL_ZH.md) 包含报告模板和自检清单。Step 2 查阅[代码简化规则](skills/ai-code-review/references/simplification-rules_zh.md)，Step 3 查阅 [Bug 忽略规则](skills/ai-code-review/references/bug-ignore-rules_zh.md)，Step 4 查阅[代码实现细节规则](skills/ai-code-review/references/code-detail-rules_zh.md)。

- 工作区改动　`$ai-code-review 审查当前未提交改动`
- 分支或 PR　`$ai-code-review 审查 main..HEAD`
- 单个提交　`$ai-code-review 审查 commit <sha>`
- 非交互或 CI　`$ai-code-review 审查 main..HEAD，自动修改代码=否，模型最终测试=否`

需要显式指定路径时，可让工具读取 `.agents/skills/ai-code-review/SKILL_ZH.md`。非交互运行时同时指定两个开关。

## 维护约定

同步更新中英文文档。大段规则和模型场景放进 `references/`，从对应技能用相对路径链接。两种语言共用 `scripts/` 中的脚本。

新增独立任务（如 `kernel-review`、`pd-review`、`api-review`）时创建 `skills/<name>/SKILL.md` 和 `SKILL_ZH.md`。目录名与 YAML 中的 `name` 一致，`description` 说明适用场景。
