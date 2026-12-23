# Review Skills

仓库根目录下的自动化 AI Code Review 规范技能集合。目录结构与仓库现有 `skills/` 及通用 Agent Skill 规范保持一致，每个子目录是一个独立的 skill 包（包含 `SKILL.md` 和按需加载的 `references/`）。

## 目录结构

```text
review_skills/
├── README.md
└── ai-code-review/
    ├── SKILL.md                           # 核心入口：审查流程
    └── references/
        ├── bug-ignore-rules.md            # Step 3 Bug 忽略规则
        ├── code-detail-rules.md           # Step 4 代码实现细节规则（源自 .cursor/rules）
        └── simplification-rules.md        # Step 2 代码简化规则
```

## 使用方式

### 1. 交互式 AI Agent 审查

直接让 Agent 读取并按 `review_skills/ai-code-review/SKILL.md` 审查当前改动、指定 commit 或分支对比：

- 审查工作区改动：`按 review_skills/ai-code-review/SKILL.md 审查当前未提交改动`
- 审查分支/PR 差异：`按 review_skills/ai-code-review/SKILL.md 审查 main..HEAD`
- 审查单个 commit：`按 review_skills/ai-code-review/SKILL.md 审查 commit <sha>`
- 非交互 / CI 带开关直接调用（跳过启动前追问）：`按 review_skills/ai-code-review/SKILL.md 审查 main..HEAD；自动修改代码=否；模型最终测试=否`

### 2. 自动发现（可选）

本目录放在仓库根目录 `review_skills/`，默认不改动任何工具的隐藏配置目录。若希望 Antigravity 等工具自动发现并按需激活该 skill，可在项目本地的 `.agents/skills.json` 中显式注册 `review_skills/ai-code-review`。

## 扩展约定

后续如需拆分专项审查技能（如 `kernel-review`、`pd-review`、`api-review`），可在本目录下新增同名子目录并遵循：

1. 每个 skill 必含 `SKILL.md`（带 `name` 与 `description` YAML frontmatter）。
2. 大段领域规则放进 `references/` 并从 `SKILL.md` 相对链接，遵循渐进式披露。
