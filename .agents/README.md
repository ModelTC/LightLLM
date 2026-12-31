# LightLLM skills

English | [简体中文](README_zh.md)

Invoke a skill by name or follow an entry below. Run commands from the repository root. Each skill has one discovery entry, `SKILL.md`, and a Chinese edition, `SKILL_ZH.md`.

| Task | Entry point | Example |
| --- | --- | --- |
| Change inference or server code | [contribute-code](skills/contribute-code/SKILL.md) | `$contribute-code Add a decode implementation for this attention backend.` |
| Review a PR, commit, branch or local diff | [ai-code-review](skills/ai-code-review/SKILL.md) | `$ai-code-review Review origin/main...HEAD, read only, skip model tests.` |
| Verify accuracy, caching or disaggregated inference | [inference-tests](skills/inference-tests/SKILL.md) | `$inference-tests Check pause and resume on Qwen3.5-0.8B.` |
| Profile inference | [lightllm-profiler-control](skills/lightllm-profiler-control/SKILL.md) | `$lightllm-profiler-control Capture one batch with the PyTorch profiler after warmup.` |

## Code review

The [seven-step workflow](skills/ai-code-review/SKILL.md) includes a report template and a final checklist. Open the [simplification rules](skills/ai-code-review/references/simplification-rules.md) for Step 2, [bug ignore rules](skills/ai-code-review/references/bug-ignore-rules.md) for Step 3 and [implementation rules](skills/ai-code-review/references/code-detail-rules.md) for Step 4.

- Working tree — `$ai-code-review Review the uncommitted changes.`
- Branch or PR — `$ai-code-review Review main..HEAD.`
- One commit — `$ai-code-review Review commit <sha>.`
- Noninteractive or CI — `$ai-code-review Review main..HEAD. Automatic edits disabled. Final model tests disabled.`

If your tool requires an explicit skill path, use `.agents/skills/ai-code-review/SKILL.md`. Set both options in noninteractive runs.

## Maintaining the skills

Keep the English and Chinese files in sync. Put detailed guidance and model scenarios in `references/` and link them from the relevant skill. Share executable helpers in `scripts/` across both languages.

For a distinct workflow such as `kernel-review`, `pd-review` or `api-review`, create `skills/<name>/SKILL.md` and `SKILL_ZH.md`. Match the directory to the YAML `name` and describe when to use the skill in `description`.
