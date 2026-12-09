# DeepSeek V4.1 deployments

## Serving SLA

Formal performance results for the Step927 H200 deployment are judged against [the serving SLA and optimization goal](SLA.md) and the formal workflow in [AGENTS.md](../../AGENTS.md).

## Current records

- [2026-12-09 Step927 H200 overnight PD certification record (`6P1D` / `5P1D` / `3P1D`, `5100c1da65`)](2026-12-09-6p1d-5100c1-overnight-cert.md) — formal overnight run record with `6P1D r30` (`0.5357%/GPU`, `3–30m` 8/8 `OFFICIAL_SLA_v2 = PASS`) and `6P1D r27` (`0.4821%/GPU`, dual `0–30m` + `3–30m` 8/8 `OFFICIAL_SLA_v2 = PASS`).
- [2026-12-08 Step927 H200 progress and run record](step927-h200-progress-20261208.md) — formal run record, runtime environment manifest checksums, multi-topology SLA v2 results, 4-engine 8xH200 comparison, cache-hit ceiling waterfall, and reproducible deployment/test commands.
- [Swarm experiment log](swarm-log.md) — chronological timestamped log of experiments, commits, reviews, and GPU utilization tracking.

## Run records

Save one Markdown file per formal deployment or test run in this directory. Start the record when selecting the source commit and update it with the actual commands and outcome.

```markdown
# <run name and date>

- Source branch: `upstream/deepseek41`
- Source commit: <full commit SHA>
- Image: <repository@sha256:digest or immutable local image ID>
- Image build command: `<exact command>`
- Deployment command: `<exact command, or N/A for a standalone test>`
- Test command: `<exact command, or N/A for a deployment-only run>`
- Configuration: <model/checkpoint, hardware and GPU assignment, config versions, and runtime inputs>
- Workload and expected outcome: <what the run checks>
- Result and errors: <observed outcome>
- Experiment record and artifacts: <paths to the exp record, logs, and outputs>
```

Use fenced code blocks for multiline commands. Capture the inputs needed to replay them and refer to credentials by environment variable name.
