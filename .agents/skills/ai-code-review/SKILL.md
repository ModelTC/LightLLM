---
name: ai-code-review
description: >-
  Standardized 7-step automated AI code review workflow for the LightLLM repository.
  Use when asked to review a pull request, branch diff, commit, or local changes.
  Evaluate PR scope and value, propose or apply simpler designs, find P0/P1 bugs
  with ignore rules and real-environment checks, review incremental code details,
  review and optimize multi-hardware platform support, run 3 convergence passes
  and optional 200+ boundary tests on a real small model, and deliver a final
  Markdown report.
---

# LightLLM automated AI code review

English | [简体中文](SKILL_ZH.md)

Use this workflow for code reviews in the LightLLM repository.

## Confirm the review settings

Confirm both settings before starting. Honor any choices the user has already given without asking again.

1. **May the reviewer edit code automatically?** (`yes` / `no`)
   - **No, review only.** In Steps 2–5, describe simpler solutions, report `P0`/`P1` bugs, list violations in the diff and assess multi-hardware platform support. Leave the code unchanged.
   - **Yes, automatic edits.** Apply simpler designs in Step 2, fix confirmed `P0`/`P1` bugs in Step 3, correct incremental violations in Step 4 and optimize multi-hardware platform support in Step 5. **A Step 1 `REJECT` still forbids all edits.**
2. **Run final tests on a real model in Step 6.3?** (`yes` / `no`)
   - **Yes.** After the three passes in Step 6.1 converge and the required checks in Step 6.2 pass, run Step 6.3 on a real small model with 200+ boundary cases (plus the 5+ CLI-tool harness verification if the diff touches reasoning or tool parsers).
   - **No.** Skip Step 6.3. Still complete Step 6.1 and, **whenever the reviewer edited code**, the unit tests and basic checks in Step 6.2. Record “Final model tests disabled at the user's request” in Step 7.

If a choice is missing, wait for the user to confirm before changing code or starting a model service.

## Review workflow

### Step 1. Assess the scope and value of the PR

Before reading the implementation in detail, compare the PR title and description, commit messages and diff. Decide **whether the change is worth merging and whether its scope is clear**. Check both criteria below.

#### 1.1 Single responsibility

- **Rule.** One PR should fix **one problem**, add **one feature** or implement **one optimization**. Keep unrelated work separate.
- **Look for**
  - Feature work mixed with unrelated bug fixes or extensive reformatting, reordering or refactoring.
  - Edits to multiple subsystems with no direct causal link or a diff unrelated to the PR title and description.
  - Debug scripts, temporary logging, local experiments or unexplained incidental optimizations.
- **Allow related changes.** Tests, necessary adaptations to callers or interfaces and directly related updates to configuration, comments or documentation can all support the same goal.
- **Action.** For multiple independent goals, group the changes by purpose, give file paths and explain how to split them into independent PRs. For serious scope problems, issue `REJECT` and ask for separate submissions.

#### 1.2 System benefit and cost to architecture and readability

- **Rule.** Establish the measurable benefit to the system. **Reject an optimization with negligible system benefit when it also damages the architecture, introduces unnecessary complexity or reduces readability or maintainability.**
- **Evaluate**
  - **System impact.** Does the optimization address a real bottleneck or hot path? Look for end-to-end or representative benchmarks. Identify conclusions that rely only on isolated microbenchmarks or assumptions, such as saving microseconds on a cold path.
  - **Cost.** Look for implicit global state, dependencies across layers, bypassed abstractions, obscure workarounds, extensive duplication, special cases and ongoing maintenance.
  - **Trade-off.** Compare the magnitude and reach of the benefit with the damage to component boundaries and future maintenance. When the risk or complexity is high and benefits are tiny or unsupported, preserve the simpler design and reject the change.
- **Allow justified complexity.** Correctness, security and stability fixes or measured hot-path optimizations may need more code. Judge them by system behavior and evidence. Line count alone cannot justify rejection.
- **Evidence for rejection.** Explain which execution path changes and why its system benefit is negligible or unproven. Identify the affected architectural boundaries or readability problems with file paths and line numbers. For a real problem, describe a simpler, less invasive alternative or specify the missing benchmarks.

#### Step 1 decision

- **Proceed** when the PR has one clear purpose and demonstrated value or a reasonable cost to benefit ratio.
- **Reject or return for splitting (`REJECT`)** if the PR mixes substantially unrelated work or its minimal benefit comes at the cost of architecture and readability. **Go straight to Step 7. Skip Steps 2–6. Do not edit code even if automatic edits were allowed.** Give the decision, evidence and proposed split or alternative. Omit minor style comments. Flag any urgent risk of severe security issues or data corruption.

---

### Step 2. Examine the design and propose a simpler solution

After Step 1 passes, read the relevant functions, callers, callees and module boundaries to understand the change and its purpose. **Look for a simpler, more direct implementation**. Consult the [simplification rules](./references/simplification-rules.md) for matching cases. Consider all four dimensions.

- **Simplicity.** Could the change use fewer abstractions, redundant states, nested blocks, branches or layers of indirection?
- **Coupling.** Can the change affect fewer modules, clarify dependency direction or avoid coupling unrelated modules or layers?
- **Cohesion.** Does each piece of logic live in the function or module responsible for its state?
- **Readability.** Do control flow and names make the intent and boundaries clear at a glance?

#### Trade-offs

- **Allow modest duplication.** A small amount of repetition can be easier to understand than a general abstraction, layers of wrappers or indirect callbacks introduced solely to deduplicate.
- **Preserve correctness and contracts.** Retain functionality, boundary conditions, performance requirements and necessary safeguards.
- **Avoid forced changes.** If the design is already simple and clear and there is no clear improvement, say “The current solution is sufficiently simple.”

#### Deliverables and execution

When a simpler, clearer solution exists, follow the chosen review mode.

- **Review only (default).** Describe the full alternative, including
  1. The main redundancy, coupling or readability issues, with files and line numbers.
  2. The recommended solution with key changes, brief pseudocode or an example.
  3. Improvements in simplicity, coupling, cohesion and readability, plus any remaining duplication or trade-offs.
- **Automatic edits allowed.** If the user requested optimization or fixes and the alternative preserves behavior and constraints, **apply it directly**. Briefly compare the structures before and after the change and include validation results.

---

### Step 3. Find bugs and effects on adjacent modules

After assessing the design, examine the changed code and its direct callers and callees for two kinds of defects.

- **Defects in the change.** Check logic, boundary cases, null values, exception handling, races, deadlocks, lock ownership, resource or reference-count leaks, dtype and shape mismatches, index overflow and numerical errors.
- **Regressions in related modules.** Check callers' and callees' interface and semantic contracts, side effects on shared state, configuration and metadata, changed assumptions across modules and related branches or paths that still rely on old behavior.

#### Severity

- **P0 (critical).** Certain or highly likely crashes, hangs or deadlocks, silent data corruption or incorrect output, severe security flaws.
- **P1 (serious).** Incorrect results on specific real paths, races, resource or memory leaks, broken contracts with neighboring modules, significant performance or stability regressions.
- **P2 (minor).** Low-risk edge cases, local robustness issues and noncritical performance or maintainability concerns.

#### Reporting and automatic fixes

- **Report only `P0` and `P1` bugs by default.** Keep the user's attention on significant issues.
- **Apply the [bug ignore rules](./references/bug-ignore-rules.md) before reporting.** Check for intentional behavior and already established exceptions.
- **Prove reachability under real startup and runtime conditions.** Trace argument validation, initialization and upstream guarantees. Exclude hypothetical or injected states that the real service cannot reach.
- **Include `P2` only when explicitly requested.**
- **Automatic fixes allowed.** Make minimal fixes for confirmed **`P0` and `P1`** bugs. Validate each fix with targeted checks and report the original issue, the change and results. Leave decisions about design trade-offs and cases that cannot be fixed safely to the user.
- Confirm every reported or fixed bug in context. Provide **severity (P0/P1), file and line number, trigger, failure mechanism, effects on related modules and a recommended or applied fix**. If none qualify, say “No P0/P1 bugs found.”

---

### Step 4. Review implementation details

After checking for bugs, apply the [implementation rules](./references/code-detail-rules.md), which draw on the [coding conventions](../contribute-code/SKILL.md).

#### Naming

Review **function, variable and class names**, including method and parameter names, as well as newly added or renamed **directory names, directory structures and file names**, introduced or changed in the diff.

- **First, match local conventions.** Follow adjacent modules for case, private `_` prefixes, domain vocabulary, common prefixes and suffixes and naming patterns for similar operators and classes; newly added directories and files must match sibling hierarchy, naming style (such as lowercase `snake_case`) and module boundaries.
- **Then check precision and readability.** Names should convey responsibilities, meaning, units and state boundaries. Avoid misleading names, vague wording and obscure abbreviations. Keep short, unambiguous names that already communicate intent.
- **Directory structure and file organization.** Place new code in an existing directory matching its responsibility or split cleanly along module boundaries. Avoid unnecessary nesting, creating a standalone directory for a single small file, mixing unrelated responsibilities into an existing directory or file, or hiding true responsibilities behind vague names such as `misc`, `utils` or `common` (also follow domain-specific conventions such as `S-05` for attention backends).
- **Limits on automatic renaming.** If edits are authorized, rename local or internal identifiers within a controlled scope and **newly introduced** identifiers, file names or directory names whose references can all be updated. Get confirmation for changes to public APIs, configuration fields, existing module paths or cross-repository contracts.

#### Scope and output

- **Check only the diff.** Limit checks and edits to added or modified lines, new functions and calls, and new or changed fields and names. Leave untouched legacy code alone.
- **Resolve conflicts.** Follow the [coding conventions](../contribute-code/SKILL.md) except for explicit review overrides in the [implementation rules](./references/code-detail-rules.md), such as `D-02`.
- **Action**
  - Review only (default). For each finding, provide the rule ID, file and line number, violation, any suggested replacement name and the smallest correction.
  - Automatic edits allowed. Make minimal corrections to the diff using the [implementation rules](./references/code-detail-rules.md) and naming guidance. Report files, locations, rule IDs and renames. Leave semantic trade-offs, whether cross-object or process-level mutable global state is truly necessary (see the `D-04` automatic-edit boundary) and changes to external contracts to the user.

---

### Step 5. Review and optimize multi-hardware platform support

Evaluate how added or modified code affects multi-hardware platform support (CUDA, Ascend NPU, MUSA and future accelerators), identify single-hardware coupling or portability gaps and optimize directly when automatic edits are allowed.

- **Key checks**
  - **Common-flow platform abstraction.** Verify that main inference flows, serving, scheduling, communication and shared utilities use `lightllm.platform` (`get_runtime()`, `get_device()`, `is_on_device()`, `to_device()`, `get_hardware_backend()`, `backend.graph`, `backend.capabilities`) and `LIGHTLLM_HARDWARE_PLATFORM`, rather than hardcoding `torch.cuda.*`, `.cuda()`, `.is_cuda`, `"nccl"`, `CUDA_VISIBLE_DEVICES` or raw GPU model/arch checks.
  - **Cross-platform imports and isolation.** Ensure shared modules do not unconditionally import hardware-specific libraries (`triton`, `flash_attn`, `sgl_kernel`, `torch_npu`, etc.) at module top level; assess whether new shared ops or attention paths should use `lightllm/platform/ops/` (`@platform_op`) or platform-aware registries with a clear error or fallback on unsupported hardware; verify `S-10` decoupling for changes under `lightllm/platform/backends/`.
- **Reasonable boundaries.** Explicitly hardware-specific kernels, operators and backends may call native hardware APIs directly. Do not force artificial wrappers inside hardware-specific kernels or require every PR to implement all hardware backends at once; focus on clean boundary isolation so other platforms still import and run safely.
- **Deliverables and execution**
  - **Review only (default).** Report affected files and line numbers, multi-hardware impact, optimization suggestions and any non-CUDA adaptation gaps. If unaffected, write “No negative impact on multi-hardware platform support.”
  - **Automatic edits allowed.** Directly migrate straightforward single-hardware hardcoding in common flows to `lightllm.platform` and convert unsafe top-level hardware imports to lazy imports when safe, then report changes and validation results. Leave major operator refactors or new backend implementations to the user.

---

### Step 6. Perform three review passes and test boundary cases on a real small model

Complete the review passes first. Start a real service for broad boundary testing only once the review converges.

#### 6.1 Repeat Steps 1–5 for three passes

- **Run Steps 1–5 three times** unless Step 1 returns `REJECT`, which goes directly to Step 7. Start each independent pass from the latest code. After automatic edits, review the updated diff through all five steps to catch new defects and missed effects on related modules.
- **Keep stable decisions.** Focus later passes on changes and missed issues. Avoid reversing sound structural choices from earlier passes as you move between simplification, rule checks and multi-hardware adjustments.
- **Exit criteria (at most three passes).** Proceed to Steps 6.2 and 6.3 only after **no new valid issues emerge**. If pass three still finds new `P0`/`P1` bugs or unresolved implementation, architecture or multi-hardware issues, **stop**. Report findings for each pass, explain what remains unsettled and leave the decision to the user.

#### 6.2 Mandatory unit tests and basic checks after edits, even when final model tests are disabled

- **Whenever the reviewer edits code in Steps 2–5, run unit tests even if Step 6.3 is disabled.** Run the affected modules' `unit_tests/`. Where coverage is missing, add targeted tests when possible and run them to completion.
- **Static checks.** For edited `.py` files, run a syntax check such as `python3 -m py_compile` and the read-only checks from `.pre-commit-config.yaml` using `black --check --line-length=120 --target-version=py310` and `flake8 --max-line-length=120`.
- If GPUs or tools are unavailable, identify each skipped check and its specific blocker. Claim success only for completed checks.

#### 6.3 Start a relevant small model and run 200+ boundary cases when enabled

> If the user disabled final model tests, skip this subsection, retain the requirements of Step 6.2 and record “Final model tests disabled at the user's request” in Step 7.

- **Model and configuration.** Start a **real service** and prefer a **small model** that exercises the changed path. Consult [inference-tests](../inference-tests/SKILL.md) for relevant launch examples. Ensure the settings activate the affected branches and features.
- **Coverage and quality.** Design and run **at least 200 distinct boundary cases** based on the changed logic, input domain, runtime states and neighboring modules. Cover applicable combinations of empty, very short and long inputs, aligned and unaligned length, page, chunk and batch boundaries, special characters, multibyte text and special tokens, concurrency, cancellation, pause and resume, invalid or missing arguments and key feature switches. Exclude duplicate requests. If the domain genuinely has fewer than 200 independent boundaries, report the actual maximum. Avoid artificial combinations to meet a quota.
- **Assertions and cleanup**
  - Assert against **a baseline, reference implementation or explicit invariant**, such as token ID or logprob agreement, state and reference counts returning to zero or numerical error tolerances. HTTP 200 alone is insufficient. Check logs for crashes, hangs, stack traces and resource anomalies.
  - Clean up the temporary processes and files created for the test. **Keep temporary test scripts, logs and artifacts out of the repository diff.**
  - Report the findings and convergence status of each pass, the model and launch arguments, categories of boundary cases and pass/fail counts. Include a minimal reproduction and log summary for each failure.
  - If a GPU, model weights or deployment prerequisites are missing, state the limitation and verification gap. Never report unexecuted tests as passed.

##### Additional rule: changes involving reasoning parser or tool parser

Whenever the diff modifies or affects a **reasoning parser** or **tool parser** (such as `lightllm/server/reasoning_parser.py`, `lightllm/server/function_call_parser.py`, or closely related parsing, streaming, or protocol adaptation in `chat_completion_handler.py`, `api_openai.py`, `api_anthropic.py`, or `api_responses.py`), run the following end-to-end harness verification in addition to the 200+ boundary cases:

- **Find 5+ CLI-tool harnesses.** Search online and select **at least 5 distinct agent/coding harnesses that support command-line (CLI/shell) tool execution** and can target custom model endpoints.
- **Construct 30+ distinct tasks.** Build and run **at least 30 distinct CLI-tool tasks** (e.g., file inspection and editing, multi-step shell commands, search and refactoring, build/test/debug loops, multi-turn and parallel tool calls, and reasoning-plus-tool interleaving; do not pad with duplicate tasks).
- **Connect both OpenAI and Anthropic interfaces.** Launch a real LightLLM model service with the relevant `--reasoning-parser` and `--tool-call-parser` arguments, wire the harnesses to **both OpenAI (`/v1/chat/completions`, and `/v1/responses` where applicable) and Anthropic (`/v1/messages`) interfaces**, and verify normal end-to-end task completion.
- **Simulate in-list and out-of-list tool names for error recovery.** Explicitly test and simulate **both** cases of model-emitted tool names:
  1. **Tool name in the request `tools` list** — verify normal parsing, argument integrity, reasoning/content separation, and task completion.
  2. **Tool name not in the request `tools` list** (simulated/injected unknown or mismatched tool names, covering the relevant `LIGHTLLM_ENABLE_TOOL_NAME_CHECK` modes as applicable) — verify that the emitted OpenAI and Anthropic responses properly drive each harness's error-feedback and self-correction loop so the model recovers and continues completing tasks instead of hanging, crashing, silently stalling, or breaking SSE/message framing.
- **Report by harness and interface.** In Step 7, report a structured completion matrix broken down by **harness** and **API interface (OpenAI vs. Anthropic)** for both in-list tool calls and out-of-list tool-name recovery (including harness versions/configurations, pass/fail counts, recovery outcomes, and minimal reproductions for failures). Clean up all temporary harness installations, workspaces, processes, and logs after testing; if network, GPU, or model prerequisites block any part, document the exact limitation without reporting unexecuted items as passed.

---

### Step 7. Deliver a final Markdown report

After the preceding steps or an immediate Step 1 rejection, summarize the review in **Markdown**. Include all of the following.

- **Verdict.** Choose `Pass`, `Needs user action` or `Reject (REJECT)` and give one sentence explaining why.
- **Purpose and value.** Describe the problem, feature or optimization, actual system benefit and scope.
- **PR changes.** Summarize affected modules, key files and implementation logic.
- **Reviewer changes and findings**
  - Simplification (Step 2). Explain the changes applied or present the simpler alternative.
  - Bugs (Step 3). List `P0` and `P1` findings with location, real trigger, impact and fix status. Include `P2` only on explicit request.
  - Incremental details and naming (Step 4). List corrected violations and renames with rule IDs and identify decisions left to the user.
  - Multi-hardware platform support (Step 5). Summarize multi-hardware impact, applied or suggested optimizations and remaining adaptation gaps.
- **Review and verification (Step 6).** Summarize all three passes, unit tests and static checks for reviewer edits, real-model results for 200+ boundary cases (plus the per-harness × per-interface completion matrix when reasoning/tool parsers are modified) and outstanding gaps.

#### Suggested report template

```markdown
## Final AI code review report

- **Verdict**  `Pass` | `Needs user action` | `Reject (REJECT)`
- **Settings**  Automatic edits `yes` / `no` | Final model tests `yes` / `no`
- **Summary**  Explain the decision in one sentence.

### Purpose and value
Describe the problem, benefit to the system and whether the PR has one clear purpose.

### PR changes
- Summarize the main changes and implementation by module or file.

### Reviewer changes and recommendations
- **Simplification (Step 2)**  Describe changes applied or proposed. If none, write “The current solution is sufficiently simple.”
- **Bugs (Step 3, P0/P1 only)**  For each issue, give severity, location, real trigger, impact and status (fixed automatically or awaiting user analysis). If none, write “No P0/P1 bugs found.”
- **Implementation details (Step 4, diff only)**  Include rule IDs, corrections, naming adjustments and pending decisions. If none, write “No incremental rule or naming issues found.”
- **Multi-hardware platform support (Step 5)**  Summarize impact, applied or suggested optimizations and any non-CUDA adaptation gaps. If unaffected, write “No negative impact on multi-hardware platform support.”

### Review and verification (Step 6)
- **Three passes**  Summarize the findings in passes 1, 2 and 3 and whether they converged.
- **Unit tests and basic checks (required after edits)**  List actual `unit_tests/`, syntax checks and read-only `black` and `flake8` commands and results. Identify cases with no edits or environmental limitations.
- **Real small model and 200+ boundary cases**  Give the model, key launch arguments, counts by category and in total, pass/fail counts and failure reproductions. If disabled, write “Final model tests disabled at the user's request.” If blocked, explain why.
- **Reasoning/tool parser harness verification (when triggered)**  When the diff touches reasoning or tool parsers, include a harness × API interface (OpenAI vs. Anthropic) matrix covering the 5+ CLI-tool harnesses, 30+ tasks, and completion results for both in-list and out-of-list tool-name error recovery (or explain why it was disabled/blocked). Otherwise write “Not applicable.”

### Outstanding issues and recommendations
- List decisions, verification gaps, proposed splits or alternatives. Write “None” if complete.
```

## Final checklist

Before delivering the report, verify each item.

- [ ] Both settings were confirmed or explicitly supplied by the user.
- [ ] Every file and line number was verified against the actual source or diff.
- [ ] Step 1 evaluated responsibility and value. Any `REJECT` includes evidence and a proposed split or alternative.
- [ ] Every reported `P0`/`P1` passed the [bug ignore rules](./references/bug-ignore-rules.md) and is reachable in the real service. `P2` was excluded by default.
- [ ] Step 4 checks and edits covered only added or changed code and left legacy code untouched.
- [ ] Step 5 evaluated and, when authorized, optimized multi-hardware platform support, and recorded the results in Step 7.
- [ ] Step 6 accurately reports all three passes, the unit tests and static checks required after edits, and either the 200+ case results (plus the 5+ CLI-tool harness × 30+ task × OpenAI/Anthropic × in-list/out-of-list tool-name recovery matrix when reasoning/tool parsers are modified), “Final model tests disabled at the user's request” or the environmental limitations.
- [ ] The Step 7 Markdown report includes the verdict, PR purpose, PR changes and reviewer changes.
- [ ] Local untracked temporary files were excluded from findings.
