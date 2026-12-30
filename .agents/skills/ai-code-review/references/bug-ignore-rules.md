# Step 3. Bug ignore rules

English | [简体中文](bug-ignore-rules_zh.md)

Use these rules when reviewing bugs and effects on adjacent modules. Check each potential `P0` or `P1` finding and any requested `P2` finding before reporting. Omit a finding only when it matches a rule **and stays within its stated scope**. Report any new failure path or situation outside the rule's boundaries.

> Add rules as review experience warrants.

## Entry template

Use this structure for new rules.

```markdown
### <Rule ID> <Rule name>

- **Pattern**  Describe the code, directory or calling convention likely to raise false positives.
- **Rationale**  Give the intentional design, constraint or upstream guarantee and cite its source where needed.
- **Scope**  State exactly which conditions allow the finding to be ignored.
- **When to report**  Identify conditions outside that scope and real defects that must still be reported.
```

## Ignore rules

### E-01. Data transfer inside the system's trust boundary

- **Pattern.** Internal modules, processes or services use plaintext transport, omit authentication or encryption, deserialize directly (e.g. `pickle`), or use another technique that assumes a trusted network. Examples include ZMQ, shared memory, internal RPC and P/D channels.
- **Rationale.** LightLLM treats its controlled internal network as a **trust domain**. See the [intra-node IPC convention](../../contribute-code/references/service-internal-ipc.md). Internal communications assume trusted participants. Omit findings based solely on applying public network controls to these transfers.
- **Scope.** Only transfers between modules, processes or services wholly within the controlled internal trust domain qualify.
- **When to report**
  - Flag risks at any interface for external callers or untrusted inputs, including public HTTP APIs, external URL or file parameters and user-submitted content.
  - Report internal **correctness, compatibility or stability defects**, including mismatched message structures or fields, dtype or length truncation, broken serialization or deserialization error handling, shared-memory locking races and deadlocks.

### E-02. Hypothetical states unreachable during real startup and execution

- **Pattern.** A finding relies on invented or injected extreme input, an invalid state, a call order that bypasses initialization or a configuration combination absent from the real service.
- **Rationale.** A scenario that earlier steps prevent cannot cause a production failure. Trace the complete path through argument validation, startup initialization and upstream scheduler or state machine constraints before deciding whether any earlier step rules it out.
- **Scope.** Ignore the finding only after **checking each stage of the code path and proving** that the service cannot reach the state during startup or execution, or that a specific earlier validation, initialization step or invariant prevents it.
- **When to report**
  - Report cases where upstream checks cannot be shown to cover all paths, or where real launch arguments, normal requests or multiprocess timing can trigger the failure.
  - For functions with several entry points, a single real path without the required guarantee is sufficient to raise the issue.
  - Document **the reachable entry point and why earlier checks fail to prevent the failure** in any report.

<!-- Add further rules using the format “### E-03. …” -->
