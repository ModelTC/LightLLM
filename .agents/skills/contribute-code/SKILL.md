---
name: contribute-code
description: Apply LightLLM coding and testing conventions when changing Python code, inference backends, Triton kernels, or server components, and also read the implementation detail and simplification rules in ai-code-review to constrain code.
---

# Contribute to LightLLM

English | [简体中文](SKILL_ZH.md)

Apply these conventions to new and changed code. Follow nearby modules for names, terminology, units, and private prefixes. Leave unrelated signatures, calls, and declarations in place.

## General conventions

- **D-01 Field comments.** Write a separate Chinese comment for each new or changed field in a `Config`, `Metadata`, `Inputs`, `BuildInfo`, dataclass, or equivalent structure. Explain what it represents, who reads it, and relevant units, bounds, shape, dtype, padding, or tail handling. Update the comment when the name or meaning changes.
- **D-02 Calls and types.** Annotate both parameters and return types of new functions and methods (especially main framework flows, public interfaces, and reusable helpers; use `-> None` for void returns and prefer concrete types, `Protocol`, `TypedDict`, or generics over `Any`). Use explicit `name=value` arguments for new calls. Avoid hiding arguments behind `*args` or `**kwargs`. Keep idiomatic calls to built-ins, positional-only APIs, and methods such as `items.append(x)`. Name every Triton launch argument, including tensors, scalars, compile-time constants, and options such as `num_warps`.
- **D-03 Production APIs.** Accept only inputs that inference needs. Keep test, benchmark, and reference functions, parameters, and branches in the relevant tests or benchmarks.
- **D-04 State ownership.** Keep state, thresholds, configuration, and tile sizes local, on their owning objects, or in explicit parameters. Introduce module-level globals, cache singletons, or constants only when the user explicitly requests them.
- **D-05 Declaration order.** Put public interfaces before private implementations in files, classes, and cohesive groups of code.
- **D-07 Function boundaries.** Keep short, single-use steps inline. Extract functions for stable reuse, distinct complex responsibilities, or separate algorithms.
- **D-12 Environment variables.** Read them through [envs_utils.py](../../../lightllm/utils/envs_utils.py). Reuse `enable_env_vars` for booleans and typed helpers for other values. Document the purpose, benefit, default, range, units, error and fallback behavior, activation time, and side effects in Chinese. Update both English and Chinese documentation for settings exposed to users or operators.
- **D-13 Initialization bounds.** Do not silently clamp parameters with `max`/`min` in `__init__`; assert valid bounds explicitly and assign directly unless saturation is part of the documented contract.
- **D-14 RPyC value boundary.** Pass immutable brine value types (`str`, `int`, `float`, `bool`, `bytes`, `None`, `tuple`) across RPyC and materialize inputs/outputs with `obtain(...)` at the boundary; never run business logic on remote `netref` proxies or pass mutable `list`/`dict` under `allow_pickle=False`.
- **D-15 Direct attribute access.** Access known fields on `args`, `config`, and parameter objects directly (`args.foo`) rather than masking missing fields or typos with `getattr(args, "foo", default)`.
- **D-16 Prefill graph annotation.** New or modified model prefill paths must explicitly hook into `@eager_on_prefill_graph`: preallocate `out` and reuse `TransformerLayerInferTpl._run_att_backend(...)` for standard attention, or decorate a void in-place helper accepting `infer_state` with `@eager_on_prefill_graph` for dynamic pre-attention or non-attention ops; do not call `backend.forward(...)` bare on prefill paths or add manual stream-capture branches.
- **D-17 Separate core calls from transforms.** Do not inline core forward calls, side-effectful callbacks/kernels, or key state transitions inside outer wrapper or higher-order transform arguments; assign the core call result on its own line first, then apply post-processing or transforms on the next line.
- **D-18 Immutable class variables.** Reserve class variables (such as `platform_name` or `runtime_cls`) for permanent class-level metadata or subclass-overridable contracts that never change after class definition; annotate them with `ClassVar[...]` and use immutable types. Keep mutable runtime state on instances (`self._xxx`), and write single-use local constants/flags/bitmasks inline with a brief comment rather than hoisting them into class variables.
- **D-19 Explicit local return annotations (recommended).** In main framework flows and reusable code, prefer annotating key local variables receiving non-obvious function/method call returns as `a: Type = b()` whenever practical so types are readable directly in diffs without jumping to definitions (recommended rather than mandatory; skip obvious literals/constructors and never break module layering to import a type).

## Specialized rules

- For ZMQ channels between processes in one service, follow [D-06 on internal communication](references/service-internal-ipc.md).
- For Triton kernels, parameters, or call sites, check [D-08 through D-11 on addressing and specialization](references/triton.md).
- For optimized paths, attention backends, hardware backends, protocols, polymorphic interfaces, intra-node RPyC calls, top-down module layout, or pruning unused APIs, consult [design rules S-01 through S-10](references/design.md).
- Also read the [ai-code-review implementation rules](../ai-code-review/references/code-detail-rules.md) and [simplification rules](../ai-code-review/references/simplification-rules.md) to constrain new and changed code with concrete checklists, examples, and design boundaries (when writing code, follow this skill's stricter conventions if a review-only override such as the D-02 argument-count threshold differs).

## Verification

Run the affected `unit_tests/` and check changed Python files against the [repository configuration](../../../.pre-commit-config.yaml). For changes to model behavior, select scenarios from [inference-tests](../inference-tests/SKILL.md). Report which checks ran and which paths remain unverified.
