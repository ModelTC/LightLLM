# Implementation trade-offs

English | [简体中文](design_zh.md)

When alternatives preserve the same behavior, boundary conditions, and performance, make path selection clear at the call site. A little duplication can keep independent implementations isolated.

| Case | Guidance |
| --- | --- |
| S-01 Kernel specialization | If different shapes or alignment constraints need different algorithms, dispatch from one entry point to separate general and optimized kernels. A single implementation is fine for small branches or differences limited to `BLOCK`, `num_warps`, or `num_stages`. |
| S-02 Internal protocols | For nodes in one deployment running the same code and model, reuse startup validation and capability fields. Avoid passing tokenizer hashes or protocol versions at every hop. Preserve compatibility for public protocols, persistent formats, and actual mixed-version deployments. State when transitional code can be removed. |
| S-03 Reachability | Check scheduling, preprocessing, and all callers before removing branches, masks, or kernels for unreachable cases. If a contract needs an assertion, check it while constructing inputs on the CPU. GPU tensor assertions can force synchronization or break CUDA Graph capture. Preserve checks for real boundaries. |
| S-04 Incremental changes | Add a new path alongside the existing one. Keep existing conditions and thresholds intact unless the change requires an adjustment. Explain any behavioral difference and verify both paths. |
| S-05 Attention backends | Split [concrete backends](../../../../lightllm/common/attention/backend/backends/) into `<impl>_prefill.py` and `<impl>_decode.py`, inheriting directly from `PrefillAttentionBackend` and `DecodeAttentionBackend` respectively. Put configuration and input structures in `__init__.py`. Each backend owns its metadata, initialization, availability checks, and forward pass. Share stateless functions and call fallback kernels directly. Avoid intermediate base classes, mixins, and inheritance from other concrete backends. |
| S-06 Polymorphism | Base classes and generic wrappers call a shared interface. Keep specialized behavior and state in the subclass. Factories and registries may select concrete types. Execution paths must avoid branching on subclass type or reading subclass-private fields. |
| S-07 Intra-node RPyC | Treat intra-node RPyC channels as a trusted domain like D-06 ZMQ. Reuse a long-lived connection established at startup with a generous `sync_request_timeout` (e.g., 150s) without wrapping it in `asyncio.wait_for`. Catch `BaseException`, log, and call `os._exit(1)` instead of retrying or swallowing errors. |
| S-08 Top-down layout | Together with D-05, order multi-layer modules top-down by architectural hierarchy: top-level facade/controller first, core sub-components/ABCs next, then low-level protocols/type aliases and private helpers (using `from __future__ import annotations`). Base classes with direct inheritance still precede their subclasses. |
| S-09 Unused interfaces | Delete newly added interfaces that have no production callers and no clear purpose. When intentionally reserving an extension point for incremental rollout or external plugins, document its design intent and rationale clearly in Chinese. |
