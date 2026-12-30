# Step 2. Simplification rules

English | [简体中文](simplification-rules_zh.md)

Use these rules when evaluating designs in Step 2. For matching cases, propose a simpler, less coupled, more cohesive and readable design. Apply it directly when authorized.

> Extend this list as more cases arise during reviews.

## Entry template

Use this structure for each new case.

```markdown
### <Case ID> <Case name>

- **Signals**  Identify matching code patterns, paths or designs.
- **Problem**  Explain the complexity, coupling or difficulty for readers.
- **Recommendation**  Describe a simpler alternative and include a short comparison if useful.
- **Trade-offs**  Describe acceptable duplication and where to stop abstracting.
- **Exceptions**  Explain when this recommendation does not apply.
```

## Simplification rules

### S-01. Accelerating operators for specific inputs, such as a specialized Triton kernel

- **Signals.** A new fast path for particular sizes, shapes, alignment, batch sizes or sequence lengths shares a function or kernel with the general algorithm. A common example is a single `@triton.jit` kernel with multiple `tl.constexpr` options or `if/else` branches selecting different algorithms.
- **Problem.** Sharing a kernel to reuse some code increases cyclomatic complexity and couples register usage and compilation settings. This makes each algorithm harder to verify independently. Changes to one path can break the other.
- **Recommendation.** Keep **one public entry point** that selects the implementation using explicit input conditions. Give the **original** and **accelerated** algorithms independent operator functions.

```python
def my_op(x, ...):
    if _match_fast_path(x, ...):
        return _my_op_fast_kernel(...)
    return _my_op_generic_kernel(...)
```

  Keep each implementation linear and independent so it can be reviewed, benchmarked and changed on its own.
- **Trade-offs.** Some repeated code between operator functions is acceptable when it isolates responsibilities, reduces review and maintenance costs and preserves the speedup on eligible inputs.
- **Exceptions.** Keep one function for launch-only differences such as `BLOCK`, `num_warps` or `num_stages`, or for small differences with little effect on nesting and cyclomatic complexity.

### S-02. Redundant protocol prefixes and configuration or tokenizer signatures inside one deployment

- **Signals.** Components within one deployment using the same model version, e.g. PD Master and Prefill/Decode, exchange internal structures or pre-tokenized token IDs. They serialize objects, configuration or vocabularies, compute fingerprints such as SHA-256, prepend a version string such as `"uint24-v1:<sha256>"` and maintain fields such as `tokenizer_signature: str` at registration, capability aggregation, node selection and send time.
- **Problem.** Internal nodes usually run the same code from the same model directory. Handling hypothetical mixed versions, internal format evolution or configuration drift with expensive signatures, per-connection capability dictionaries, repeated intersection over all nodes and extra checks before sending adds state, cross-file dependencies and branches. A single field cannot guarantee correct operation if deployments actually mix code versions or weights.
- **Recommendation.** Remove redundant version prefixes, configuration or tokenizer fingerprints and per-hop compatibility checks. Use a feature switch, existing fields or a simple boolean with startup validation to select the path.
  - Avoid introducing fingerprint fields such as `tokenizer_signature`, `schema_hash` or `protocol_version_prefix`.
  - If a node's capability matters, expose it directly through a boolean or existing field. Avoid propagating and comparing hash strings throughout registration, aggregation and sending.
- **Trade-offs.** Enforce consistent code, model weights and tokenizer weights through deployment and release practices. Keep the core runtime free of extra signatures for accidental mixed deployments.
- **Exceptions.** Preserve compatibility for external protocols, public clients requiring long-lived version support and persistent formats. During a genuine rolling upgrade that requires prolonged coexistence of old and new versions where a switch or field is insufficient, temporary checks are acceptable. State their scope and removal plan in the PR.

### S-03. Operator optimizations or fallbacks for cases the service cannot reach

- **Signals.** An operator, Triton kernel or metadata builder adds masks, branches, fallbacks, kernel launches or specializations for conditions excluded by the scheduler or caller contract. Examples include `query_len == 0` in a prefill batch, collections guaranteed to be nonempty and impossible configuration or shape combinations.
- **Problem.** Unreachable inputs add ongoing costs such as an extra `eq` or `masked_fill` kernel on every step, more complex control flow and additional maintenance and tests. The fallback can hide the contract and conceal a future upstream violation.
- **Recommendation**
  1. Trace the real call chain through scheduling, preprocessing, validation and upstream invariants. Use the standard in [bug ignore rule E-02](./bug-ignore-rules.md).
  2. Once unreachability is confirmed, **remove the dedicated handling or optimization from the operator or hot path**, including unnecessary branches, masks and fallbacks.
  3. If future regressions or misuse are a concern, fail fast with an `assert` that includes key values at the **CPU input or scheduler boundary**, while the values are Python scalars or lists. Avoid checks such as `assert (tensor ...).all()` in GPU hot paths, `create_att_metadata` and kernel wrappers. They may force GPU-to-CPU synchronization or break CUDA Graph capture.

```python
# Avoid extra GPU metadata masks for empty segments that scheduling excludes.
b_conv_buffer_idx = req.masked_fill(bounds[1:] == bounds[:-1], -1)

# Assert at CPU input construction time without synchronizing the GPU.
input_token_len = seq_len - req.cur_kv_len
assert input_token_len > 0, f"prefill req_idx={req.req_idx} must have query_len > 0, got {input_token_len}"
```

- **Trade-offs.** An assertion at the boundary exposes a contract violation immediately and keeps operators and hot paths simple, cheap and explicit.
- **Exceptions.** Keep handling for cases that are reachable in the real service. Leave changes in place when they introduce no added complexity or overhead, such as moving a condition to an outer `if` to keep operator behavior consistent with tests and existing state semantics.

<!-- Use this entry structure for further cases. -->

### S-04. Add support for a new case incrementally

- **Signals.** A PR adding support or an optimized path also removes, merges or rewrites proven conditions, thresholds or implementations. Examples include combining both paths under a broad `try_*` or `handle_*` entry point and adding forwarding wrappers across several layers.
- **Problem.** Rewriting existing paths to create a shared abstraction can silently change behavior and increase the size and regression risk of the diff. Reviewers have difficulty distinguishing the new feature from changes in established behavior.
- **Recommendation**
  1. **Preserve the existing path.** Keep its conditions, thresholds and implementation unless the task explicitly requires a change.
  2. **Add a separate path.** Use a clear branch and an independent implementation alongside the existing logic.
  3. **Limit the layers involved.** When the caller can handle the change, avoid extra forwarding wrappers and general abstractions across modules.
  4. **Explain changes to existing behavior separately.** Give the reason, compare old and new behavior and provide verification evidence.

```python
# Avoid rewriting existing conditions to merge both cases into one broad handler.
result = try_run_unified(x, ...)

# Preserve the original path and add the new case in its own branch.
if existing_condition:
    result = run_existing(x)
elif new_condition:
    result = run_new(x)
else:
    result = run_default(x)
```

- **Trade-offs.** A little repetition between branches keeps the existing implementation intact, the diff clear and the cost of review and rollback low.
- **Exceptions.** Unification or changes to existing policy are the explicit goal of the PR, with a clear account of behavior changes and complete validation.

<!-- Use this entry structure for further cases. -->

### S-05. Split attention backends by phase and inherit directly from the phase base class

- **Signals.** Look for any of the following when adding or modifying an attention backend under `lightllm/common/attention/backend/backends/`.
  - A file such as `triton.py` or `flashinfer.py` contains both `prefill` and `decode` backends.
  - An intermediate base class or mixin, such as `NVFP4DeviceBackend` or `NVFP4FlashInferBase`, shares validation, workspace allocation, metadata construction or `forward` logic.
  - A concrete backend inherits from another concrete implementation, e.g. `NVFP4FA3PrefillBackend(NVFP4TritonPrefillBackend)`, `NVFP4TritonDecodeBackend(..., TritonGQADecodeBackend)` or `NVFP4FlashInferPrefillBackend(..., FlashInferGQAPrefillBackend)`. This creates multiple inheritance or inheritance across quantization schemes or operators.
- **Problem.** Prefill and decode, different operators (Triton, FA3, FlashInfer) and different quantization strategies have different constraints and evolve independently. Intermediate or cross-backend inheritance couples implementations, obscures the method resolution order and constructor sequence and makes it hard to change `create_att_metadata`, `forward` or `check_runtime_available` in isolation.
- **Recommendation.** Follow the existing layout and inheritance used by `gqa/gqa_noquant/`, `gqa/gqa_fp8kv/`, `gqa/gqa_intxkv/`, `mla/`, `qsa/`, `gdn/`, `kda/` and `sparse_mla/`.
  1. **Split the files by phase.** Use `<impl>_prefill.py` and `<impl>_decode.py`, for example `triton_prefill.py`, `triton_decode.py`, `fa3_prefill.py`, `flashinfer_prefill.py` and `flashinfer_decode.py`. Reserve `__init__.py` for structures such as `AttConfig` and `AttInputs`.
  2. **Inherit directly from the phase base.** Use `PrefillAttentionBackend[Config, Metadata, Inputs]` for prefill and `DecodeAttentionBackend[Config, Metadata, Inputs]` for decode. Each implementation owns its `*Metadata`, `__init__`, `create_att_metadata`, `forward`, `check_att_config_supported` and `check_runtime_available`.
  3. **Share only pure functions.** Put stateless device checks, configuration validation, view construction or fallback calls in `utils.py` or a kernel module. Have each backend invoke them explicitly. Call fallback kernels or entry functions directly. Avoid inheriting from a fallback backend.

```python
# Avoid mixing phases in one file and combining mixins, intermediate bases and cross-backend inheritance.
class MyDeviceBackend: ...
class MyFlashInferBase(MyDeviceBackend): ...
class MyFlashInferPrefillBackend(MyFlashInferBase, FlashInferGQAPrefillBackend): ...
class MyFA3PrefillBackend(MyTritonPrefillBackend): ...

# Use separate files, phase bases and pure functions as in gqa_noquant, gqa_fp8kv and mla.
# triton_prefill.py
class MyTritonPrefillBackend(PrefillAttentionBackend[MyAttConfig, MyTritonPrefillMetadata, GQAAttInputs]): ...

# triton_decode.py
class MyTritonDecodeBackend(DecodeAttentionBackend[MyAttConfig, MyTritonDecodeMetadata, GQAAttInputs]): ...

# fa3_prefill.py calls the Triton fallback kernel directly without inheriting from MyTritonPrefillBackend.
class MyFA3PrefillBackend(PrefillAttentionBackend[MyAttConfig, MyFA3PrefillMetadata | MyTritonPrefillMetadata, GQAAttInputs]): ...

# flashinfer_prefill.py / flashinfer_decode.py
class MyFlashInferPrefillBackend(PrefillAttentionBackend[MyAttConfig, MyFlashInferPrefillMetadata, GQAAttInputs]): ...
class MyFlashInferDecodeBackend(DecodeAttentionBackend[MyAttConfig, MyFlashInferDecodeMetadata, GQAAttInputs]): ...
```

- **Trade-offs.** **Allow modest duplication across backend files**, including `get_scratch_buffer_bytes`, `create_att_metadata`, CUDA Graph wrapper maintenance and `check_runtime_available` boilerplate. Each file should be self-contained, readable and independently extensible.
- **Exceptions.** None. Every concrete class in `lightllm/common/attention/backend/backends/` inherits directly from `PrefillAttentionBackend` or `DecodeAttentionBackend`.

<!-- Use this entry structure for further cases. -->

### S-06. Keep concrete subclass logic out of base classes and generic wrappers

- **Signals.** Look for any of these patterns in a base class, abstraction, general wrapper or dispatcher for polymorphic subclasses such as `ReasoningParser`.
  - A check such as `isinstance(self.detector, SomeConcreteSubclass)`, `isinstance(self, SomeConcreteSubclass)` or a comparison against a subclass name or enum selects a different signature, arguments or handling for one subclass.
  - A wrapper reads or copies private subclass attributes such as `self.detector._dsml_token_id` or `self.detector._token_id_capable`.
  - A base class or wrapper maintains state, a cache window or helper logic for a single subclass in `__init__` or another method. Examples include `_tool_token_window` and `_tool_window_line_start` in `ReasoningParser` specifically for `DeepSeekV4ReasoningDetector`.
- **Problem.** Generic code should depend on a stable interface. Special cases for subclasses create **dependencies in both directions**. Adding or modifying a subclass then requires editing the base class or wrapper, increasing the risk of regressions and burdening unrelated subclasses with extra branches and state.
- **Recommendation**
  1. **Use a polymorphic contract for shared responsibilities.** Align signatures and default behavior in the base class and relevant subclasses. Place specialized logic, state and validation in the corresponding subclass. A base class or wrapper calls the shared interface without checking concrete types with `isinstance` or reading subclass-private fields.
  2. **Isolate features unique to one subclass.** If a capability belongs to a single subclass, implement it there or at its own entry point. Keep the base contract and generic wrapper independent of that subclass.

```python
# Avoid depending on concrete subclasses through isinstance in a common wrapper or base class.
class ReasoningParser:
    def parse_stream_chunk(self, chunk_text: str, token_id: Optional[int] = None) -> Tuple[Optional[str], Optional[str]]:
        if isinstance(self.detector, DeepSeekV4ReasoningDetector):
            ret = self.detector.parse_streaming_increment(chunk_text, token_id=token_id)
        else:
            ret = self.detector.parse_streaming_increment(chunk_text)
        return ret.reasoning_text, ret.normal_text


# Use one interface. Give each subclass its own specialized logic and state.
# The wrapper calls the shared interface without knowing the concrete type.
class ReasoningParser:
    def parse_stream_chunk(self, chunk_text: str, token_id: Optional[int] = None) -> Tuple[Optional[str], Optional[str]]:
        ret = self.detector.parse_streaming_increment(new_text=chunk_text, token_id=token_id)
        return ret.reasoning_text, ret.normal_text
```

- **Trade-offs.** Minimal default implementations or unused shared parameters in unrelated subclasses are acceptable to preserve dependency direction. Avoid adding an `isinstance` branch to a base class or wrapper merely to save signature changes.
- **Exceptions.** References to concrete types are allowed only at **creation boundaries**, such as a factory registry or `DetectorMap` selecting and constructing a subclass from configuration. Execution and parsing paths must remain independent of concrete subclass types.

<!-- Add further cases using the format “### S-07. …” -->

### S-07. Treat intra-node RPyC calls as trusted: keep a long-lived connection with a generous timeout and fail fast

- **Signals.** An intra-node RPyC client or caller between processes on the same node (such as a local metadata/state service over an abstract Unix socket) shows any of the following patterns:
  - Setting a short `sync_request_timeout` (such as 30s) or wrapping the internal RPC in an outer per-request timeout (such as `asyncio.wait_for(..., timeout=...)`);
  - Repeatedly probing, reconnecting or retrying the long-lived connection, or swallowing exceptions in callers with local fallback branches.
- **Problem.** Like intra-node ZMQ (see `D-06` in [code-detail-rules.md](./code-detail-rules.md) / [Internal communication rule D-06](../../contribute-code/references/service-internal-ipc.md)), intra-node RPyC operates inside a **controlled trust domain**. The connection is established at module startup, so complex reconnect logic and layered timeouts are unnecessary; callers only need each RPC call to succeed.
- **Recommendation**
  1. **Keep a long-lived connection with a generous timeout.** Reuse the connection established at startup with a generous `sync_request_timeout` (such as `RPC_TIMEOUT_SECONDS = 150`), and do not wrap internal RPCs in `asyncio.wait_for`.
  2. **Fail fast on error.** Catch `BaseException` at the RPC boundary (so non-`Exception` failures are not missed), log the exception and immediately call `os._exit(1)` so the launcher/process manager handles recovery.
  3. **Simplify callers.** Remove reconnect loops, retries and exception-swallowing fallback logic for internal RPyC calls.

```python
# Avoid: short timeout, clearing/reconnecting on failure and catching only Exception.
RPC_TIMEOUT_SECONDS = 30

def _call(self, method: str, *args):
    with self._lock:
        if self._connection is None or self._connection.closed:
            self._connection = unix_connect(
                self.socket_address,
                config={"allow_pickle": False, "sync_request_timeout": self.rpc_timeout_s},
            )
        try:
            return obtain(getattr(self._connection.root, method)(*args))
        except Exception:
            self._connection.close()
            self._connection = None
            raise


# Prefer: reuse the startup connection, use a generous timeout, and log + os._exit(1) on BaseException.
RPC_TIMEOUT_SECONDS = 150

def _call(self, method: str, *args):
    with self._lock:
        try:
            return obtain(getattr(self._connection.root, method)(*args))
        except BaseException as exc:
            logger.exception(
                "service rpyc call failed, method=%s, address=%r: %s",
                method,
                self.socket_address,
                exc,
            )
            os._exit(1)
```

- **Trade-offs.** Terminating the current process on an intra-node RPyC failure trades local self-healing for a simple call path free of hidden corrupted state.
- **Exceptions.** (1) Cross-node RPCs or untrusted external network boundaries; (2) Normal business return values or capacity-protection signals (such as `("busy", (503, msg))` / `ServerBusyError` when `/dev/shm` is full, cache misses or expired write leases), which are still handled per their business contract.

<!-- Add further cases using the format “### S-08. …” -->

### S-08. Order classes and definitions top-down by architectural hierarchy

- **Signals.** A module defines a top-level facade or controller alongside its core sub-components and low-level protocols, specs, or type aliases (e.g., `HardwareBackend`, `HardwareBackendRuntime`, and several `Protocol` definitions), but lays them out bottom-up—burying the main entry class at the bottom of the file behind hundreds of lines of leaf types.
- **Problem.** With `from __future__ import annotations`, Python evaluates type annotations lazily, so composition relationships do not require leaf types to be declared first. Putting leaf types first forces readers and reviewers to scroll through low-level details before seeing the top-level structure of the module.
- **Recommendation.** Together with `D-05` (public before private), organize multi-layer modules **top-down**: **top-level facade/controller → core sub-components/abstract bases → low-level contracts/protocols/type aliases → private helpers**, using brief section comments to mark each layer:

```python
from __future__ import annotations

# --- Top-level facade ---
class HardwareBackend: ...

# --- Core subsystem ABCs and capabilities ---
class HardwareBackendRuntime(ABC): ...
class HardwareBackendGraph(ABC): ...
class DeviceCapabilities: ...

# --- Low-level device types and cross-hardware protocols ---
DeviceLike = Union[int, str, torch.device]
class DeviceStream(Protocol): ...
```

- **Trade-offs.** Requires `from __future__ import annotations` (or forward string annotations where evaluated at runtime) in exchange for letting readers understand the module's primary abstraction on the first screen.
- **Exceptions.** (1) Direct inheritance (`class Sub(Base)`) still requires the base class to be defined before its subclass at runtime; (2) Small flat data-only modules, or untouched legacy files (never reorder legacy code outside the current diff).

<!-- Add further cases using the format “### S-09. …” -->

### S-09. Remove unused interfaces in new code; document the rationale when deliberately reserved

- **Signals.** Newly added methods, properties, module-level pass-through wrappers, empty config classes, or `__all__` exports have **no callers in production paths**—for example, `list_*`, `get_*`, or `discover_*` helpers added purely for symmetry or "just in case", or helpers only exercised by unit tests.
- **Problem.** Unused public interfaces inflate API surface area, add reading noise, create accidental compatibility burdens during future refactors, and often overlap with `D-03` (keeping test-only code out of production).
- **Recommendation**
  1. **Delete by default.** Audit every newly introduced public method and function; if it has no production caller and no clear reservation purpose, remove it (along with tests that existed solely to cover it).
  2. **Document deliberate extension points.** When an interface is intentionally reserved for incremental rollout, external plugins, or subclass hooks, keeping it is acceptable **only with a clear Chinese docstring/comment** explaining its design intent, expected callers, and why it is retained.

```python
# Avoid: adding unused ornamental helpers or one-line wrappers with no production caller.
class PlatformRegistry:
    def list_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends.keys()))


# Prefer 1: delete it until an actual caller needs it.
# Prefer 2: if deliberately reserved as an extension hook, document its design intent clearly.
class HardwareBackendRuntime(ABC):
    def dist_init_kwargs(self, target_device: torch.device) -> dict[str, Any]:
        """返回传递给 init_process_group 的平台专属附加参数。

        设计初衷：供 HCCL 等需额外传 pg_options 或 device_id 的后端子类覆写，无需复制建组流程；
        CUDA 默认返回空字典以避免触发 device-bound split 影响 RL 动态建组。
        """
        return {}
```

- **Trade-offs.** Prefer YAGNI: adding a 3-line method later when a real caller appears is cheaper than carrying dead API surface today.
- **Exceptions.** (1) Methods required to satisfy an ABC or `Protocol` contract; (2) External protocol, CLI, HTTP, or entry-point callbacks; (3) Untouched legacy code outside the current diff.

### S-10. Decouple hardware platform backends; allow inheriting from CUDA classes only for fully CUDA-compatible hardware

- **Signals.** Under `lightllm/platform/backends/`, a backend implementation exhibits any of the following patterns:
  - Creating a generic intermediate base class or directory such as `cuda_like` / `CudaLikeBackend` to share code across multiple hardware platforms;
  - A non-CUDA-compatible hardware backend (such as Ascend NPU or another distinct accelerator stack) inherits from `CudaBackend`, `CudaRuntime`, `CudaGraph`, or from another concrete hardware backend to reuse boilerplate.
- **Problem.** Different hardware ecosystems (runtime APIs, collective libraries, device graphs, capability models, and memory semantics) evolve independently. Introducing cross-backend inheritance or intermediate base classes couples unrelated hardware platforms together, hides platform-specific differences behind MRO overrides, and turns changes to one backend into regressions on others.
- **Recommendation**
  1. **Decouple backends by default.** Each hardware platform implements its own `HardwareBackend`, `HardwareBackendRuntime`, and `HardwareBackendGraph` subclasses independently (inheriting directly from the abstract bases in `lightllm/platform/backend.py`), with zero cross-backend inheritance.
  2. **Keep `cuda/` concrete and direct.** Implement `CudaBackend`, `CudaRuntime`, and `CudaGraph` directly under `lightllm/platform/backends/cuda/` without an extra `cuda_like` abstraction layer.
  3. **Narrow exception for fully CUDA-compatible hardware.** Only hardware that is genuinely drop-in compatible with the `torch.cuda` runtime/graph ecosystem (such as MUSA) may inherit from the `cuda` backend classes (`CudaBackend` / `CudaRuntime` / `CudaGraph`) to make small, targeted overrides (e.g., `platform_name` and `_detect_capabilities`). No other cross-backend inheritance is permitted.

```python
# Avoid: creating an intermediate cuda_like base, or letting non-CUDA hardware inherit from CUDA/another backend.
class CudaLikeBackend(HardwareBackend): ...
class AscendBackend(CudaBackend): ...

# Prefer: decoupled concrete backends; only fully CUDA-compatible hardware may inherit from CudaBackend for small tweaks.
# backends/cuda/__init__.py
class CudaBackend(HardwareBackend): ...

# backends/musa/__init__.py (fully CUDA-compatible hardware -> small override on CudaBackend is allowed)
class MusaBackend(CudaBackend):
    platform_name: ClassVar[str] = "musa"
    def _detect_capabilities(self, runtime: CudaRuntime) -> DeviceCapabilities: ...

# backends/ascend/__init__.py (non-CUDA hardware -> completely independent implementation)
class AscendBackend(HardwareBackend): ...
```

- **Trade-offs.** Accept modest boilerplate duplication across non-CUDA hardware backends (`runtime.py`, `graph.py`, capability probing) in exchange for clean hardware isolation and independent evolution, while avoiding pointless full duplication for hardware that is genuinely CUDA-drop-in compatible.
- **Exceptions.** Only hardware backends that are **fully CUDA-compatible** may inherit from the `cuda` backend classes for minor adjustments; all other backends must remain strictly decoupled from `cuda` and from one another.

### S-11. Prefer separate concrete classes selected at the creation boundary over shared intermediate bases and type-string `if/else`

- **Signals.** Look for any of the following when adding a new implementation variant under an existing abstraction (such as a new storage encoding, data layout or strategy variant for a state or module).
  - Turning an existing concrete class into a hollow subclass and extracting a shared intermediate base class solely to reuse boilerplate while mixing variant differences inside that parent.
  - Adding a type/format string field (such as `kv_format`, `layout_type` or `variant`) to configs, states or objects and branching with `if format == ... else ...` across layout calculations, validation, factories and downstream callers.
  - Translating external arguments into an internal format string and threading it down the call stack instead of instantiating distinct concrete classes once at the boundary.
- **Problem.** Combining variants with different internal structures or evolution paths via a shared intermediate base and string `if/else` branches intrudes on stable legacy code (violating `S-04`) and turns a one-time creation decision into scattered branches across the codebase, forcing every new variant to edit the shared parent and every branch site.
- **Recommendation.** Generalize the principle behind `S-05` and `S-10` from backends to states, configs and other multi-variant abstractions.
  1. **Use parallel standalone classes.** Give variants with distinct layouts or encoding rules separate `*Config` / `*State` (or concrete) classes inheriting directly from the top-level category base (such as `FullAttentionState` or `BoundedAttentionState`), without an intermediate base class and with minimal or zero edits to existing implementations.
  2. **Make the choice once at the creation boundary.** Select and instantiate the concrete class at the factory/config entry point, dispatch factories by `isinstance(config, ...)`, and let downstream code rely on concrete types and shared interfaces rather than passing intermediate format strings for `if/else`.
  3. **Reuse shared logic through stateless pure functions.** Extract truly common transfer, helper or view logic into stateless functions or pure data structures instead of coupling state classes through inheritance.

```python
# Avoid extracting a shared intermediate base and branching on a format string across the call stack.
@dataclass(frozen=True)
class PackedCacheConfig:
    format: str = "format_a"

    @property
    def entry_bytes(self) -> int:
        if self.format == "format_b":
            return ...
        return ...


class FormatAState(PackedCacheConfigBaseState):
    pass


class FormatBState(PackedCacheConfigBaseState):
    pass


# Prefer parallel standalone classes inheriting directly from the top-level base, dispatched by type at creation.
class FormatAState(CategoryBaseState): ...
class FormatBState(CategoryBaseState): ...


def create_state(config: FormatAConfig | FormatBConfig, ...) -> FormatAState | FormatBState:
    if isinstance(config, FormatAConfig):
        return FormatAState(config=config, ...)
    if isinstance(config, FormatBConfig):
        return FormatBState(config=config, ...)
    raise TypeError(f"unsupported config: {type(config).__name__}")
```

- **Trade-offs.** **Allow modest boilerplate duplication across parallel standalone classes** in exchange for zero intrusion on existing variants, no format-string `if/else` sprawl, and self-contained files that can evolve independently.
- **Exceptions.** When variants differ only in scalar hyperparameters (such as window size, group size or ratio) without changing internal layout or core behavior, keep them as fields on the same class instead of splitting classes.

### S-12. Avoid special-casing model-specific magic values in shared modules; derive behavior from orthogonal config attributes

- **Signals.** Look for any of the following in shared backends, state managers, schedulers or cross-model modules.
  - Using a specific numeric value of one parameter as a proxy for a separate, orthogonal capability or policy (e.g., `if config.compress_ratio == 128:` to mean “full compressed history without TopK”, or `head_dim == 512` / `num_heads == 64` to detect a particular model branch).
  - Hardcoding one current model's concrete numbers (such as `// 128`, `+ 128`, or `in (0, 4, 128)`) inside capacity checks, buffer budgets, metadata builders or tiling formulas instead of deriving them from config fields like `window_size`, `compress_ratio` and `index_topk`.
  - Reaching from a generic backend into model-specific fields named after magic values (such as `infer_state.dsv4_c128_indices`), baking one model's coincidental configuration into shared code.
- **Problem.** Such special cases rely on an accidental correlation in a single model and implicitly couple orthogonal dimensions. As soon as a new model changes the window size, introduces a different compression ratio (such as C1/C2/C64), or toggles TopK at the same ratio, hardcoded checks break or silently take the wrong path.
- **Recommendation**
  1. **Model orthogonal capabilities explicitly.** Represent independent knobs as first-class config fields or derived semantic properties (such as `window_size`, `compress_ratio`, `index_topk`, `has_compressed_cache` and `use_shared_compressed_indices`). Let each model populate the config at construction time, and have shared layers branch only on semantic attributes rather than magic numbers.
  2. **Parameterize budgets and formulas by config variables.** Compute capacity checks, index widths and tile limits from `window_size`, `compress_ratio`, `index_topk`, etc., so new parameter combinations work without code changes.
  3. **Keep model-specific lookup behind an abstract interface.** When underlying metadata construction differs by model, have the shared layer call an abstract method (such as `infer_state.get_shared_lengths(config.compress_ratio)`) instead of indexing model- and ratio-specific attributes directly.

```python
# Avoid special-casing a magic value (128) in a shared backend to infer both TopK policy and buffer budgets.
if att_config.compress_ratio == 128:
    entries = max(1, build_info.max_seq_len // 128)
    if align64(entries) + 128 > staged_capacity:
        raise NotImplementedError(...)
    shared = infer_state.dsv4_swa_lengths + infer_state.dsv4_c128_lengths


# Prefer driving shared logic and budgets from orthogonal config fields and semantic properties.
if att_config.has_compressed_cache:
    entries = max(1, build_info.max_seq_len // att_config.compress_ratio)
    if att_config.index_topk is not None:
        entries = min(entries, att_config.index_topk)
    if align64(entries) + att_config.window_size > staged_capacity:
        raise NotImplementedError(...)

shared = (
    infer_state.get_shared_lengths(att_config.compress_ratio)
    if att_config.use_shared_compressed_indices
    else None
)
```

- **Trade-offs.** Adding a few explicit orthogonal fields or read-only properties on configs eliminates magic-number coupling in shared modules and keeps them naturally extensible across new models and parameter combinations.
- **Exceptions.** Genuine hardware or fused-kernel constraints (such as TensorCore tile alignment or a fixed head dimension required by a specific kernel) should still be validated and rejected explicitly at admission time (`__post_init__` or `check_att_config_supported`), without using those constants as proxies for unrelated policies.

<!-- Add further cases using the format “### S-13. …” -->
