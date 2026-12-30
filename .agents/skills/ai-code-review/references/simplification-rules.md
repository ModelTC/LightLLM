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

### S-08. Split attention states by encoding scheme and inherit directly from the category base class

- **Signals.** Look for any of the following when adding a new KV encoding or quantization scheme (such as NVFP4 or a new FP8 variant) under `lightllm/common/attention/state/`.
  - Turning an existing concrete state into a hollow subclass and extracting a shared intermediate base class (such as `PackedSlidingWindowState` or `PackedSlidingWindowConfig`) to host multiple encodings.
  - Adding a `kv_format: str` field to an existing `*Config` or `*State` and branching with `if self.kv_format == ... else ...` across byte-layout properties, alignment, `__post_init__` and `get_state_type`.
  - Dispatching in `create_*_state` on a string attribute (such as `config.kv_format`) instead of the config class itself, or querying `att_state_manager.get_state` by the newly extracted intermediate state base.
- **Problem.** Different KV encodings have distinct quantization groups, scale layouts, alignment rules and evolution paths. Injecting a new encoding into an existing state or forcing a shared intermediate base intrudes on verified legacy paths (violating `S-04`), spreads format `if/else` branches throughout the state layer and hurts single-file readability.
- **Recommendation.** Mirror `S-05` and follow existing state implementations such as `packed_mla/fp8_e8m0_packed_mla_state.py`, `qsa/fp8_per_head_state.py`, `sliding_window/nvfp4_swa_state.py` and `compressed_att/nvfp4_compressed_att_state.py`.
  1. **Use standalone classes inheriting directly from the category base.** Give each encoding its own `*Config` and `*State` module inheriting directly from `FullAttentionState` or `BoundedAttentionState`, with no intermediate state base class and minimal or zero edits to existing state files.
  2. **Dispatch factories by type and query by category base.** Dispatch in `create_*_state` via `isinstance(config, ...)`. In `infer_struct`, call `att_state_manager.get_state(...)` with `state_class=FullAttentionState` or `BoundedAttentionState` plus `state_type_filter`.
  3. **Share only stateless transfer helpers and pure data views.** Reuse stateless Triton transfer functions (such as `transfer_packed_pages` and `copy_swa_window`) and pure view dataclasses (such as `CompressedAttentionLayerView`), rather than sharing state logic via inheritance.

```python
# Avoid extracting a shared intermediate base and branching on a kv_format string.
@dataclass(frozen=True)
class PackedSlidingWindowConfig:
    kv_format: str = "fp8_group64_e8m0"

    @property
    def kv_data_bytes(self) -> int:
        if self.kv_format == "nvfp4_block16":
            return (self.kv_dim - self.rope_dim) // 2 + self.rope_dim * 2
        return self.kv_dim + self.rope_dim


class FP8E8M0SlidingWindowState(PackedSlidingWindowState):
    pass


class NVFP4SlidingWindowState(PackedSlidingWindowState):
    pass


# Prefer standalone Config/State classes inheriting directly from BoundedAttentionState with type dispatch.
class FP8E8M0SlidingWindowState(BoundedAttentionState): ...
class NVFP4SlidingWindowState(BoundedAttentionState): ...


def create_sliding_window_state(
    config: FP8E8M0SlidingWindowConfig | NVFP4SlidingWindowConfig,
    request_capacity: int,
    mtp_step: int = 0,
    device: str | torch.device = "cuda",
) -> FP8E8M0SlidingWindowState | NVFP4SlidingWindowState:
    if isinstance(config, FP8E8M0SlidingWindowConfig):
        return FP8E8M0SlidingWindowState(
            config=config, request_capacity=request_capacity, mtp_step=mtp_step, device=device
        )
    if isinstance(config, NVFP4SlidingWindowConfig):
        return NVFP4SlidingWindowState(
            config=config, request_capacity=request_capacity, mtp_step=mtp_step, device=device
        )
    raise TypeError(f"unsupported sliding window config: {type(config).__name__}")
```

- **Trade-offs.** **Allow modest boilerplate duplication across standalone state files** (such as page-pool setup and CPU/DP/PD transfer wrappers) in exchange for zero intrusion on existing encodings, no format `if/else` sprawl and self-contained files.
- **Exceptions.** When a variant only changes scalar parameters (such as `window_size`, `compress_ratio` or `group_size`) without changing the encoding layout, keep it as a field on the same Config/State rather than splitting classes.

### S-09. Avoid redundant intermediate format strings and scheme-specific boolean flags

- **Signals.** Look for either of the following when adding a new quantization or encoding path.
  - Translating CLI arguments (such as `args.llm_kv_type`) into an extra internal string (such as `kv_format = "fp8_group64_e8m0" | "nvfp4_block16"`) via a helper mapper (e.g., `dsv4_kv_format`), storing it in multiple configs and branching with `if kv_format == ...` down the call stack.
  - Using a boolean named after one concrete scheme (such as `nvfp4 = False` or `NVFP4: tl.constexpr = False`) in layer inference or Triton kernels to switch between encoding paths.
- **Problem.**
  1. Intermediate format strings leak a one-time creation decision into every downstream module, adding an unnecessary translation layer and fragile string comparisons.
  2. A boolean named after one scheme has ambiguous semantics (`nvfp4=False` does not tell the reader whether the path is FP8, BF16 or unquantized—especially misleading on non-quantized paths like an indexer) and breaks signatures as soon as a third scheme is added.
- **Recommendation**
  1. **Select concrete classes at the creation boundary.** Validate `args.llm_kv_type` once at config/state/att-config creation time and instantiate concrete classes (such as `NVFP4DSV4AttentionConfig`, `NVFP4CxSWAAttConfig` and `NVFP4SlidingWindowState`), eliminating intermediate `kv_format` strings and mapper helpers.
  2. **Use an explicit extensible mode parameter at the kernel boundary.** When a fused kernel or op entry needs to select among multiple write quantization modes, pass a self-describing literal/mode parameter (such as `kv_quant_mode: Literal["none", "fp8", "nvfp4"]` or `KV_QUANT_MODE: tl.constexpr = "fp8"`) instead of a scheme-specific boolean flag.

```python
# Avoid mapping to an intermediate kv_format string and passing a concrete-scheme boolean to kernels.
nvfp4 = False
if not is_in_indexer:
    nvfp4 = compressed.config.kv_format == "nvfp4_block16"
_compress_norm_rope_pack_kernel[(token_num,)](..., NVFP4=nvfp4)


# Prefer distinguishing concrete state classes and passing an explicit, extensible kv_quant_mode.
kv_quant_mode = "none"
if not is_in_indexer:
    kv_quant_mode = "nvfp4" if isinstance(compressed, NVFP4CompressedAttentionState) else "fp8"
_compress_norm_rope_pack_kernel[(token_num,)](..., KV_QUANT_MODE=kv_quant_mode)
```

- **Trade-offs.** Performing one explicit dispatch at creation boundaries and fused-kernel entries trades a small branch at the edge for zero intermediate string plumbing and clear, extensible kernel signatures.
- **Exceptions.** Genuine binary toggles whose `True`/`False` meanings are inherently self-contained (such as `causal: bool`, `has_sinks: bool`, `is_prefill: bool` or `write: bool`) should remain `bool`.

<!-- Add further cases using the format “### S-10. …” -->
