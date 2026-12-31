# Step 4. Implementation rules

English | [简体中文](code-detail-rules_zh.md)

These rules bring the [coding conventions](../../contribute-code/SKILL.md) into Step 4. The shared conventions take precedence except where this document explicitly defines a review override.

> [!IMPORTANT]
> Apply every rule **only to the diff**. Check and, in automatic mode, edit only added or modified code, including new functions, calls, structures and files, and changed fields. Leave existing untouched code in place. Avoid incidental migration or reordering.

## D-01. Write a Chinese comment for every Config, Metadata and Inputs field

- **Source.** [Coding convention D-01](../../contribute-code/SKILL.md).
- **Scope.** New or modified `*Config`, `*Metadata`, `*Inputs`, `*BuildInfo`, state configuration classes, `dataclass` definitions and comparable structures.
- **Checks**
  - Give each attribute its own clear Chinese comment. Avoid vague comments that group several fields together.
  - Explain the field's role in the system or algorithm, where and by whom it is consumed, units, boundaries and relevant shape and dtype conventions. Examples include `[batch_size]` versus `[num_tokens]` and whether padding or tails are included.
  - Update the Chinese comment whenever a field's name or meaning changes. The following example uses Chinese as required in source files.

```python
@dataclass
class VerifyInputs:
    # 待校验 token ID 序列，shape=[num_tokens], dtype=int64，不包含 padding，由 verify kernel 消费
    token_ids: torch.Tensor
    # 每个请求在本次批次中的有效长度，shape=[batch_size], dtype=int32，由 scheduler 与 attention 消费
    seq_lens: torch.Tensor
```

## D-02. Named arguments and type annotations for new code

- **Source.** [Coding convention D-02](../../contribute-code/SKILL.md) with a review threshold of `>= 3` arguments. **For ordinary calls with `< 3` arguments, this review threshold overrides the general requirement to name all arguments.**
- **Scope.** New function calls, Triton launches and function signatures. Keep existing calls and signatures outside the change intact.
- **Checks**
  - **Ordinary calls.** With `>= 3` arguments, **require** explicit `param_name=value` syntax. With `< 3` arguments, naming is optional.
  - **Triton operators.** Name **every** argument to `kernel[grid](...)`, including tensors, scalars, `tl.constexpr` arguments such as `TOPK` and `BLOCK` and launch settings such as `num_warps`. Use `param_name=value` throughout.
  - **Unpacking.** Avoid unnecessary `*args`, `*activations` and `**kwargs` expansions that obscure the actual parameter list.
  - **Parameter and return type annotations.** Annotate both parameters and **return types** of new functions and methods—especially main framework flows, abstract base classes, public APIs, and reusable helpers (use `-> None` for void returns).
  - **Avoid vague `Any` returns.** Keep return types accurate instead of defaulting to `-> Any` when an object has a clear contract. For polymorphic, multi-hardware, or plugin interfaces, prefer concrete types, `Protocol`, `TypedDict`, or `TypeVar`/`ParamSpec` generics so readers and IDEs can immediately inspect the contract.
  - **Preserve type continuity on main flows.** When a main framework flow calls an older reusable helper that lacks a return annotation, prefer adding the return annotation to that helper (when safe) or annotating the receiving variable at the main call site so readability is not broken.
  - **Exceptions.** Exempt Python built-ins such as `len`, `min`, `isinstance` and `str`, positional-only arguments of C or third-party libraries, and unambiguous idiomatic methods with one argument such as `.append(x)` from keyword checks.

```python
def run_pack(src: torch.Tensor, dst: torch.Tensor, num_tokens: int) -> None:
    # Name every argument in an ordinary call with at least three arguments.
    result = build_prompt(
        req_id=req_id,
        messages=messages,
        tools=tools,
        enable_thinking=enable_thinking,
    )
    # Avoid build_prompt(req_id, messages, tools, enable_thinking) or build_prompt(*args, **kwargs).

    # Names are optional for built-ins and ordinary calls with fewer than three arguments.
    count = len(result)
    limit = min(num_tokens, count)

    # Name every Triton launch argument regardless of the argument count.
    _pack_kernel[(limit,)](
        src_ptr=src,
        dst_ptr=dst,
        num_tokens=limit,
        BLOCK=128,
        num_warps=4,
    )
    # Avoid _pack_kernel[(limit,)](src, dst, limit, 128, num_warps=4).
```

## D-03. Keep test-only code out of production paths

- **Source.** [Coding convention D-03](../../contribute-code/SKILL.md).
- **Scope.** Production code outside test and benchmark directories.
- **Checks**
  - Remove functions, parameters and branches that exist solely for tests, benchmarks or comparisons.
  - Implement any such behavior in the test or benchmark and call the production interface from there.
  - Keep production API parameters limited to data supplied by actual inference. Avoid optional parameters added solely for tests.

```python
# Avoid adding a test-only parameter and branch to a production API.
def build_batch(req_ids: list[int], force_dummy_for_test: bool = False) -> Batch:
    ...


# Keep inference parameters here. Build inputs and compute reference results in tests.
def build_batch(req_ids: list[int]) -> Batch:
    ...
```

## D-04. Avoid unrequested global variables and constants

- **Source.** [Coding convention D-04](../../contribute-code/SKILL.md).
- **Scope.** Module-level definitions unless explicitly requested by the user.
- **Checks**
  - Avoid mutable module state, global dictionaries, lists and singleton caches, along with global configuration constants and aliases for magic numbers.
  - Pass configuration, thresholds, tile sizes and state explicitly or define them in a class, configuration object or local scope. In particular, defaults that describe module behavior, data layout or resource budgets belong on the corresponding configuration class (such as `*Config` or `*AttConfig`) as defaulted fields validated at construction time—avoiding module-level constants while naturally allowing callers to override them.
  - Keep local values local. Reuse alone is insufficient reason to introduce an uppercase module constant or hidden mutable state.
  - Obtain explicit user agreement or instructions before adding a necessary module-level variable or constant.
  - **Verification and exemptions.** Scan added or modified module-level assignments (`Assign`/`AnnAssign`) file by file rather than skimming by eye. `logger`, `__all__`, and typing definitions (such as `TypeAlias`, `TypeVar`, and `ParamSpec`) are exempt.
  - **Automatic-edit boundary** (when automatic edits are enabled):
    - **Edit directly:** Inline thresholds, retry counts and default configuration constants used only within the same file, class or module default parameters into parameter defaults, local variables or class attributes (updating test references within the diff).
    - **Confirm with the user:** Mutable process-level global state genuinely shared across objects or modules (such as global locks, rate-limit timestamps or singleton caches), or top-level constants tied to external contracts or aligned with existing public constants in adjacent modules.

```python
# Avoid introducing unrequested module-level constants or mutable caches.
_DEFAULT_BLOCK_SIZE = 128
DEFAULT_STAGED_BYTES = 64 * 1024 * 1024
_TEMP_CACHE: dict[str, object] = {}


# Put defaults on the corresponding config class or function parameters so callers can override them.
@dataclass(frozen=True)
class MyBackendConfig:
    # Staging buffer size in bytes; callers may override per memory budget.
    staged_bytes: int = 64 * 1024 * 1024


def process_items(items: list[int], block_size: int = 128) -> None:
    ...
```

## D-05. Order public declarations before private ones

- **Source.** [Coding convention D-05](../../contribute-code/SKILL.md).
- **Scope.** Newly written files, classes and code blocks.
- **Checks**
  - Place public functions, classes and constants before functions and constants used only within the file (for constants, this applies only to top-level constants explicitly retained under `D-04`; adding new top-level constants is discouraged).
  - Within a class, put public methods before private ones.
  - Keep cohesive code together with block comments to distinguish groups. Preserve public-before-private order inside each group.
  - Avoid moving unchanged declarations just to reorder an existing file.

```python
def capture_output_logprobs(...) -> None:
    ...


# --- Partial kernels for sampled logprobs ---
def _output_logprobs_partial(...) -> None:
    ...


def _output_logprobs_finish(...) -> None:
    ...
```

## D-06. Fail fast on intra-node ZMQ errors

- **Source.** [Internal communication rule D-06](../../contribute-code/references/service-internal-ipc.md).
- **Scope.** Internal ZMQ channels between processes of one service in `lightllm/server/**/*.py`.
- **Checks**
  - The intra-node ZMQ channel is trusted. Its interface sends and receives objects.
  - On send, receive or deserialization failure, log the address and exception once and immediately terminate the process with `os._exit(1)`.
  - During startup, before the process reports `init ok` to the launcher, propagate bind errors to the startup code so it can terminate the process.
  - Never retry, `sleep` before retrying, drop a message and continue, or catch an exception just to log it and keep running.
  - Propagate `CancelledError` when a task is cancelled. It signals shutdown and does not indicate a damaged channel.

```python
def send(self, message: object) -> None:
    try:
        self._socket.send(pickle.dumps(message))
    except Exception as exc:
        logger.exception(f"service ipc send failed, address={self._address}: {exc}")
        os._exit(1)
```

## D-07. Limit unnecessary small helpers, especially private ones

- **Source.** Review-specific rule.
- **Scope.** New code in this change.
- **Checks**
  - Splitting brief, linear logic into many helpers, especially **private functions with one caller**, forces the reader to jump between definitions.
  - Inline short steps closely tied to the main flow so a reader can follow it from top to bottom.
  - Extract a function only for stable reuse at multiple sites, a separate complex responsibility or a case that explicitly calls for isolation under the [simplification rules](./simplification-rules.md), such as separate fast and general operator paths under `S-01`.

```python
# Avoid splitting a few single-use steps across multiple private helpers.
def prepare_request(req: Req) -> PreparedReq:
    prompt = _strip_prompt(text=req.prompt)
    tokens = _tokenize_prompt(tokenizer=req.tokenizer, prompt=prompt)
    return PreparedReq(tokens=tokens, max_len=_calc_max_len(req=req))


def _strip_prompt(text: str) -> str:
    return text.strip()


def _tokenize_prompt(tokenizer: Tokenizer, prompt: str) -> list[int]:
    return tokenizer.encode(prompt)


def _calc_max_len(req: Req) -> int:
    return min(req.max_new_tokens, req.limit)


# Inline simple, single-use steps so the main flow is easy to read.
def prepare_request(req: Req) -> PreparedReq:
    prompt = req.prompt.strip()
    tokens = req.tokenizer.encode(prompt)
    max_len = min(req.max_new_tokens, req.limit)
    return PreparedReq(tokens=tokens, max_len=max_len)
```

## D-08. Delay conversion of loaded index vectors to `int64` in Triton kernels

- **Source.** Review-specific rule.
- **Scope.** New or modified address offsets and index computations in Triton kernels.
- **Checks**
  - **Avoid widening an index vector early and keeping it live.** If an `idx` vector from `tl.load(...)` or `tl.arange` needs 64-bit addressing only for a multiplication with a large stride, avoid keeping `idx = tl.load(...).to(tl.int64)` across multiple uses. Keep `idx` in `int32` and **cast the scalar stride** with `tl.cast(stride, tl.int64)`, or promote at the multiplication.
  - **Reason.** Widening the whole vector early extends the lifetime of 64-bit registers. In the original H200 / Triton 3.6.0 microbenchmark with a 128-element vector and `num_warps=1`, `idx = tl.load(...).to(tl.int64)` used `n_regs=34`. Casting only the scalar stride or inlining `.to(tl.int64)` at the multiplication kept `n_regs=32`.
  - **Required checks**
    1. **A Python `int` passed as `tl.constexpr` does not default to `int64`.** Triton treats values that fit, such as `stride = 2 ** 23`, as `int32`. The expression `int32_idx * constexpr_stride` can overflow. The measured result of `383 * 2**23` was `-1082130432` without a cast and `3212836864` with `tl.cast(stride, tl.int64)`. To keep `idx` as `int32`, **verify that the multiplying stride is actually `tl.int64`**, either a runtime `int64` argument or an explicit `tl.cast(stride, tl.int64)`.
    2. **Check intermediate expressions before multiplying by the stride.** In `((a + b) * c) * stride_i64`, `(a + b) * c` may already exceed `2**31 - 1`. Some offsets have no `int64` stride, for example a contiguous output index `((seq_start + token_idx) * head_num + head_id) * head_dim`. Introduce `int64` before the first possible overflow. Prefer promoting a **scalar factor** such as `seq_start` so the vector can stay narrow.
    3. **Use actual compiler metrics and overflow tests.** Compare `n_regs` and `n_spills` before and after the change and exercise regression cases with strides or offsets outside `int32` range.

```python
# Avoid keeping the entire loaded index vector live as int64 across uses.
idx = tl.load(idx_ptr + offs).to(tl.int64)
a = tl.load(out_ptr + idx * stride)
b = tl.load(out_ptr + idx)

# Keep int32 indices. Promote the scalar stride to int64 to prevent tl.constexpr overflow.
idx = tl.load(idx_ptr + offs)
stride_i64 = tl.cast(stride, tl.int64)
a = tl.load(out_ptr + idx * stride_i64)
b = tl.load(out_ptr + idx)
```

## D-09. Keep frequently changing parameters out of `tl.constexpr`

- **Source.** Review-specific rule.
- **Scope.** New or changed Triton kernels, including `@triton.jit` signatures, `do_not_specialize` and `kernel[grid](...)` calls.
- **Checks**
  - **Distinguish structural constants from runtime values.** Reserve `tl.constexpr` for small, stable sets of values needed for compile-time behavior or tile shapes. Examples include `BLOCK`, `DIM`/`HEAD_DIM`, the length of `tl.arange(0, ...)`, `tl.dot` tile dimensions and a few switches such as `CAUSAL`, `SHARED` or `MASK_EMPTY`.
  - **Avoid `tl.constexpr` for frequently changing or high-cardinality values.** New requests or batches would continually trigger Triton JIT recompilation, latency spikes and potential compilation cache growth. Watch for these cases.
    - Dynamic lengths, counts and splits such as `seq_len`, `max_kv_len`, `num_tokens`, `batch_size`, `tiles` and `splits`, especially arbitrary integers computed with `cdiv` or `min`.
    - Dynamic windows, boundaries or floating-point scalars, e.g. `left`/`right`, `scale` or thresholds with many possible values across requests or layers.
    - Frequently changing strides should be runtime `int` values. Annotate an outer stride as `tl.int64` if it or its product with an `int32` index can overflow. Triton 3.6 checks `: int` as `i32` at launch and raises `OverflowError` at `>= 2**31`. **Rule `D-11` takes precedence for stable strides and permits individual `tl.constexpr` values**. Never pack them into tuples.
  - **Check implicit specialization of ordinary scalars.** Triton may specialize runtime integers based on `== 1` or `% 16 == 0`. Alternating between 1, multiples of 16 and unaligned values can trigger extra compilations. Add frequently changing integer scalars that do not benefit from specialization, such as `count`, `tiles`, `splits`, `capacity` and `batch`, to `@triton.jit(do_not_specialize=[...])`.
  - **Bucket fixed compile-time lengths, preferably by powers of two.** For example, pass `BLOCK = triton.next_power_of_2(splits)` as `tl.constexpr` and the real `splits` as a runtime parameter with `do_not_specialize`. Mask by the actual count.
  - **Exception.** If measurements justify retaining an enumerated `tl.constexpr`, verify a small, explicit upper bound on the possible values and document the maximum number of compiled variants.

```python
# Avoid recompilation from tl.constexpr lengths and split counts that vary per request or batch.
@triton.jit
def _reduce_splits(
    MID: tl.tensor,
    LSE: tl.tensor,
    OUT: tl.tensor,
    SPLITS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
):
    ...


# Keep only the aligned block size constant. Pass dynamic values at runtime and limit specialization.
@triton.jit(do_not_specialize=["splits", "num_tokens"])
def _reduce_splits(
    mid: tl.tensor,
    lse: tl.tensor,
    out: tl.tensor,
    splits: int,
    num_tokens: int,
    BLOCK: tl.constexpr,
):
    ...
```

## D-10. Name and order Triton arguments with uppercase non-stride constants last

- **Source.** Review-specific rule.
- **Scope.** New or changed Triton `@triton.jit` signatures and corresponding `kernel[grid](...)` calls.
- **Checks.** The stride-specific rules in **`D-11`** take precedence.
  - **Only non-stride compile-time constants may use uppercase names.** A `tl.constexpr` parameter other than a stride may be uppercase or start with a capital, e.g. `HEADS`, `DIM`, `BT`, `BLOCK` or `GROUPS`. Use **lowercase `snake_case`** for tensor pointers, runtime scalars and **every stride**, including `tl.constexpr` strides under `D-11`.
  - **Group non-stride constants at the end.** List runtime arguments first, with tensors followed by their strides and other scalars, then the non-stride `tl.constexpr` parameters. Keep ordinary constants together after runtime arguments and launch options such as `num_warps` and `num_stages` last at the call site. Even `tl.constexpr` strides stay next to their tensor under `D-11`.
  - **Update callers and decorators together.** When renaming a `@triton.jit` parameter, update all named arguments at `kernel[grid](...)` calls (`D-02`) and names in `@triton.jit(do_not_specialize=[...])` (`D-09`).

```python
# Avoid uppercase runtime parameters and an uppercase stride tuple separated from its tensor.
@triton.jit(do_not_specialize=["Capacity", "Batch"])
def _dequantize(
    Tiles: tl.tensor,
    Batch: int,
    K: tl.tensor,
    V: tl.tensor,
    KO: tl.tensor,
    VO: tl.tensor,
    TABLE: tl.tensor,
    REQ: tl.tensor,
    LENGTH: tl.tensor,
    CU: tl.tensor,
    Capacity: int,
    KS: tl.constexpr,
    VS: tl.constexpr,
    TS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BT: tl.constexpr,
):
    ...


# List lowercase per-dimension strides after the tensor (see D-11). Put other constants last in uppercase.
@triton.jit(do_not_specialize=["capacity", "batch"])
def _dequantize(
    tiles: tl.tensor,
    batch: int,
    k: tl.tensor,
    k_stride_t: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_d: tl.constexpr,
    v: tl.tensor,
    v_stride_t: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_d: tl.constexpr,
    ko: tl.tensor,
    vo: tl.tensor,
    table: tl.tensor,
    table_stride_r: int,
    table_stride_t: int,
    req: tl.tensor,
    length: tl.tensor,
    cu: tl.tensor,
    capacity: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BT: tl.constexpr,
):
    ...
```

## D-11. Special rules for Triton strides take precedence over `D-09` and `D-10`

- **Source.** Review-specific rule.
- **Scope.** New or changed Triton `@triton.jit` signatures and corresponding `kernel[grid](...)` calls.
- **Priority.** For strides, **this rule overrides the general conventions in `D-09` and `D-10`**. Stable strides may use `tl.constexpr` and remain lowercase next to their tensor.
- **Checks**
  - **Choose the parameter type based on stability.**
    - Pass frequently changing strides as runtime `int` arguments. Annotate outer strides as `tl.int64` when the stride itself or its product with an `int32` index can overflow.
    - **Consider `tl.constexpr`** for strides with a small, stable range, such as static KV cache strides, `req_to_token_indexs` strides and a contiguous dimension with `stride_d == 1`. Constant folding can reduce register use and spills, especially in loops with frequent addressing and high register pressure. In the recorded H200 / Triton 3.6.0 measurements at `dim=128`, `_dequantize` fell from `72 regs` to `64 regs`, `_prefill` `n_spills` from `124` to `54` and `_decode` `n_spills` from `152` to `62`. Lightweight kernels may see an increase. For example, `_quantize` went from `29` to `31` with `0 spill`. Treat specialization as a recommendation and check actual `n_regs` and `n_spills` when needed.
  - **Pass each dimension separately.** Even for `tl.constexpr`, use separate arguments such as `k_stride_t: tl.constexpr, k_stride_h: tl.constexpr, k_stride_d: tl.constexpr`. Avoid tuples such as `KS: tl.constexpr` and `META_STRIDES: tl.constexpr`.
  - **Use lowercase names throughout.** All strides, including `tl.constexpr` values, use lowercase `snake_case`, e.g. `k_stride_t` and `table_stride_r`.
  - **Keep strides adjacent to their tensor.** Even `tl.constexpr` strides must immediately follow their tensor. If several 1D tensors share a stride with the same meaning, list them together followed by that stride. Never move the stride to the end of the parameter list.
  - **Preserve overflow safety under `D-08`.** A Python `int` used as `tl.constexpr` typically becomes `int32` when it fits. For any `tl.constexpr` stride such as `k_stride_t` or `v_stride_t` whose product with an `int32` index may overflow, explicitly use `tl.cast(k_stride_t, tl.int64)` in the kernel while keeping the index vector in `int32`. Match the signature's tensor and stride order in the named `kernel[grid](...)` call (`D-02`).

```python
# Avoid passing strides as an uppercase tuple far from its tensor.
def _quantize(
    kv: tl.tensor,
    indices: tl.tensor,
    k: tl.tensor,
    v: tl.tensor,
    count: int,
    IS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    XS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUPS: tl.constexpr,
):
    ...


# Use individual lowercase strides after each tensor. Stable strides may use tl.constexpr. Put other constants last.
def _quantize(
    kv: tl.tensor,
    kv_stride_t: int,
    kv_stride_h: int,
    kv_stride_d: int,
    indices: tl.tensor,
    indices_stride: int,
    k: tl.tensor,
    k_stride_t: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_d: tl.constexpr,
    v: tl.tensor,
    v_stride_t: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_d: tl.constexpr,
    count: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUPS: tl.constexpr,
):
    ...
```

## D-12. Read and add environment variables through `lightllm/utils/envs_utils.py` and document them

- **Source.** Review-specific rule.
- **Scope.** Added or changed environment variable reads, validation and feature checks. Do not check or migrate unchanged code.
- **Checks**
  - **Centralize `os.getenv` and `os.environ` access.** Use functions in `lightllm/utils/envs_utils.py` to read boolean switches (`True`/`False`, `1`/`0`, `ON`/`OFF`), numeric settings and strings. Keep direct `os.getenv(...)` calls and duplicate parsers out of business logic.
  - **Reuse `enable_env_vars` for all boolean switches.** For `True`/`False` settings, call `enable_env_vars("LIGHTLLM_XXX")` from `lightllm/utils/envs_utils.py`. Avoid adding `is_xxx_enabled()` or `raw in (...)` helpers for custom parsing or `0/1/true/false/on/off/yes/no` validation, even inside `envs_utils.py`.
  - **Add dedicated functions in `envs_utils.py` for non-booleans.** Only create a named helper in `lightllm/utils/envs_utils.py` for a non-boolean value such as an integer, float, enum or string. Provide complete type annotations and use `@lru_cache(maxsize=None)` where appropriate.
  - **Provide detailed comments and documentation for every new variable.**
    - Describe the problem and purpose, expected benefits and use cases, measurements or trade-offs where relevant, defaults, allowed values, units, boundaries, error behavior, restart requirements, constraints, side effects and fallback conditions. Put boolean comments near the `enable_env_vars` call and register them in `envs_utils.py` as needed. For other types, write a Chinese docstring or comment on the helper. The example keeps these required source comments in Chinese.
    - For user-facing or operational variables update **both Chinese and English** documentation under `docs/`, for example `docs/CN/source/tutorial/api_server_args.rst` and `docs/EN/source/tutorial/api_server_args.rst` or related feature or deployment guides. Cover purpose, value, defaults, activation and usage constraints.

```python
# Avoid direct os.getenv calls in business logic and custom boolean validation.
# Moving this raw in (...) check into envs_utils.py would still duplicate parsing.
def is_fused_flashinfer_softmax_enabled() -> bool:
    raw = os.getenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", "0").strip().lower()
    if raw in ("0", "false", "off", "no", ""):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    raise ValueError(
        f"LIGHTLLM_FUSED_FLASHINFER_SOFTMAX must be boolean (0/1/true/false/on/off/yes/no), got {raw!r}"
    )


# For booleans, use envs_utils.enable_env_vars. Document purpose, benefit and constraints in Chinese.
from lightllm.utils.envs_utils import enable_env_vars

# 环境变量 LIGHTLLM_FUSED_FLASHINFER_SOFTMAX（默认 False，重启生效，取值遵循 enable_env_vars: ON/TRUE/1）：
# 作用：在非 greedy 采样热路径中用 flashinfer.sampling.softmax 融合原地 logits.div_ + torch.softmax。
# 价值：减少一次 [batch, vocab] FP32 logits 的 HBM 读写；H200 微基准（V=128K~152K, B=1~128）实测约 1.8x~2.5x 加速。
# 约束：仅作用于 CUDA FP32 连续、无约束、非全 greedy、未请求 top-k logprobs 且 temperature >= 0.1 的请求。
use_fused_softmax = enable_env_vars("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX") and ...


# For int, float or str, add a helper in lightllm/utils/envs_utils.py with a Chinese docstring.
@lru_cache(maxsize=None)
def get_pd_master_tokenizer_threads() -> int:
    """每个 PD Master worker 用于分词的专用线程池线程数（默认 6，需为正整数，重启生效）。

    作用：控制 PD Master 分词线程池并发度。
    价值：单 worker 1M tokens 压测下 6 线程可达 5.24x 吞吐且事件循环抖动可控（p99=25.2ms）。
    """
    threads = int(os.getenv("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS", "6"))
    if threads <= 0:
        raise ValueError("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS must be a positive integer")
    return threads
```

## D-13. Do not silently clamp parameters with `max`/`min` during initialization

- **Source.** Review-specific rule.
- **Scope.** Added or modified `__init__` or member initialization logic in this change (leave untouched legacy code alone).
- **Checks**
  - During class member initialization, do not silently clamp arguments into a seemingly valid range using `max(0, int(x))`, `max(1, x)`, `min(limit, x)`, etc., as that hides caller bugs.
  - Assign fields directly; when a parameter has range constraints, assert them explicitly with `assert` to fail fast.
  - Exceptions apply only when requirements or an external contract explicitly mandate saturation/clamping (and this is documented in comments or docs).

```python
# Avoid: silently clamping bounds during init hides invalid caller inputs.
class ShmPageManager:
    def __init__(self, num_pages: int):
        self.num_pages = max(0, int(num_pages))


# Prefer: assert valid bounds explicitly, then assign directly.
class ShmPageManager:
    def __init__(self, num_pages: int):
        assert num_pages >= 0, f"num_pages must be non-negative, got {num_pages}"
        self.num_pages = int(num_pages)
```

## D-14. Pass RPyC inputs and outputs by value; never run business logic on remote `netref` proxies

- **Source.** Review-specific rule.
- **Scope.** Added or modified `@rpyc.exposed` server methods and client RPC calls in this change (leave untouched legacy code alone).
- **Checks**
  - Before entering core business logic, ensure RPyC **inputs and return values** are local value objects. Never retain remote `netref` proxies or iterate, mutate or compare them directly, which causes hidden cross-process round trips and concurrency hazards.
  - Prefer immutable types that RPyC brine serializes by value (`str`, `int`, `float`, `bool`, `bytes`, `None`, and `tuple`s thereof), and call `obtain(...)` explicitly at the RPC boundary when `pickle` is enabled or proxy risk exists.
  - **Mind the `allow_pickle=False` boundary.** `rpyc.utils.classic.obtain` relies on `pickle.loads(pickle.dumps(proxy))`. When `allow_pickle=False` is set, never pass mutable objects such as `list` or `dict` (they become `netref`s and raise `ValueError: pickling is disabled` under `obtain(...)`); use immutable value types such as `tuple` instead.

```python
# Avoid: passing mutable lists under allow_pickle=False or operating directly on potential netrefs.
@rpyc.exposed
def release_pages(self, page_indexes):
    for p in page_indexes:  # If netref, each iteration triggers a remote RPC.
        ...


# Prefer: use immutable value types (tuple/int/str, etc.) and obtain at the RPC boundary.
@rpyc.exposed
def release_pages(self, page_indexes) -> None:
    pages = tuple(int(p) for p in obtain(page_indexes))
    ...
```

## D-15. Avoid unnecessary `getattr` on `args` and parameter objects

- **Source.** Review-specific rule.
- **Scope.** Added or modified code in this change (leave untouched legacy code alone).
- **Checks**
  - Unless necessary, do not read known attributes of `args`, `config`, parameter objects or internal objects via `getattr(args, "foo", default)`; access `args.foo` directly.
  - Direct attribute access exposes typos, broken contracts and uninitialized fields early instead of masking them with fallback defaults.
  - Use `getattr` only when the attribute name is genuinely dynamic at runtime or the object contract is explicitly optional/polymorphic with no shared interface.

```python
# Avoid: masking typos or missing fields on known parameter objects with getattr defaults.
if getattr(args, "output_constraint_mode", None) == "xgrammar" and getattr(args, "run_mode", None) in (
    "normal",
    "prefill",
    "decode",
):
    ...


# Prefer: direct attribute access.
if args.output_constraint_mode == "xgrammar" and args.run_mode in ("normal", "prefill", "decode"):
    ...
```

## D-16. New or modified model prefill paths must explicitly support `@eager_on_prefill_graph`

- **Source.** Review-specific rule.
- **Scope.** Newly added models or added/modified model prefill forward paths (`context_forward`, `context_attention_forward`, `_context_attention_kernel`, linear/sparse attention, multimodal feature injection, etc.; leave untouched legacy code alone).
- **Checks**
  - `PrefillAttentionBackend.forward` does not implicitly break graph capture; every dynamic step that cannot be captured inside Prefill CUDA Graph must explicitly go through `lightllm.common.basemodel.prefill_cuda_graph.eager_on_prefill_graph`.
  - **Standard attention backend calls (no dynamic pre-attention logic).** Preallocate `out` inside the graph and invoke `TransformerLayerInferTpl._run_att_backend(backend=..., infer_state=..., att_inputs=..., out=...)` (which is already decorated with `@eager_on_prefill_graph`). Do **not** call `backend.forward(...)` directly on a prefill path.
  - **Dynamic pre-attention or non-attention steps** (such as MLA KV decompression, Sparse MLA/QSA dynamic indexers, or multimodal feature injection that depend on runtime sequence lengths, cache metadata, or host sync). Encapsulate the dynamic logic in an **in-place, void (`-> None`) helper accepting an `infer_state` parameter** decorated with `@eager_on_prefill_graph`, keeping graph-capturable projections and `out` allocation in the caller.
  - **No manual graph-capture plumbing.** Do not add `torch.cuda.is_current_stream_capturing()` branches or manual `CUDAGraph` splitting / `tensor_to_no_ref_tensor` calls inside model layers.
  - **Exemptions.** Decode-only draft layers (`attention_config.prefill is None`) and standalone vision encoders (e.g., ViT) are exempt.

```python
# Avoid: calling backend.forward directly on a new model's prefill path breaks --enable_prefill_cudagraph.
def _context_attention_kernel(self, q, kv, infer_state, layer_weight, out=None) -> torch.Tensor:
    return backend.forward(
        infer_state=infer_state,
        att_metadata=infer_state.att_metadata[backend.att_config],
        att_inputs=inputs,
        out=self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device),
        alloc_func=self.alloc_tensor,
    )


# Prefer 1: standard attention reuses TransformerLayerInferTpl._run_att_backend (@eager_on_prefill_graph).
def _context_attention_kernel(self, q, kv, infer_state, layer_weight, out=None) -> torch.Tensor:
    output = self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device)
    self._run_att_backend(
        backend=backend,
        infer_state=infer_state,
        att_inputs=inputs,
        out=output,
    )
    return output


# Prefer 2: dynamic pre-attention (indexer/decompression) or non-attention in-place ops use @eager_on_prefill_graph.
def _context_attention_kernel(self, q, kv, infer_state, layer_weight, out=None) -> torch.Tensor:
    if out is None:
        out = self.alloc_tensor((q.shape[0], q.shape[1], self.v_head_dim), dtype=q.dtype, device=q.device)
    self._custom_prefill_kernel(q=q, infer_state=infer_state, layer_weight=layer_weight, out=out)
    return out


@eager_on_prefill_graph
def _custom_prefill_kernel(
    self, q: torch.Tensor, infer_state: InferStateInfo, layer_weight: Any, out: torch.Tensor
) -> None:
    ...
    backend.forward(
        infer_state=infer_state,
        att_metadata=infer_state.att_metadata[backend.att_config],
        att_inputs=inputs,
        out=out,
        alloc_func=self.alloc_tensor,
    )
```

## D-17. Keep core execution calls on their own line instead of nesting them inside wrapper transforms

- **Source.** Review-specific rule.
- **Scope.** Added or modified Python control flow, forward execution, and graph-capture/post-processing code (leave untouched legacy code alone).
- **Checks**
  - **Separate execution from post-processing.** Do not inline a core forward call, side-effectful callback/kernel invocation, or key state transition directly inside an outer wrapper or higher-order transform call (e.g., `_map_tensors(value=prefill_func(...), fn=...)` or `postprocess(run_layers(...))`). Execute the core call on its own line into a named local variable, then apply the transform or post-processing on the next line.
  - **Preserve readability and debuggability.** Keeping the main step on its own line makes the primary dataflow obvious, separates core-compute tracebacks from post-processing failures, and simplifies interactive debugging.
  - **Reasonable boundary.** Simple, side-effect-free lookups and trivial expressions (such as `len(items)`, `x.shape[0]`, or `tuple(items)`) do not need to be split.

```python
# Avoid: nesting the core forward call inside an outer transform hides the main execution step.
with BreakableCudaGraph(mem_pool=self.mempool) as graph:
    graph_input_tensors = [torch.empty_like(e) for e in input_tensors]
    graph_out_tensors = _map_tensors(
        value=prefill_func(graph_input_tensors, infer_state),
        fn=lambda tensor: tensor.contiguous(),
    )


# Prefer: run the core forward call on its own line, then apply the transform on the next line.
with BreakableCudaGraph(mem_pool=self.mempool) as graph:
    graph_input_tensors = [torch.empty_like(e) for e in input_tensors]
    graph_out_tensors = prefill_func(graph_input_tensors, infer_state)
    graph_out_tensors = _map_tensors(value=graph_out_tensors, fn=lambda tensor: tensor.contiguous())
```

## D-18. Keep class variables immutable and limited to class-level contracts; do not store mutable state or hoist local single-use constants onto classes

- **Source.** [Coding convention D-18](../../contribute-code/SKILL.md) (complements `D-04`).
- **Scope.** Added or modified class definitions and class attributes in this change (leave untouched legacy code alone).
- **Checks**
  - **Immutable after class definition.** Class variables such as `HardwareBackend.platform_name` should represent permanent class-level metadata or constants that are never reassigned or mutated at runtime after the class is defined.
  - **Do not hoist local single-use constants onto classes.** Reserve class variables for genuine class-level metadata, public contract tokens, or subclass-overridable hooks (such as `platform_name`, `runtime_cls`, `graph_cls`, or `ALL_PLATFORMS`). Do not promote single-method constants, driver bitmasks, or flags (e.g., `_CUDA_HOST_REGISTER_PORTABLE = 1`, `_CUDA_HOST_REGISTER_MAPPED = 2`) into class variables—write them inline at the call site with a concise comment so readers do not have to jump back to the class header.
  - **Do not use class variables as disguised globals.** Never store mutable runtime state—such as dictionaries, lists, sets, counters, caches, or runtime flags—on class attributes (e.g., `class Foo: _cache = {}`). Mutable class variables share the same hazards as module-level globals (`D-04`): cross-instance and subclass state leakage, concurrency races, and test pollution. Keep runtime state on instances initialized in `__init__` (`self._xxx`).
  - **Signal intent with `ClassVar` and immutable types.** Annotate read-only class constants with `typing.ClassVar[...]` and prefer immutable types (`str`, `int`, `float`, `bool`, `tuple`, `frozenset`). When process-wide shared state is needed, encapsulate it in an instantiable class held explicitly or exposed via `@lru_cache(maxsize=1)` rather than storing mutable containers on class attributes.
  - **Reasonable boundaries and exemptions.** Instance field declarations on `@dataclass`, `NamedTuple`, `TypedDict`, and `Enum` members are not shared mutable class variables (though mutable `@dataclass` defaults must still use `field(default_factory=...)`). If mutable class-level state is genuinely required, obtain explicit user confirmation as under `D-04`.

```python
# Avoid: storing mutable runtime state on classes, or hoisting single-use method flags to class variables.
class PlatformOpRegistry:
    _dispatchers: dict[str, object] = {}  # Shared across all instances and subclasses like a global.
    active_platform: Optional[str] = None


class CudaRuntime:
    _CUDA_HOST_REGISTER_PORTABLE: ClassVar[int] = 1  # Single-use local flag; keep inline instead.
    _CUDA_HOST_REGISTER_MAPPED: ClassVar[int] = 2


# Prefer: reserve class variables for class-level contracts (ClassVar), keep mutable state on instances,
# and write single-use flags inline with a brief comment.
class HardwareBackend:
    platform_name: ClassVar[str]


class CudaBackend(HardwareBackend):
    platform_name: ClassVar[str] = "cuda"


class CudaRuntime:
    def register_host_memory(self, address: int, size_bytes: int) -> None:
        # 1 (PORTABLE) | 2 (MAPPED)
        torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(address, size_bytes, 1 | 2))


class OpRegistry:
    def __init__(self) -> None:
        self._dispatchers: dict[str, OpDispatcher] = {}
        self._active_platform: Optional[str] = None
```

## D-19. Prefer annotating key local variables receiving function call returns (`a: Type = b()`)

- **Source.** [Coding convention D-19](../../contribute-code/SKILL.md) (complements `D-02`).
- **Severity.** **Recommended (not mandatory, follow whenever practical)**—in review-only mode, report as a readability suggestion rather than a standalone merge blocker; **when automatic edits are enabled, apply these annotations directly wherever the concrete type is clear and respects module layering**.
- **Scope.** Added or modified main framework flows, orchestration paths, public APIs, and reusable helpers in this change (leave untouched legacy code alone).
- **Checks**
  - **Prefer annotating non-obvious call returns.** When assigning the result of a function or method call whose concrete type is not immediately obvious from the right-hand side—such as factories, registry lookups, dynamic loaders, or cross-module helpers—prefer writing `var: Type = call(...)` whenever practical so readers reviewing a plain diff or skimming a core flow can follow the types without jumping to definitions.
  - **Avoid redundant noise.** Simple literals, built-ins, or direct constructor calls whose type is already explicit on the right-hand side (such as `registry = PlatformRegistry()`, `count = len(items)`, or `flag = False`) do not need redundant annotations; empty containers whose element type cannot be inferred (such as `modules: list[str] = []`) are still good candidates to annotate.
  - **Respect layering boundaries.** Never introduce upward or circular imports solely to annotate a local variable (e.g., Layer-0 infrastructure must not import `lightllm.server` or `lightllm.models`); instead, ensure the called helper itself carries an accurate return annotation.

```python
# Avoid: chaining factory and registry calls in a main flow without annotating received types.
def get_hardware_backend() -> HardwareBackend:
    platform_registry = get_platform_registry()
    op_registry = get_op_registry()
    spec = platform_registry.get(name=platform_name)
    backend_cls = spec.load_backend_cls()
    backend = backend_cls()
    return backend


# Prefer: annotate key call-return variables inline (a: Type = b()) so dataflow types read directly.
def get_hardware_backend() -> HardwareBackend:
    platform_registry: PlatformRegistry = get_platform_registry()
    op_registry: OpRegistry = get_op_registry()
    spec: PlatformSpec = platform_registry.get(name=platform_name)
    backend_cls: type[HardwareBackend] = spec.load_backend_cls()
    backend: HardwareBackend = backend_cls()
    return backend
```

## D-20. Add concise Chinese docstrings (Google-style I/O + bullet notes) for important or non-obvious new/modified functions

- **Source.** [Coding convention D-20](../../contribute-code/SKILL.md).
- **Severity.** **Recommended for missing docstrings (judgment-based, incremental only); mandatory for stale/misleading docstrings**—apply strictly to newly added or modified functions and methods in the diff; do **not** require or apply docstring rewrites on untouched legacy functions.
- **Scope.** Added or modified functions, methods, `@platform_op` / Triton kernel wrappers, abstract base interfaces, and orchestration entry points in this change.
- **Checks**
  - **Keep it tiered and concise ("enough is enough").** Judge by interface importance and whether inputs, outputs, and behavior are already clear from the name and `D-02` type annotations—avoid expanding every medium helper into a long docstring:
    - **Omit**: self-explanatory short private helpers, trivial properties, and subclass overrides (e.g. `AscendRuntime.empty_cache`) that match the base class contract unchanged (document only subclass-specific caveats or overrides).
    - **1–2 line summary**: ordinary functions whose purpose benefits from a brief Chinese description (keeping technical terms, identifiers, and formulas in English/backticks) without needing parameter lists.
    - **Full docstring**: important boundaries, multi-argument operators, or functions with non-obvious shapes, in-place behavior, side effects, sync/CUDA Graph constraints, or custom math.
  - **Use Google style for parameter inputs/outputs and a concise bullet list for supplementary notes.** Lead with a one-line summary of responsibility (never restating the function name), then clarify what the signature and types cannot express:
    - **Parameters, returns, and exceptions (Google style, all-or-nothing `Args:`):** Use `Args:` and `Returns:` (plus `Raises:` when non-obvious failure contracts exist) to document parameter/return semantics, tensor `shape`/`dtype`/contiguity/units, valid bounds, `None` meaning, and in-place mutation (e.g. `out is x`). When a 1–2 line summary suffices, omit the entire `Args:`/`Returns:` block; once you open an `Args:` block, list all parameters completely (keep obvious ones to a brief phrase rather than leaving half the signature undocumented) and do not duplicate `D-02` type annotations unless adding concrete detail such as shape/dtype.
    - **Supplementary notes (concise bullet list):** Use brief `- ` bullets when needed for cross-cutting behavior—side effects, state/lock ownership, GPU-CPU synchronization, CUDA Graph compatibility, fallback conditions, a **concise mathematical description or formula** (including computation order and key rounding semantics) for uncommon, custom, or fused operators (such as `gated_rms_norm`, variant norms, or quantized kernels), or a short concrete example (3–5 lines) for complex indexing, alignment/padding, or chunking math.
  - **Reserve "设计初衷" (design rationale) for major functions or explicit user requests.** Only include a "设计初衷" block on major entry points, core orchestration/base interfaces, or when the user explicitly asks for it; avoid padding ordinary functions with design-rationale essays.
  - **Distinguish missing vs. stale comments, and avoid boilerplate.** Never repeat the function name, duplicate `D-02` type annotations, or write zero-information lines (`device: 设备编号`, `Returns: 返回结果`). Inline comments inside function bodies should explain *why* (invariants, hardware constraints, sync/locking order), not translate code line by line. During review, only add or suggest missing docstrings for clearly important or non-obvious functions, whereas **any existing docstring rendered stale or contradictory by modified parameters, semantics, or side effects must be updated**.

```python
# Avoid: missing key contracts on a multi-argument op, or padding trivial helpers with empty Args/Returns / "设计初衷".
@platform_op(register_as_all=True)
def gated_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    z: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    gate_type: str = "silu",
    round_before_gate: bool = False,
) -> torch.Tensor:
    """执行 gated_rms_norm。"""
    ...


def _normalize_device_id(device: int) -> int:
    """归一化设备编号。

    Args:
        device: 设备编号。

    Returns:
        设备编号。

    设计初衷：
    - 为了统一设备编号格式...  # 简单私有函数不要强加“设计初衷”或零信息量复述
    """
    return device


# Prefer: one-line summary + concise bullet math notes + Google-style Args/Returns; omit boilerplate on trivial overrides.
@platform_op(register_as_all=True)
def gated_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    z: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    gate_type: str = "silu",
    round_before_gate: bool = False,
) -> torch.Tensor:
    """执行带门控与可选分组的 RMSNorm。

    数学定义（按组大小 ``G = group_size or N`` 在 FP32 下计算
    ``RMSNorm_G(u) = u / sqrt(mean(u^2) + eps)``，门控 ``g = silu(z)`` 或 ``sigmoid(z)``）：
    - ``norm_before_gate=True``：``y = (RMSNorm_G(x) * weight + bias) * g``；
    - ``norm_before_gate=False``：``y = RMSNorm_G(x * g) * weight + bias``；
    - ``round_before_gate=True``：在乘 ``weight`` 前（以及 ``norm_before_gate=True`` 时乘 ``g`` 前）
      按 ``x.dtype`` 舍入以对齐 Triton 实现。

    Args:
        x: 输入张量，末维为 ``N``（支持 2D/3D 与非连续切片）。
        weight: 缩放权重，形状 ``(N,)``。
        bias: 可选偏置，非 ``None`` 时形状为 ``(N,)``。
        eps: 方差数值稳定项。
        z: 门控张量，与 ``x`` 元素总数一致且末维为 ``N``（支持 2D/3D 与非连续切片）。
        out: 可选输出缓冲区，形状须与 ``x`` 一致（支持原地 ``out is x``）；
            非 ``None`` 时写入并返回 ``out``（输出 dtype 取 ``out.dtype``）。
        group_size: 分组归一化大小，须整除 ``N``；为 ``None`` 时按整维 ``N`` 归一化。
        norm_before_gate: ``True`` 表示先归一化再乘门控，``False`` 表示先乘门控再归一化。
        gate_type: 门控激活类型，仅支持 ``"silu"`` 或 ``"sigmoid"``。
        round_before_gate: 是否按 ``x.dtype`` 执行中间舍入（对齐 Qwen4 Triton 语义）。

    Returns:
        与 ``x`` 同形状的归一化结果张量；若传入 ``out`` 则直接返回 ``out``，空张量直接返回空输出。
    """
    ...


class AscendRuntime(HardwareBackendRuntime):
    # 与基类契约完全一致的简单覆写直接省略重复 docstring
    def empty_cache(self) -> None:
        torch.npu.empty_cache()
```

## D-21. Name multi-option switches after the dimension as an extensible mode parameter, not a concrete-scheme boolean

- **Source.** Review-specific rule.
- **Scope.** Naming and typing of added or modified function parameters, local variables and `@triton.jit` compile-time switches.
- **Checks**
  - **Distinguish binary predicates from extensible choice dimensions.** Reserve `bool` for genuinely binary on/off semantics. When a variable or parameter selects among multiple implementation, quantization or algorithm variants, do not name a `bool` after one specific variant (such as `nvfp4 = False` or `use_v2 = False`). Name it after the **abstract dimension** (such as `quant_mode`, `layout_mode` or `QUANT_MODE: tl.constexpr`) using self-describing literal or enum values (such as `"none"`, `"fp8"`, `"nvfp4"`).
  - **Why.** With a concrete-scheme boolean, `False` hides what actually happens (another default scheme or no transformation at all, which misleads readers on inapplicable paths) and forces breaking signature changes once a third option is introduced. Dimension-named mode parameters keep every path explicit and extensible.
  - **Reasonable boundary.** Inherently binary flags (such as `causal: bool`, `is_prefill: bool`, `has_sinks: bool` or `write: bool`) should stay `bool`.

```python
# Avoid naming a multi-option switch after one concrete variant; False is ambiguous and non-extensible.
nvfp4 = False
if need_quant:
    nvfp4 = ...
_pack_kernel[(n,)](..., NVFP4=nvfp4)


# Prefer a dimension-named mode parameter whose values are self-describing and extensible.
quant_mode = "none"
if need_quant:
    quant_mode = "nvfp4" if isinstance(state, NVFP4State) else "fp8"
_pack_kernel[(n,)](..., QUANT_MODE=quant_mode)
```

## D-22. Avoid bare `*` keyword-only separators in function declarations

- **Source.** Review-specific rule.
- **Scope.** Newly added or modified function and method declarations in the diff (leave untouched legacy signatures alone).
- **Checks**
  - **Avoid bare `*,` in parameter lists.** Do not insert a standalone `*` separator (such as `def fn(a, b=0, *, c, d=1):` or `def fn(*, a, b):`) just to force keyword-only calls or to place a required parameter after optional defaulted ones. Such signatures hurt readability and look awkward.
  - **Put required parameters first and rely on `D-02`.** Order all required parameters before optional parameters with default values. LightLLM already enforces named-argument calls (`param=value`) via `D-02` rather than relying on syntactic `*,` barriers.
  - **Reasonable boundaries.**
    - Keyword parameters that follow a genuine variadic `*args` (such as `def wrapper(*args, flag: bool = False):`) are standard Python syntax, not a bare `*` separator.
    - Subclass overrides or callbacks that must match an untouched base-class, standard-library, or third-party signature already containing `*,` are exempt.
    - Do not reorder parameters of existing public or cross-module APIs without checking callers; in automatic-edit mode, confirm with the user before changing public or external signatures.

```python
# Avoid: inserting a bare `*,` separator mid-signature (especially to put a required param after defaults).
def create_gdn_state(
    config: ConvSSMStateConfig,
    request_capacity: int,
    mtp_step: int = 0,
    *,
    device: str | torch.device,
    ssm_state_mode: str = "native",
) -> GDNState:
    ...


# Prefer: declare required parameters before optional defaults and rely on D-02 named arguments at call sites.
def create_gdn_state(
    config: ConvSSMStateConfig,
    request_capacity: int,
    device: str | torch.device,
    mtp_step: int = 0,
    ssm_state_mode: str = "native",
) -> GDNState:
    ...
```
