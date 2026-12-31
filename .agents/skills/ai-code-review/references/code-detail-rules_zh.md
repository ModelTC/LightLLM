# Step 4 代码实现细节规则

[English](code-detail-rules.md) | 简体中文

本文件汇总自仓库 [开发约定](../../contribute-code/SKILL_ZH.md)，用于 Step 4（代码实现细节 Review）。若与开发约定存在差异，以 [开发约定](../../contribute-code/SKILL_ZH.md) 为权威来源。

> [!IMPORTANT]
> 本文件全部规则**严格采用增量检查**：只检查（及在自动化模式下修改）本次 diff 新增或修改的代码（新函数、新调用、新结构定义、新文件及被修改字段）。**不对未改动的老代码执行这些检查**，也不要求顺手改造或搬动历史代码。

## D-01：Config、Metadata 与 Inputs 成员必须有中文注释

- **来源**：[开发约定 D-01](../../contribute-code/SKILL_ZH.md)
- **适用范围**：新增或修改的 `*Config`、`*Metadata`、`*Inputs` 以及同类的 `*BuildInfo`、状态配置类、`dataclass` 等结构定义对象。
- **检查要点**：
  - 每个属性成员必须单独配备清晰的中文注释，不要把多个字段合并写在一条模糊注释下。
  - 注释需说明字段的业务/算法含义、在何处/由谁消费，以及必要的单位、边界或张量形状/dtype 约定（例如 `[batch_size]` 还是 `[num_tokens]`、是否包含 padding 或 tail 等）。
  - 已有字段发生语义或命名变化时，同步更新对应的中文注释。

```python
@dataclass
class VerifyInputs:
    # 待校验 token ID 序列，shape=[num_tokens], dtype=int64，不包含 padding，由 verify kernel 消费
    token_ids: torch.Tensor
    # 每个请求在本次批次中的有效长度，shape=[batch_size], dtype=int32，由 scheduler 与 attention 消费
    seq_lens: torch.Tensor
```

## D-02：新代码的命名参数与类型标注

- **来源**：合并自 [开发约定 D-02](../../contribute-code/SKILL_ZH.md)与 Review 自定义阈值（`>= 3` 参必命名；**本条审查口径覆盖开发约定对普通 `< 3` 参调用的全量命名要求**）
- **适用范围**：本次改动中新写的函数调用、Triton kernel 调用和新写的函数签名（旧代码既有调用和签名保持不动）。
- **检查要点**：
  - **普通新函数调用**：实参数量 `>= 3` 时，**必须**显式写成 `param_name=value` 形式；实参数量 `< 3` 时不强制命名。
  - **Triton 算子调用**：保持**全量命名**。`kernel[grid](...)` 中的张量、标量、`tl.constexpr` 参数（包括 `TOPK`、`BLOCK` 等）以及 `num_warps` 等启动参数都须写成 `param_name=value`。
  - **避免隐式展开传参**：如非必要，不要用 `*args`、`*activations`、`**kwargs` 把一组参数展开传进去，避免隐藏真实参数列表。
  - **参数与返回值类型标注**：新写的函数与方法（尤其是主框架流程、抽象基类、公共接口与被多处复用的工具函数）的参数和**返回值**都必须带完整类型标注（无返回值显式标注 `-> None`）。
  - **避免泛滥使用 `Any`**：返回值类型应尽量准确，不要用 `-> Any` 敷衍具有明确结构或方法契约的对象；多硬件/多态抽象接口优先使用具体类型、`Protocol`、`TypedDict` 或 `TypeVar`/`ParamSpec` 泛型表达调用方实际依赖的契约，方便阅读与 IDE 补全跳转。
  - **主框架链路类型连贯**：当主框架复用流程调用尚未标注返回类型的既有工具函数时，优先在安全范围内为被调复用函数补全返回类型（或在主流程关键接收变量上标明类型），避免类型链在主流程中断裂。
  - **豁免范围**：Python 内置函数（如 `len`、`min`、`isinstance`、`str`）、C/第三方库的 positional-only 参数，以及不涉及歧义的单参惯用方法调用（如 `.append(x)`）豁免命名参数检查。

```python
def run_pack(src: torch.Tensor, dst: torch.Tensor, num_tokens: int) -> None:
    # 普通函数 >= 3 个实参：必须显式命名
    result = build_prompt(
        req_id=req_id,
        messages=messages,
        tools=tools,
        enable_thinking=enable_thinking,
    )
    # 避免：build_prompt(req_id, messages, tools, enable_thinking) 或 build_prompt(*args, **kwargs)

    # 内置函数 / < 3 参普通调用：不强制命名
    count = len(result)
    limit = min(num_tokens, count)

    # Triton 调用：无论参数数量均须全量命名
    _pack_kernel[(limit,)](
        src_ptr=src,
        dst_ptr=dst,
        num_tokens=limit,
        BLOCK=128,
        num_warps=4,
    )
    # 避免：_pack_kernel[(limit,)](src, dst, limit, 128, num_warps=4)
```

## D-03：测试代码不进正式实现

- **来源**：[开发约定 D-03](../../contribute-code/SKILL_ZH.md)
- **适用范围**：正式路径代码（非测试/benchmark 目录）。
- **检查要点**：
  - 正式路径不保留只为测试、benchmark 或对照方便而存在的函数、参数和分支。
  - 需要此类行为时，应在测试或 benchmark 中自行实现并调用正式接口。
  - 正式接口的参数须对应真实推理会传入的数据，不为测试场景增加可选参数。

```python
# 避免：正式接口增加仅测试使用的参数和分支
def build_batch(req_ids: list[int], force_dummy_for_test: bool = False) -> Batch:
    ...


# 推荐：正式接口只保留真实推理参数，对照/构造逻辑放在测试文件中
def build_batch(req_ids: list[int]) -> Batch:
    ...
```

## D-04：不随意定义全局变量和全局常数

- **来源**：[开发约定 D-04](../../contribute-code/SKILL_ZH.md)
- **适用范围**：模块顶层（除非用户明确要求）。
- **检查要点**：
  - 不要随意在模块顶层定义全局变量（如模块级可变状态、全局字典/列表/缓存单例）或全局常数（如顶层配置常量、魔法数字别名）。
  - 配置、阈值、分块大小或状态优先通过参数显式传递，或放在类/配置对象/局部作用域内部定义；特别是描述模块行为、数据布局或资源预算的默认常数，应归属到对应的配置类（如 `*Config` / `*AttConfig`）作为带默认值字段并在构造期校验，既避免散落为模块顶层全局常量，也天然保留外部调用方按需传入覆盖的能力。
  - 不要为了复用顺手把局部值抽成模块顶层的全大写常数，也不要自行引入隐藏的模块级可变全局状态。
  - 如确有必要新增模块级全局变量或全局常数，须先得到用户明确同意或指令。
  - **核查方式与豁免**：审查时须逐文件扫描本次 diff 新增/修改的模块顶层赋值（`Assign`/`AnnAssign`），不要仅靠肉眼跳过；`logger`、`__all__` 及类型定义（如 `TypeAlias`、`TypeVar`、`ParamSpec`）豁免。
  - **自动化处置边界**（允许自动修改时）：
    - **直接自动修改**：仅在本文件、本类或本模块默认参数内使用的阈值、重试次数、默认配置常量，直接内联为参数默认值、局部变量或类属性（同步更新本次 diff 内的测试引用）；
    - **留待用户确认**：确实需要跨对象/跨模块共享的可变进程级全局状态（如全局锁、限频时间戳、缓存单例），或涉及对外公开契约/需与相邻模块既有公开常量对齐的顶层常量。

```python
# 避免：模块顶层新增未要求的全局常数或可变缓存
_DEFAULT_BLOCK_SIZE = 128
DEFAULT_STAGED_BYTES = 64 * 1024 * 1024
_TEMP_CACHE: dict[str, object] = {}


# 推荐：归属到对应配置类字段或函数参数默认值，既无全局常量又允许外部传入覆盖
@dataclass(frozen=True)
class MyBackendConfig:
    # 临时缓冲区大小（字节），支持调用方按显存预算覆盖。
    staged_bytes: int = 64 * 1024 * 1024


def process_items(items: list[int], block_size: int = 128) -> None:
    ...
```

## D-05：公开在前，私有在后

- **来源**：[开发约定 D-05](../../contribute-code/SKILL_ZH.md)
- **适用范围**：新写的文件、类和代码块。
- **检查要点**：
  - 文件中对外的函数、类、常量放在前面，只给本文件用的函数和常量放在后面（涉及常量时仅适用于按 `D-04` 确需保留的顶层常量，不鼓励新增顶层常量）。
  - 类中同样保持公开方法在前、私有方法在后。
  - 强内聚的代码块可以放在一起并用块注释与其他代码分开，但块内仍须保持公开在前、私有在后。
  - 修改旧代码时，不要为了调整顺序去搬动本次没碰到的声明。

```python
def capture_output_logprobs(...) -> None:
    ...


# --- 采样 logprob 的分段 kernel ---
def _output_logprobs_partial(...) -> None:
    ...


def _output_logprobs_finish(...) -> None:
    ...
```

## D-06：节点内 ZMQ 必须成功（fail-fast）

- **来源**：[节点内通信 D-06](../../contribute-code/references/service-internal-ipc_zh.md)
- **适用范围**：`lightllm/server/**/*.py` 中同一服务进程之间的内部 ZMQ 通道。
- **检查要点**：
  - 节点内 ZMQ 是受信任的内部通道，接口只负责收发对象。
  - 发送、接收、反序列化失败时，必须记录一条带地址和异常的日志，然后调用 `os._exit(1)` 让进程退出。
  - 启动阶段尚未向 launcher 回报 `init ok` 时，绑定失败继续把异常抛给启动流程，由其结束进程。
  - 禁止为该通道加重试、`sleep` 后再试、丢弃消息后继续，或捕获后只打日志。
  - 取消任务时的 `CancelledError` 须继续往外抛（代表进程正在退出，不是通道损坏）。

```python
def send(self, message: object) -> None:
    try:
        self._socket.send(pickle.dumps(message))
    except Exception as exc:
        logger.exception(f"service ipc send failed, address={self._address}: {exc}")
        os._exit(1)
```

## D-07：非必要不要抽取过多小函数（尤其是私有小函数）

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新写的代码。
- **检查要点**：
  - 如非必要，不要把原本简短、直线化的逻辑拆成大量小函数，尤其是**只在一处调用的私有小函数**，否则会让读者在函数间频繁跳转，极大降低可读性。
  - 优先把短小、与主流程强相关的步骤直接内联写在主流程里，保持自上而下的连续阅读体验。
  - 仅在以下情况才抽取函数：确实在多处有稳定复用、自身职责独立且逻辑较复杂，或属于 [simplification-rules_zh.md](./simplification-rules_zh.md) 中明确需要拆分隔离的场景（如 `S-01` 算子快慢路径拆分）。

```python
# 避免：为了几行单次使用逻辑拆出多个私有小函数，阅读时反复跳转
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


# 推荐：简单、单次使用的逻辑直接内联，主流程一眼读完
def prepare_request(req: Req) -> PreparedReq:
    prompt = req.prompt.strip()
    tokens = req.tokenizer.encode(prompt)
    max_len = min(req.max_new_tokens, req.limit)
    return PreparedReq(tokens=tokens, max_len=max_len)
```

## D-08：Triton 算子避免提前将 `load` 出来的索引向量转为 `int64`

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的 Triton kernel 地址偏移与索引计算代码。
- **检查要点**：
  - **不要提前拓宽并长期持有 `int64` 索引向量**：如果 `tl.load(...)` 得到的索引向量 `idx`（或 `tl.arange` 构造的向量）只在大 stride 乘法处需要 64 位寻址，不要把变量本身直接写死为 `idx = tl.load(...).to(tl.int64)` 跨多处存活；优先保持 `idx` 为 `int32`，改为**转换标量 stride**（`tl.cast(stride, tl.int64)`）或在乘法处按需提升。
  - **原因**：在 GPU kernel 中提前将整条索引向量转为 `int64` 并跨多个使用点存活，会让 64 位寄存器生命周期拉长、增加寄存器占用（实测 H200 / Triton 3.6.0，`num_warps=1` 的 128 元素向量微基准中，`idx = tl.load(...).to(tl.int64)` 占 `n_regs=34`，而仅转换标量 stride 或仅在乘法处内联 `.to(tl.int64)` 均保持 `n_regs=32`）。
  - **注意事项（必核查）**：
    1. **`tl.constexpr` 的 Python `int` 默认不是 `int64`**：只要数值能放进 `int32`（例如 `stride = 2 ** 23`），Triton 会按 `int32` 处理，`int32_idx * constexpr_stride` 仍会溢出（实测 `383 * 2**23` 不转时得到 `-1082130432`，加 `tl.cast(stride, tl.int64)` 后得到 `3212836864`）。因此“保持 `idx` 为 `int32`”的前提是**确认相乘的 `stride` 本身确实是 `tl.int64`**（运行时 `int64` 参数或显式 `tl.cast(stride, tl.int64)`）。
    2. **核查乘上 stride 之前的中间子表达式**：例如 `((a + b) * c) * stride_i64` 中，如果 `(a + b) * c` 本身就可能超过 `2**31 - 1`，或者某个偏移表达式根本没有 `int64` stride（如连续输出下标 `((seq_start + token_idx) * head_num + head_id) * head_dim`），则仍须在可能溢出之前引入 `int64`——优先转其中的**标量因子**（如 `seq_start`），而非整条向量。
    3. **最终以实际编译的 `n_regs`/`n_spills` 与溢出单测为准**：修改前后可对比 Triton 编译产物的寄存器占用，并覆盖超出 `int32` 范围的 stride/偏移回归用例。

```python
# 避免：提前把 load 出来的索引向量整体转为 int64 并跨多处复用（拉长 64 位寄存器生命周期）
idx = tl.load(idx_ptr + offs).to(tl.int64)
a = tl.load(out_ptr + idx * stride)
b = tl.load(out_ptr + idx)

# 推荐：索引向量保持 int32，只把标量 stride 转为 int64（同时防止 tl.constexpr int32 溢出）
idx = tl.load(idx_ptr + offs)
stride_i64 = tl.cast(stride, tl.int64)
a = tl.load(out_ptr + idx * stride_i64)
b = tl.load(out_ptr + idx)
```

## D-09：Triton 算子避免将可能频繁变化的参数标记为 `tl.constexpr`

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的 Triton kernel（`@triton.jit` 函数签名、`do_not_specialize` 与 `kernel[grid](...)` 调用）。
- **检查要点**：
  - **严格区分编译期结构常量与运行时参数**：只有取值集合小且稳定、且确实被编译期语义或分块形状依赖的参数（如 `BLOCK`、`DIM`/`HEAD_DIM`、`tl.arange(0, ...)` 的长度、`tl.dot` 的分块尺寸、少量布尔开关如 `CAUSAL`/`SHARED`/`MASK_EMPTY`）才应标记为 `tl.constexpr`。
  - **禁止把可能频繁变化或取值空间大的参数标为 `tl.constexpr`**：否则运行期间不同请求/批次会持续触发 Triton JIT 重编译，造成显著延迟抖动甚至编译缓存膨胀。典型反例包括：
    - 动态长度、数量与分片数：如 `seq_len`、`max_kv_len`、`num_tokens`、`batch_size`、`tiles`、`splits`（尤其是由 `cdiv`/`min` 等算出的任意整数）；
    - 动态窗口、边界或浮点标量：如会随请求或层配置变化较多取值的 `left`/`right`、`scale`、阈值等；
    - stride 参数：经常变化的 stride 仍应作为运行时 `int`（可能超过 `int32` 范围或与 `int32` 索引相乘溢出的外层 stride 标为 `tl.int64`，因 Triton 3.6 中 `: int` 会在发射时按 `i32` 校验并在 `>= 2**31` 时抛 `OverflowError`）传入；**对于不怎么变化的 stride，允许按 `D-11`（优先级高于本条）单独作为 `tl.constexpr` 传入**（禁止打包成 tuple）。
  - **同步核查普通标量的隐式特化**：Triton 默认会对运行时整数参数做特化（如 `== 1` 或 `% 16 == 0`），导致在 `1`、16 的倍数与非对齐值之间切换时仍可能反复编译。对于经常波动且不依赖特化优化的整数标量（如 `count`、`tiles`、`splits`、`capacity`、`batch`），应显式放入 `@triton.jit(do_not_specialize=[...])`。
  - **需要编译期固定长度时优先按桶/2 的幂对齐**：例如传入 `BLOCK = triton.next_power_of_2(splits)` 作为 `tl.constexpr`，而将真实的 `splits` 作为普通运行时参数（配合 `do_not_specialize`）传入并做 mask。
  - **例外情况**：若出于实测性能收益确需保留枚举型 `tl.constexpr`，须确认取值集合有明确且较小的上界，并说明最大编译变体数量。

```python
# 避免：将随请求/批次变化的真实长度或分片数标为 tl.constexpr，运行中会反复触发重编译
@triton.jit
def _reduce_splits(
    MID: tl.tensor,
    LSE: tl.tensor,
    OUT: tl.tensor,
    SPLITS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
):
    ...


# 推荐：仅将对齐后的编译期块大小保留为 tl.constexpr，动态值改为运行时参数并按需取消隐式特化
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

## D-10：Triton 算子参数命名与顺序（仅常量大写且靠后放置）

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的 Triton kernel（`@triton.jit` 函数签名及对应的 `kernel[grid](...)` 调用）。
- **检查要点**（**优先级说明**：stride 参数的特殊规则见 **`D-11`**，其优先级高于本条）：
  - **仅非 stride 的编译期常量可用大写开头或全大写**：除 `D-11` 规定的 `tl.constexpr` stride 外，只有标注为 `tl.constexpr` 的编译期常量参数允许使用全大写或大写字母开头命名（如 `HEADS`、`DIM`、`BT`、`BLOCK`、`GROUPS`）；其余非 `tl.constexpr` 的运行时参数（包括张量指针、运行时标量）以及**所有 stride 参数（无论是否为 `tl.constexpr`）**一律使用**全小写 `snake_case`**，提升可读性。
  - **非 stride 常量参数统一靠后**：参数列表按“运行时参数（张量、紧随其后的 stride 与其他标量）在前 → 非 stride 的 `tl.constexpr` 常量在后”排列，不要把普通 `tl.constexpr` 常量穿插在运行时参数中间或前面（`num_warps`、`num_stages` 等启动参数继续放在调用末尾）；`tl.constexpr` stride 仍须紧邻所属 tensor，详见 `D-11`。
  - **同步更新调用与装饰器**：重命名 `@triton.jit` 参数时，须同步更新对应的 `kernel[grid](...)` 全量命名参数调用（见 `D-02`）以及 `@triton.jit(do_not_specialize=[...])` 中的参数名（见 `D-09`）。

```python
# 避免：非 constexpr 的张量/标量参数也用大写或首字母大写，且 stride 打包成大写 tuple 常量并远离 tensor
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


# 推荐：stride 按维度单独小写紧跟 tensor（不常变化时可标 tl.constexpr，详见 D-11），其余常量统一大写靠后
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

## D-11：Triton 算子 stride 参数的特殊规则（优先级高于 `D-09` / `D-10`）

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的 Triton kernel（`@triton.jit` 函数签名及对应的 `kernel[grid](...)` 调用）。
- **优先级声明**：针对 stride 参数，本条规则**优先级高于 `D-09`、`D-10` 中的一般常量规范原则**（允许不常变化的 stride 标为 `tl.constexpr`，且不受“常量须大写、须放末尾”约束）。
- **检查要点**：
  - **按稳定性选择是否作为常量**：
    - 经常变化的 stride：使用运行时 `int` 参数传入（可能超过 `int32` 范围或与 `int32` 索引相乘溢出的外层 stride 标为 `tl.int64`）。
    - 不怎么变化、取值集合小且稳定的 stride（如静态 KV cache stride、`req_to_token_indexs` stride、固定连续维 `stride_d == 1`）：**建议**标记为 `tl.constexpr`（编译期常量折叠可减少寄存器占用与 spill，尤其在循环内高频寻址且寄存器吃紧的算子中效果明显；如实测 H200 / Triton 3.6.0 `dim=128` 下，`_dequantize` 从 `72 regs` 降至 `64 regs`，`_prefill` `n_spills` 从 `124` 降至 `54`，`_decode` `n_spills` 从 `152` 降至 `62`）。但并非所有轻量算子都会下降（如 `_quantize` 从 `29` 变为 `31`，仍为 `0 spill`），因此作为**建议**而非强制，必要时以实际 `n_regs`/`n_spills` 为准。
  - **禁止以 tuple 打包传入**：即使标为 `tl.constexpr`，stride 也必须**按维度单独传入**（如 `k_stride_t: tl.constexpr, k_stride_h: tl.constexpr, k_stride_d: tl.constexpr`），不要打包成 `KS: tl.constexpr`、`META_STRIDES: tl.constexpr` 等 tuple。
  - **命名一律小写**：即使是 `tl.constexpr` stride，也**不得大写**，统一使用全小写 `snake_case`（如 `k_stride_t`、`table_stride_r`）。
  - **位置紧邻所属 tensor**：即使是 `tl.constexpr` stride，也**不得移到参数列表末尾**，必须紧跟在对应的 tensor 参数后面（多个 1D 张量共享同一语义 stride 时，将该组张量连续排列后紧接对应 stride 参数），避免把 tensor 和 stride 隔开。
  - **兼顾 `D-08` 溢出安全**：`tl.constexpr` 的 Python `int` 默认按 `int32` 处理，凡可能与 `int32` 索引相乘溢出的 `tl.constexpr` stride（如 `k_stride_t`、`v_stride_t`），核内须显式 `tl.cast(k_stride_t, tl.int64)`（保持索引向量本身为 `int32`）。调用处 `kernel[grid](...)` 保持与签名一致的成对顺序（见 `D-02`）。

```python
# 避免：stride 打包成大写 tuple 常量，且与对应 tensor 分隔较远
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


# 推荐：stride 单独传入、一律小写、紧跟所属 tensor（稳定 stride 可标 tl.constexpr），其他常量大写靠后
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

## D-12：环境变量统一通过 `lightllm/utils/envs_utils.py` 读取或新增，并附详细注释与文档

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的环境变量读取、校验及开关判断（不对未改动的老代码执行检查或迁移）。
- **检查要点**：
  - **禁止在业务模块散落 `os.getenv` / `os.environ`**：无论是布尔开关（`True`/`False`、`1`/`0`、`ON`/`OFF`）还是数值/字符串配置，统一通过 `lightllm/utils/envs_utils.py` 暴露的方法读取，不在业务模块内直接调用 `os.getenv(...)` 或各自重复实现解析函数。
  - **布尔开关一律复用 `enable_env_vars`**：对于 `True`/`False` 类开关，直接复用 `lightllm/utils/envs_utils.py` 中的 `enable_env_vars("LIGHTLLM_XXX")`；**不推荐**为了 `0/1/true/false/on/off/yes/no` 校验或自定义布尔解析单独再写一个 `is_xxx_enabled()` / `raw in (...)` 函数（即使写在 `envs_utils.py` 里也不推荐）。
  - **非布尔环境变量在 `envs_utils.py` 中新增专用函数**：仅当环境变量为整数、浮点、枚举或字符串等非布尔类型时，才在 `lightllm/utils/envs_utils.py` 中新增具名 helper 函数（带完整类型标注，并按需决定是否加 `@lru_cache(maxsize=None)`）。
  - **每个新增环境变量必须有详细注释与文档**：
    - 须清晰说明：**① 作用与解决的问题**、**② 价值/预期收益与适用场景**（必要时附实测数据或权衡）、**③ 默认值、合法取值/单位与边界/异常行为**（含是否需重启生效）、**④ 关键约束/副作用或回退条件**（布尔开关写在 `enable_env_vars` 调用点附近，必要时同时在 `envs_utils.py` 登记说明；非布尔开关写在对应 helper 的中文 docstring/注释中）。
    - 面向用户或运维的环境变量，须同步更新**中英文** `docs/` 对应文档（如 `docs/CN/source/tutorial/api_server_args.rst` 与 `docs/EN/source/tutorial/api_server_args.rst`，或其他相关特性/部署文档），补充其作用、价值、默认值、生效方式与使用约束。

```python
# 避免：在业务模块中直接读取 os.getenv，或为布尔开关重复编写自定义解析与校验函数
# （即使把下面这种 raw in (...) 布尔解析搬进 envs_utils.py 也不推荐）
def is_fused_flashinfer_softmax_enabled() -> bool:
    raw = os.getenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", "0").strip().lower()
    if raw in ("0", "false", "off", "no", ""):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    raise ValueError(
        f"LIGHTLLM_FUSED_FLASHINFER_SOFTMAX must be boolean (0/1/true/false/on/off/yes/no), got {raw!r}"
    )


# 推荐 1：布尔开关统一直接复用 envs_utils.enable_env_vars，并附详细注释说明作用、价值与约束
from lightllm.utils.envs_utils import enable_env_vars

# 环境变量 LIGHTLLM_FUSED_FLASHINFER_SOFTMAX（默认 False，重启生效，取值遵循 enable_env_vars: ON/TRUE/1）：
# 作用：在非 greedy 采样热路径中用 flashinfer.sampling.softmax 融合原地 logits.div_ + torch.softmax。
# 价值：减少一次 [batch, vocab] FP32 logits 的 HBM 读写；H200 微基准（V=128K~152K, B=1~128）实测约 1.8x~2.5x 加速。
# 约束：仅作用于 CUDA FP32 连续、无约束、非全 greedy、未请求 top-k logprobs 且 temperature >= 0.1 的请求。
use_fused_softmax = enable_env_vars("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX") and ...


# 推荐 2：非布尔类型环境变量（int/float/str 等）在 lightllm/utils/envs_utils.py 中新增 helper 并写明作用与价值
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

## D-13：类成员初始化禁止用 `max`/`min` 强行钳制参数范围

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的类 `__init__` 等成员初始化逻辑（不对未改动的老代码执行检查或修改）。
- **检查要点**：
  - 在类成员初始化时，不要使用 `max(0, int(x))`、`max(1, x)`、`min(limit, x)` 等方式默默将参数强制钳制到看似合理的范围，避免掩盖调用方的传参错误。
  - 直接赋值给成员属性；如果参数存在取值范围限制，直接用 `assert` 断言明确暴露问题。
  - 仅在需求或外部契约明确规定必须做饱和截断/钳制（并在注释或文档中写明）时例外。

```python
# 避免：初始化时用 max 强行钳制参数范围，掩盖非法输入
class ShmPageManager:
    def __init__(self, num_pages: int):
        self.num_pages = max(0, int(num_pages))


# 推荐：有范围限制时直接 assert 断言，再直接赋值
class ShmPageManager:
    def __init__(self, num_pages: int):
        assert num_pages >= 0, f"num_pages must be non-negative, got {num_pages}"
        self.num_pages = int(num_pages)
```

## D-14：RPyC 输入输出优先按值传递，禁止在远程 `netref` 上做业务操作

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的 RPyC `@rpyc.exposed` 服务端方法及客户端 RPC 调用（不对未改动的老代码执行检查或修改）。
- **检查要点**：
  - 在进入核心业务逻辑前，对 RPyC 接口的**输入参数与返回值**统一确保为本地值对象（不要直接持有或在远程 `netref` 代理对象上做遍历、修改、比较等操作，避免隐藏的跨进程往返与并发问题）。
  - 接口契约优先使用 RPyC brine 可直接按值序列化的不可变类型（`str`、`int`、`float`、`bool`、`bytes`、`None` 以及由它们组成的 `tuple`），并在启用 `pickle` 的通道或存在代理风险时在边界处显式调用 `obtain(...)`。
  - **注意 `allow_pickle=False` 边界**：`rpyc.utils.classic.obtain` 底层依赖 `pickle.loads(pickle.dumps(proxy))`；若两端配置了 `allow_pickle=False`，严禁传递 `list`/`dict` 等可变对象（会变成 `netref` 并在 `obtain(...)` 时抛 `ValueError: pickling is disabled`），必须改为 `tuple` 等值类型。

```python
# 避免：在 allow_pickle=False 下传入 list 等可变对象，或直接操作可能为 netref 的入参/返回值
@rpyc.exposed
def release_pages(self, page_indexes):
    for p in page_indexes:  # 若为 netref，逐元素访问会触发远程 RPC
        ...


# 推荐：契约使用不可变值类型（tuple/int/str 等），并在 RPC 边界统一先 obtain
@rpyc.exposed
def release_pages(self, page_indexes) -> None:
    pages = tuple(int(p) for p in obtain(page_indexes))
    ...
```

## D-15：如非必要，禁止使用 `getattr` 读取 `args` 等参数对象的属性

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的代码（不对未改动的老代码执行检查或修改）。
- **检查要点**：
  - 如非必要，不要使用 `getattr(args, "foo", default)` 读取 `args`、`config`、参数对象或内部对象的已知属性；优先直接用 `args.foo` 访问。
  - 直接访问能尽早暴露字段拼写错误、契约缺失或未初始化问题，避免被默认值静默掩盖。
  - 仅在属性名确实是运行时动态字符串，或对象契约明确为可选/多态（且无统一接口）时才允许使用 `getattr`。

```python
# 避免：对已知参数对象使用 getattr 加默认值兜底，掩盖拼写错误或缺失字段
if getattr(args, "output_constraint_mode", None) == "xgrammar" and getattr(args, "run_mode", None) in (
    "normal",
    "prefill",
    "decode",
):
    ...


# 推荐：直接通过属性访问
if args.output_constraint_mode == "xgrammar" and args.run_mode in ("normal", "prefill", "decode"):
    ...
```

## D-16：新增或修改模型的 Prefill 路径必须显式支持 `@eager_on_prefill_graph`

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增的模型，或新增/修改的模型 Prefill 前向路径（`context_forward`、`context_attention_forward`、`_context_attention_kernel`、线性/稀疏注意力、多模态特征注入等；不对未改动的老代码执行检查）。
- **检查要点**：
  - `PrefillAttentionBackend.forward` 不做隐式自动断图；所有在 Prefill CUDA Graph 捕获期间无法入图的动态步骤，都必须显式接入 `lightllm.common.basemodel.prefill_cuda_graph.eager_on_prefill_graph`。
  - **标准 Attention Backend 调用（无前置动态逻辑）**：在图内预分配 `out` 后，统一经由 `TransformerLayerInferTpl._run_att_backend(backend=..., infer_state=..., att_inputs=..., out=...)` 调用（该基类方法已带 `@eager_on_prefill_graph`）；**禁止**在 Prefill 路径中直接裸调 `backend.forward(...)`。
  - **带前置动态逻辑或非 Attention 的动态算子**（如 MLA KV 解压、Sparse MLA / QSA 动态 indexer、多模态特征叠加等依赖运行时 seq_len/缓存元数据或 host 同步的步骤）：必须将动态逻辑收口到**原地写入 `out`（无返回值）且参数包含 `infer_state`** 的函数/方法上，并显式添加 `@eager_on_prefill_graph`；外层在图内完成可捕获投影与输出张量预分配。
  - **禁止手写图捕获分支**：不要在模型层里手动判断 `torch.cuda.is_current_stream_capturing()` 或手工拆段/调用 `tensor_to_no_ref_tensor`。
  - **豁免范围**：纯 Decode 草稿层（`attention_config.prefill is None`）及独立视觉编码器（如 ViT）豁免本条检查。

```python
# 避免：新增模型在 Prefill 路径直接裸调 backend.forward，开启 --enable_prefill_cudagraph 时会失败
def _context_attention_kernel(self, q, kv, infer_state, layer_weight, out=None) -> torch.Tensor:
    return backend.forward(
        infer_state=infer_state,
        att_metadata=infer_state.att_metadata[backend.att_config],
        att_inputs=inputs,
        out=self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device),
        alloc_func=self.alloc_tensor,
    )


# 推荐 1：标准注意力直接复用基类已带 @eager_on_prefill_graph 的 _run_att_backend
def _context_attention_kernel(self, q, kv, infer_state, layer_weight, out=None) -> torch.Tensor:
    output = self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device)
    self._run_att_backend(
        backend=backend,
        infer_state=infer_state,
        att_inputs=inputs,
        out=output,
    )
    return output


# 推荐 2：有动态前置逻辑（如 indexer/解压）或非 attention 原地算子时，显式添加 @eager_on_prefill_graph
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

## D-17：核心执行步骤单独成行（避免高阶包装内联嵌套核心调用）

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的 Python 控制流、前向推理与图捕获/后处理代码（不对未改动的老代码执行检查）。
- **检查要点**：
  - **核心调用与后处理转换分行书写**：不要将核心前向调用、带副作用的回调/算子执行或关键状态变更直接内联塞进外层转换或高阶包装函数的参数中（例如 `_map_tensors(value=prefill_func(...), fn=...)`、`postprocess(run_layers(...))`）；应先在独立一行执行核心调用并赋给具名局部变量，下一行再做后处理、类型转换或封装。
  - **提升可读性与排障体验**：拆分后主执行链路一目了然，发生异常时堆栈能直接区分是核心计算失败还是后处理失败，也便于断点调试与检查中间输出。
  - **合理边界**：纯无副作用的轻量属性访问、简短表达式或基础构造（如 `len(items)`、`x.shape[0]`、`tuple(items)`）无需刻意拆行，避免过度碎片化。

```python
# 避免：将核心前向调用 prefill_func(...) 直接内联在外层转换 _map_tensors(...) 参数中，掩盖主执行步骤
with BreakableCudaGraph(mem_pool=self.mempool) as graph:
    graph_input_tensors = [torch.empty_like(e) for e in input_tensors]
    graph_out_tensors = _map_tensors(
        value=prefill_func(graph_input_tensors, infer_state),
        fn=lambda tensor: tensor.contiguous(),
    )


# 推荐：核心前向调用独立成行，下一行再做张量规范化/后处理
with BreakableCudaGraph(mem_pool=self.mempool) as graph:
    graph_input_tensors = [torch.empty_like(e) for e in input_tensors]
    graph_out_tensors = prefill_func(graph_input_tensors, infer_state)
    graph_out_tensors = _map_tensors(value=graph_out_tensors, fn=lambda tensor: tensor.contiguous())
```

## D-18：类变量仅用于类级永久不可变契约，禁止存放可变状态或将局部单用常量提成类变量

- **来源**：[开发约定 D-18](../../contribute-code/SKILL_ZH.md)（与 `D-04` 互补）
- **适用范围**：本次改动中新增或修改的类定义及其类属性（不对未改动的老代码执行检查）。
- **检查要点**：
  - **定义后永久不变**：类似 `HardwareBackend.platform_name` 这样的类变量，在类定义完成后应当是永久不变的类级元信息或契约常量，不得在运行期对类变量重新赋值或就地修改。
  - **不把局部单用常量/标志位提成类变量**：类变量仅用于承载类级身份标识、对外契约标记或供子类覆写的模板类属性（如 `platform_name`、`runtime_cls`、`graph_cls`、`ALL_PLATFORMS`）。仅在单个方法内部使用一次的常量、驱动位掩码或标志位（如 `_CUDA_HOST_REGISTER_PORTABLE = 1`、`_CUDA_HOST_REGISTER_MAPPED = 2`），直接内联写在调用代码处并配简短注释即可，不要提升到类变量污染类命名空间。
  - **禁止以类变量充当变相全局变量**：不要把运行期可变的字典、列表、集合、计数器、缓存或开关挂在类变量上（例如 `class Foo: _cache = {}`）。这类可变类变量本质上与模块级全局变量无异（违反 `D-04` 精神），还会造成跨实例/跨子类状态串扰、多线程竞态与单测污染；所有运行时可变状态都应归属到实例（在 `__init__` 中初始化为 `self._xxx`）。
  - **推荐用 `ClassVar` 与不可变类型表达意图**：只读类常量建议显式标注 `typing.ClassVar[...]` 并采用不可变类型（`str`、`int`、`float`、`bool`、`tuple`、`frozenset` 等）；若需要跨实例共享进程级注册表或服务状态，优先封装为独立可实例化类再按需持有或通过 `@lru_cache(maxsize=1)` 获取，而非挂在类变量上。
  - **合理边界与豁免**：`@dataclass`、`NamedTuple`、`TypedDict`、`Enum` 中的字段或枚举成员声明不视为可变类变量（但 `@dataclass` 的可变默认容器仍须使用 `field(default_factory=...)`，禁止共享默认对象）；若确有必要引入运行时可变的类级状态，按 `D-04` 留待用户明确确认。

```python
# 避免：在类变量上存放运行时可变状态，或将单处使用的标志位/魔数提升为类变量
class PlatformOpRegistry:
    _dispatchers: dict[str, object] = {}  # 所有实例与子类共享同一可变字典，等同全局变量
    active_platform: Optional[str] = None


class CudaRuntime:
    _CUDA_HOST_REGISTER_PORTABLE: ClassVar[int] = 1  # 仅在单个方法使用一次，不要提成类变量
    _CUDA_HOST_REGISTER_MAPPED: ClassVar[int] = 2


# 推荐：类变量仅保留类级契约常量（标注 ClassVar），可变状态放实例属性，局部单用标志直接内联写死并注释
class HardwareBackend:
    platform_name: ClassVar[str]


class CudaBackend(HardwareBackend):
    platform_name: ClassVar[str] = "cuda"


class CudaRuntime:
    def register_host_memory(self, address: int, size_bytes: int) -> None:
        # cudaHostRegister 标志位：1 (PORTABLE) | 2 (MAPPED)
        torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(address, size_bytes, 1 | 2))


class OpRegistry:
    def __init__(self) -> None:
        self._dispatchers: dict[str, OpDispatcher] = {}
        self._active_platform: Optional[str] = None
```

## D-19：主框架与复用流程中接收函数调用返回值的关键变量建议显式标注类型（`a: Type = b()`）

- **来源**：[开发约定 D-19](../../contribute-code/SKILL_ZH.md)（配合 `D-02` 使用）
- **约束级别**：**建议（非强制，但尽量遵循）**——仅审查模式下作为提升可读性的建议，不单独作为阻断合并的硬性条件；**在用户允许自动修改/优化时，只要类型明确且不破坏分层边界，应直接顺手补全**。
- **适用范围**：本次改动中新增或修改的主框架编排流程、公共接口实现与高频复用代码（不对未改动的老代码执行检查）。
- **检查要点**：
  - **调用返回值尽量显式标类型**：当通过函数/方法调用接收返回值，且从右侧调用表达式本身无法一眼看出具体类型时（例如工厂函数、注册表查询、动态加载、跨模块 helper 调用），**建议尽量**写成 `var: Type = call(...)`，让读者在纯文本 diff 审查或快速通读主流程时无需跳转定义即可看清类型流转。
  - **合理边界（避免无意义噪声）**：右侧本身已直接给出明确类型的简单字面量或直接类构造（如 `registry = PlatformRegistry()`、`count = len(items)`、`flag = False`）无需重复标注；空容器无法推断元素类型时（如 `modules: list[str] = []`）建议标明。
  - **尊重分层边界**：不得为了给局部变量写类型注解而引入跨层/循环导入（例如 Layer-0 基础设施不得为了标注而导入上层 `lightllm.server` 或 `lightllm.models`）；此类场景应由被调复用函数自身维护返回类型标注。

```python
# 避免：主流程连续调用多个工厂/注册表函数却不标注接收变量类型，阅读 diff 时必须反复跳转定义
def get_hardware_backend() -> HardwareBackend:
    platform_registry = get_platform_registry()
    op_registry = get_op_registry()
    spec = platform_registry.get(name=platform_name)
    backend_cls = spec.load_backend_cls()
    backend = backend_cls()
    return backend


# 推荐：关键调用返回值显式写成 a: Type = b()，主流程类型脉络一目了然
def get_hardware_backend() -> HardwareBackend:
    platform_registry: PlatformRegistry = get_platform_registry()
    op_registry: OpRegistry = get_op_registry()
    spec: PlatformSpec = platform_registry.get(name=platform_name)
    backend_cls: type[HardwareBackend] = spec.load_backend_cls()
    backend: HardwareBackend = backend_cls()
    return backend
```

## D-20：新增或修改的重要及语义不明确函数，补充中文注释（Google 风格参数说明 + 简洁要点）

- **来源**：[开发约定 D-20](../../contribute-code/SKILL_ZH.md)
- **约束级别**：**缺失注释为建议（按重要性与清晰度自行判断，严格仅限增量）；过时/误导注释为必改**——**所有规则只对本次新添加或修改的函数生效，暂时不对未改动的老代码施加**。
- **适用范围**：本次改动中新增或修改的函数、方法、`@platform_op` / Triton kernel 包装函数、抽象基类接口与主框架编排入口。
- **检查要点**：
  - **按重要性与清晰度分级，够用即止**：结合接口重要程度以及仅看函数名和 `D-02` 类型标注能否直接看懂输入/输出含义来决定注释详略，避免把普通中等函数过度展开成冗长文档：
    - **直接省略**：一眼自明的简短私有 helper、简单 `@property`，以及完全遵循基类契约、无额外差异的子类覆写（如 `AscendRuntime.empty_cache`；仅在子类有专属差异或限制时说明差异）；
    - **1~2 行摘要**：一般函数用 1~2 行中文概括职责即可（专有名词、标识符、公式保留英文与反引号），无需展开参数列表；
    - **完整 docstring**：重要边界接口、多参数算子，或输入/输出、shape、原地语义、副作用、同步/CUDA Graph 约束、自定义数学定义不一眼明了的函数。
  - **参数输入/输出采用 Google 规范，补充说明采用简洁要点列表**：首行一句话概括核心职责（不要同义复述函数名），随后只补充签名和类型标注表达不了的关键信息：
    - **参数、返回值与异常（Google 风格，`Args:` 要么整块省、写了就列齐）**：使用 `Args:` / `Returns:`（存在非显而易见的异常契约时补 `Raises:`）清晰说明参数与返回值的业务含义、张量 `shape` / `dtype` / 连续性 / 单位、合法边界、`None` 语义以及原地修改（如 `out is x`）。能用 1~2 行摘要讲清时整块省略 `Args:`/`Returns:`；一旦展开 `Args:`，建议把该函数的参数列齐（直白参数一句话带过即可，避免只列一半显得残缺），且不在 `Args:` 中重复抄写 `D-02` 已有类型标注（除非补充具体 shape/dtype 细节）。
    - **补充说明（简洁要点列表）**：使用简短的 `- ` 要点列表按需说明跨参数约束与行为——副作用、状态/锁归属、是否触发 GPU-CPU 同步、CUDA Graph 兼容性、回退条件；对于不常见、自定义或融合变体算子（如 `gated_rms_norm`、变体归一化、自定义激活或量化算子），建议在注释中写出对应的**数学描述/公式**（含计算顺序与关键舍入精度语义），让读者和各硬件后端实现者无需通读代码即可对齐语义；涉及复杂索引映射、对齐/padding 或分块逻辑时，可附 3~5 行简短具体示例。
  - **“设计初衷”按需克制书写**：**仅在重要函数（如顶层入口、核心编排/抽象基类、关键公共算子）或用户明确要求时**写“设计初衷”；普通业务函数与辅助函数不要强行堆砌“设计初衷”。
  - **区分“缺失”与“过时”，拒绝无信息量灌水**：
    - 不要复述函数名、重复 `D-02` 已有类型标注或写零信息量条目（避免 `device: 设备编号`、`Returns: 返回结果`）；
    - 函数体内的行内注释只解释“为什么”（不变量、硬件限制、锁/同步顺序、公式由来），不逐行翻译代码；
    - Review 时对**缺失注释**仅在重要接口或契约明显不自明时补充/提示，不对普通函数强行刷屏；但修改函数参数、行为、副作用或异常契约导致**已有注释过时或与实现矛盾时，必须同步修正**。

```python
# 避免：多参数算子缺少关键契约说明，或给简单辅助函数强行堆砌零信息量 Args/Returns 与“设计初衷”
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


# 推荐：一句话职责 + 简洁要点数学定义 + Google 风格 Args/Returns；无差异子类覆写直接省略重复注释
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

## D-21：多选一策略禁止以单一具体方案命名布尔开关，须使用表达维度的可扩展模式参数

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的函数参数、局部变量以及 `@triton.jit` kernel 编译期开关的命名与类型设计。
- **检查要点**：
  - **区分“二元开关”与“多选一维度”**：布尔变量只应用于天然只有真/假语义的开关；当变量或参数实际表达的是“在多种实现/量化/算法方案中择一”时，**禁止**拿某一种具体方案名做成 `bool`（如 `nvfp4 = False`、`use_v2 = False`），应改为表达**抽象维度本身**的模式/枚举参数（如 `quant_mode`、`layout_mode`、`QUANT_MODE: tl.constexpr`），取值为语义自解释的字面量或枚举（如 `"none"` / `"fp8"` / `"nvfp4"`）。
  - **原因**：以单一具体方案名作布尔值时，`False` 的真实含义是不透明的（可能是旧默认方案，也可能根本不适用该处理，极易误导读者），且一旦接入第三种方案就必须破坏接口签名；按维度命名模式参数能让每条路径语义清晰、自然可扩展。
  - **合理边界**：本身就是天然二元语义的开关（如 `causal: bool`、`is_prefill: bool`、`has_sinks: bool`、`write: bool`）仍应保持 `bool`，不要过度包装成字符串。

```python
# 避免：用单一具体方案名作布尔开关，False 含义模糊（是默认方案还是不量化？）且不可扩展
nvfp4 = False
if need_quant:
    nvfp4 = ...
_pack_kernel[(n,)](..., NVFP4=nvfp4)


# 推荐：按抽象维度命名模式参数，所有取值语义自解释且易于扩展新方案
quant_mode = "none"
if need_quant:
    quant_mode = "nvfp4" if isinstance(state, NVFP4State) else "fp8"
_pack_kernel[(n,)](..., QUANT_MODE=quant_mode)
```

## D-22：函数/方法声明中尽量避免使用裸 `*` 强制关键字参数分隔符

- **来源**：Review 自定义规范
- **适用范围**：本次改动中新增或修改的函数与方法声明（未改动的老函数签名保持不动）。
- **检查要点**：
  - **尽量不写裸 `*,`**：不要在参数列表中插入单独的 `*` 分隔符（例如 `def fn(a, b=0, *, c, d=1):` 或 `def fn(*, a, b):`）来强制关键字传参，或把必填参数硬塞在带默认值的可选参数后面；这种写法视觉割裂、可读性差且不美观。
  - **必填参数前置，靠 `D-02` 约定具名调用**：按自然顺序将必填参数放在带默认值的可选参数之前；仓库已通过 `D-02` 约束调用方显式使用 `param=value` 具名传参，无需靠语法层的裸 `*,` 做隔离。
  - **合理边界（不误报）**：
    - 紧跟在真实可变位置参数 `*args` 之后的关键字参数（如 `def wrapper(*args, flag: bool = False):`）属于 Python 语法必然，不属于裸 `*` 分隔符；
    - 子类覆写或回调接口为匹配未改动父类、标准库或第三方库既有 `*,` 签名而保留的写法予以豁免；
    - 不得在未同步检查调用方的情况下重排既有公开或跨模块接口的参数顺序；自动化修改模式下，调整对外或既有公共签名须留给用户确认。

```python
# 避免：在参数列表中插入裸 `*,`（尤其是把必填参数放到默认参数之后）
def create_gdn_state(
    config: ConvSSMStateConfig,
    request_capacity: int,
    mtp_step: int = 0,
    *,
    device: str | torch.device,
    ssm_state_mode: str = "native",
) -> GDNState:
    ...


# 推荐：将必填参数放在可选默认参数之前，调用处遵循 D-02 具名传参
def create_gdn_state(
    config: ConvSSMStateConfig,
    request_capacity: int,
    device: str | torch.device,
    mtp_step: int = 0,
    ssm_state_mode: str = "native",
) -> GDNState:
    ...
```
