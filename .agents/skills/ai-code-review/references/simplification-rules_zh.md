# Step 2 代码简化规则

[English](simplification-rules.md) | 简体中文

本文件记录 Step 2（深度 Review 与方案简化）中沉淀下来的**代码简化规则**。当改动命中某类场景时，按对应条目评估并给出更简洁、解耦、内聚、可读的方案（或按授权直接优化）。

> 后续按实际评审经验持续补充。

## 条目模板

每新增一条简化规则，建议按以下结构记录：

```markdown
### <场景编号>：<场景名称>

- **识别信号**：出现什么代码模式、目录或设计时命中该场景。
- **常见过度设计 / 问题**：原方案为何复杂、耦合或难以阅读。
- **推荐处置方案**：更直接、简洁的替代做法（可附简短对比示例）。
- **允许的权衡**：例如可容忍的适度重复、不追求过度抽象的边界。
- **例外情况**：什么条件下不应套用本条建议。
```

## 简化规则清单

### S-01：特定输入条件下的算子加速优化（如 Triton kernel 特化）

- **识别信号**：为特定输入条件（如特定规模、shape、对齐情况、batch/seq 范围等）新增算子加速实现，并将新实现与原有通用实现写进同一个算子函数/kernel（常见于在单个 `@triton.jit` kernel 中叠加多个 `tl.constexpr` 或 `if/else` 分支切换不同算法路径）。
- **常见过度设计 / 问题**：为了复用公共代码而让新旧方案共用一个算子函数，会显著提高圈复杂度、寄存器/编译配置耦合度与阅读成本，review 时难以独立核对两条路径的正确性，后续改其中一条路径也容易误伤另一条。
- **推荐处置方案**：保持**统一的对外入口函数**，在入口内根据明确的输入条件选择对应分支，将**原有实现**与**新加速实现**拆分为各自独立的算子函数：

```python
def my_op(x, ...):
    if _match_fast_path(x, ...):
        return _my_op_fast_kernel(...)
    return _my_op_generic_kernel(...)
```

  每条算子实现保持独立、直线化、易单独 review、压测和演进。
- **允许的权衡**：接受独立算子函数之间保留一定的代码冗余，优先换取清晰的职责隔离、更低的 review 与修改成本，同时完整保留特定条件下的性能收益。
- **例外情况**：仅调整启动参数（如 `BLOCK`、`num_warps`、`num_stages`）或差异极小、不明显增加控制流嵌套与圈复杂度时，无需强行拆分出多个算子函数。

### S-02：同一部署内部节点间无意义的协议版本前缀或配置/分词器签名校验

- **识别信号**：在同一次部署、同一模型版本的内部组件/服务节点之间（如 PD Master ↔ Prefill/Decode），为了复用或传递内部数据（如预分词 token IDs、内部结构等），额外将对象/配置/词表序列化后计算哈希指纹（如 SHA-256），再拼接 `"uint24-v1:<sha256>"` 之类协议版本前缀，并在注册、能力聚合、选点与发送前逐跳维护和比对签名字段（例如 `tokenizer_signature: str`）。
- **常见过度设计 / 问题**：内部服务节点通常基于同一份代码版本和同一模型目录启动；为了假想的“旧版混部 / 内部格式演进 / 同模型配置漂移”引入重型签名计算、每连接能力字典、全节点交集刷新和发送前二次校验，会平白增加状态字段、跨文件耦合、控制流分支及维护成本，但实际工程意义极低（真正混部了不同版本代码或不同权重时，系统本身就不应只靠一个局部字段兜底）。
- **推荐处置方案**：删除无意义的协议版本前缀、配置/分词器哈希签名及逐跳兼容性校验逻辑，直接按明确的功能开关或简洁的布尔/字段判断（以及既有启动期参数检查）决定是否启用该路径：
  - 不要在数据结构中新增 `tokenizer_signature`、`schema_hash`、`protocol_version_prefix` 等指纹字段；
  - 若确实需要判断某节点是否支持某特性，直接使用简单明确的布尔标记或原有字段本身，避免在注册、聚合和发送链路上层层传递与比对哈希字符串。
- **允许的权衡**：不针对“同一集群内人为混用不同版本代码或不同模型/分词器权重”做运行期签名兜底；此类问题应由部署发布一致性保证，而不是污染核心代码结构。
- **例外情况**：① 面向外部客户端或需要长期多版本共存的对外公开协议、持久化存储格式；② 明确处于真实滚动升级过渡期、新旧版本**确需**长期混部且无法通过简单开关/字段区分时，可短期保留，并应在 PR 中说明适用范围与移除计划。

### S-03：为真实链路中不会出现的场景在算子侧做优化或兜底

- **识别信号**：为真实服务调度或上层契约中不会出现的输入/边界情况（例如 prefill 批中的 `query_len == 0`、被上游保证非空的集合、不存在的配置/shape 组合等），在算子、Triton kernel 或 metadata 构建路径中专门新增掩码、分支、兜底逻辑、额外 kernel launch 或特化优化。
- **常见过度设计 / 问题**：为不可达场景长期背负额外的运行时开销（如每步多余的 `eq`/`masked_fill` kernel）、控制流复杂度与维护/测试成本，同时掩盖真实的调用契约（若上游某天意外破坏契约，兜底反而会把问题隐藏起来）。
- **推荐处置方案**：
  1. 先沿真实调用链（调度、预处理、参数校验、上层不变量）核查该场景是否真的会发生（核查口径与 [bug-ignore-rules_zh.md](./bug-ignore-rules_zh.md) 中的 `E-02` 一致）。
  2. 确认真实链路中不会出现时，**不要在算子/热路径上做专项处理或优化**，直接删除多余的分支、掩码与兜底代码。
  3. 若仍担心后续回归或误用，优先在 **CPU 侧入口/调度边界**（数据仍为 Python 标量/列表处）加一条 `assert` 做 fail-fast 拦截并打印关键值；**不要**在 GPU 热路径、`create_att_metadata` 或 kernel 封装里加 `assert (tensor ...).all()` 这类会引入 GPU→CPU 同步或破坏 CUDA Graph capture 的断言。

```python
# 避免：在 GPU 热路径 metadata 中为调度不会下发的空段做额外掩码兜底
b_conv_buffer_idx = req.masked_fill(bounds[1:] == bounds[:-1], -1)

# 推荐：在 CPU 侧输入构造入口直接断言拦截（零 GPU 同步开销）
input_token_len = seq_len - req.cur_kv_len
assert input_token_len > 0, f"prefill req_idx={req.req_idx} must have query_len > 0, got {input_token_len}"
```

- **允许的权衡**：遇到违背契约的异常输入时直接通过边界断言暴露问题，换取算子与热路径的简洁、低开销和契约清晰。
- **例外情况**：① 经链路核查确认真实服务运行环境中确实可以触达该场景；② 改动本身没有增加额外复杂度或运行时开销（例如仅把内层条件提到外层 `if`，使算子对已有单测与相关状态语义保持自洽），无需为了删而删。

<!-- 在此按 “### S-04：...” 格式继续添加简化规则 -->

### S-04：新增场景时优先增量接入，避免顺手重构原有逻辑

- **识别信号**：PR 的目标是支持一个新场景或新增一条优化路径，但同时删除、合并或重写了原有已验证的条件判断、阈值限制或实现逻辑（例如把新旧路径强行收拢进同一个宽泛的 `try_*` / `handle_*` 通用入口，或顺手在多个层级之间新增转发封装）。
- **常见过度设计 / 问题**：借“统一抽象”之名改写老路径，会在无意间改变原有行为边界、放大 diff 与回归面，让 reviewer 难以分辨“哪些是新增能力、哪些是既有逻辑变化”。
- **推荐处置方案**：
  1. **保留原有路径不变**：除非本次任务明确要求调整，否则不动原有分支条件、阈值与实现；
  2. **新路径增量并列接入**：用清晰的独立分支与独立实现处理新场景，与原有路径隔离；
  3. **最小化改动层级**：能直接在调用处接入时，不额外引入跨层转发封装或通用抽象；
  4. **如需改变原有逻辑**：应单独说明改动原因、前后行为差异及验证依据，避免夹带在新增场景的实现中。

```python
# 避免：新增场景时重写原有门控，把新旧逻辑揉进一个宽泛入口
result = try_run_unified(x, ...)

# 推荐：原有路径保持不动，新场景通过独立分支增量接入
if existing_condition:
    result = run_existing(x)
elif new_condition:
    result = run_new(x)
else:
    result = run_default(x)
```

- **允许的权衡**：接受新旧分支之间存在少量重复代码，换取原逻辑零侵入、diff 清晰、审查与回滚成本最低。
- **例外情况**：本次 PR 本身的目标就是统一或调整原有规则/策略，且已明确说明前后差异并提供完整验证。

<!-- 在此按 “### S-05：...” 格式继续添加简化规则 -->

### S-05：Attention Backend 须按 prefill/decode 分文件并直接继承基类，禁止中间复用类或跨后端继承

- **识别信号**：在 `lightllm/common/attention/backend/backends/` 下新增或修改 attention backend 时出现以下任一模式：
  - 将 `prefill` 和 `decode` 后端写进同一个文件（如 `triton.py`、`flashinfer.py`）；
  - 为了复用校验、workspace 分配、元数据构建或 `forward` 逻辑，抽取中间复用基类/mixin（如 `NVFP4DeviceBackend`、`NVFP4FlashInferBase`）；
  - 直接继承另一个具体后端实现类（如 `NVFP4FA3PrefillBackend(NVFP4TritonPrefillBackend)`、`NVFP4TritonDecodeBackend(..., TritonGQADecodeBackend)`、`NVFP4FlashInferPrefillBackend(..., FlashInferGQAPrefillBackend)`），形成多继承或跨量化/跨算子后端继承链。
- **常见过度设计 / 问题**：attention backend 的 `prefill` 与 `decode`、以及不同算子（Triton / FA3 / FlashInfer）与不同量化方案各自演进节奏和约束差异大；引入中间复用基类或继承其他具体后端，会把多个实现强耦合在一起（MRO 与构造函数顺序隐晦、改动一处容易误伤另一处、无法独立调整 `create_att_metadata`/`forward`/`check_runtime_available`）。
- **推荐处置方案**：严格对齐仓库既有目录结构与继承规范（参考 `gqa/gqa_noquant/`、`gqa/gqa_fp8kv/`、`gqa/gqa_intxkv/`、`mla/`、`qsa/`、`gdn/`、`kda/`、`sparse_mla/`）：
  1. **按阶段拆分为独立文件**：每个后端实现拆为 `<impl>_prefill.py` 与 `<impl>_decode.py`（如 `triton_prefill.py`、`triton_decode.py`、`fa3_prefill.py`、`flashinfer_prefill.py`、`flashinfer_decode.py`），`__init__.py` 只存放 `AttConfig` / `AttInputs` 等数据结构定义。
  2. **直接从阶段基类继承**：所有 prefill 后端直接继承 `PrefillAttentionBackend[Config, Metadata, Inputs]`，所有 decode 后端直接继承 `DecodeAttentionBackend[Config, Metadata, Inputs]`，各自独立定义专属的 `*Metadata`、`__init__`、`create_att_metadata`、`forward`、`check_att_config_supported` 与 `check_runtime_available`。
  3. **仅通过纯函数复用**：设备检查、配置校验、视图构造或回退算子调用等可提取为 `utils.py` 或 kernel 模块中的无状态纯函数，由各后端显式调用；回退到其他实现时直接调用对应 kernel/入口函数，不继承另一个 backend 类。

```python
# 避免：prefill/decode 混在同一文件，且叠加 mixin、中间基类和跨后端继承
class MyDeviceBackend: ...
class MyFlashInferBase(MyDeviceBackend): ...
class MyFlashInferPrefillBackend(MyFlashInferBase, FlashInferGQAPrefillBackend): ...
class MyFA3PrefillBackend(MyTritonPrefillBackend): ...

# 推荐：分文件 + 直接继承阶段基类 + 纯函数复用（参照 gqa_noquant / gqa_fp8kv / mla）
# triton_prefill.py
class MyTritonPrefillBackend(PrefillAttentionBackend[MyAttConfig, MyTritonPrefillMetadata, GQAAttInputs]): ...

# triton_decode.py
class MyTritonDecodeBackend(DecodeAttentionBackend[MyAttConfig, MyTritonDecodeMetadata, GQAAttInputs]): ...

# fa3_prefill.py（回退路径直接调用 Triton kernel 函数，不继承 MyTritonPrefillBackend）
class MyFA3PrefillBackend(PrefillAttentionBackend[MyAttConfig, MyFA3PrefillMetadata | MyTritonPrefillMetadata, GQAAttInputs]): ...

# flashinfer_prefill.py / flashinfer_decode.py
class MyFlashInferPrefillBackend(PrefillAttentionBackend[MyAttConfig, MyFlashInferPrefillMetadata, GQAAttInputs]): ...
class MyFlashInferDecodeBackend(DecodeAttentionBackend[MyAttConfig, MyFlashInferDecodeMetadata, GQAAttInputs]): ...
```

- **允许的权衡**：**容忍各 backend 文件之间存在适度的代码重复**（如 `get_scratch_buffer_bytes`、`create_att_metadata`、CUDA Graph wrapper 维护及 `check_runtime_available` 模板代码），优先保证各后端完全解耦、阅读时单文件自包含，并拥有独立的扩展性与灵活性。
- **例外情况**：无；`lightllm/common/attention/backend/backends/` 下的具体 backend 类统一直接继承 `PrefillAttentionBackend` 或 `DecodeAttentionBackend`。

<!-- 在此按 “### S-06：...” 格式继续添加简化规则 -->

### S-06：禁止在基类或通用封装类中针对具体子类做特化分支（反向依赖）

- **识别信号**：在基类、抽象层或面向多态子类的通用封装/调度类（如 `ReasoningParser`）中，出现以下任一模式：
  - 使用 `isinstance(self.detector, SomeConcreteSubclass)`、`isinstance(self, SomeConcreteSubclass)` 或子类名/枚举判断，为某个具体子类单独走不同调用签名、不同参数或不同处理分支；
  - 读取或拷贝某个具体子类的私有属性（如 `self.detector._dsml_token_id`、`self.detector._token_id_capable`）；
  - 在基类或通用封装类的 `__init__` / 方法中，为单个子类维护专属状态字段、缓存窗口或辅助逻辑（例如在 `ReasoningParser` 中为 `DeepSeekV4ReasoningDetector` 单独维护 `_tool_token_window`、`_tool_window_line_start`）。
- **常见过度设计 / 问题**：基类与通用封装类应当只依赖稳定、统一的抽象契约，不应感知具体子类的存在与实现细节。让基类/封装类为某个子类特化逻辑会形成**反向依赖与双向耦合**：每新增或修改一个子类都要回头改动基类/封装类，放大回归面，同时让原本与该子类无关的其他子类路径被迫承载无意义的分支和状态。
- **推荐处置方案**：
  1. **通过多态统一契约**：如果该能力属于公共职责，直接统一基类与相关子类的接口签名和默认行为，将特化逻辑、专属状态与校验全部内聚到对应子类内部；基类/通用封装类只面向统一接口直接调用，不出现 `isinstance` 判断具体子类或访问子类私有属性。
  2. **确属单子类专属能力时保持隔离**：若该能力只属于单个子类、不应扩充公共基类契约，则在子类自身内部闭环完成（或在其独立入口处理），不要反向修改基类或通用封装类去特化适配该子类。

```python
# 避免：在通用封装类/基类中用 isinstance 为具体子类特化调用逻辑，形成反向依赖
class ReasoningParser:
    def parse_stream_chunk(self, chunk_text: str, token_id: Optional[int] = None) -> Tuple[Optional[str], Optional[str]]:
        if isinstance(self.detector, DeepSeekV4ReasoningDetector):
            ret = self.detector.parse_streaming_increment(chunk_text, token_id=token_id)
        else:
            ret = self.detector.parse_streaming_increment(chunk_text)
        return ret.reasoning_text, ret.normal_text


# 推荐：统一接口契约并由各子类多态实现（特化状态与逻辑内聚在子类内部）
# 基类与各子类保持统一的调用契约，封装类不感知具体子类类型：
class ReasoningParser:
    def parse_stream_chunk(self, chunk_text: str, token_id: Optional[int] = None) -> Tuple[Optional[str], Optional[str]]:
        ret = self.detector.parse_streaming_increment(new_text=chunk_text, token_id=token_id)
        return ret.reasoning_text, ret.normal_text
```

- **允许的权衡**：为保持基类与封装类零反向依赖，可接受在无关子类中保留极简的默认实现或忽略未使用的公共参数；不要为了“少改几个子类签名”而把 `isinstance` 特化分支塞进基类或通用封装类。
- **例外情况**：仅在工厂注册表/映射表（如 `DetectorMap` 根据配置选择并构造具体子类）等**纯创建边界**允许引用具体子类；业务执行与解析链路中禁止针对具体子类做特化分支。

<!-- 在此按 “### S-07：...” 格式继续添加简化规则 -->

### S-07：节点内 RPyC 调用属于信任域，长连接配置较长超时并在出错时直接退出进程

- **识别信号**：同一节点内部进程间的 RPyC 客户端或调用方（如基于抽象 Unix socket 的本地元数据/状态服务客户端）出现以下任一模式：
  - 将 `sync_request_timeout` 设得较短（如 30s），或在外层调用处再包一层按请求超时（如 `asyncio.wait_for(..., timeout=...)`）截断内部 RPC；
  - 围绕长连接反复做状态探测/重建/重试，或在调用方吞异常并编写降级兜底分支。
- **常见过度设计 / 问题**：节点内 RPyC 与节点内 ZMQ（参见 [code-detail-rules_zh.md](./code-detail-rules_zh.md) 的 `D-06` / [节点内通信 D-06](../../contribute-code/references/service-internal-ipc_zh.md)）一样属于**受控信任域**；连接在模块启动后就已建立，无需维护复杂的重连与多层超时逻辑，只需关注每次 RPC 调用是否成功。
- **推荐处置方案**：
  1. **维护长连接并配置较长超时**：连接建立后复用长连接，配置较长 `sync_request_timeout`（如 `RPC_TIMEOUT_SECONDS = 150`），不要在外层套 `asyncio.wait_for` 截断内部 RPC。
  2. **调用失败直接退出（fail-fast）**：调用处捕获 `BaseException`（防止遗漏非 `Exception` 异常），记录日志后直接调用 `os._exit(1)`，交由 launcher/进程管理器处理。
  3. **简化调用方**：删除针对内部 RPyC 的重连、重试和吞异常降级逻辑。

```python
# 避免：短超时 + 异常后清空连接重试 + 仅捕 Exception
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


# 推荐：复用启动后建立的长连接 + 较长超时 + 捕获 BaseException 记日志后 os._exit(1)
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

- **允许的权衡**：一旦同节点 RPyC 调用失败即终止当前进程，换取极简、无隐藏损坏状态的调用链路，不做局部自愈。
- **例外情况**：① 跨节点或外部不可信网络边界的 RPC；② 正常业务返回值或容量保护信号（如 `/dev/shm` 已满时服务端返回的 `("busy", (503, msg))` / `ServerBusyError`、缓存未命中、写租约 `expired` 等），仍按业务契约处理。

### S-08：Attention State 按编码方案拆分为独立类并直接继承基类，禁止抽公共中间类或靠格式字符串 `if/else`

- **识别信号**：在 `lightllm/common/attention/state/` 下新增 KV 编码/量化方案（如 NVFP4、FP8 变体）时出现以下任一模式：
  - 将原有具体 State 改写成空壳子类，并向上抽出一层公共中间类（如 `PackedSlidingWindowState` / `PackedSlidingWindowConfig`）承载多种编码；
  - 在原有 `*Config` / `*State` 中新增 `kv_format: str` 字段，并在字节布局计算、对齐、`__post_init__`、`get_state_type` 等处反复写 `if self.kv_format == ... else ...`；
  - `create_*_state` 工厂函数依据字符串字段（如 `config.kv_format`）而非配置类本身分发，`infer_struct` 依赖新抽的公共中间 State 类查询状态。
- **常见过度设计 / 问题**：不同 KV 编码在量化分组、scale 排布、行对齐与演进节奏上差异很大；把新编码塞进既有 State 或强抽公共中间类，既会侵入已验证的老路径、放大回归面（违背 `S-04`），又会在整个 State 层引入大量 `kv_format` 条件分支，降低单文件可读性。
- **推荐处置方案**：与 `S-05` 对称，对齐 `packed_mla/fp8_e8m0_packed_mla_state.py`、`qsa/fp8_per_head_state.py`、`sliding_window/nvfp4_swa_state.py` 与 `compressed_att/nvfp4_compressed_att_state.py` 的仓库既有结构：
  1. **每种编码独立成类、直接继承类别基类**：新增编码对应独立的 `*Config` 与 `*State` 文件，直接继承 `FullAttentionState` 或 `BoundedAttentionState`，不抽公共中间 State 基类，尽量保持原有编码 State 文件不动；
  2. **工厂按类型分发、查询用类别基类**：`create_*_state` 通过 `isinstance(config, ...)` 分发具体 State 类；`infer_struct` 调用 `att_state_manager.get_state(...)` 时传入 `state_class=FullAttentionState` 或 `BoundedAttentionState` 配合 `state_type_filter`；
  3. **仅复用无状态搬运函数与纯数据结构**：页面/窗口搬运 Triton kernel（如 `transfer_packed_pages`、`copy_swa_window`）与只读层视图（如 `CompressedAttentionLayerView`）可共享，不通过继承链复用状态逻辑。

```python
# 避免：抽出公共中间类并在 Config/State 内用 kv_format 字符串反复 if/else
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


# 推荐：各自独立 Config/State 直接继承 BoundedAttentionState，工厂按 isinstance 分发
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

- **允许的权衡**：**容忍独立 State 文件之间保留适度的模板代码重复**（如页池初始化、CPU/DP/PD 传输包装方法），优先换取老编码零侵入、无格式 `if/else` 污染与单文件自包含。
- **例外情况**：仅改变标量超参（如 `window_size`、`compress_ratio`、`group_size`）而不改变编码结构与存储布局时，保留为同一 Config/State 的字段，不拆类。

### S-09：消除冗余中间格式字符串与具体方案布尔开关（边界选类、算子用显式模式参数）

- **识别信号**：新增量化/编码路径时出现以下任一模式：
  - 将启动参数（如 `args.llm_kv_type`）再映射成一套内部字符串（如 `kv_format = "fp8_group64_e8m0" | "nvfp4_block16"`），通过辅助转换函数（如 `dsv4_kv_format`）塞进多层配置并沿整条调用链反复 `if kv_format == ...`；
  - 在层推理或 Triton kernel 中以某一种具体方案名作为布尔开关（如 `nvfp4 = False`、`NVFP4: tl.constexpr = False`），靠 `True`/`False` 区分新旧路径。
- **常见过度设计 / 问题**：
  1. 冗余的中间格式字符串把一次性的创建期决策泄漏到所有下游模块，既增加额外映射层，又迫使各处做脆弱的字符串比对；
  2. 以单个方案名命名的布尔开关语义含糊（例如 `nvfp4=False` 无法表达“实际是 FP8 还是不量化/BF16”，在 indexer 等不量化路径上传 `nvfp4=False` 尤为误导），且未来接入第三种量化方案时必须破坏接口签名。
- **推荐处置方案**：
  1. **创建边界直接选类**：只在模型配置/State/AttConfig 的创建边界校验一次 `args.llm_kv_type` 并实例化对应的具体类（如 `NVFP4DSV4AttentionConfig`、`NVFP4CxSWAAttConfig`、`NVFP4SlidingWindowState`），删除中间 `kv_format` 字符串及转换函数；
  2. **算子层改用可扩展的模式参数**：当融合 kernel 或算子入口确实需要区分多种写入量化模式时，使用语义自解释的枚举/字面量模式参数（如 `kv_quant_mode: Literal["none", "fp8", "nvfp4"]`、`KV_QUANT_MODE: tl.constexpr = "fp8"`），替代具体方案布尔标志。

```python
# 避免：先映射中间字符串 kv_format，再把具体方案名做成布尔开关传给 kernel
nvfp4 = False
if not is_in_indexer:
    nvfp4 = compressed.config.kv_format == "nvfp4_block16"
_compress_norm_rope_pack_kernel[(token_num,)](..., NVFP4=nvfp4)


# 推荐：运行期通过具体 State 类型区分，kernel 使用显式可扩展的 kv_quant_mode
kv_quant_mode = "none"
if not is_in_indexer:
    kv_quant_mode = "nvfp4" if isinstance(compressed, NVFP4CompressedAttentionState) else "fp8"
_compress_norm_rope_pack_kernel[(token_num,)](..., KV_QUANT_MODE=kv_quant_mode)
```

- **允许的权衡**：在最外层创建工厂与融合算子入口保留一次显式分发，换取中间链路零字符串透传与算子参数语义清晰可扩展。
- **例外情况**：二元开关本身描述的就是天然互斥的真/假语义（如 `causal: bool`、`has_sinks: bool`、`is_prefill: bool`、`write: bool`），应继续使用 `bool`，不要强行改成字符串模式。

<!-- 在此按 “### S-10：...” 格式继续添加简化规则 -->
