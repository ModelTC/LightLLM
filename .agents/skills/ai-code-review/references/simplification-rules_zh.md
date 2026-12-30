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

<!-- 在此按 “### S-08：...” 格式继续添加简化规则 -->

### S-08：按架构层级自顶向下排布文件内的类与定义

- **识别信号**：单个模块中同时包含顶层门面/主控对象、核心子组件类以及底层协议/数据结构/辅助类型（例如 `HardwareBackend`、`HardwareBackendRuntime` 与多个 `Protocol`），但文件按自底向上排布——将大量底层 `Protocol`、细粒度配置或叶子结构堆在文件前半段，真正的顶层主类被埋在文件末尾。
- **常见过度设计 / 问题**：Python 文件在开启 `from __future__ import annotations` 后类型注解本身延迟求值，类之间的组合关系并不受定义先后顺序限制；沿用 C/C++ 式的“叶子类型在前、主类垫底”排布，会迫使读者先翻过几百行底层细节才能看到模块的顶层全貌，大幅降低阅读和 review 效率。
- **推荐处置方案**：与 `D-05`（公开在前、私有在后）协同，按**“总门面 / 主控对象 → 核心子组件 / 抽象基类 → 底层契约 / Protocol / 类型别名 → 私有辅助实现”**的自顶向下顺序组织文件，并用简短块注释清晰分层：

```python
from __future__ import annotations

# --- 顶层门面 ---
class HardwareBackend: ...

# --- 核心子系统抽象与能力画像 ---
class HardwareBackendRuntime(ABC): ...
class HardwareBackendGraph(ABC): ...
class DeviceCapabilities: ...

# --- 底层设备类型与跨硬件协议 ---
DeviceLike = Union[int, str, torch.device]
class DeviceStream(Protocol): ...
```

- **允许的权衡**：文件头部需开启 `from __future__ import annotations`（或在少数运行期求值位置使用字符串前向引用），换取读者打开文件第一眼即可掌握核心架构与主控入口。
- **例外情况**：① 存在直接继承关系时（`class Sub(Base)`），父类在 Python 运行期必须先于子类定义；② 仅包含少量扁平数据结构定义的文件，或未改动的历史旧文件（不要为了顺手调顺序去搬动本次未触碰的老代码）。

<!-- 在此按 “### S-09：...” 格式继续添加简化规则 -->

### S-09：删除新代码中从未被调用的无意义接口；确需预留的接口须写明保留意义

- **识别信号**：本次改动新增的类方法、属性、模块级便捷转发函数、空壳配置类或 `__all__` 导出项，在真实生产路径中**从未被调用**（例如仅为了“接口对称性”、“以后可能用到”而顺手添加的 `list_*` / `get_*` / `discover_*` 封装，或只在单元测试里调用过的辅助方法）。
- **常见过度设计 / 问题**：过早暴露未被消费的公开接口会平白扩大 API 维护面、增加阅读噪音，后续一旦演进还会背负不必要的兼容性包袱，且往往与 `D-03`（测试代码不进正式实现）冲突。
- **推荐处置方案**：
  1. **默认直接删除**：核查本次新增的每个公开方法与函数；若生产路径无调用且无明确预留理由，直接删除（同步精简对应测试，不为了保住无用接口而写测试）。
  2. **有意预留须完整注释**：若确属渐进式架构演进或给外部插件/子类预留的扩展点（如模板方法钩子、尚未全面接入的新框架入口），允许保留，但**必须在函数/类上写明完整的中文注释**，说明其设计初衷、预期调用方与保留意义，便于后续维护者判断去留。

```python
# 避免：顺手新增无生产调用方的装饰性查询接口或单行转发函数
class PlatformRegistry:
    def list_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends.keys()))


# 推荐 1：没有真实需求直接删掉，需要时再加
# 推荐 2：若确需为外部扩展预留钩子，须写完整中文注释说明设计初衷与预期消费方
class HardwareBackendRuntime(ABC):
    def dist_init_kwargs(self, target_device: torch.device) -> dict[str, Any]:
        """返回传递给 init_process_group 的平台专属附加参数。

        设计初衷：供 HCCL 等需额外传 pg_options 或 device_id 的后端子类覆写，无需复制建组流程；
        CUDA 默认返回空字典以避免触发 device-bound split 影响 RL 动态建组。
        """
        return {}
```

- **允许的权衡**：坚持 YAGNI（用到再加），宁可未来需要时再补一个 3 行方法，也不要提前堆积无人调用的接口。
- **例外情况**：① 实现抽象基类或 `Protocol` 契约所必需的方法；② 外部标准协议、CLI/HTTP/entry-point 回调入口；③ 本次未改动的老代码。

### S-10：硬件后端实现须完全解耦禁止相互继承，仅完全兼容 CUDA 的硬件允许继承 CUDA 类做小幅修改

- **识别信号**：在 `lightllm/platform/backends/` 下新增或修改硬件后端实现时出现以下任一模式：
  - 为了在多个硬件间复用代码，抽象出 `cuda_like` / `CudaLikeBackend` 等中间基类或宽泛目录；
  - 非完全兼容 CUDA 的硬件后端（例如昇腾 Ascend NPU 或其他异构加速卡）为了复用模板代码，继承 `CudaBackend` / `CudaRuntime` / `CudaGraph` 或继承另一个具体硬件后端类。
- **常见过度设计 / 问题**：不同硬件生态的运行时 API、通信库、设备图机制、能力模型与演进节奏差异很大；引入中间基类或跨硬件后端相互继承会把原本独立的硬件实现强耦合在一起，改动一个硬件后端极易误伤另一个硬件，阅读时也必须跳多个父类才能还原完整行为。
- **推荐处置方案**：
  1. **各硬件后端默认完全解耦、各自独立实现**：不同硬件的 `HardwareBackend`、`HardwareBackendRuntime`、`HardwareBackendGraph` 直接继承 `lightllm/platform/backend.py` 中的抽象基类，禁止不同 backends 之间相互继承。
  2. **`cuda/` 直接落地具体实现**：在 `lightllm/platform/backends/cuda/` 下直接实现 `CudaBackend`、`CudaRuntime`、`CudaGraph`，不额外包一层 `cuda_like` 中间抽象。
  3. **唯一例外（完全兼容 CUDA 的硬件）**：仅对完全兼容 `torch.cuda` 生态的硬件（例如通过 `torchada` 兼容层运行的 MUSA），允许在各自后端目录中直接继承 `cuda/` 中的具体类（如 `CudaBackend` / `CudaRuntime` / `CudaGraph`）做小幅度覆写（例如仅调整 `platform_name` 与 `_detect_capabilities`）；其余硬件一律不允许跨后端继承。

```python
# 避免：抽取 cuda_like 中间基类，或让非 CUDA 兼容硬件继承 CUDA / 其他硬件后端
class CudaLikeBackend(HardwareBackend): ...
class AscendBackend(CudaBackend): ...

# 推荐：除完全兼容 CUDA 的硬件外，各硬件后端完全解耦、各自独立实现
# backends/cuda/__init__.py
class CudaBackend(HardwareBackend): ...

# backends/musa/__init__.py（完全兼容 CUDA 的硬件，允许继承 CudaBackend 做小幅修改）
class MusaBackend(CudaBackend):
    platform_name: ClassVar[str] = "musa"
    def _detect_capabilities(self, runtime: CudaRuntime) -> DeviceCapabilities: ...

# backends/ascend/__init__.py（非 CUDA 兼容硬件，必须完全独立解耦实现）
class AscendBackend(HardwareBackend): ...
```

- **允许的权衡**：接受不同非 CUDA 兼容硬件之间保留适度的模板代码重复（如 `runtime.py`、`graph.py` 与能力探测框架），换取清晰的硬件边界与独立演进能力；同时对真正完全兼容 CUDA 的硬件免去整套 CUDA 封装的机械复制。
- **例外情况**：仅**完全兼容 CUDA 的硬件**允许继承 `cuda` 后端类做小幅修改，其他任何硬件后端均禁止继承 `cuda` 或相互继承。

### S-11：多变体场景优先用独立类在创建边界定型，避免抽公共中间类与透传类型字符串做 `if/else`

- **识别信号**：为一个既有抽象新增不同实现变体（例如同一 State/模块下新增新的存储编码、数据布局或策略变体）时，出现以下任一模式：
  - 为了复用样板代码，把原有具体类改成空壳子类并向上抽出一层公共中间类，把多个变体的差异塞进同一父类里；
  - 在 Config、State 或模块对象中新增类型/格式字符串字段（如 `kv_format`、`layout_type`、`variant`），并在布局计算、校验、工厂与下游调用链里反复写 `if format == ... else ...`；
  - 在创建边界把外部参数转译成一套内部格式字符串后层层透传，而不是直接实例化不同的具体类。
- **常见过度设计 / 问题**：用“公共中间类 + 类型字符串 `if/else`”强行合并内部结构或演进节奏不同的变体，既会侵入原本稳定的老实现、放大回归面（违背 `S-04`），又会把本可在创建期一次性确定的类型差异泄漏为全链路的分支判断，导致后续每加一种变体都要回头修改父类和所有 `if/else` 分支。
- **推荐处置方案**（与 `S-05`、`S-10` 思想一脉相承，从 Backend 推广至 State、Config 等多变体模块）：
  1. **平行拆分为独立具体类**：内部结构或编码规则不同的变体，各自独立成 `*Config` / `*State`（或具体实现类）并直接继承顶层类别基类（如 `FullAttentionState`、`BoundedAttentionState`），不抽公共中间父类，尽量保持老实现零改动；
  2. **选择只发生在创建边界**：在工厂或配置构建入口一次性根据参数决定实例化哪个具体类，工厂按 `isinstance(config, ...)` 分发；后续链路依靠对象类型与统一契约运行，不透传中间格式字符串做 `if/else`；
  3. **共性靠无状态纯函数复用**：可复用的底层搬运、校验或视图逻辑抽为无状态函数/纯数据结构显式调用，而不是通过继承层次强行合并状态类。

```python
# 避免：抽公共中间类并靠类型字符串在父类与调用链中反复 if/else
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


# 推荐：各变体独立成类并直接继承顶层基类，在创建边界按类型分发，消除中间字符串 if/else
class FormatAState(CategoryBaseState): ...
class FormatBState(CategoryBaseState): ...


def create_state(config: FormatAConfig | FormatBConfig, ...) -> FormatAState | FormatBState:
    if isinstance(config, FormatAConfig):
        return FormatAState(config=config, ...)
    if isinstance(config, FormatBConfig):
        return FormatBState(config=config, ...)
    raise TypeError(f"unsupported config: {type(config).__name__}")
```

- **允许的权衡**：**容忍平行独立类之间保留适度的样板代码重复**，优先换取老路径零侵入、消除全链路 `if/else` 污染，以及各变体单文件自包含、可独立演进。
- **例外情况**：变体间仅改变标量超参（如窗口长度、分组大小、压缩比）而不改变内部结构、存储布局或核心逻辑时，保留为同一类的配置字段，无需拆类。

### S-12：通用模块禁止用特定模型的魔数/巧合值特判行为，须由正交的语义配置属性推导

- **识别信号**：在通用后端、状态管理、调度器或跨模型复用的模块中，出现以下任一模式：
  - 用某个参数的特定魔数反推另一项原本正交的能力或策略（例如写 `if config.compress_ratio == 128:` 表示“全量读取、不走 TopK”，或用 `head_dim == 512`、`num_heads == 64` 暗指某种特定模型分支）；
  - 在容量校验、缓冲预算、步级元数据或分块计算中硬编码某款当前模型的具体数值（如写死 `// 128`、`+ 128`、`in (0, 4, 128)`），而不是由 `window_size`、`compress_ratio`、`index_topk` 等配置变量推导；
  - 通用后端直接按带魔数后缀的模型私有字段分支（如直接读取 `infer_state.dsv4_c128_indices`），把特定模型的配置巧合写死进公共层。
- **常见过度设计 / 问题**：这类特判依赖的是“当前某款模型刚好满足该数值组合”的偶然巧合，把两个本来正交的维度隐式耦合在一起。一旦新模型调整了窗口大小、换了压缩倍率（如 C1/C2/C64），或在同一压缩倍率下改变是否启用 TopK，所有魔数特判都会失效或静默走错路径，扩展性极差。
- **推荐处置方案**：
  1. **正交能力显式建模**：将独立的策略/能力作为 Config 的一等字段或派生语义属性表达（例如将 `index_topk`、`window_size`、`compress_ratio` 分开定义，并提供 `has_compressed_cache`、`use_shared_compressed_indices` 等语义属性），由各模型在构造 Config 时显式声明，通用层只读语义属性而非判断魔数；
  2. **预算与逻辑由配置变量参数化**：容量检查、索引宽度与分块公式统一基于 `window_size`、`compress_ratio`、`index_topk` 等配置变量计算，不把某款模型的具体值写死在条件或算式里；
  3. **模型特化收口到模型侧接口**：若底层元数据构造确实因模型而异，通用层只调用抽象接口方法（如 `infer_state.get_shared_lengths(config.compress_ratio)`），把模型侧的差异留在模型实现内部。

```python
# 避免：在通用后端用特定模型的魔数 128 特判策略和预算，把“是否 TopK”与“压缩倍率 == 128”隐式绑死
if att_config.compress_ratio == 128:
    entries = max(1, build_info.max_seq_len // 128)
    if align64(entries) + 128 > staged_capacity:
        raise NotImplementedError(...)
    shared = infer_state.dsv4_swa_lengths + infer_state.dsv4_c128_lengths


# 推荐：用正交的语义配置字段（window_size / compress_ratio / index_topk）与派生属性驱动通用逻辑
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

- **允许的权衡**：在 Config 上增加少量语义清晰的正交字段或只读属性，换取通用模块彻底摆脱具体模型魔数、天然适配任意参数组合与新模型演进。
- **例外情况**：底层硬件指令或固定融合算子本身存在物理/编译期硬约束时（如 MMA/TensorCore 瓦片对齐、特定融合 kernel 仅支持固定 head dim），可在该算子的准入校验（`__post_init__` 或 `check_att_config_supported`）中明确拦截并报错，但不应把该数值当成其他正交策略的判断条件。

<!-- 在此按 “### S-13：...” 格式继续添加简化规则 -->
