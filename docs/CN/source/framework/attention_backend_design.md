# Attention Backend 架构设计

本文定义 attention 计算层的分层、公共类型、接口契约和实现约束。具体 kernel 的调优参数、Tensor 形状细节和历史实现过程不在本文维护；它们属于代码、docstring 和测试。attention 状态存储（KV cache、线性注意力的 conv/SSM 状态）的设计见《Attention Resources 架构设计》。

## 1. 设计目标

`lightllm/common/attention/backend/` 把"如何为一步推理准备 kernel 参数"和"如何执行一次 attention"从模型代码与推理状态中分离出来。设计满足：

- kernel 不读写 `InferStateInfo`，所有输入通过显式类型传入。
- `AttConfig` 在模型加载时确定，在加载时选择并构造 backend 实例；不支持的配置在 warmup 之前报错，而不是在第一次推理时。
- 每步共用的派生参数（页表、累积偏移、split 调度、FlashInfer plan 等）在第一层之前计算一次，持有同一份 `AttConfig` 的层共用一份。
- CUDA graph 的捕获和 replay 走同一条路径；replay 只改变 Tensor 内容，graph 依赖的地址和主机侧参数保持不变。
- microbatch overlap 的两个并发步各自持有参数，互不共享存储。
- 同一 attention 算法的不同实现（Triton、FlashInfer、FA3、FlashMLA、FlashKDA、FlashQLA 等）共用同一组 `AttConfig` 和 `AttInputs`。

## 2. 分层和职责

```mermaid
flowchart TD
    Layer[模型层 layer infer] -->|attention_config| Manager[AttentionBackendManager]
    Manager -->|get_backend：按角色、阶段、microbatch 和逻辑层取 backend| Layer
    Infer[model._create_inferstate] --> Batch[InferStateInfo]
    Batch -->|create_att_metadata| Manager
    Manager -->|每份 AttConfig 一次 backend.create_att_metadata| AttentionMetadata[infer_state.att_metadata]
    Layer -->|写 KV cache / 解析逐层数据| State[AttentionStateManager]
    AttentionMetadata -->|按 backend 取本步参数| Layer
    Layer -->|forward| Impl[backend 实例]
    Impl --> Kernels[lightllm/common/attention/backend/kernels 与第三方库]
```

backend 和 kernel 不导入模型。`AttentionBackendManager` 放在 `lightllm/common/attention/backend/` 根目录，负责按模型登记 backend；它只在 `TYPE_CHECKING` 里为注解引用 `TpPartBaseModel` 和 `InferStateInfo`。

### 2.1 模型层

模型的 layer infer 负责：

- 加载时，`attention_config(model)` 根据模型配置和本层的 attention state 返回 `LayerAttentionConfig`，描述 prefill 和 decode 各自需要的 `AttConfig`，以及可选的指定实现。层的全部静态属性（因果性、softmax scale、滑窗、sinks、ALiBi、图像 span、KV 量化方式、线性注意力的状态模式等）都写入 `AttConfig`。
- 在调用 attention 之前把本层的 K/V 写入 KV cache。
- 每次调用时解析 KV 量化 scale（`state.get_layer_kv_scales(layer)`）、线性注意力的 conv/SSM 状态视图、稀疏注意力的 top-k 索引和融合投影，构造族的 `AttInputs`，用当前 backend 对应的 attention state 直接调用 `forward`。

GQA 的声明和调用写在各模型的 layer infer 上。`LlamaTransformerLayerInfer` 和 `BloomTransformerLayerInfer` 各自实现：`attention_config()` 通过 `gqa_att_config` 默认让 prefill 和 decode 使用同一份配置（按 `--llm_kv_type` 返回 `GQAAttConfig`、`IntXKVAttConfig` 或 `FP8KVAttConfig`），`_context_attention_kernel` / `_token_attention_kernel` 从 manager 取本层的 backend 并调用。通用的 `TransformerLayerInferTpl` 不假定 attention 类型。派生模型和 Llama、Bloom 一样，在自己的 `attention_config()` 里调用 `gqa_att_config` 构造配置：GPT-OSS 打开 sinks 和滑窗，Bloom 打开 ALiBi，Starcoder 关掉 ALiBi，Gemma4（仅滑窗层）和 Neo 在 prefill 打开图像区间，DFlash / DFlash2 只声明 decode。组装 `GQAAttInputs` 时通过 `gqa_att_inputs` 直接写入本层权重与 scale：GPT-OSS 传入 `attn_sinks`，Bloom 传入 `tp_alibi`，其余 GQA 层这两项是 `None`。Gemma4 和 DFlash2 的 KV 存储布局和本层 head 不一致，它们在调用 backend 前把 cache 视图切成 `(slots, kv_heads, head_dim)`。

模型层不直接调用 attention kernel。`unit_tests/common/attention/test_attention_call_sites.py` 检查 layer infer、infer state、model 和 `attention_backend/manager.py` 不导入 attention kernel 模块（视觉编码器除外，它在单张图像内计算 attention，不使用 KV cache），并检查 `lightllm/common/attention/backend/**` 在运行时不导入模型侧或 `common.basemodel` 代码（`basemodel/triton_kernel` 通用算子工具除外）：backend 只在 `TYPE_CHECKING` 下为注解引用 `InferStateInfo`。`GraphMode` 定义在 `lightllm/common/types.py`，不再放在 `infer_struct.py` 中。

### 2.2 模型初始化与每步参数

`AttentionBackendManager` 与 `AttentionStateManager` 的组织方式一致：启动流程创建一对 manager，各模型通过 `bind_att_manager` 绑定同一对，再由 `prepare_attention_states` 登记本模型的 State。manager 内按模型角色（`att_state_role`，即 `main`、`draft0` … `draft35`）区分各模型，层按 `(角色, 阶段, microbatch 序号, 逻辑层号)` 查找 backend，与按 `(角色, 状态类型, 逻辑层号)` 查找 State 对应。

- `register_backends(model)` 在 `ModeBackend.init_model` 里、KV 分配与各模型 `init_runtime` 之前，由 `_init_att_backend` 为本角色调用一次，同一角色重复登记时报错。它对每层调用 `attention_config(model)`，显式遍历 prefill 和 decode 配置，先按 `AttConfig` 分组，再为各 `(phase, microbatch_index, AttConfig)` 组合各构建一个 backend。构造时传入 `AttentionBuildInfo`：`page_size` 与 `diverse_mode` 来自启动参数，`max_seq_len`、`graph_max_batch_size`、`max_decode_rows`、`graph_max_kv_seq_len`、`max_decode_rows_per_request` 与 `dynamic_verify` 来自当前模型实例（草稿可以和主模型不同）。选择交给本次注册独有的 `BackendSelector(args, build_info, role=role)`。selector 集中处理 CLI、auto 优先级和 EP 排除规则，manager 保存层绑定。同一角色、同阶段、同 `microbatch_index` 下 `AttConfig` 相同的层共用实例；不同角色、不同 `microbatch_index` 不共用实例，因为实例持有本角色与本路的跨步存储和 CUDA graph 张量。某阶段的 `AttConfig` 为 `None` 时该层在此阶段不登记，例如 DFlash / DFlash2 草稿层只在 decode 计算。没有 attention State 的角色（纯 FFN 草稿模型）不登记 backend，`has_attention(role)` 为假。全部角色登记后调用 `finish_backend_registration()`，再在 KV 存储分配前由 `init_shared_workspace()` 一次性分配共享的 `_scratch` 与 `_reused` 两块缓冲。未完成登记就分配、查询或建步状态会直接报错。
- 共享缓冲拆分两块独立的 `int8` 张量，均由 main 与 draft 共用一份 `AttentionBackendManager` 统一持有：
  - `scratch`（`get_scratch_buffer_bytes()` / `scratch_tensor(nbytes=...)`）：步内瞬时可覆写区（例如 FlashInfer wrapper `plan()` / `run()` 的临时空间）。manager 对全部已登记实例取最大值分配一次；各实例（含 overlap 两个 microbatch）在同一条 CUDA stream 上顺序执行，因此直接复用该张量前缀，无需按 overlap 乘倍。
  - `reused`（`get_reused_buffer_bytes()` / `alloc_reused_bytes(nbytes=...)`）：步内写一次、同组各层后续只读复用的区域（例如 FA3 decode 页表、FlashInfer decode 页索引、DeepSeek V3.2 sparse MLA decode slot map）。manager 按 `(role, phase)` 累加其下所有 microbatch 实例向上对齐到 256 字节后的需求，并取最大值分配一次（prefill 节点忽略 decode 阶段）。每次调用 `create_att_metadata_by_group` 或 `create_microbatch_overlap_att_metadata` 建步前，内部先调用 `_reset_reused_bytes()` 将游标归零；overlap 时 microbatch 0 与 1 在同一游标周期内连续切分，保证两路互不覆盖。模型专用的前置 workspace（如 GLM-5 prefill 的 FP8 反量化缓冲、DeepSeek V4 的 `SwaPrefillBuffer`）由模型层或 `bind_shared_workspace()` 自行持有，不占用此处的共享缓冲。
- `get_backend(model_role, phase, logical_layer_id, microbatch_index)` 返回该层在该阶段与 microbatch 下的 backend，层在每次调用 attention 时查找。
- `create_att_metadata_by_group(infer_state)` 在非 overlap 步对 `infer_state.att_state_role` 本阶段的每份 `AttConfig` 调用一次 `backend.create_att_metadata`，返回 `{att_config: att_metadata}`；overlap 步调用 `create_microbatch_overlap_att_metadata(infer_state, infer_state1)` 顺序构建两路 metadata。没有状态组的阶段返回空字典。
- `requires_cpu_cache_sync`：是否有任一角色登记的实现不能与 CPU cache 搬运在 GPU 上并行。

`register_backends` 完成登记后不持有模型：

- 模型与后端各自持有自己的固定容量标量：`AttentionBackend` 在构造时从 `AttentionBuildInfo` 拷贝 `page_size`、`max_seq_len`、`max_decode_rows`、`graph_max_kv_seq_len`、`max_decode_rows_per_request`、`dynamic_verify` 等容量（不再冗余挂到 `InferStateInfo` 上）；`graph_max_len_in_batch` 的 MTP 余量调整在模型构造函数中完成，首次准备 graph 步之前就已确定。

层的因果性（`causal`）在 `attention_config` 中写入 `AttConfig`。

每步流程：`model._create_inferstate(model_input, microbatch_index=0, graph_mode=GraphMode.EAGER)` 填充请求字段（含 `att_state_manager` 与 `attention_backend_manager`）并调用 `init_some_extra_state` 生成索引张量；随后 `_prefill` / `_decode` 调用 `attention_backend_manager.create_att_metadata_by_group(infer_state)`，或 overlap 路径通过 `_attach_microbatch_overlap_att_metadata` 调用 `create_microbatch_overlap_att_metadata(infer_state0, infer_state1)` 生成本步 `infer_state.att_metadata`。`graph_mode`（`GraphMode.EAGER`、`CAPTURE`、`REPLAY`）保存在 `infer_state.graph_mode` 上，backend 据此准备 eager、捕获和 replay 步。只写 KV cache 的步骤（如 DSpark 的 KV-only `context_forward`）直接在模型层内投影并写入 KV，不调用 attention backend。

### 2.3 模型层直接调用 backend

```python
# 加载时（_init_att_backend）
model.attention_backend_manager.register_backends(model)  # 调用每层的 attention_config(model)
# 每次调用
backend = infer_state.attention_backend_manager.get_backend(
    model_role=infer_state.att_state_role,
    phase="decode",
    logical_layer_id=self.layer_num_,
    microbatch_index=infer_state.microbatch_index,
)
o = backend.forward(
    infer_state=infer_state,
    att_metadata=infer_state.att_metadata[backend.att_config],
    att_inputs=inputs,
    out=...,
    alloc_func=...,
)
```

MLA 的 prefill 与 decode 使用不同的 `AttConfig` 类型；GQA（`GQAAttConfig` / `IntXKVAttConfig` / `FP8KVAttConfig`）、QSA（`QSAAttConfig` / `FP8PerTensorQSAAttConfig` / `FP8PerHeadQSAAttConfig`）、Sparse MLA（`RopeSparseMLAAttConfig` / `NopeSparseMLAAttConfig`）、GDN（`NativeGDNAttConfig` / `ReplayGDNAttConfig`）和 KDA（`NativeKDAAttConfig` / `ReplayKDAAttConfig`）按量化方案、RoPE 形态或 SSM 状态布局拆分配置类型。输出 `out` 由调用方分配，`alloc_func` 语义见第 4.4 节。

`lightllm/common/attention/backend/selector.py` 按 `AttConfig` 的类型确定算法族，按名称选择实现，规则见第 5 节。

### 2.4 Backend 层

`AttentionBackend` 实例提供创建本步状态的 `create_att_metadata` 和计算本层输出的 `forward`。

- `PrefillAttentionBackend` 与 `DecodeAttentionBackend` 分别代表 prefill 与 decode 两个阶段（通过类层次而非 `phase` 字符串字段区分）；基类实例记录 `att_config`、`role` 和 `microbatch_index`。选择器只把 backend 绑定到它声明的阶段，登记到错误阶段时抛出 `TypeError`。
- 构造函数接收 `(role, microbatch_index, att_config, build_info)`。子类从 `AttentionBuildInfo` 拷贝用到的容量（如 `page_size`、`max_seq_len`、`max_decode_rows` 等），不长期持有整份 `build_info`。
- `create_att_metadata(infer_state)` 为本步生成一份 `AttentionMetadata`。持有同一份 `AttConfig` 的层通过 `infer_state.att_metadata[backend.att_config]` 直接使用它。backend 内部保存需要的标量、图捕获缓冲区，不保存整份 `InferStateInfo`。
- `forward(infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty)` 使用实例持有的 `att_config`，结合当前层的张量计算输出。需要区分 CUDA graph 捕获时读取 `infer_state.graph_mode`。
- 实例属性 `requires_cpu_cache_sync` 声明 CPU cache 搬运是否需要与该 backend 的计算同步。

例如，两层 MLA decode 只有 `softmax_scale` 不同，就是两份 `AttConfig`，各建一个 backend，也各准备一份 metadata。scale 从这份静态配置读取。

### 2.5 Kernel 层

`lightllm/common/attention/backend/kernels/<family>/` 存放 Triton kernel 及其封装；第三方库（FA3、FlashInfer、FlashMLA、FlashKDA、FlashQLA）只由 backend 层调用。

## 3. 类型及其生命周期

每步的主流程是 `InferStateInfo → backend.create_att_metadata → att_metadata → backend.forward`。模型为这一步提供请求长度和 KV 索引，各后端只在 `att_metadata` 中保留 kernel 所需的参数。

需要跨步保存的标量和 CUDA graph 状态在构造时准备，保存在这一份 `(role, phase, microbatch_index, AttConfig)` 的 backend 实例上。`AttentionBackendManager` 管理两块共享缓冲：

- `scratch` 缓冲：通过 `get_scratch_buffer_bytes()` 上报需求，manager 在 `init_shared_workspace()` 时取所有已登记实例的最大值分配一次。`create_att_metadata` 时 backend 调用 `scratch_tensor(nbytes=...)` 获取自己需要长度的前缀（同一 CUDA stream 上各步与 overlap microbatch 顺序执行，可安全复用）。FlashInfer 在此时用它建立并 plan wrapper，`forward` 只跑已经 plan 好的 wrapper；GQA 的大小来自启动参数 `flashinfer_workspace_size`，MLA 使用实现内的固定常量（不放入 `InferStateInfo` 或 `AttentionBuildInfo`）。不需要 `scratch` 的 backend 返回 `0`。
- `reused` 缓冲：一步写一次、同组各层复用的共享数据（如 FA3 decode 页表、FlashInfer decode 页索引、DeepSeek V3.2 sparse MLA decode slot map）通过 `get_reused_buffer_bytes()` 上报单次大小，`create_att_metadata` 内调用 `alloc_reused_bytes(nbytes)` 向游标切分。进入一个 step 时，`create_att_metadata_by_group` 内部先重置游标；microbatch overlap 时走 `create_microbatch_overlap_att_metadata`，仅重置一次游标，使 microbatch 1 紧接 microbatch 0 往后切分互不覆盖。`reused` 总长度取各 `(role, phase)` 对齐 256 字节后求和的最大值。

族的静态配置和一次调用的张量用 `Att`：具体类型是 `*AttConfig`、`*AttInputs`，字段是 `att_config`、`att_inputs`。一步里多个模型层共用的状态仍是 `AttentionMetadata`，字段是 `att_metadata`。`LayerAttentionConfig` 是模型层交出的 prefill 与 decode 那一对 `AttConfig`，本身不是 `AttConfig`。

| 类型 | 生命周期 | 内容 |
| --- | --- | --- |
| `LayerAttentionConfig` | 模型加载时，由模型层 `attention_config` 返回 | 该模型层 prefill 与 decode 各自的 `AttConfig`。它本身不是 `AttConfig`。 |
| `*AttConfig` | 模型加载时确定 | 一次 attention 的静态配置：head 数、维度、dtype、scale、因果性、滑窗、sinks、KV 量化方式等。frozen / `unsafe_hash` dataclass，构造时校验字段。 |
| `AttentionBuildInfo` | 模型加载时，登记 backend 之前 | 这个模型实例的 `page_size`、最大序列长度、`graph_max_batch_size`、`diverse_mode`、`max_decode_rows`、`graph_max_kv_seq_len`、`max_decode_rows_per_request` 和 `dynamic_verify`。 |
| `AttentionBackend` | 模型加载时创建 | 按 `(role, phase, microbatch_index, AttConfig)` 复用实例，实例记录 `att_config`、`role`、`microbatch_index`，构造时从 `AttentionBuildInfo` 拷贝所用容量。 |
| `InferStateInfo` | 每步一次 | 保存请求张量、累积偏移、prefill 的 cached prefix、请求与 KV 索引、当前 `microbatch_index`、`graph_mode`（来自 `lightllm/common/types.py`）和所属 `att_state_role`，以及各配置的 `att_metadata` 映射。 |
| `att_metadata` | 属于当前 microbatch，同一份 `AttConfig` 的层共用 | 层通过 `infer_state.att_metadata[backend.att_config]` 取出状态。各后端的状态只持有所需字段或预先准备的页表、索引和 wrapper。 |
| `*AttInputs` | 每次 attention 调用 | 这次 attention 的张量：q、KV cache 视图、量化 scale、状态视图、稀疏索引或页表等。 |

其他约定：

- KV cache 由模型层在 attention 之前写入，不由 backend 写入。
- attention state 显式传参，不经过全局 forward context；microbatch overlap 的两个并发步各自持有 `InferStateInfo` 与 `att_metadata`。
- 共享 `scratch` 与共享 `reused` 是两块独立的 `int8` 张量，全部角色共用同一对缓冲（`scratch` 按最大单个需求分配，`reused` 按各 `(role, phase)` 的 256 字节对齐累加需求最大值分配）。

## 4. 接口契约

### 4.1 `AttConfig` 与 `BackendSelector` 构造

- `AttConfig` 只描述这次 attention 的静态形状和算法选项，不含任何每步数据。`require_positive` 等校验在 `__post_init__` 中执行。
- `BackendSelector._construct` 在服务主进程先调用子类的 `check_att_config_supported(role, att_config, build_info)`，全部 rank 确认配置受支持后再构造 `backend_cls(role=..., microbatch_index=..., att_config=..., build_info=...)`（构造或支持检查失败时跳过候选，显式指定则抛出 `ValueError`；阶段不匹配直接抛出 `TypeError`）。例如 Triton GQA 不支持非默认 scale、右侧窗口、sinks 和非因果，FA3 GQA 的 FP8 KV 只支持 BF16 模型，FlashKDA 的 conv 宽度只支持 4。构造成功后通过 `runtime_is_available(...)` 调用 `check_runtime_available(role, att_config, build_info)`，在 rank 0 子进程中探测库和 GPU 可用性并广播结果（`runtime_check._spawn_check` 已加 `@lru_cache` 避免重复起子进程）。Triton 保持基类的空实现，不启子进程。
- backend 只持有静态配置与启动容量，同一 `(role, phase, microbatch_index)` 下相同 `AttConfig` 的层共用一个实例。
- 模型层必须把模型要求的全部层属性（因果性、sinks、滑窗、量化方式等）写入 `AttConfig`，让 backend 拒绝无法执行的配置，而不是静默按默认行为计算。

### 4.2 InferStateInfo

- backend 读取模型为当前 microbatch 准备的 `InferStateInfo` 以及构造时从 `AttentionBuildInfo` 拷贝的固定容量（`max_decode_rows`、`max_decode_rows_per_request`、`dynamic_verify`、`graph_max_kv_seq_len` 等）。
- `req_to_token_indexs[b_req_idx[i], pos]` 是请求 `i` 第 `pos` 个 token 的物理 cache 槽位。
- decode 默认每个请求一行。投机解码时，固定布局下每个请求有 `max_decode_rows_per_request` 个连续行；`dynamic_verify` 布局下行数可变，相同 `b_req_idx` 的连续行属于同一请求，`HOLD_REQUEST_ID` padding 行自成一组。
- 线性注意力的投机解码行从请求最后一个被接受的行恢复状态；当 `max_decode_rows_per_request > 1` 时，GDN / KDA decode backend 在 `create_att_metadata` 中通过 `infer_state.att_state_manager` 取该角色的 `mtp_state_index`（而非在 `InferStateInfo` 上额外保留引用）。
- `graph_mode`（`GraphMode.EAGER` / `CAPTURE` / `REPLAY`）保存在 `infer_state.graph_mode` 上，graph 长度容量由 backend 构造时从 `build_info.graph_max_kv_seq_len` 获取。

稀疏索引按坐标分别命名：`topk_cache_indices` 是物理 KV 槽位；`topk_token_positions` 是请求内 token 位置；`topk_ragged_indices` 是拼接后的 key 位置。GLM-5 FP8 prefill 使用请求内位置并加上来自 `att_metadata.query_rows` 的偏移，DeepSeek V3.2 FP8 prefill 使用拼接后的位置。CxSWA 的压缩缓存使用 `compressed_indices` / `compressed_lengths`。

### 4.3 AttentionBackend.create_att_metadata

`backend.create_att_metadata(infer_state)` 对每个状态组每步执行一次，包括 CUDA graph 的捕获步和 replay 步，在第一层之前、捕获之外运行。跨步复用的缓冲区保存在组的代表实例上，由 `create_att_metadata` 生成本步状态。约束：

1. **replay 把新 metadata 的张量抄进捕获时的 metadata。** `copy_for_cuda_graph` 对 `att_metadata` 里每个张量字段做 `copy_`，和原来 decode state 的 `copy_for_decode_cuda_graph` 一样。graph 捕获的是这些地址；本步新建的张量要先抄进去，replay 才读得到。
2. **主机侧字段在 replay 时保持捕获时的值，且必须对每次 replay 有效。** 网格大小、scratch 大小和 kernel 配置被固化在 graph 中，graph 步应按容量而不是捕获步的实际长度确定。只用于选择 kernel 配置、kernel 自己在 GPU 上读取实际长度的字段称为 hint，可以取本步实际值，必须在 docstring 中注明。例如 Triton GQA decode 的 `kv_seq_len_bound` 是界，`max_kv_seq_len` 是 hint。
3. **固定大小的步内只读缓冲从 `reused` 切出**：如 FA3 decode 页表、FlashInfer decode 页索引、DeepSeek V3.2 sparse MLA decode slot map 均在 `create_att_metadata` 中通过 `alloc_reused_bytes` 按 `max_decode_rows` 容量切片复用。
4. 第三方库的有状态对象（FlashInfer wrapper、FlashMLA scheduler metadata）按 `batch_size` 保存在当前 `(role, phase, microbatch_index)` 的 backend 实例上；replay 步原地改写其缓冲并在 GPU 上或用 `fast_decode_plan` 重新规划，不新建对象。

启用 prefill CUDA graph 时，有状态的 prefill（线性注意力、稀疏 attention 的 CPU 步）作为 graph 段之间的 CPU 步执行，从 replay 步自己的 `new_infer_state.att_metadata[backend.att_config]` 读取参数。

### 4.4 AttentionBackend.forward

```python
backend.forward(infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty) -> out
```

- 填充并返回调用方提供的 `out`；`out` 不得与输入或 attention state 别名。
- kernel 尽可能直接写入 `out`。GDN 和 KDA prefill 直接或按需复制写回 `out`（`eager` / `GraphMode.REPLAY` 均由调用方传入 `out`，不再传 `out=None`）。BF16 FlashMLA sparse prefill 的 head 已对齐且 `out` 连续时可直接写入；需要补齐 head、目标不连续或只有旧版 kernel 时，按 query 分块计算并复制到 `out`，限制临时显存。其他需要拷贝的情况包括 Neo FA3 的 kernel 自行分配输出，以及多个 chunk 先以 FP32 合并。
- 临时缓冲只通过 `alloc_func(shape, dtype=, device=)` 分配，backend 不保留任何缓冲；调用方的分配器负责复用和 graph 生命周期。
- CUDA graph 重放时，已捕获的 kernel 读取捕获时的张量地址，backend 在重放前更新这些地址上的内容。
- 线性注意力（GDN、KDA）的 backend 原地更新调用方提供的 conv/SSM 状态视图，每步每层恰好执行一次。replay 状态（保存逐 token 历史以便提交被接受的前缀）由 replay decode backend 在 `forward` 末尾通过 `AttInputs.replay_state` 调用 `finish_decode_token`，游标只在状态的最后一个逻辑层推进。backend 层只依赖该调用协议，不导入 `attention_state` 包。

## 5. 选择实现

- 实现名称与命令行一致：`--att_backend FAMILY.PHASE=BACKEND` 按算法族和阶段指定实现，例如 `gqa.prefill=fa3`、`gdn.prefill=flashqla`；算法族名来自注册表中的 `Family.name`（`gqa`、`mla`、`sparse_mla`、`cx_swa`、`gdn`、`kda`、`qsa`），未指定的项为 `auto`。命令行解析时按注册表校验键和实现名。
- 一个名称可以对应同一族的多个 backend，取第一个能用该 `AttConfig` 构造的 backend。未量化（`GQAAttConfig`）、分组整数（`IntXKVAttConfig`）和 FP8（`FP8KVAttConfig`）是各自的 GQA 配置，命令行都叫 `gqa`，其中分组整数只登记 `triton`，显式写 `fa3` 或 `flashinfer` 会在加载时拒绝。QSA 按量化方式拆为 `QSAAttConfig`、`FP8PerTensorQSAAttConfig`、`FP8PerHeadQSAAttConfig`，命令行都叫 `qsa`。稀疏 MLA 按 RoPE/NoPE 拆为 `RopeSparseMLAAttConfig`（DeepSeek V3.2）和 `NopeSparseMLAAttConfig`（GLM-5），命令行都叫 `sparse_mla`，可显式选择 `flashmla` 或（对支持的组合）`fa3`，不支持该 cache 格式时直接报错；兼容名称 `flashmla_sparse` 和 `auto` 保留按格式选择的行为。KDA 的 `flashkda` 与 `triton` 是各自的 prefill backend，选中 FlashKDA 之后每步都走 FlashKDA。
- `--llm_kv_type` 决定各层构造出的具体 `*AttConfig` 类型（以及其中的量化字段），选择器只在对应类型登记的实现中挑选。
- `auto` 按优先级依次尝试：`BackendSelector` 先调用 `check_att_config_supported` 并构造实例，再通过 `runtime_is_available` 检查机器与库可用性。都不满足时尝试退回 `triton`（Triton 没有机器检查）。例如 Neo 的图像 span 不被 FlashInfer 支持，会被自动跳过。
- 显式指定的实现同样做支持校验与机器检查。实现不存在、配置不支持或机器检查失败时，在模型加载时抛出 `ValueError`。
- `auto` 选择时，`--enable_ep_moe` 排除 `flashinfer`；开启 `--mtp_step > 0` 且配置族定义了 `mtp_decode_auto_priority`（当前为 `GQAAttConfig`、`FP8KVAttConfig`、`MLADecodeAttConfig`）时，decode 优先 `fa3`。无滑窗的 `bidirectional_image_spans`（如 Neo）通过 `GQAAttConfig.prefill_auto_priority` 在 prefill 优先尝试 `("fa3", "triton", "flashinfer")`。显式指定的实现不受 `auto` 优先级和 EP 规则影响。
- 层只在 `LayerAttentionConfig` 里给出两个阶段的 `AttConfig`。实现由命令行和「哪个 backend 接受这份配置」决定，层在执行时从 `attention_backend_manager.get_backend` 取到已选好的 backend。Bloom 的 ALiBi、Gemma4 滑窗里的图像双向 attention 不被 FA3 和 FlashInfer 接受，`auto` 会落到 `triton`。稀疏 MLA 的 `auto` / `flashmla_sparse` 按 cache 格式在 FlashMLA 和 FA3 之间选择：BF16 为 prefill FlashMLA、decode FA3，FP8 group64 则相反。KDA 仍由命令行的 `kda.prefill` / `kda.decode` 选择。

## 6. 分组与时序

### 6.1 分组

prefill、decode 各自按 `(role, phase, microbatch_index, AttConfig)` 分组。同组配置相同的层共用一个 backend，也只准备一次参数。

| 模型 | 组 | 说明 |
| --- | --- | --- |
| Llama 系 GQA | 1 | 所有层同一组。 |
| Gemma4（Triton） | 1~2 | 滑窗层和全注意力层的 `AttConfig` 不同（head dim、滑窗、prefill 图像 span），因此会按不同 `AttConfig` 分组构建；各组 Triton metadata 仅占极少轻量字段，切换 FlashInfer 时会按各自的 `AttConfig` 分别 plan。 |
| Qwen3-Next | 2 | GQA 全注意力层一组，GDN 层一组。 |
| DeepSeek V2/V3（FA3 MLA） | 1 | prefill 用 `MLAPrefillAttConfig`，decode 用 `MLADecodeAttConfig`。 |
| GLM-5 | 2 | `NopeSparseMLAAttConfig` 层一组，`KDAAttConfig`（Native/Replay）层一组。 |
| DeepSeek V4 | 每个压缩比一组 | `CxSWAAttConfig` 按 `compress_ratio`（如 C4、C128、C1、C2 或 0）分组。 |

main 与 MTP draft 模型（以及开启 overlap 时的 microbatch 0 与 1）各自持有独立的 backend 实例与 step metadata。

### 6.2 时序

模型加载（`ModeBackend.init_model`）：

1. 构造各模型与各层（如 GLM-5 在稀疏层 `__init__` 创建每 microbatch 的 `fp8_workspace`，DeepSeek V4 在模型 `_init_custom` 创建 `SwaPrefillBuffer`）。
2. `bind_att_manager()` 绑定共享的 `AttentionStateManager` 与 `AttentionBackendManager`，调用各模型的 `prepare_attention_states()`、`finish_state_registration()` 与 `load_full_att_calibration(args)`。
3. 各模型依次调用 `_init_att_backend()`（内部调用 `attention_backend_manager.register_backends(model)` 按角色登记两阶段 backend）；全部角色登记完成后调用 `finish_backend_registration()` 与一次 `init_shared_workspace()`（分配 `scratch` 与 `reused`）。
4. `manager.initialize_storage(...)` 根据剩余显存分配 KV cache 与 bounded 状态存储，随后逐模型调用 `bind_shared_workspace()` 与 `init_runtime()`（HOLD 页绑定、warmup、CUDA graph 捕获）。

`AttConfig` 在 state 登记与标定加载之后、`init_runtime` 之前于 `_init_att_backend` 阶段通过 `attention_config(model)` 确定（所需的 head 数、量化模式与标定文件信息此时均已就绪）。

每步由 `_create_inferstate` 生成基础 `InferStateInfo`，随后非 overlap 路径调用 `attention_backend_manager.create_att_metadata_by_group(infer_state)`、overlap 路径通过 `_attach_microbatch_overlap_att_metadata` 调用 `create_microbatch_overlap_att_metadata(infer_state0, infer_state1)`，将 `{att_config: att_metadata}` 写入各自的 `infer_state.att_metadata`。

## 7. CUDA Graph 时序

```mermaid
sequenceDiagram
    participant M as 模型
    participant A as InferStateInfo
    participant B as AttentionBackend
    participant G as CUDA graph
    M->>M: 捕获步 _create_inferstate(graph_mode=CAPTURE)
    M->>B: create_att_metadata(infer_state)
    B-->>M: attention state（保存的地址）
    M->>A: 保存 att_metadata
    M->>G: 在 torch.cuda.graph 中运行各层 forward
    M->>M: replay 步 _create_inferstate(graph_mode=REPLAY)
    M->>B: create_att_metadata(infer_state)，原地更新张量 / wrapper
    M->>G: copy_for_cuda_graph 把请求张量拷入捕获时的 InferStateInfo
    M->>G: graph.replay()
```

`copy_for_cuda_graph` 在 replay 前刷新状态直接引用的 batch 张量（如 `b_seq_len`）。`backend.create_att_metadata` 原地刷新代表实例持有的派生张量。

## 8. 算法族概览

| 族 | `AttConfig` | 实现 | 说明 |
| --- | --- | --- | --- |
| `gqa` | `GQAAttConfig`、`IntXKVAttConfig`、`FP8KVAttConfig` | `triton`、`flashinfer`、`fa3` | 按量化格式分为 `gqa_noquant/`、`gqa_intxkv/`、`gqa_fp8kv/` 三个子包；覆盖 MHA/MQA/GQA、自定义 scale、因果/非因果、单侧/双侧滑窗、sinks、ALiBi、int8/int4 分组量化 KV、FP8 KV（FlashInfer 按 tensor、FA3 按 head）、图像 span 内双向注意力；decode 支持三种投机解码布局。 |
| `mla` | `MLAPrefillAttConfig`、`MLADecodeAttConfig` | `triton`、`flashinfer`、`fa3` | softmax scale（含 YaRN mscale）由模型层计算并写入 `AttConfig`。Triton decode 的 split 调度由 `create_att_metadata` 在第一层之前生成；GLM 256 维 prefill 使用专用 kernel。 |
| `sparse_mla` | `RopeSparseMLAAttConfig`、`NopeSparseMLAAttConfig` | `fa3`、`flashmla`、`flashmla_sparse` | `rope/`（DeepSeek V3.2）和 `nope/`（GLM-5）两个子包。top-k、kpool 等 `create_att_metadata` 依赖的参数在 `AttConfig` 中；top-k 索引由模型层的 indexer 计算并通过 `*AttInputs` 传入。DeepSeek V3.2 的 metadata 含 `ks`、`ke`、`lengths` 和 `ragged_mem_index`（decode 的 slot map 从 `reused` 缓冲切出）；GLM-5 prefill 的 `query_rows` 放在 `att_metadata.query_rows` 上，不再挂在 `InferStateInfo` 上。 |
| `cx_swa` | `CxSWAAttConfig` | `flashmla` | DeepSeek V4 系列。x 是 `compress_ratio`：每 x 个原始 token 压成压缩 cache 的一行，0 表示只有滑窗。V4 用 C4、C128，V4.1 用 C1、C2。只有 FlashMLA 一种实现。 |
| `qsa` | `QSAAttConfig`、`FP8PerTensorQSAAttConfig`、`FP8PerHeadQSAAttConfig` | `fa3` | Qwen4。按未量化、per-tensor FP8 与 per-head FP8 拆分为 `qsa_noquant/`、`qsa_fp8_per_tensor/`、`qsa_fp8_per_head/` 三个子包，indexer 选出页表后由 FA3 计算。命令行均为 `qsa`。 |
| `gdn` | `NativeGDNAttConfig`、`ReplayGDNAttConfig` | `triton`、`flashqla`（prefill） | Gated DeltaNet（Qwen3-Next 等）。`native/` 更新 conv 与 SSM；`replay/` 使用 replay SSM 状态并在 decode 追加 history。 |
| `kda` | `NativeKDAAttConfig`、`ReplayKDAAttConfig` | `triton`、`flashkda` | Kimi Delta Attention（GLM-5-Next 线性层）。Triton prefill 只走 Triton。FlashKDA prefill 自己加载 kernel，选中后每步都走 FlashKDA。 |

## 9. 目录和代码组织

```text
lightllm/common/
├── types.py                                 # GraphMode
├── basemodel/
│   ├── basemodel.py                         # _init_att_backend、_create_inferstate
│   └── infer_struct.py                      # InferStateInfo、att_metadata
└── attention/
    ├── backend/
    │   ├── manager.py                       # AttentionBackendManager、LayerAttentionConfig
    │   ├── backend.py                       # 公共接口：AttentionBackend、AttentionBuildInfo
    │   ├── selector.py                      # BackendSelector：选择规则与角色内的 backend 实例复用
    │   ├── runtime_check.py                 # rank 0 子进程探测与 @lru_cache 缓存
    │   ├── backends/
    │   │   ├── __init__.py                  # require_positive、configure_flashinfer_jit_arch
    │   │   └── <family>/
    │   │       ├── __init__.py              # 该族的 AttConfig 与 AttInputs（或子包入口）
    │   │       └── <phase_backend>.py       # AttentionMetadata、Prefill/DecodeBackend
    │   └── kernels/<family>/                # Triton kernel 与封装
    └── state/                               # AttentionStateManager 与各类 Full/Bounded State
```

其中按量化方案、RoPE 形态或 SSM 布局拆分子包的族布局如下：

```text
gqa/
├── __init__.py                              # gqa_att_config、gqa_att_inputs、gqa_has_q_scale 等入口
├── gqa_noquant/                             # GQAAttConfig + triton/fa3/flashinfer prefill & decode
├── gqa_intxkv/                              # IntXKVAttConfig + triton_prefill.py / triton_decode.py
└── gqa_fp8kv/                               # FP8KVAttConfig + fa3/flashinfer prefill & decode
sparse_mla/
├── rope/                                    # RopeSparseMLAAttConfig、dsv32_indexer.py、flashmla/fa3
└── nope/                                    # NopeSparseMLAAttConfig、flashmla/fa3
qsa/
├── qsa_noquant/                             # QSAAttConfig + fa3_prefill.py / fa3_decode.py
├── qsa_fp8_per_tensor/                      # FP8PerTensorQSAAttConfig + fa3_prefill.py / fa3_decode.py
└── qsa_fp8_per_head/                        # FP8PerHeadQSAAttConfig + fa3_prefill.py / fa3_decode.py
gdn/
├── native/{triton_prefill.py, triton_decode.py, flashqla_prefill.py}
└── replay/{triton_prefill.py, triton_decode.py, flashqla_prefill.py}
kda/
├── utils.py
├── native/{triton_prefill.py, triton_decode.py, flashkda_prefill.py}
└── replay/{triton_prefill.py, triton_decode.py, flashkda_prefill.py}
```

视觉编码器的 `attention_vit/` 不使用 KV cache，不属于本层。

## 10. 新增实现

1. 若是新算法族，在 `backends/<family>/__init__.py` 定义 `AttConfig`（frozen / `unsafe_hash`、构造时校验）和 `AttInputs`，并写清张量布局。
2. 在 `backends/<family>/<backend>.py` 定义 backend 和本步 metadata。backend 在 `check_att_config_supported` 中检查配置，并在 `__init__` 从 `AttentionBuildInfo` 拷贝 `page_size` 等容量。需要共享 `scratch` 时覆盖 `get_scratch_buffer_bytes()`，并在 `create_att_metadata` 里通过 `infer_state.attention_backend_manager.scratch_tensor(nbytes=...)` 获取前缀视图。需要步内层间复用的缓冲时覆盖 `get_reused_buffer_bytes()` 并调用 `infer_state.attention_backend_manager.alloc_reused_bytes(nbytes)`。`create_att_metadata` 遵守第 4.3 节的约束，`forward` 读取当前层的输入。同一 `(role, phase, microbatch_index, AttConfig)` 的层共用这个实例和它建出的 metadata。GDN 与 KDA 通过注册表中独立的 `Native*AttConfig` 与 `Replay*AttConfig` 类选择 native 或 replay 后端，另一种 prefill kernel（如 FlashQLA / FlashKDA）以子类覆盖 `forward` 表达。
3. 在 `selector.py` 的 `_REGISTRY` 中登记该 `AttConfig` 的家族名、实现路径和 `auto`（及可选 MTP decode）优先级。
4. 模型层在 `attention_config()` 中返回两个阶段的配置。逐层数据在模型层解析后通过 `AttInputs` 传入。

## 11. 测试和评审要求

- backend 与独立的 torch 参考实现对比（量化路径对比反量化后的参考，容差需说明来源），覆盖 cached prefix、各 decode 布局和该实现声明支持的层属性。
- 不支持的 `AttConfig` 在构造时被拒绝；选择器测试覆盖 `auto` 跳过不支持的配置、显式指定不支持时报错。
- 新的 decode backend 加入 `unit_tests/common/attention/backends/test_backend_cuda_graph.py`：同一 `(microbatch, batch size)` 的捕获步与 replay 步保持地址和布局、值等于 eager 构造、主机字段除 hint 外不变、不同 microbatch 不共享存储。
- 在 `unit_tests/common/basemodel/test_attention_backend_manager.py` 中验证相同 `AttConfig` 的层共用一个 backend，只声明了某一阶段的层不为另一阶段构建 backend。
- 至少一个测试通过 LightLLM 的 `CudaGraph.capture_decode` / `replay` 在长度变化后 replay。
- 重构已有路径时，用相同输入与改动前对比各层输出逐位一致；有意改变行为的修复单独提交并附回归测试。

## 12. 非目标

- CUDA graph 依赖 `InferStateInfo.copy_for_cuda_graph` 刷新请求张量。
- KV cache 写入仍由模型层完成。
