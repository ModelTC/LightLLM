# Attention Backend 架构设计

本文定义 attention 计算层的分层、公共类型、接口契约和实现约束。具体 kernel 的调优参数、Tensor 形状细节和历史实现过程不在本文维护；它们属于代码、docstring 和测试。attention 状态存储（KV cache、线性注意力的 conv/SSM 状态）的设计见《Attention Resources 架构设计》。

## 1. 设计目标

`lightllm/common/attention_backend/` 把"如何为一步推理准备 kernel 参数"和"如何执行一次 attention"从模型代码与推理状态中分离出来。设计满足：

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
    Manager -->|get_backend：按角色、阶段和逻辑层取 backend| Layer
    Infer[model._create_inferstate] --> Batch[InferStateInfo]
    Batch -->|create_att_metadata| Manager
    Manager -->|每份 AttConfig 一次 backend.create_att_metadata| AttentionMetadata[infer_state.att_metadata]
    Layer -->|写 KV cache / 解析逐层数据| State[AttentionStateManager]
    AttentionMetadata -->|按 backend 取本步参数| Layer
    Layer -->|forward| Impl[backend 实例]
    Impl --> Kernels[lightllm/common/attention_backend/kernels 与第三方库]
```

backend 和 kernel 不导入模型。`AttentionBackendManager` 放在 `lightllm/common/attention_backend/` 根目录，负责按模型登记 backend；它只在 `TYPE_CHECKING` 里为注解引用 `TpPartBaseModel` 和 `InferStateInfo`。

### 2.1 模型层

模型的 layer infer 负责：

- 加载时，`attention_config(model)` 根据模型配置和本层的 attention state 返回 `LayerAttentionConfig`，描述 prefill 和 decode 各自需要的 `AttConfig`，以及可选的指定实现。层的全部静态属性（因果性、softmax scale、滑窗、sinks、ALiBi、图像 span、KV 量化方式、线性注意力的状态模式等）都写入 `AttConfig`。
- 在调用 attention 之前把本层的 K/V 写入 KV cache。
- 每次调用时解析 KV 量化 scale（`state.get_layer_kv_scales(layer)`）、线性注意力的 conv/SSM 状态视图、稀疏注意力的 top-k 索引和融合投影，构造族的 `AttInputs`，用当前 backend 对应的 attention state 直接调用 `forward`。

GQA 的声明和调用写在各模型的 layer infer 上。`LlamaTransformerLayerInfer` 和 `BloomTransformerLayerInfer` 各自实现：`attention_config()` 默认让 prefill 和 decode 使用同一份 `GQAAttConfig`，`_context_attention_kernel` / `_token_attention_kernel` 从 manager 取本层的 backend 并调用。通用的 `TransformerLayerInferTpl` 不假定 attention 类型。派生模型和 Llama、Bloom 一样，在自己的 `attention_config()` 里直接构造 `GQAAttConfig`：GPT-OSS 打开 sinks 和滑窗，Bloom 打开 ALiBi，Starcoder 关掉 ALiBi，Gemma4 和 Neo 在 prefill 打开图像区间，DFlash 只声明 decode。组装 `GQAAttInputs` 时直接写入本层权重：GPT-OSS 传入 `attn_sinks`，Bloom 传入 `tp_alibi`，其余 GQA 层这两项是 `None`。Gemma4 和 DFlash2 的 KV 存储布局和本层 head 不一致，它们在调用 backend 前把 cache 视图切成 `(slots, kv_heads, head_dim)`。

模型层不直接调用 attention kernel。`unit_tests/common/attention/test_attention_call_sites.py` 检查 layer infer、infer state、model 和 `attention_backend/manager.py` 不导入 attention kernel 模块（视觉编码器除外，它在单张图像内计算 attention，不使用 KV cache），并检查 `lightllm/common/attention_backend/**` 在运行时不导入模型侧代码：backend 只在 `TYPE_CHECKING` 下为注解引用 `InferStateInfo`。`GraphMode` 定义在 `infer_struct.py`，FlashMLA 滑窗 prefill 在运行时从那里引入它来判断捕获步。

### 2.2 模型初始化与每步参数

`AttentionBackendManager` 与 `AttentionStateManager` 的组织方式一致：启动流程创建一对 manager，各模型通过 `bind_att_manager` 绑定同一对，再由 `prepare_attention_states` 登记本模型的 State。manager 内按模型角色（`att_state_role`，即 `main`、`draft0` … `draft35`）区分各模型，层按 `(角色, 阶段, 逻辑层号)` 查找 backend，与按 `(角色, 状态类型, 逻辑层号)` 查找 State 对应。

- `register_backends(model)` 在 `ModeBackend.init_model` 里、各模型 `init_runtime` 之前，由 `_init_att_backend` 为本角色调用一次，同一角色重复登记时报错。它对每层调用 `attention_config(model)`，显式遍历 prefill 和 decode 配置，先按 `AttConfig` 分组，再为每组构建一个 backend。构造时传入 `AttentionBuildInfo`：`page_size` 和 `diverse_mode` 来自启动参数，`max_seq_len` 与 `graph_max_batch_size` 来自这个模型实例（草稿可以和主模型不同）。选择交给本次注册独有的 `BackendSelector(args, build_info)`。selector 集中处理 CLI、auto 优先级和 EP 排除规则，manager 保存层绑定。同一角色内阶段和 `AttConfig` 都相同的层共用实例；不同角色不共用实例，因为实例持有本角色的跨步存储和 CUDA graph 张量。某阶段的 `AttConfig` 为 `None` 时该层在此阶段不登记，例如 DFlash 草稿层只在 decode 计算。没有 attention State 的角色（纯 FFN 草稿模型）不登记 backend，`has_attention(role)` 为假。KV 规划前，`hold_shared_claims()` 先占住已经声明的字节。全部角色登记后调用 `finish_backend_registration()`，再由 `init_shared_workspace()` 分配 scratch 和 reused，只分配一次。未完成登记就分配、查询或建步状态会直接报错。每层都会重写的 scratch 用 `get_scratch_buffer_bytes()` 上报，manager 取最大值单独放一块 tensor，backend 用的时候再调用 `scratch_tensor`。一步写一次、各层复用的缓冲在推理第一次用到时由 backend 调用 `alloc_reused_bytes` 切。每个 (role, phase) 从缓冲开头往下切，role 之间以及 prefill 和 decode 之间因此重叠。每个 role 阶段先调用 `reset_reused_bytes`，大家共用一个游标。缓冲长度取这些合值的最大值，超出这块长度的分配直接报错。`alloc_reused_bytes` 返回这块里的 tensor。模型自己保存要跨 role 复用的切片。每段按 256 字节对齐，排在草稿后面。FA3 decode 页表和 FlashInfer 的页索引属于只读区；GLM-5 反复 gather 的 KV、topk、seqlens 属于草稿区，`cu_seqlens_q` 和 DeepSeek V4 的 SWA 属于只读区。CUDA graph 捕获的 FlashInfer 页索引不进这块缓冲，由 decode backend 在构造时私下分配。
- `get_backend(model_role, phase, logical_layer_id)` 返回该层在该阶段的 backend，层在每次调用 attention 时查找。
- `create_att_metadata_by_group(infer_state)` 在每个 microbatch 对 `infer_state.att_state_role` 本阶段的每份 `AttConfig` 调用一次 `backend.create_att_metadata`，返回 `{att_config: att_metadata}`。没有状态组的阶段返回空字典。
- `requires_cpu_cache_sync`：是否有任一角色登记的实现不能与 CPU cache 搬运在 GPU 上并行。

`register_backends` 完成登记后不持有模型：

- manager 持有一块共享 workspace。main 与 draft 共用 manager，独立 manager 之间不共享。同一 key 的声明取较大的字节数，草稿读取主模型区域的前缀。
- 模型在 `_create_inferstate` 中把 page size、模型序列容量、graph batch 容量、最大 decode 行数和 diverse 开关写入 `InferStateInfo`，同时准备本步的 decode 行数、dynamic verify 布局、投机状态索引和 CUDA graph KV 长度容量。manager 只分派到本角色、本阶段的 backend。
- `graph_max_len_in_batch` 的 MTP 余量调整在模型构造函数中完成，首次准备 graph 步之前就已确定。

层的因果性（`attention_is_causal`）在 `attention_config` 中写入 `AttConfig`。

每步只有一个入口。`model._create_inferstate(model_input, microbatch_index, graph_mode=...)` 填充请求字段（包括 `att_state_manager` 与 `attention_backend_manager`），调用 `init_some_extra_state` 生成索引张量，然后从 `MtpManager` 取得 decode 每请求行数、从模型参数判断 dynamic verify 布局、从本角色的 recurrent State 取得投机状态索引，并在 graph 步检查和填入 KV 长度容量，最后调用 `attention_backend_manager.create_att_metadata_by_group(infer_state)`，返回完整的状态。`graph_mode`（`GraphMode.EAGER`、`CAPTURE`、`REPLAY`）在创建时传入并保存在 `infer_state.graph_mode` 上，backend 据此准备 eager、捕获和 replay 步。只写 KV cache 的步骤（DSpark 的 KV-only 提交）传 `build_attention=False`；这些步骤和没有 attention backend 的角色都跳过 attention 字段准备与状态构建。

### 2.3 模型层直接调用 backend

```python
# 加载时（_init_att_backend）
model.attention_backend_manager.register_backends(model)  # 调用每层的 attention_config(model)
# 每次调用
backend = infer_state.attention_backend_manager.get_backend(infer_state.att_state_role, "decode", self.layer_num_)
o = backend.forward(infer_state, infer_state.att_metadata[backend.att_config], GQAAttInputs(...), out=..., alloc_func=...)
```

MLA 的 prefill 与 decode 使用不同的 `AttConfig` 类型，其余族通常相同。输出 `out` 由调用方分配，`alloc_func` 语义见第 4.4 节。

`lightllm/common/attention_backend/selector.py` 按 `AttConfig` 的类型确定算法族，按名称选择实现，规则见第 5 节。

### 2.4 Backend 层

`AttentionBackend` 实例提供创建本步状态的 `create_att_metadata` 和计算本层输出的 `forward`。

- 实例属性 `name` 是实现名，`phase` 是运行阶段（`"prefill"` 或 `"decode"`）。选择器只把 backend 绑定到它声明的阶段，注册表登记到错误阶段时抛出 `TypeError`。
- 构造函数接收 `AttentionBuildInfo`。用到的 backend 把 page size、diverse 或 FlashInfer 的 plan 参数抄到自己的成员上，不保留整份对象。`check_att_config_supported` 与 `check_runtime_available` 仍然只看 `AttConfig`。
- `create_att_metadata(infer_state, workspace=...)` 为本步生成一份 `AttentionMetadata`。持有同一份 `AttConfig` 的层直接使用它。page size 这类构造时就确定的值放在 `AttentionMetadata` 中。backend 保存需要的标量和缓冲区，不保存整份 `InferStateInfo`。
- `forward(infer_state, att_metadata, att_inputs, ...)` 使用实例持有的 `att_config`，结合当前层的张量计算输出。需要区分 CUDA graph 捕获时读取 `infer_state.graph_mode`。
- 实例属性 `requires_cpu_cache_sync` 声明 CPU cache 搬运是否需要与该 backend 的计算同步。

例如，两层 MLA decode 只有 `softmax_scale` 不同，就是两份 `AttConfig`，各建一个 backend，也各准备一份 metadata。scale 从这份静态配置读取。

### 2.5 Kernel 层

`lightllm/common/attention_backend/kernels/<family>/` 存放 Triton kernel 及其封装；第三方库（FA3、FlashInfer、FlashMLA、FlashKDA、FlashQLA）只由 backend 层调用。

## 3. 类型及其生命周期

每步的主流程是 `InferStateInfo → backend.create_att_metadata → att_metadata → backend.forward`。模型为这一步提供请求长度和 KV 索引，各后端只在 `att_metadata` 中保留 kernel 所需的参数。

需要跨步保存的标量和 CUDA graph 页索引在构造时准备，保存在这一份 `AttConfig` 的 backend 上。共享缓冲只有一块。backend scratch 用 `get_scratch_buffer_bytes()` 报字节数，manager 取最大值单独放一块 tensor。`create_att_metadata` 时 backend 调用 `scratch_tensor`，用自己的前缀。FlashInfer 在这时用它建立 wrapper；`forward` 只跑已经 plan 好的 wrapper。GQA 的大小来自启动参数 `flashinfer_workspace_size`，MLA 使用实现内的固定大小，这些私有选项不放入 `InferStateInfo` 或 `AttentionBuildInfo`。不需要这段 scratch 的 backend 返回 0。一步写一次、各层复用的缓冲由 backend 的 `alloc_reused_bytes` 自己向 manager 申请。进入一个 role 阶段时，`create_att_metadata_by_group` 把游标拨回开头，backend 再调用 `alloc_reused_bytes` 往下切。两个 microbatch 同时活着时走 `create_microbatch_overlap_att_metadata`，只重置一次，第二个 microbatch 接着往下切。各 role 阶段共用一个游标，缓冲取各 (role, phase) 合值的最大值。

族的静态配置和一次调用的张量用 `Att`：具体类型是 `*AttConfig`、`*AttInputs`，字段是 `att_config`、`att_inputs`。一步里多个模型层共用的状态仍是 `AttentionMetadata`，字段是 `att_metadata`。`LayerAttentionConfig` 是模型层交出的 prefill 与 decode 那一对 `AttConfig`，本身不是 `AttConfig`。

| 类型 | 生命周期 | 内容 |
| --- | --- | --- |
| `LayerAttentionConfig` | 模型加载时，由模型层 `attention_config` 返回 | 该模型层 prefill 与 decode 各自的 `AttConfig`。它本身不是 `AttConfig`。 |
| `*AttConfig` | 模型加载时确定 | 一次 attention 的静态配置：head 数、维度、dtype、scale、因果性、滑窗、sinks、KV 量化方式等。frozen dataclass，可哈希，构造时校验字段。 |
| `AttentionBuildInfo` | 模型加载时，登记 backend 之前 | 这个模型实例的 page size、最大序列长度、CUDA graph batch 和 diverse 开关。 | 
| `AttentionBackend` | 模型加载时创建 | 每层持有各阶段的 backend，相同阶段与 `AttConfig` 的层共用同一实例。构造时从 `AttentionBuildInfo` 抄走自己用的标量。 |
| `InferStateInfo` | 每步一次 | 保存请求张量、累积偏移、prefill 的 cached prefix、投机解码的行布局、CUDA graph 容量和 microbatch 编号，以及本角色固定的 page size、模型序列容量、graph batch 容量、最大 decode 行数和 diverse 开关。 |
| `att_metadata` | 属于当前 microbatch，同一份 `AttConfig` 的层共用 | 层通过 `infer_state.att_metadata[backend.att_config]` 取出状态。各后端的状态只持有所需字段或预先准备的页表、索引和 wrapper。 |
| `*AttInputs` | 每次 attention 调用 | 这次 attention 的张量：q、KV cache 视图、量化 scale、状态视图、稀疏索引等。 |

其他约定：

- KV cache 由模型层在 attention 之前写入，不由 backend 写入。
- attention state 显式传参，不经过全局 forward context；microbatch overlap 的两个并发步各自持有 attention state。
- 共享 workspace 是一块 int8 缓冲。开头是每层重写的草稿，长度取最大值。后面是只读区，各段相加并按 256 字节对齐。同一 key 取较大的声明，草稿模型读取前缀。

## 4. 接口契约

### 4.1 `AttConfig` 与 backend 构造

- `AttConfig` 只描述这次 attention 的静态形状和算法选项，不含任何每步数据。`require_positive` 等校验在 `__post_init__` 中执行。
- `AttentionBackend.__init__` 调用子类的 `check_att_config_supported(att_config)`。配置不受支持时抛出 `NotImplementedError`。例如 Triton GQA 不支持非默认 scale、右侧窗口、sinks 和非因果，FA3 GQA 的 FP8 KV 只支持 BF16 模型，FlashKDA 的 conv 宽度只支持 4。构造成功后调用 `check_runtime_available(att_config)`，在子进程里确认库和 GPU 能跑这个实现。`auto` 失败则试下一个名字；显式指定的名字失败则在加载时抛出 `ValueError`。Triton 保持基类的空实现，不启子进程。
- backend 只持有静态配置，相同 `AttConfig` 的所有层共用一个实例。
- 模型层必须把模型要求的全部层属性（因果性、sinks、滑窗、量化方式等）写入 `AttConfig`，让 backend 拒绝无法执行的配置，而不是静默按默认行为计算。

### 4.2 InferStateInfo

- backend 直接读取模型为当前 microbatch 准备的 `InferStateInfo`。
- `req_to_token_indexs[b_req_idx[i], pos]` 是请求 i 第 pos 个 token 的物理 cache 槽位。
- decode 默认每个请求一行。投机解码时，固定布局下每个请求有 `max_decode_rows_per_request` 个连续行；dynamic verify 布局下行数可变，相同 `b_req_idx` 的连续行属于同一请求，`pad_req_idx` 的行是 padding，各自独立。
- 线性注意力的投机解码行从请求最后一个被接受的行恢复状态；模型在 `_init_att_backend` 检查每个角色最多只有一个带投机状态索引的 recurrent State。每步 decode 行数大于 1 时，`_create_inferstate` 将本角色 State 的 `mtp_state_index` 引用直接写入 `req_to_mtp_state_index`；prefill 和单行 decode 保持为 `None`。
- `cuda_graph_max_kv_seq_len` 在捕获和 replay 步给出 graph 的长度容量，eager 步为 `None`。`graph_mode` 区分 eager、捕获和 replay。
- `model_max_seq_len` 是包含 MTP 余量的模型序列容量，区别于本步的 `max_kv_seq_len` 和模型子类使用的 `max_seq_len`。`max_decode_rows` 包含 MTP 行数、TPSP 对齐和最大 graph batch；这些容量在同一角色内保持不变，不随请求长度更新。

稀疏索引按坐标分别命名：`topk_cache_indices` 是物理 KV 槽位；`topk_token_positions` 是请求内 token 位置；`topk_ragged_indices` 是拼接后的 key 位置。GLM FP8 prefill 使用请求内位置并加上 `q_kv_start_loc`，DeepSeek V3.2 FP8 prefill 使用拼接后的位置。SWA 的压缩缓存使用 `compressed_indices` / `compressed_lengths`。

### 4.3 AttentionBackend.create_att_metadata

`backend.create_att_metadata(infer_state)` 对每个状态组每步执行一次，包括 CUDA graph 的捕获步和 replay 步，在第一层之前、捕获之外运行。跨步复用的缓冲区保存在组的代表实例上，由 `create_att_metadata` 生成本步状态。约束：

1. **replay 把新 metadata 的张量抄进捕获时的 metadata。** `copy_for_cuda_graph` 对 `att_metadata` 里每个张量字段做 `copy_`，和原来 decode state 的 `copy_for_decode_cuda_graph` 一样。graph 捕获的是这些地址；本步新建的张量要先抄进去，replay 才读得到。
2. **主机侧字段在 replay 时保持捕获时的值，且必须对每次 replay 有效。** 网格大小、scratch 大小和 kernel 配置被固化在 graph 中，graph 步应按容量而不是捕获步的实际长度确定。只用于选择 kernel 配置、kernel 自己在 GPU 上读取实际长度的字段称为 hint，可以取本步实际值，必须在 docstring 中注明。例如 Triton GQA decode 的 `kv_seq_len_bound` 是界，`max_kv_seq_len` 是 hint。
3. **eager 步可以使用新分配的存储**，但固定大小的缓冲（如 FlashInfer 的页索引）应按容量预分配、按 microbatch 切片复用，避免每个 graph batch size 各保存一份。
4. 第三方库的有状态对象（FlashInfer wrapper、FlashMLA scheduler metadata）按 `(microbatch_index, batch_size)` 保存；replay 步原地改写其缓冲并在 GPU 上或用 `fast_decode_plan` 重新规划，不能创建新对象。

启用 prefill CUDA graph 时，有状态的 prefill（线性注意力、稀疏 attention 的 CPU 步）作为 graph 段之间的 CPU 步执行，从 replay 步自己的 `new_infer_state.att_metadata[backend.att_config]` 读取参数。

### 4.4 AttentionBackend.forward

```python
backend.forward(infer_state, att_metadata, att_inputs, *, out, alloc_func=torch.empty) -> out
```

- 填充并返回调用方提供的 `out`；`out` 不得与输入或 attention state 别名。
- kernel 尽可能直接写入 `out`。GDN 和 KDA prefill 在 eager 模式下可传 `out=None` 使用 kernel 返回的输出。Graph replay 时，KDA 直接写入捕获的地址，GDN chunk kernel 的结果只复制一次到捕获的地址。BF16 FlashMLA sparse prefill 的 head 已对齐且 `out` 连续时可直接写入。需要补齐 head、目标不连续或只有旧版 kernel 时，按 query 分块计算并复制到 `out`，限制临时显存。其他需要拷贝的情况包括 Neo FA3 的 kernel 自行分配输出，以及多个 chunk 先以 FP32 合并。
- 临时缓冲只通过 `alloc_func(shape, dtype=, device=)` 分配，backend 不保留任何缓冲；调用方的分配器负责复用和 graph 生命周期。
- CUDA graph 重放时，已捕获的 kernel 读取捕获时的张量地址，backend 在重放前更新这些地址上的内容。
- 线性注意力（GDN、KDA）的 backend 原地更新调用方提供的 conv/SSM 状态视图，每步每层恰好执行一次。replay 状态（保存逐 token 历史以便提交被接受的前缀）由 replay decode backend 在 `forward` 末尾通过 `AttInputs.replay_state` 调用 `finish_decode_token`，游标只在状态的最后一个逻辑层推进。backend 层只依赖该调用协议，不导入 `attention_state` 包。

## 5. 选择实现

- 实现名称与命令行一致：`--att_backend FAMILY.PHASE=BACKEND` 按算法族和阶段指定实现，例如 `gqa.prefill=fa3`、`gdn.prefill=flashqla`；算法族名来自注册表中的 `Family.name`（`gqa`、`mla`、`sparse_mla`、`cx_swa`、`gdn`、`kda`、`qsa`），未指定的项为 `auto`。命令行解析时按注册表校验键和实现名。
- 一个名称可以对应同一族的多个 backend，取第一个能用该 `AttConfig` 构造的 backend。未量化、分组整数和 FP8 是各自的 GQA 配置，命令行都叫 `gqa`。分组整数只登记 `triton`，显式写 `fa3` 或 `flashinfer` 会在加载时拒绝。稀疏 MLA 可显式选择 `flashmla` 或 `fa3`，不支持该 cache 格式时直接报错；兼容名称 `flashmla_sparse` 和 `auto` 保留原有的按格式选择 FlashMLA/FA3 的行为；KDA 的 `flashkda` 与 `triton` 是各自的 prefill backend，选中 FlashKDA 之后每步都走 FlashKDA。
- `--llm_kv_type` 决定 `AttConfig` 的 `kv_quant`，选择器只在接受该量化方式的实现中挑选。
- `auto` 按优先级依次尝试：backend 能以该 `AttConfig` 构造（不抛出 `NotImplementedError`），且 `check_runtime_available` 通过。先构造再检查，因为检查要启动子进程。都不满足时退回 Triton（Triton 没有机器检查）。例如 Neo 的图像 span 不被 FlashInfer 支持，会被自动跳过。
- 显式指定的实现同样做这次机器检查。实现不存在、配置不支持或机器检查失败时，在模型加载时抛出 `ValueError`。
- `auto` 选择时，EP MoE 排除 FlashInfer；有 MTP 时 decode 优先 FA3。显式指定的实现不受这两条自动选择规则影响。
- 层只在 `LayerAttentionConfig` 里给出两个阶段的 `AttConfig`。实现由命令行和「哪个 backend 接受这份配置」决定，层在执行时从 `attention_backend_manager.get_backend` 取到已选好的 backend。Bloom 的 ALiBi、Gemma4 滑窗里的图像双向 attention 不被 FA3 和 FlashInfer 接受，`auto` 会落到 Triton。稀疏 MLA 的 `auto` / `flashmla_sparse` 按 cache 格式在 FlashMLA 和 FA3 之间选择：BF16 为 prefill FlashMLA、decode FA3，FP8 group64 则相反。KDA 仍由命令行的 `kda.prefill` / `kda.decode` 选择。

## 6. 分组与时序

### 6.1 分组

prefill、decode 各自按 `AttConfig` 分组。配置相同的层共用一个 backend，也只准备一次参数。

| 模型 | 组 | 说明 |
| --- | --- | --- |
| Llama 系 GQA | 1 | 所有层同一组。 |
| Gemma4（Triton） | 1 | 滑窗层和全注意力层的 `AttConfig` 不同（head dim、滑窗、图像 span），但 Triton GQA 的准备工作与 `AttConfig` 无关，因此共用一份 attention state。若改用 FlashInfer，会按 head dim 自动分成两组，各自 plan。 |
| Qwen3-Next | 2 | GQA 全注意力层一组，GDN 层一组。 |
| DeepSeek V2/V3（FA3 MLA） | 1 | |
| GLM-5 | 2 | 稀疏 MLA 层一组，KDA 层一组。 |
| DeepSeek V4 | 每个压缩比一组 | SWA 稀疏 MLA 的 scheduler metadata 依赖压缩比。 |

main 与 MTP draft 模型不共用组的 attention state。

### 6.2 时序

模型加载：

1. 构造各层。
2. `prepare_attention_states` 与 KV 容量 profiling。GLM-5 及其 MTP 草稿模型在这一步按 prefill microbatch 预留 FP8 KV 反量化 workspace。稀疏注意力层将当前 microbatch 的 workspace 作为 `SparseMLAPrefillAttInputs.fp8_workspace` 传给 FA3。
3. 各模型的 `_init_att_backend` 调用共享 manager 的 `register_backends(model)`：调用每层的 `attention_config()`，按本角色登记两个阶段的 backend。全部角色登记后调用 `finish_backend_registration()`，再调用一次 `init_shared_workspace()`。随后各模型 `init_runtime` 执行 warmup 和 CUDA graph 捕获。

`AttConfig` 在 KV 分配之后确定，因为 KV head 数、量化 KV 的 group size 和是否有静态 q scale 都来自该层的 attention state。

每步由 `_create_inferstate` 创建完整的状态，其中 `attention_backend_manager.create_att_metadata_by_group` 为本角色本阶段的每份 `AttConfig` 创建一份状态。microbatch overlap 的两个 `InferStateInfo` 各自持有 `att_metadata`。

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
| `gqa` | `GQAAttConfig` | `triton`、`triton_quant`（int8/int4 分组量化 KV）、`flashinfer`、`fa3` | 覆盖 MHA/MQA/GQA、自定义 scale、因果/非因果、单侧/双侧滑窗、sinks、ALiBi、FP8 KV（FlashInfer 按 tensor、FA3 按 head）、图像 span 内双向注意力；decode 支持三种投机解码布局。 |
| `mla` | `MLAPrefillAttConfig`、`MLADecodeAttConfig` | `triton`、`flashinfer`、`fa3` | softmax scale（含 YaRN mscale）由模型层计算并写入 `AttConfig`。Triton decode 的 split 调度由 `create_att_metadata` 在第一层之前生成；GLM 256 维 prefill 使用专用 kernel。 |
| `sparse_mla` | `SparseMLAAttConfig` | `fa3`、`flashmla`、`flashmla_sparse` | DeepSeek V3.2、GLM-5。top-k、kpool 等 `create_att_metadata` 依赖的参数在 `AttConfig` 中。top-k 索引由模型层的 indexer 计算并通过 `AttInputs` 传入。每一步 sparse metadata 都带 ks、ke、lengths 和 ragged slot map，由 `create_att_metadata` 写入。decode 的 slot map 从 reused buffer 切，一块按最大 decode 行数乘序列容量，两个 microbatch 各切一刀。建 metadata 前游标归零，eager 和 CUDA graph 都写这一段。eager 只露出当步的 `total_token_num` 个槽；capture/replay 按 `batch_size * graph_max_kv_seq_len` 露出，因为图捕获的是这块 view 的长度，而捕获函数会在 metadata 建完后把 `total_token_num` 改成 graph 容量。DeepSeek V3.2 的 indexer 读这四项。GLM-5 自己的 indexer 元数据（`Glm5NextInferStateInfo.nsa_metadata`）仍在模型的 `InferStateInfo` 上。 |
| `cx_swa` | `CxSWAAttConfig` | `flashmla` | DeepSeek V4 系列。x 是 `compress_ratio`：每 x 个原始 token 压成压缩 cache 的一行，0 表示只有滑窗。V4 用 C4、C128，V4.1 用 C1、C2。只有 FlashMLA 一种实现。 |
| `qsa` | `QSAAttConfig`、`FP8QSAAttConfig` | `fa3` | Qwen4。indexer 选出页表后由 FA3 计算。未量化和 FP8 KV 的命令行都是 `qsa`。 |
| `gdn` | `GDNAttConfig` | `triton`、`flashqla`（prefill） | Gated DeltaNet（Qwen3-Next 等）。`native/` 更新 conv 与 SSM；`replay/` 的 prefill 继承 native，decode 追加 history。 |
| `kda` | `KDAAttConfig` | `triton`、`flashkda` | Kimi Delta Attention（GLM-5-Next 线性层）。Triton prefill 只走 Triton。FlashKDA prefill 自己加载 kernel，选中后每步都走 FlashKDA。`replay/` 继承同一种实现，conv 不同时才替换 `forward`。 |

## 9. 目录和代码组织

```text
lightllm/common/attention_backend/
├── manager.py                      # AttentionBackendManager、LayerAttentionConfig
├── backend.py                      # 公共接口：AttentionBackend、AttentionBuildInfo
├── selector.py                     # BackendSelector：选择规则与角色内的 backend 实例复用
├── backends/
│   ├── __init__.py                 # require_positive、configure_flashinfer_jit_arch
│   └── <family>/
│       ├── __init__.py             # 该族的 AttConfig 与 AttInputs
│       └── <backend>.py            # AttentionMetadata、Backend
└── kernels/<family>/               # Triton kernel 与封装
lightllm/common/basemodel/
├── basemodel.py                    # _init_att_backend、_create_inferstate
└── infer_struct.py                 # GraphMode、当前 microbatch 的 att_metadata
```

GDN 与 KDA 里计算不同的 replay 类放在 replay/，并继承 native 类。计算相同的 prefill 直接用 native 类，由 AttConfig.use_ssm_replay 选择状态布局：

```text
gdn/
├── native/triton.py、native/flashqla.py
└── replay/triton.py                # replay decode
kda/
├── utils.py                        # native 与 replay 共用的函数
├── flashkda.py                     # 加载 FlashKDA kernel
├── native/triton.py、native/flashkda.py
└── replay/triton.py                # replay prefill 与 decode
```

视觉编码器的 `attention_vit/` 不使用 KV cache，不属于本层。

## 10. 新增实现

1. 若是新算法族，在 `backends/<family>/__init__.py` 定义 `AttConfig`（frozen、构造时校验）和 `AttInputs`，并写清张量布局。
2. 在 `backends/<family>/<backend>.py` 定义 backend 和本步状态。backend 构造时检查配置，并从 `AttentionBuildInfo` 写入 page size 等容量。需要共享 scratch 时覆盖 `get_scratch_buffer_bytes`，并在 `create_att_metadata` 里使用传入的张量。需要层间复用的缓冲时直接调用 `manager.alloc_reused_bytes`，把返回的 tensor 留在 backend 上。`create_att_metadata` 遵守第 4.3 节的约束，`forward` 读取当前层的输入。同一份 `AttConfig` 的层共用这个实例和它建出的 metadata。GDN 与 KDA 由 AttConfig.use_ssm_replay 选择 native 或 replay 类。计算相同的 prefill 共用 native 类；计算不同的 replay 类继承 native 并替换 `forward`。另一种 prefill kernel（如 FlashQLA）同样以子类表达，不复制整个类。
3. 在 `selector.py` 的注册表中登记该实现的名称、backend 和 `auto` 优先级。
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




## TODOs

1. 推理接口
