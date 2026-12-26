# 双微批次计算与通信重叠

每个前向只处理一个微批次。两个前向在同一个线程里通过 `greenlet` 直接互跳（`g0 <-> g1`）轮流向 GPU 提交工作。模型层保持普通同步写法，无需 `yield from`。只有 DeepEP 中显式调用 `yield_microbatch_fn()` 的通信边界会把执行权交给对端微批。

## 模型与调度器

`--enable_prefill_microbatch_overlap` 和 `--enable_decode_microbatch_overlap` 分别启用两个阶段的双批次调度。每路持有自己的 `InferStateInfo`，`microbatch_index` 用于选择通信组、attention metadata 和工作区，`is_microbatch_overlap` 显式标记当前步是否处于 TBO 模式，`peer_greenlet` 指向对端微批的 `greenlet`。

双批次沿用原有的输入准备流程。Prefill 按每路实际 token 数独立补齐。Decode 取两路中较大的 batch size 和 KV 长度选择同一张图，再为每路创建对应模式的 attention metadata。前向结束后，每路按自己的原始长度裁剪输出。

模型在 `lightllm/common/basemodel/basemodel.py` 对外保留统一的同步 `forward(model_inputs)` 入口与共用的 `_run_prefill` / `_run_decode` 前后处理，通过多继承将单路与双路前向执行分别拆分到两个独立 Mixin：

- `basemodel_single_infer.py`（`SingleBatchInferHelper`）：单路直接同步执行，不依赖 `greenlet`（未安装 `greenlet` 且关闭 TBO 时仍可正常运行）。
- `basemodel_tbo_infer.py`（`TboInferHelper`）：双路通过 `_run_tbo_microbatches` 为每路创建一个 `greenlet`（未安装则抛出 `ModuleNotFoundError`），并将对端 `greenlet` 绑定到 `InferStateInfo.peer_greenlet`，在 `InferStateInfo.yield_microbatch()` 处直接切换到对端；一方先结束则主循环继续排空另一方，最终按输入顺序返回 tuple 结果。
- 异常退出时先通过 `GreenletExit` 展开并清理挂起的前向，清空 `peer_greenlet` 并恢复 `is_microbatch_overlap`，再释放张量缓存。多路使用相同的 OS 线程，切换前应退出仅属于当前微批次的 CUDA Stream 等线程局部作用域。

## 模型层接入

所有模型层和 MoE 后端都保持普通同步函数并直接返回 Tensor 或 tuple，无需感知 `greenlet` 或 `yield_microbatch()`。`FusedMoeWeight` 根据 `infer_state.is_microbatch_overlap` 显式提取 `yield_microbatch_fn = infer_state.yield_microbatch`（非 TBO 时为 `None`）并透传给 DeepEP 算子。

## MoE 内部的切换点

DeepSeek-V2/V3 和 Qwen3 MoE 的 EP 路径调用 `experts()` 从路由 logits 选择专家。DeepSeek-V4 调用 `experts_with_topk()`，传入自定义 TopK 结果。两条路径都先采集逻辑专家 ID，再映射到实际执行布局。

`grouped_fused_moe_ep/prefill_decode_sync.py` 与 `grouped_fused_moe_ep/prefill_decode_overlap.py` 分别实现单微批同步与双微批交错两套独立的 DeepEP 量化、dispatch、专家计算和 combine 流程，由 `fused_experts()` 按 `yield_microbatch_fn` 是否为 `None` 分发。双批次进入 `prefill_decode_overlap.py` 后，无条件在切换点调用 `yield_microbatch_fn()` 把执行权交给对端微批，恢复后由计算流等待对应 CUDA Event 再使用通信结果。密集层、TP 和 SM100 Mega MoE 不经过这些切换点。

DeepSeek-V2/V3 和 DeepSeek-V4 在 DeepEP 路径上都传入共享专家的计算函数。单批次在异步 combine 期间执行它；双批次 decode 在量化前执行；双批次 prefill 在 dispatch 后、等待接收前执行以掩盖 dispatch 尾延迟并与对端 dispatch/combine 重叠。

| 阶段 | 切换点 | 恢复后 |
| --- | --- | --- |
| Decode 1 | dispatch 提交并释放输入后 | 计算流等待接收完成，执行专家 GEMM 和归约 |
| Decode 2 | combine 提交并释放输入后 | 计算流等待 combine，加上共享专家结果并返回 |
| Prefill 1 | dispatch 输入就绪并记录事件后 | 发起需要 CPU 读取专家行数的 dispatch，执行共享专家、专家 GEMM 并释放 `recv_x` |
| Prefill 2 | 专家 GEMM 提交、释放 `recv_x` 并记录事件后 | 发起异步 combine 并释放 `gather_out`/`handle` |
| Prefill 3 | combine 提交并释放输入后 | 等待 combine，加上共享专家结果并返回 |

Prefill 在发起 dispatch 和 combine 前各自记录事件：第一次切换让对方先提交 attention 与我方 `dispatch0` 重叠；第二次切换在我方 `gemm0` 发射并释放 `recv_x0` 后切给对端，使对端 `dispatch1` 与我方 `shared0 + gemm0` 重叠、同时避免双份 `recv_x` 共存，且随后我方 `combine0` 与对端 `shared1 + gemm1` 重叠；最后一次切换允许批次 0 在批次 1 的 combine 期间进入下一层。每层返回后才收集 hidden。DeepSeek-V4 跨层传递的张量只供融合 mHC post/pre 算子使用。

## CUDA Graph 和回归验证

Decode 捕获时，两路输出都完成后才调用 `to_no_ref_tensor()`，避免第二路复用第一路的输出存储；捕获与运行结束后立即清空 `InferStateInfo.peer_greenlet`，避免图缓存持有残留协程引用。回放复用捕获的操作和事件依赖。单批次 prefill 保留分段捕获，双批次 prefill 使用 eager 模式，两路共享一次张量缓存作用域。

`unit_tests/common/basemodel/test_tbo.py` 覆盖同线程切换、单路免 `greenlet`、异常清理、跨层顺序和输出收集。`unit_tests/common/fused_moe/test_tbo_deepep.py` 在两张支持 NCCL GIN 的 Hopper GPU 上用真实 DeepEP 对比串行和双批次执行，并在变更输入后验证 CUDA Graph 回放。
