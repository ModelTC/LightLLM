# 双微批次计算与通信重叠

每个前向只处理一个微批次。两个前向在同一个线程里通过 `greenlet` 直接互跳（`g0 <-> g1`）轮流向 GPU 提交工作。模型层保持普通同步写法，无需 `yield from`。只有 DeepEP 中显式调用 `TboScheduler.yield_microbatch()` 的通信边界会把执行权交给对端微批。

## 模型与调度器

`--enable_prefill_microbatch_overlap` 和 `--enable_decode_microbatch_overlap` 分别启用两个阶段的双批次调度。每路持有自己的 `InferStateInfo`，`microbatch_index` 用于选择通信组、attention metadata 和工作区。

双批次沿用原有的输入准备流程。Prefill 按每路实际 token 数独立补齐。Decode 取两路中较大的 batch size 和 KV 长度选择同一张图，再为每路创建对应模式的 attention metadata。前向结束后，每路按自己的原始长度裁剪输出。

模型在 `lightllm/common/basemodel/basemodel.py` 对外保留统一的同步 `forward(model_inputs)` 入口与共用的 `_run_prefill` / `_run_decode` / `_prefill_forward` / `_decode_forward` 流程，内部通过 `lightllm/common/tbo.py` 的 `TboScheduler` 调度：

- 单路时 `TboScheduler.run()` 直接内联执行，不依赖 `greenlet`（未安装 `greenlet` 且关闭 TBO 时仍可正常运行）。
- 双路时 `TboScheduler.run()` 为每路创建一个专用的 `_MicrobatchGreenlet` 子类实例（未安装 `greenlet` 则抛出 `ModuleNotFoundError`），并将对端协程绑定到 `runner.peer`，在 `TboScheduler.yield_microbatch()` 处直接切换到对端；`TboScheduler.is_active()` 与 `TboScheduler.yield_microbatch()` 仅对 `_MicrobatchGreenlet` 生效，避免外部无关 `greenlet` 误激活 TBO；一方先结束则主循环继续排空另一方，最终按输入顺序返回 tuple 结果。
- 异常退出时跳过未启动对端、通过 `GreenletExit` 展开并清理挂起的前向，保留首个清理异常以确保双端均完成退出并断开 `peer` 引用，随后再释放张量缓存。多路使用相同的 OS 线程，切换前应退出仅属于当前微批次的 CUDA Stream 等线程局部作用域。

## 模型层接入

所有模型层和 MoE 后端（`FusedMoeWeight`、`FuseMoeBaseImpl` 及其子类）都保持普通同步函数并直接返回 Tensor 或 tuple，无需感知 `greenlet` 或透传 `yield_microbatch` 回调。

## MoE 内部的切换点

DeepSeek-V2/V3 和 Qwen3 MoE 的 EP 路径调用 `experts()` 从路由 logits 选择专家。DeepSeek-V4 调用 `experts_with_topk()`，传入自定义 TopK 结果。两条路径都先采集逻辑专家 ID，再映射到实际执行布局。

`grouped_fused_moe_ep/entry.py` 作为统一入口，按 `TboScheduler.is_active()` 分发到 `grouped_fused_moe_ep/prefill_decode_sync.py`（单微批同步，恢复全量 DeepGEMM SM）或 `grouped_fused_moe_ep/prefill_decode_overlap.py`（双微批交错）。双批次进入 `prefill_decode_overlap.py` 后，无条件在切换点调用 `TboScheduler.yield_microbatch()` 把执行权交给对端微批，恢复后由计算流等待对应 CUDA Event 再使用通信结果。密集层、TP 和 SM100 Mega MoE 不经过这些切换点。

DeepSeek-V2/V3 和 DeepSeek-V4 在 DeepEP 路径上都传入共享专家的计算函数。单批次在异步 combine 期间执行它；双批次 decode 在量化前执行；双批次 prefill 在 dispatch 后、等待接收前执行以掩盖 dispatch 尾延迟并与对端 dispatch/combine 重叠。

| 阶段 | 切换点 | 恢复后 |
| --- | --- | --- |
| Decode 1 | dispatch 提交并释放输入后 | 计算流等待接收完成，执行专家 GEMM 和归约 |
| Decode 2 | combine 提交并释放输入后 | 计算流等待 combine，加上共享专家结果并返回 |
| Prefill 1 | dispatch 输入就绪并记录事件后 | 发起需要 CPU 读取专家行数的 dispatch，执行共享专家、专家 GEMM 并释放 `recv_x` |
| Prefill 2 | 专家 GEMM 提交、释放 `recv_x` 并记录事件后 | 发起异步 combine 并释放 `gather_out`/`handle` |
| Prefill 3 | combine 提交并释放输入后 | 等待 combine，加上共享专家结果并返回 |

Prefill 在发起 dispatch 和 combine 前各自记录事件：第一次切换让对方先提交 attention 与我方 `dispatch0` 重叠；第二次切换在我方 `gemm0` 发射并释放 `recv_x0` 后切给对端，使对端 `dispatch1` 与我方 `shared0 + gemm0` 重叠、同时提前释放 `recv_x0` 降低峰值显存，且随后我方 `combine0` 与对端 `shared1 + gemm1` 重叠；最后一次切换允许批次 0 在批次 1 的 combine 期间进入下一层。每层返回后才收集 hidden。DeepSeek-V4 跨层传递的张量只供融合 mHC post/pre 算子使用。

## CUDA Graph 和回归验证

Decode 捕获时，两路输出都完成后才调用 `to_no_ref_tensor()`，避免第二路复用第一路的输出存储；`InferStateInfo` 不持有任何 `greenlet` 引用，图缓存不存在残留协程泄漏风险。回放复用捕获的操作和事件依赖。单批次 prefill 保留分段捕获，双批次 prefill 使用 eager 模式，且单/双路 eager prefill 均仅在 transformer 层循环内启用 `g_cache_manager`，退出层循环即释放缓存再执行 `post_infer`。

`unit_tests/common/basemodel/test_tbo.py` 覆盖同线程切换、单路免 `greenlet`、外部无关 `greenlet` 隔离、异常清理、跨层顺序和输出收集。`unit_tests/common/fused_moe/test_tbo_deepep.py` 在两张支持 NCCL GIN 的 Hopper GPU 上用真实 DeepEP 对比串行和双批次执行，并在变更输入后验证 CUDA Graph 回放。
