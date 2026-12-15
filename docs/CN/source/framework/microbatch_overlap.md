# 双微批次计算与通信重叠

每个前向只处理一个微批次。两个前向在同一个线程里轮流向 GPU 提交工作。模型层用 `yield from self.ffn(...)` 取得计算结果，再执行残差更新、mHC 或 DeepStack。只有 DeepEP 中显式标记的通信边界会把执行权交给另一批次。

## 模型与调度器

`--enable_prefill_microbatch_overlap` 和 `--enable_decode_microbatch_overlap` 分别启用两个阶段的双批次调度。每路持有自己的 `InferStateInfo`，`microbatch_index` 用于选择通信组、attention metadata 和工作区。

双批次沿用原有的输入准备流程。Prefill 按每路实际 token 数独立补齐。Decode 取两路中较大的 batch size 和 KV 长度选择同一张图，再为每路创建对应模式的 attention metadata。前向结束后，每路按自己的原始长度裁剪输出。

模型对外保留同步的 `forward`、prefill 和 decode 入口。内部两路各自创建一个 `_forward` 生成器，由 `lightllm/common/tbo.py` 直接驱动，无需事件循环、额外线程或第三方调度库。

- 单批次用 `run_single` 在当前线程中执行到返回。分段 prefill 捕获回调也通过这个入口同步取回层输出。
- 双批次用 `run_two_batch(self._forward(state0), self._forward(state1))` 交替推进两路。每次 `next()` 一直执行到遇到 `OverlapPoint` 或返回。一方先结束时继续执行另一方，最终按输入顺序返回结果。
- 每路独立复制调用方的 Python 上下文，避免串用请求状态。异常退出时先关闭挂起的前向，再释放张量缓存。两路使用相同的线程，切换前应退出仅属于当前微批次的 CUDA Stream 等线程局部作用域。

## 模型层接入

普通同步层仍可直接返回 Tensor 或 tuple。需要通信重叠的层使用下面的写法。

```python
def token_forward(self, hidden, infer_state, layer_weight):
    # attention、归一化和残差按原模型顺序执行
    ffn_out = yield from self.ffn(hidden, infer_state, layer_weight)
    return hidden + ffn_out
```

公共模板的 `ffn` 兼容原有同步 `_ffn` 和可挂起的 EP 实现。同步计算直接返回结果，不会切换批次。若单独测试生成器形式的层，可用 `run_single(layer.token_forward(...))` 取得结果。

## MoE 内部的切换点

DeepSeek-V2/V3 和 Qwen3 MoE 的 EP 路径通过 `yield from layer_weight.experts.forward(...)` 执行 `experts()`，从路由 logits 选择专家。DeepSeek-V4 调用 `experts_with_topk()`，传入自定义 TopK 结果。两条路径都先采集逻辑专家 ID，再映射到实际执行布局。

`grouped_fused_moe_ep/prefill_decode_sync.py` 负责 DeepEP 的量化、dispatch、专家计算和 combine。双批次时，`yield DISPATCH_SUBMITTED` 等语句将切换点交给调度器，外层的 `yield from` 逐层传递切换点和返回值。恢复后仍要由计算流等待对应 CUDA Event，才能安全使用通信结果。密集层、TP 和 SM100 Mega MoE 不经过这些切换点。

DeepSeek-V4 在 DeepEP 路径上传入共享专家的计算函数。单批次在异步 combine 期间执行它。双批次 prefill 在发出 dispatch 后执行，双批次 decode 在量化前执行。DeepSeek-V2/V3 沿用普通前向的顺序，先计算独立共享专家，再进行路由。

| 阶段 | 切换点 | 恢复后 |
| --- | --- | --- |
| Decode 1 | `DISPATCH_SUBMITTED` | 计算流等待接收完成，执行专家 GEMM 和归约 |
| Decode 2 | `COMBINE_SUBMITTED` | 计算流等待 combine，返回路由结果 |
| Prefill 1 | `DISPATCH_INPUT_READY` | 发起需要 CPU 读取专家行数的 dispatch |
| Prefill 2 | `COMBINE_INPUT_READY` | 发起异步 combine |
| Prefill 3 | `COMBINE_SUBMITTED` | 计算流等待 combine，返回路由结果 |

Prefill 的前两个事件都在切换前记录。第一次切换让对方先提交 attention，第二次切换保证批次 1 的 dispatch 先于批次 0 的 combine 进入通信流。两种阶段的最后一次切换都允许批次 0 在批次 1 的 combine 期间进入下一层。每层返回后才收集 hidden。DeepSeek-V4 跨层传递的张量只供融合 mHC post/pre 算子使用。

## CUDA Graph 和回归验证

Decode 捕获时，两路输出都完成后才调用 `to_no_ref_tensor()`，避免第二路复用第一路的输出存储。回放复用捕获的操作和事件依赖。单批次 prefill 保留分段捕获，双批次 prefill 使用 eager 模式，两路共享一次张量缓存作用域。

`unit_tests/common/basemodel/test_tbo.py` 覆盖同线程切换、上下文隔离、异常清理、跨层顺序和输出收集。`unit_tests/common/fused_moe/test_tbo_deepep.py` 在两张支持 NCCL GIN 的 Hopper GPU 上用真实 DeepEP 对比串行和双批次执行，并在变更输入后验证 CUDA Graph 回放。
