# Triton 寻址与特化

[English](triton.md) | 简体中文

## D-08 在溢出前提升精度

用最大合法 shape 和 stride 检查每个中间结果。索引向量本身能用 int32 表示时，优先在大偏移乘法处转标量，避免长期持有 int64 向量。

```python
idx = tl.load(index_ptr + offsets)
offset = idx * tl.cast(k_stride_t, tl.int64)
```

即使 `k_stride_t` 是 `tl.constexpr`，`383 * 2**23` 也会超出有符号 int32。若 `(a + b) * c` 先溢出，最后再乘 int64 stride 已经太迟。覆盖超大偏移回归，并比较编译产物中的 `n_regs` 和 `n_spills`。

## D-09 控制编译变体

- 分块形状、`tl.arange` 长度等依赖编译期语义且取值有限的参数使用 `tl.constexpr`。枚举特化要说明变体上界及收益。
- 请求长度、batch、分片数、动态窗口和 scale 等多变参数在运行时传入。固定形状可用 2 的幂分桶，按真实长度做 mask。
- 频繁变化且不依赖特化的整数参数，按需加入 `@triton.jit(do_not_specialize=[...])`，检查值为 1、16 的倍数和非对齐值时的隐式特化。

## D-10 参数顺序和命名

张量和运行时标量用小写 snake_case。除 stride 外，编译期常量大写并排在运行时参数之后，启动参数放在调用末尾。重命名时同步更新签名、具名调用和 `do_not_specialize`。

## D-11 stride 优先使用专门约定

- stride 按维度单独传入，始终小写并紧跟张量，例如 `k, k_stride_t, k_stride_h, k_stride_d`。共享 stride 的一组张量连续排列，随后传 stride。避免打包成 tuple。
- 动态 stride 用运行时参数，超出 int32 的值用 `tl.int64`。固定布局的 stride 可以标为 `tl.constexpr`，仍紧跟张量，按 D-08 检查乘法。用实测的寄存器和 spill 变化决定是否保留特化。
