# Triton addressing and specialization

English | [简体中文](triton_zh.md)

## D-08 Promote before overflow

Check each intermediate expression at the largest supported shape and stride. If indices fit in int32, promote the scalar at the multiplication that produces a large offset. This keeps the int64 vector lifetime short.

```python
idx = tl.load(index_ptr + offsets)
offset = idx * tl.cast(k_stride_t, tl.int64)
```

Even when `k_stride_t` is a `tl.constexpr`, `383 * 2**23` exceeds signed int32. If `(a + b) * c` overflows first, multiplying by an int64 stride later cannot recover the result. Test large offsets and compare `n_regs` and `n_spills` in the compiled kernels.

## D-09 Limit compiled variants

- Use `tl.constexpr` for parameters with a small set of values that the compiler needs, such as tile dimensions or the length of a `tl.arange`. For enumerated specializations, state the maximum number of variants and the expected benefit.
- Pass variable request lengths, batch sizes, split counts, windows, and scales at runtime. When a fixed shape is necessary, bucket sizes by powers of two and mask by the actual length.
- For frequently changing integers that need no specialization, consider `@triton.jit(do_not_specialize=[...])`. Check for implicit specialization at 1, multiples of 16, and unaligned values.

## D-10 Parameter order and naming

Use lowercase snake_case for tensors and runtime scalars. Put uppercase compile-time constants after runtime parameters, with the stride exception below. Place launch options last. Keep the signature, named arguments, and `do_not_specialize` in sync when renaming.

## D-11 Stride conventions take precedence

- Pass each dimension's stride separately, in lowercase, directly after its tensor, as in `k, k_stride_t, k_stride_h, k_stride_d`. Group tensors that share a stride and pass the stride immediately after them. Avoid packing strides into a tuple.
- Pass dynamic strides at runtime, using `tl.int64` for values outside int32. Fixed-layout strides can use `tl.constexpr` and still follow their tensor. Apply D-08 to multiplications and use measured register usage and spills to decide whether to keep the specialization.
