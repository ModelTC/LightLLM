import torch
import triton
import triton.language as tl


@triton.jit
def softmax_topk_kernel(
    topk_weights_ptr,
    topk_indices_ptr,
    gating_output_ptr,
    input_row_stride,
    output_weights_row_stride,
    output_indices_row_stride,
    n_rows,
    n_cols,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    TOP_K: tl.constexpr,
    NEED_MASK: tl.constexpr,
    RENORM: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_offs < n_rows
    col_offs = tl.arange(0, BLOCK_N)

    in_ptrs = gating_output_ptr + row_offs[:, None] * input_row_stride + col_offs[None, :]
    if NEED_MASK:
        mask = row_mask[:, None] & (col_offs[None, :] < n_cols)
    else:
        mask = row_mask[:, None]
    values = tl.load(in_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

    k_offs = tl.arange(0, BLOCK_TOPK)
    out_w = tl.zeros([BLOCK_M, BLOCK_TOPK], dtype=tl.float32)
    out_i = tl.zeros([BLOCK_M, BLOCK_TOPK], dtype=tl.int32)
    sum_prob = tl.zeros([BLOCK_M], dtype=tl.float32)

    if RENORM:
        # Softmax denominator Z cancels under top-k renormalization:
        # (exp(x_i - m) / Z) / sum_j(exp(x_j - m) / Z) == exp(x_i - m) / sum_j(exp(x_j - m)).
        # Select top-k directly on logits and only exponentiate the TOP_K winners.
        max_logit = tl.zeros([BLOCK_M], dtype=tl.float32)
        for i in tl.static_range(TOP_K):
            val, idx = tl.max(values, axis=1, return_indices=True)
            if i == 0:
                max_logit = val
                w = tl.where(val > -float("inf"), 1.0, 0.0)
            else:
                w = tl.exp(val - max_logit)
            sum_prob += w
            slot_mask = k_offs[None, :] == i
            out_w = tl.where(slot_mask, w[:, None], out_w)
            out_i = tl.where(slot_mask, idx[:, None].to(tl.int32), out_i)
            values = tl.where(col_offs[None, :] == idx[:, None], -float("inf"), values)
        inv_sum = 1.0 / tl.maximum(sum_prob, 1e-8)
        out_w = out_w * inv_sum[:, None]
    else:
        row_max = tl.max(values, axis=1)
        probs = tl.exp(values - row_max[:, None])
        inv_denom = 1.0 / tl.sum(probs, axis=1)
        probs = probs * inv_denom[:, None]
        for i in tl.static_range(TOP_K):
            max_p, idx = tl.max(probs, axis=1, return_indices=True)
            slot_mask = k_offs[None, :] == i
            out_w = tl.where(slot_mask, max_p[:, None], out_w)
            out_i = tl.where(slot_mask, idx[:, None].to(tl.int32), out_i)
            probs = tl.where(col_offs[None, :] == idx[:, None], -float("inf"), probs)

    out_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    tl.store(
        topk_weights_ptr + row_offs[:, None] * output_weights_row_stride + k_offs[None, :],
        out_w,
        mask=out_mask,
    )
    tl.store(
        topk_indices_ptr + row_offs[:, None] * output_indices_row_stride + k_offs[None, :],
        out_i,
        mask=out_mask,
    )


def _select_launch_config(num_tokens: int, num_experts: int, block_n: int):
    # Keep each row reduction inside a single warp so all TOP_K iterations stay in warp
    # shuffles without cross-warp __syncthreads(), while batching rows for small/medium E.
    if block_n >= 512:
        num_warps = 1 if block_n <= 1024 else min(max(1, block_n // 256), 16)
        return 1, num_warps
    if block_n != num_experts:
        if num_tokens >= 512 and block_n <= 128:
            return 2, 1
        return 1, 1
    if block_n == 256:
        bm = 8 if num_tokens >= 1024 else (4 if num_tokens >= 64 else 1)
        return bm, bm
    if block_n == 128:
        bm = 16 if num_tokens >= 1024 else (4 if num_tokens >= 64 else 1)
        return bm, (8 if bm >= 16 else bm)
    bm = 16 if num_tokens >= 512 else (4 if num_tokens >= 64 else 1)
    return bm, (4 if bm >= 4 else 1)


def softmax_topk(gating_output: torch.Tensor, topk: int, renorm: bool = False):
    assert gating_output.dim() == 2, "The dim of gating_output must be 2."
    num_tokens, num_experts = gating_output.shape
    device = gating_output.device

    if gating_output.stride(-1) != 1:
        gating_output = gating_output.contiguous()

    topk_vals = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    topk_idxs = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    if num_tokens == 0:
        return topk_vals, topk_idxs

    block_n = max(2, triton.next_power_of_2(num_experts))
    block_topk = max(2, triton.next_power_of_2(topk))
    need_mask = block_n != num_experts
    block_m, num_warps = _select_launch_config(num_tokens, num_experts, block_n)

    grid = (triton.cdiv(num_tokens, block_m),)
    softmax_topk_kernel[grid](
        topk_vals,
        topk_idxs,
        gating_output,
        gating_output.stride(0),
        topk_vals.stride(0),
        topk_idxs.stride(0),
        num_tokens,
        num_experts,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_TOPK=block_topk,
        TOP_K=topk,
        NEED_MASK=need_mask,
        RENORM=renorm,
        num_warps=num_warps,
    )

    return topk_vals, topk_idxs
