# adopt from https://github.com/triton-lang/triton/issues/3698#issuecomment-2067681396
import torch
import triton
import triton.language as tl
from triton.language.standard import _log2, sum, zeros_like

from lightllm.utils.device_utils import is_hopper


@triton.jit
def _compare_and_swap(x, x_1, ids, flip, i: tl.core.constexpr, n_dims: tl.core.constexpr, valid_count):
    n_outer: tl.core.constexpr = x.numel >> n_dims
    shape: tl.core.constexpr = [n_outer * 2 ** i, 2, 2 ** (n_dims - i - 1)]
    y = tl.core.reshape(x, shape)
    y_1 = tl.core.reshape(x_1, shape)
    # slice left/right with 'stride' 2**(n_dims - i - 1)
    mask = tl.core.arange(0, 2)[None, :, None]
    left = tl.core.broadcast_to(sum(tl.where(mask == 0, y, 0.0), 1)[:, None, :], shape)
    right = tl.core.broadcast_to(sum(tl.where(mask == 1, y, 0.0), 1)[:, None, :], shape)
    left = tl.core.reshape(left, x.shape)
    right = tl.core.reshape(right, x.shape)

    left_1 = tl.core.broadcast_to(sum(tl.where(mask == 0, y_1, 0.0), 1)[:, None, :], shape)
    right_1 = tl.core.broadcast_to(sum(tl.where(mask == 1, y_1, 0.0), 1)[:, None, :], shape)
    left_1 = tl.core.reshape(left_1, x_1.shape)
    right_1 = tl.core.reshape(right_1, x_1.shape)
    # idx
    y_idx = tl.core.reshape(ids, shape)
    left_idx = tl.core.broadcast_to(sum(y_idx * (1 - mask), 1)[:, None, :], shape)
    right_idx = tl.core.broadcast_to(sum(y_idx * mask, 1)[:, None, :], shape)
    left_idx = tl.core.reshape(left_idx, x.shape)
    right_idx = tl.core.reshape(right_idx, x.shape)

    # actual compare-and-swap
    idtype = tl.core.get_int_dtype(bitwidth=x.dtype.primitive_bitwidth, signed=True)
    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)

    greater = left > right
    if valid_count is not None:
        # Padding sorts below every valid key, including -inf and the most
        # negative representable bias. Keep the original order for ties.
        greater = (left_idx < valid_count) & ((right_idx >= valid_count) | greater)
    cond = (greater ^ flip).to(tl.int1)

    ret = ix ^ tl.core.where(cond, ileft ^ iright, zeros_like(ix))

    new_ids = ids ^ tl.core.where(cond, left_idx ^ right_idx, zeros_like(ids))

    # swap x_1
    idtype_1 = tl.core.get_int_dtype(bitwidth=x_1.dtype.primitive_bitwidth, signed=True)
    ileft_1 = left_1.to(idtype_1, bitcast=True)
    iright_1 = right_1.to(idtype_1, bitcast=True)
    ix_1 = x_1.to(idtype_1, bitcast=True)
    ret_1 = ix_1 ^ tl.core.where(cond, ileft_1 ^ iright_1, zeros_like(ix_1))

    return ret.to(x.dtype, bitcast=True), ret_1.to(x_1.dtype, bitcast=True), new_ids


@triton.jit
def _bitonic_merge(
    x, x_1, ids, stage: tl.core.constexpr, order: tl.core.constexpr, n_dims: tl.core.constexpr, valid_count
):
    """
    order_type 0 == ascending
    order_type 1 == descending
    order_type 2 == alternating
    """
    n_outer: tl.core.constexpr = x.numel >> n_dims
    tl.core.static_assert(stage <= n_dims)
    # flip denotes whether to re-arrange sub-sequences of elements in ascending or
    # descending order.
    # if flip = 00000000... then all elements will be re-arranged ascendingly at this stage
    # if flip = 00110011... then all the elements will be re-arranged alternatingly (with
    # a stride of 2) at this stage
    if order == 2:
        shape: tl.core.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2 ** stage]
        flip = tl.core.reshape(tl.core.broadcast_to(tl.core.arange(0, 2)[None, :, None], shape), x.shape)
    else:
        flip = order
    # perform `stage` rounds of `compare-and-swap`
    for i in tl.core.static_range(stage):
        x, x_1, ids = _compare_and_swap(x, x_1, ids, flip, i + (n_dims - stage), n_dims, valid_count)
    return x, x_1, ids


@triton.jit
def argsort(
    x, x_1, ids, dim: tl.core.constexpr = None, descending: tl.core.constexpr = tl.core.CONSTEXPR_0, valid_count=None
):
    # handle default dimension or check that it is the most minor dim
    _dim: tl.core.constexpr = len(x.shape) - 1 if dim is None else dim
    tl.core.static_assert(_dim == len(x.shape) - 1, "only minor dimension is currently supported")
    # iteratively run bitonic merge-sort steps
    n_dims: tl.core.constexpr = _log2(x.shape[_dim])

    for i in tl.core.static_range(1, n_dims + 1):
        x, x_1, ids = _bitonic_merge(x, x_1, ids, i, 2 if i < n_dims else descending, n_dims, valid_count)
    return x, x_1, ids


@triton.jit
def _select_topk(scores, weights, ids, valid_count, BLOCK: tl.constexpr, K: tl.constexpr):
    # Only the first K positions are consumed by the caller. Resolve ties
    # with the same ordering as the full sort, including at the Kth position.
    remaining = scores
    indexes = tl.full((BLOCK,), 0, tl.int32)
    selected = tl.full((BLOCK,), 0.0, tl.float32)
    fallback = tl.min(((ids >= valid_count) | (tl.abs(scores) < float("inf"))).to(tl.int32), axis=0) == 0
    # Stop on the first tie. A non-finite input bypasses selection entirely.
    j = 0
    while (j < K) & ~fallback:
        match = remaining == tl.max(remaining, axis=0)
        # With one match the sum is in [BLOCK, 2 * BLOCK). Two or more
        # matches always overflow that interval, even if one is expert 0.
        code = tl.sum(tl.where(match, ids + BLOCK, 0), axis=0)
        fallback = code >= 2 * BLOCK
        indexes = tl.where(ids == j, code - BLOCK, indexes)
        selected = tl.where(ids == j, tl.sum(tl.where(match, weights, 0.0), axis=0), selected)
        remaining = tl.where(match, -float("inf"), remaining)
        j += 1
    if fallback:
        # Sort keys and indices only. Carrying a third vector through
        # every bitonic stage is unnecessary even on the fallback path.
        _, _, indexes = argsort(scores, scores, ids, descending=True, valid_count=valid_count)
        selected = tl.gather(weights, indexes, axis=0)
    return selected, indexes


@triton.jit
def grouped_topk_kernel(
    gating_output_ptr,
    gating_output_stride_m,
    gating_output_stride_n,
    correction_bias_ptr,
    correction_bias_stride,
    scores_buffer_ptr,  # [token_num, total_expert_num]
    scores_stride_m,
    scores_stride_n,
    scores_stride_token_m,
    scores_stride_group,
    scores_stride_group_v,
    out_topk_weights,
    out_topk_weights_stride_m,
    out_topk_weights_stride_n,
    out_topk_ids,
    out_topk_ids_stride_m,
    out_topk_ids_stride_n,
    group_num,
    group_expert_num,
    total_expert_num,  # group_num * group_expert_num == total_expert_num
    topk_num,
    group_topk_num,
    IS_SIGMOID: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    EXPERT_BLOCK_SIZE: tl.constexpr,  # tl.next_power_two_of(total_expert_num)
    EXPERT_GROUP_NUM: tl.constexpr,  # tl.next_power_two_of(group_num)
    EXPERT_GROUP_SIZE: tl.constexpr,  # tl.next_power_two_of(group_expert_num)
    RENORMALIZE: tl.constexpr,
    GROUP_SCORE_USED_TOPK_NUM: tl.constexpr,
    PARTIAL_K: tl.constexpr,
    routed_scaling_factor,
):
    token_index = tl.program_id(axis=0)
    offs_n = tl.arange(0, EXPERT_BLOCK_SIZE)
    hidden_states = tl.load(
        gating_output_ptr + token_index * gating_output_stride_m + offs_n * gating_output_stride_n,
        mask=offs_n < total_expert_num,
        other=-float("inf"),
    ).to(tl.float32)
    if IS_SIGMOID:
        old_scores = tl.sigmoid(hidden_states)
    else:
        old_scores = tl.softmax(hidden_states)

    if HAS_CORRECTION_BIAS:
        scores = old_scores + tl.load(
            correction_bias_ptr + offs_n * correction_bias_stride, mask=offs_n < total_expert_num, other=-10000000.0
        )
    else:
        scores = old_scores

    if EXPERT_GROUP_NUM == 1:
        storage_dtype: tl.constexpr = tl.float64 if gating_output_ptr.dtype.element_ty == tl.float64 else tl.float32
        mask_scores = tl.where(offs_n < total_expert_num, scores, -float("inf")).to(storage_dtype)
    else:
        offs_group = tl.arange(0, EXPERT_GROUP_NUM)
        offs_group_v = tl.arange(0, EXPERT_GROUP_SIZE)
        tl.store(scores_buffer_ptr + scores_stride_m * token_index + offs_n, scores, mask=offs_n < total_expert_num)
        tl.debug_barrier()
        group_scores = tl.load(
            scores_buffer_ptr
            + scores_stride_token_m * token_index
            + offs_group[:, None] * scores_stride_group
            + offs_group_v[None, :] * scores_stride_group_v,
            mask=(offs_group < group_num)[:, None] & (offs_group_v < group_expert_num)[None, :],
            other=-10000000.0,
        )  # [group, group_size]

        group_value = tl.sum(
            tl.where(
                (offs_group < group_num)[:, None] & (offs_group_v < GROUP_SCORE_USED_TOPK_NUM)[None, :],
                tl.sort(group_scores, dim=1, descending=True),
                0.0,
            ),
            axis=1,
        )

        sorted_group_value = tl.sort(group_value, descending=True)
        group_topk_value = tl.sum(tl.where(offs_group == group_topk_num - 1, sorted_group_value, 0.0))
        mask_group_scores = tl.where(
            ((group_value >= group_topk_value)[:, None]) & ((offs_group_v < group_expert_num)[None, :]),
            group_scores,
            -10000000.0,
        )

        tl.store(
            scores_buffer_ptr
            + scores_stride_token_m * token_index
            + offs_group[:, None] * scores_stride_group
            + offs_group_v[None, :] * scores_stride_group_v,
            mask_group_scores,
            mask=((offs_group < group_num)[:, None]) & ((offs_group_v < group_expert_num)[None, :]),
        )  # [group, group_size]
        tl.debug_barrier()
        mask_scores = tl.load(
            scores_buffer_ptr + scores_stride_m * token_index + offs_n,
            mask=offs_n < total_expert_num,
            other=-10000000.0,
        )
    if PARTIAL_K:
        sorted_scores, sorted_indexes = _select_topk(
            mask_scores, old_scores, offs_n, total_expert_num, EXPERT_BLOCK_SIZE, PARTIAL_K
        )
    else:
        _, sorted_scores, sorted_indexes = argsort(
            mask_scores,
            old_scores,
            offs_n,
            descending=True,
            valid_count=total_expert_num if EXPERT_GROUP_NUM == 1 else None,
        )

    if RENORMALIZE:
        sum_scores = tl.sum(tl.where(offs_n < topk_num, sorted_scores, 0.0))
        sorted_scores = sorted_scores / sum_scores
    tl.store(
        out_topk_weights + token_index * out_topk_weights_stride_m + offs_n,
        sorted_scores * routed_scaling_factor,
        mask=offs_n < topk_num,
    )
    tl.store(out_topk_ids + token_index * out_topk_ids_stride_m + offs_n, sorted_indexes, mask=offs_n < topk_num)


def triton_grouped_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    scoring_func: str = "softmax",
    group_score_used_topk_num=2,
    routed_scaling_factor: float = 1.0,
):

    token_num, total_expert_num = gating_output.shape
    has_correction_bias = correction_bias is not None
    if has_correction_bias:
        if correction_bias.numel() != total_expert_num:
            raise ValueError("Expected one correction bias per expert")
        correction_bias = correction_bias.reshape(-1)
    if gating_output.dtype == torch.float64:
        dtype = torch.float64
    else:
        dtype = torch.float32

    scores_buffer = None
    if num_expert_group != 1:
        scores_buffer = torch.empty((token_num, total_expert_num), dtype=dtype, device=gating_output.device)
    out_topk_weights = torch.empty((token_num, topk), dtype=torch.float32, device=gating_output.device)
    out_topk_ids = torch.empty((token_num, topk), dtype=torch.long, device=gating_output.device)

    assert total_expert_num % num_expert_group == 0

    # With one group we can select K maxima directly. Bound the unrolled
    # reductions by the depth of the reduction tree. A full bitonic sort
    # needs depth * (depth + 1) / 2 compare-and-swap stages. For small
    # blocks the sort is mostly warp-local. Require at least one warp of
    # candidates per maximum to amortize the cross-warp reductions.
    partial_selection = (
        num_expert_group == 1
        and 0 < topk <= (total_expert_num - 1).bit_length()
        and topk * 32 <= triton.next_power_of_2(total_expert_num)
        and gating_output.dtype == torch.float32
        and is_hopper(gating_output.device)
    )
    if token_num <= 256 or partial_selection:
        num_warps = 4
    else:
        num_warps = 1

    grouped_topk_kernel[(token_num,)](
        gating_output,
        *gating_output.stride(),
        correction_bias,
        correction_bias.stride(0) if has_correction_bias else 0,
        scores_buffer,
        total_expert_num,
        1,
        total_expert_num,
        total_expert_num // num_expert_group,
        1,
        out_topk_weights,
        *out_topk_weights.stride(),
        out_topk_ids,
        *out_topk_ids.stride(),
        group_num=num_expert_group,
        group_expert_num=total_expert_num // num_expert_group,
        total_expert_num=total_expert_num,
        topk_num=topk,
        group_topk_num=topk_group,
        IS_SIGMOID=scoring_func == "sigmoid",
        HAS_CORRECTION_BIAS=has_correction_bias,
        EXPERT_BLOCK_SIZE=triton.next_power_of_2(total_expert_num),
        EXPERT_GROUP_NUM=triton.next_power_of_2(num_expert_group),
        EXPERT_GROUP_SIZE=triton.next_power_of_2(total_expert_num // num_expert_group),
        RENORMALIZE=renormalize,
        GROUP_SCORE_USED_TOPK_NUM=group_score_used_topk_num,
        PARTIAL_K=topk if partial_selection else 0,
        routed_scaling_factor=float(routed_scaling_factor),
        num_warps=num_warps,
        num_stages=1,
    )
    return out_topk_weights, out_topk_ids
