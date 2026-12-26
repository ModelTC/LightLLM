import torch

import triton
import triton.language as tl


@triton.jit
def _kv_trans_prefill_node_kernel(
    input_mems_ptr,
    input_stride_0,
    input_stride_1,
    input_stride_2,
    input_token_idx_ptr,
    input_idx_stride,
    input_dp_idx_ptr,
    input_dp_idx_stride,
    output_ptr,
    output_stride_0,
    output_stride_1,
    output_stride_2,
    output_token_idx_ptr,
    output_idx_stride,
    dp_size_in_node,
    max_input_tokens,
    out_token_capacity,
    token_num: int,
    head_num: int,
    head_dim: int,
    grid_count: int,
    HAS_INPUT_BOUND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    input_stride_0 = tl.cast(input_stride_0, dtype=tl.int64)
    input_stride_1 = tl.cast(input_stride_1, dtype=tl.int64)
    output_stride_0 = tl.cast(output_stride_0, dtype=tl.int64)
    output_stride_1 = tl.cast(output_stride_1, dtype=tl.int64)
    input_idx_stride = tl.cast(input_idx_stride, dtype=tl.int64)
    input_dp_idx_stride = tl.cast(input_dp_idx_stride, dtype=tl.int64)
    output_idx_stride = tl.cast(output_idx_stride, dtype=tl.int64)
    dp_size_in_node = tl.cast(dp_size_in_node, dtype=tl.int64)
    max_input_tokens = tl.cast(max_input_tokens, dtype=tl.int64)
    out_token_capacity = tl.cast(out_token_capacity, dtype=tl.int64)

    head_num_dim = head_num * head_dim
    tid = tl.program_id(0).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    while tid < token_num:
        dp_index = tl.load(input_dp_idx_ptr + tid * input_dp_idx_stride).to(tl.int64)
        input_token_idx = tl.load(input_token_idx_ptr + tid * input_idx_stride).to(tl.int64)
        output_token_idx = tl.load(output_token_idx_ptr + tid * output_idx_stride).to(tl.int64)
        valid = (
            (dp_index >= 0)
            & (dp_index < dp_size_in_node)
            & (input_token_idx >= 0)
            & (output_token_idx >= 0)
            & (output_token_idx < out_token_capacity)
        )
        if HAS_INPUT_BOUND:
            valid = valid & (input_token_idx < max_input_tokens)
        if valid:
            input_ptr = tl.load(input_mems_ptr + dp_index).to(tl.pointer_type(output_ptr.dtype.element_ty))
            for block_idx in tl.range(0, tl.cdiv(head_num_dim, BLOCK_SIZE), 1, num_stages=NUM_STAGES):
                cur_offs = block_idx * BLOCK_SIZE + offs
                in_datas = tl.load(
                    input_ptr + input_stride_0 * input_token_idx + cur_offs, mask=cur_offs < head_num_dim
                )
                tl.store(
                    output_ptr + output_stride_0 * output_token_idx + cur_offs,
                    in_datas,
                    mask=cur_offs < head_num_dim,
                )

        tid += grid_count

    return


def kv_trans_v2_for_p_node(
    input_mems: torch.Tensor,
    input_idx: torch.Tensor,
    input_dp_idx: torch.Tensor,
    output: torch.Tensor,
    output_idx: torch.Tensor,
    dp_size_in_node: int,
    input_token_num: int = None,
):
    """
    input_memes 是一个 torch.uint64 的tensor, 其内部存储了当前使用的对应的mem_manager对象中kv cache的首指针。
    """
    assert input_mems.is_contiguous()
    assert output.is_contiguous()
    assert len(input_mems.shape) == 1
    assert dp_size_in_node > 0
    assert len(input_mems) == dp_size_in_node
    assert len(output.shape) == 3
    assert input_idx.dim() == 1 and output_idx.dim() == 1 and input_dp_idx.dim() == 1
    assert len(input_idx) == len(output_idx)
    assert len(input_idx) == len(input_dp_idx)
    if input_token_num is not None:
        assert input_token_num >= 0

    out_token_capacity, head_num, head_dim = output.shape
    token_num = len(input_idx)
    if token_num == 0 or head_num == 0 or head_dim == 0:
        return
    # 用较少的资源来做数据传输，防止占用过多的 sm 计算单元
    grid_count = 20
    BLOCK_SIZE = 256
    NUM_STAGES = 3
    grid = (grid_count,)

    _kv_trans_prefill_node_kernel[grid](
        input_mems,
        *output.stride(),
        input_idx,
        input_idx.stride(0),
        input_dp_idx,
        input_dp_idx.stride(0),
        output,
        *output.stride(),
        output_idx,
        output_idx.stride(0),
        dp_size_in_node=dp_size_in_node,
        max_input_tokens=0 if input_token_num is None else input_token_num,
        out_token_capacity=out_token_capacity,
        token_num=token_num,
        head_num=head_num,
        head_dim=head_dim,
        grid_count=grid_count,
        HAS_INPUT_BOUND=input_token_num is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_STAGES=NUM_STAGES,
        num_warps=1,
    )
    return


@triton.jit
def _kv_trans_decode_node_kernel(
    output_mems_ptr,
    output_stride_0,
    output_stride_1,
    output_stride_2,
    output_token_idx_ptr,
    output_idx_stride,
    output_token_dp_index_ptr,
    output_dp_idx_stride,
    input_ptr,
    input_stride_0,
    input_stride_1,
    input_stride_2,
    input_token_idx_ptr,
    input_idx_stride,
    dp_size_in_node,
    in_token_capacity,
    max_output_tokens,
    token_num: int,
    head_num: int,
    head_dim: int,
    grid_count: int,
    HAS_OUTPUT_BOUND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    CARD_NUM_PER_D: tl.constexpr,
):
    input_stride_0 = tl.cast(input_stride_0, dtype=tl.int64)
    input_stride_1 = tl.cast(input_stride_1, dtype=tl.int64)
    output_stride_0 = tl.cast(output_stride_0, dtype=tl.int64)
    output_stride_1 = tl.cast(output_stride_1, dtype=tl.int64)
    output_idx_stride = tl.cast(output_idx_stride, dtype=tl.int64)
    output_dp_idx_stride = tl.cast(output_dp_idx_stride, dtype=tl.int64)
    input_idx_stride = tl.cast(input_idx_stride, dtype=tl.int64)
    dp_size_in_node = tl.cast(dp_size_in_node, dtype=tl.int64)
    in_token_capacity = tl.cast(in_token_capacity, dtype=tl.int64)
    max_output_tokens = tl.cast(max_output_tokens, dtype=tl.int64)

    head_num_dim = head_num * head_dim
    tid = tl.program_id(0).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    while tid < token_num:
        dp_index = tl.load(output_token_dp_index_ptr + tid * output_dp_idx_stride).to(tl.int64)
        input_token_idx = tl.load(input_token_idx_ptr + tid * input_idx_stride).to(tl.int64)
        output_token_idx = tl.load(output_token_idx_ptr + tid * output_idx_stride).to(tl.int64)
        valid = (
            (dp_index >= 0)
            & (dp_index < dp_size_in_node)
            & (input_token_idx >= 0)
            & (input_token_idx < in_token_capacity)
            & (output_token_idx >= 0)
        )
        if HAS_OUTPUT_BOUND:
            valid = valid & (output_token_idx < max_output_tokens)
        if valid:
            for block_idx in tl.range(0, tl.cdiv(head_num_dim, BLOCK_SIZE), 1, num_stages=NUM_STAGES):
                cur_offs = block_idx * BLOCK_SIZE + offs
                in_datas = tl.load(
                    input_ptr + input_stride_0 * input_token_idx + cur_offs, mask=cur_offs < head_num_dim
                )
                for mem_index in tl.range(
                    dp_index * CARD_NUM_PER_D, (dp_index + 1) * CARD_NUM_PER_D, num_stages=NUM_STAGES
                ):
                    output_ptr = tl.load(output_mems_ptr + mem_index).to(tl.pointer_type(input_ptr.dtype.element_ty))
                    tl.store(
                        output_ptr + output_stride_0 * output_token_idx + cur_offs,
                        in_datas,
                        mask=cur_offs < head_num_dim,
                    )

        tid += grid_count

    return


def kv_trans_v2_for_d_node(
    output_mems: torch.Tensor,
    output_idx: torch.Tensor,
    output_dp_idx: torch.Tensor,
    input: torch.Tensor,
    input_idx: torch.Tensor,
    dp_size_in_node: int,
    output_token_num: int = None,
):
    """
    output_mems 是一个 torch.uint64 的tensor, 其内部存储了当前使用的对应的mem_manager对象中kv cache的首指针。
    """
    assert output_mems.is_contiguous()
    assert input.is_contiguous()
    assert len(output_mems.shape) == 1
    assert len(input.shape) == 3
    assert input_idx.dim() == 1 and output_idx.dim() == 1 and output_dp_idx.dim() == 1
    assert len(input_idx) == len(output_idx)
    assert len(input_idx) == len(output_dp_idx)
    assert dp_size_in_node > 0
    assert len(output_mems) % dp_size_in_node == 0
    if output_token_num is not None:
        assert output_token_num >= 0

    card_num_per_d = len(output_mems) // dp_size_in_node

    in_token_capacity, head_num, head_dim = input.shape
    token_num = len(input_idx)
    if token_num == 0 or card_num_per_d == 0 or head_num == 0 or head_dim == 0:
        return
    # 用较少的资源来做数据传输，防止占用过多的 sm 计算单元
    grid_count = 20
    BLOCK_SIZE = 256
    NUM_STAGES = 3
    grid = (grid_count,)

    _kv_trans_decode_node_kernel[grid](
        output_mems,
        *input.stride(),
        output_idx,
        output_idx.stride(0),
        output_dp_idx,
        output_dp_idx.stride(0),
        input,
        *input.stride(),
        input_idx,
        input_idx.stride(0),
        dp_size_in_node=dp_size_in_node,
        in_token_capacity=in_token_capacity,
        max_output_tokens=0 if output_token_num is None else output_token_num,
        token_num=token_num,
        head_num=head_num,
        head_dim=head_dim,
        grid_count=grid_count,
        HAS_OUTPUT_BOUND=output_token_num is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_STAGES=NUM_STAGES,
        CARD_NUM_PER_D=card_num_per_d,
        num_warps=1,
    )
    return


@triton.jit
def _kv_trans_for_dp_kernel(
    input_mems_ptr,
    input_stride_0,
    input_stride_1,
    input_stride_2,
    input_stride_3,
    input_token_idx_ptr,
    input_idx_stride,
    input_token_dp_index_ptr,
    input_dp_idx_stride,
    output_ptr,
    output_stride_0,
    output_stride_1,
    output_stride_2,
    output_stride_3,
    output_token_idx_ptr,
    output_idx_stride,
    dp_size_in_node,
    max_input_tokens,
    out_token_capacity,
    layer_num: tl.constexpr,
    token_num: int,
    head_num: int,
    head_dim: int,
    grid_count: int,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    CARD_NUM_PER_D: tl.constexpr,
    RANK_IN_DP: tl.constexpr,
):
    input_stride_0 = tl.cast(input_stride_0, dtype=tl.int64)
    input_stride_1 = tl.cast(input_stride_1, dtype=tl.int64)
    output_stride_0 = tl.cast(output_stride_0, dtype=tl.int64)
    output_stride_1 = tl.cast(output_stride_1, dtype=tl.int64)
    input_idx_stride = tl.cast(input_idx_stride, dtype=tl.int64)
    input_dp_idx_stride = tl.cast(input_dp_idx_stride, dtype=tl.int64)
    output_idx_stride = tl.cast(output_idx_stride, dtype=tl.int64)
    dp_size_in_node = tl.cast(dp_size_in_node, dtype=tl.int64)
    max_input_tokens = tl.cast(max_input_tokens, dtype=tl.int64)
    out_token_capacity = tl.cast(out_token_capacity, dtype=tl.int64)

    head_num_dim = head_num * head_dim
    tid = tl.program_id(0).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    while tid < token_num:
        dp_index = tl.load(input_token_dp_index_ptr + tid * input_dp_idx_stride).to(tl.int64)
        input_token_idx = tl.load(input_token_idx_ptr + tid * input_idx_stride).to(tl.int64)
        output_token_idx = tl.load(output_token_idx_ptr + tid * output_idx_stride).to(tl.int64)
        valid = (
            (dp_index >= 0)
            & (dp_index < dp_size_in_node)
            & (input_token_idx >= 0)
            & (input_token_idx < max_input_tokens)
            & (output_token_idx >= 0)
            & (output_token_idx < out_token_capacity)
        )
        if valid:
            mem_index = RANK_IN_DP + dp_index * CARD_NUM_PER_D
            input_ptr = tl.load(input_mems_ptr + mem_index).to(tl.pointer_type(output_ptr.dtype.element_ty))
            for layer_idx in tl.range(0, layer_num, 1):
                for block_idx in tl.range(0, tl.cdiv(head_num_dim, BLOCK_SIZE), 1, num_stages=NUM_STAGES):
                    cur_offs = block_idx * BLOCK_SIZE + offs
                    in_datas = tl.load(
                        input_ptr + input_stride_0 * layer_idx + input_stride_1 * input_token_idx + cur_offs,
                        mask=cur_offs < head_num_dim,
                    )
                    tl.store(
                        output_ptr + output_stride_0 * layer_idx + output_stride_1 * output_token_idx + cur_offs,
                        in_datas,
                        mask=cur_offs < head_num_dim,
                    )

        tid += grid_count

    return


def kv_trans_for_dp(
    input_mems: torch.Tensor,
    input_idx: torch.Tensor,
    input_dp_idx: torch.Tensor,
    output: torch.Tensor,
    output_idx: torch.Tensor,
    dp_size_in_node: int,
    rank_in_dp: int,
    input_token_num: int = None,
):
    """
    input_mems 是一个 torch.uint64 的tensor, shape为(layer_num, mem_num)，其内部存储了当前使用的对应的mem_manager对象中kv cache的首指针。
    """
    assert input_mems.is_contiguous()
    assert output.is_contiguous()
    assert len(input_mems.shape) == 1
    assert len(output.shape) == 4
    assert input_idx.dim() == 1 and output_idx.dim() == 1 and input_dp_idx.dim() == 1
    assert len(input_idx) == len(output_idx)
    assert len(output_idx) == len(input_dp_idx)
    assert dp_size_in_node > 0
    assert len(input_mems) % dp_size_in_node == 0

    card_num_per_d = len(input_mems) // dp_size_in_node
    assert 0 <= rank_in_dp < card_num_per_d

    layer_num, out_token_capacity, head_num, head_dim = output.shape
    max_input_tokens = out_token_capacity if input_token_num is None else input_token_num
    assert max_input_tokens >= 0
    token_num = len(output_idx)
    if token_num == 0 or layer_num == 0 or head_num == 0 or head_dim == 0:
        return
    # 用较少的资源来做数据传输，防止占用过多的 sm 计算单元
    grid_count = 20
    BLOCK_SIZE = 256
    NUM_STAGES = 3
    grid = (grid_count,)

    in_stride_0 = max_input_tokens * head_num * head_dim
    in_stride_1 = head_num * head_dim
    in_stride_2 = head_dim
    in_stride_3 = 1

    _kv_trans_for_dp_kernel[grid](
        input_mems,
        in_stride_0,
        in_stride_1,
        in_stride_2,
        in_stride_3,
        input_idx,
        input_idx.stride(0),
        input_dp_idx,
        input_dp_idx.stride(0),
        output,
        *output.stride(),
        output_idx,
        output_idx.stride(0),
        dp_size_in_node=dp_size_in_node,
        max_input_tokens=max_input_tokens,
        out_token_capacity=out_token_capacity,
        layer_num=layer_num,
        token_num=token_num,
        head_num=head_num,
        head_dim=head_dim,
        grid_count=grid_count,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_STAGES=NUM_STAGES,
        CARD_NUM_PER_D=card_num_per_d,
        RANK_IN_DP=rank_in_dp,
        num_warps=1,
    )

    return
