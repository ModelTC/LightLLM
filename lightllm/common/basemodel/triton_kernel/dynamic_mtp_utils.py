"""动态 MTP verify 选行/ModelInput 压缩与 decode 元数据填充算子。"""

from typing import Optional

import triton
import triton.language as tl
import torch

from lightllm.common.basemodel.batch_objs import ModelInput
from lightllm.common.basemodel.mtp_manager import MtpManager


# 动态 verify 行选择。
@triton.jit
def _fwd_kernel_cumprod_scores(
    req_to_next_token_scores,
    req_to_next_token_scores_stride,
    b_req_idx,
    max_draft_step,
    packed_scores,
    BLOCK_SIZE: tl.constexpr,
    PACKED_ROWS_PER_REQ: tl.constexpr,
):
    # 阶段 1：定位当前请求在 scores 表中的行基址，仅读取参与本次选行的前 PACKED_ROWS_PER_REQ 列。
    # max_draft_step 仅用于计算 b_req_idx 中每个请求占据的物理行步长 (max_draft_step + 1)。
    cur_index = tl.program_id(0)
    cur_req_idx = tl.load(b_req_idx + cur_index * (max_draft_step + 1))
    base_ptr = req_to_next_token_scores + cur_req_idx * req_to_next_token_scores_stride

    offset = tl.arange(0, BLOCK_SIZE)
    load_mask = offset < PACKED_ROWS_PER_REQ

    scores = tl.load(pointer=base_ptr + offset, mask=load_mask, other=0.0)
    # 阶段 2：固定 target 行（offset 0）分数为 1.0，仅对 draft 条件接受概率 clamp 到 [0.01, 0.99]，
    # 保证前缀生存概率单调非增，避免全局 top-k 选中后续 draft 行却漏选其前缀。
    scores = tl.where(offset == 0, 1.0, scores)
    scores = tl.where((offset != 0) & (scores >= 0.99), 0.99, scores)
    scores = tl.where((offset != 0) & (scores <= 0.01), 0.01, scores)

    # 阶段 3：计算前缀累乘得到生存概率，直接紧凑写入 packed_scores，不回写原表（保持输入只读）。
    cumulative_scores = tl.cumprod(scores, axis=0)

    tl.store(
        pointer=packed_scores + cur_index * PACKED_ROWS_PER_REQ + offset,
        value=cumulative_scores,
        mask=load_mask,
    )
    return


@triton.jit
def _fwd_kernel_mark_selected_row_mask(
    packed_topk_indices,
    selected_row_mask,
    num_selected,
    PACKED_ROWS_PER_REQ: tl.constexpr,
    FULL_ROWS_PER_REQ: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # 阶段 1：计算当前线程负责的 packed_topk_indices 下标与有效掩码。
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid_mask = offsets < num_selected
    # 阶段 2：读取全局 top-k 选出的扁平 packed 下标，转为 int32 便于后续整除/取模。
    packed_index = tl.load(pointer=packed_topk_indices + offsets, mask=valid_mask, other=0).to(tl.int32)
    # 阶段 3：将 packed 下标映射回完整验证批的物理行下标；等宽时编译期直接复用下标。
    if PACKED_ROWS_PER_REQ == FULL_ROWS_PER_REQ:
        row_index = packed_index
    else:
        req_offset = packed_index // PACKED_ROWS_PER_REQ
        step_offset = packed_index % PACKED_ROWS_PER_REQ
        row_index = req_offset * FULL_ROWS_PER_REQ + step_offset
    # 阶段 4：在完整行掩码的对应位置置 1。
    tl.store(pointer=selected_row_mask + row_index, value=1, mask=valid_mask)


def sample_dynamic_mtp_row_mask(
    dynamic_batch_size: int,
    b_req_idx: torch.Tensor,
    req_to_next_token_scores: torch.Tensor,
    max_draft_step: int,
    pre_draft_step: int = None,
) -> torch.Tensor:
    """根据各请求的 draft 条件接受概率，选出动态 MTP verify 需要保留的行掩码。

    该函数只读访问 `req_to_next_token_scores`，不会原地修改其中的分数，因此多次调用幂等。

    操作流程：
        1. 归一化并校验参数，计算请求数 `req_num` 与参与选行的候选总数 `valid_row_num`。
        2. 调用 `_fwd_kernel_cumprod_scores`：按请求读取前 `pre_draft_step + 1` 列条件分数，
           将第 0 列固定为 `1.0`、draft 列 clamp 到 `[0.01, 0.99]` 后做前缀累乘，直接紧凑写入
           一维缓冲 `packed_scores`（形状 `[req_num * (pre_draft_step + 1)]`）。
        3. 在 `packed_scores` 上执行 `torch.topk(..., k=dynamic_batch_size, sorted=False)`，
           得到选中项在紧凑空间中的扁平下标 `packed_topk_indices`。
        4. 分配全零的 `selected_row_mask`（形状 `[req_num * (max_draft_step + 1)]`），
           当 `dynamic_batch_size > 0` 时调用 `_fwd_kernel_mark_selected_row_mask` 将紧凑下标
           映射回完整物理行位置并置 `1`。

    参数：
        dynamic_batch_size: 本轮 verify 需要保留的总行数，需满足 `0 <= dynamic_batch_size <= valid_row_num`。
        b_req_idx: 一维连续 CUDA 张量，形状 `[req_num * (max_draft_step + 1)]`，
            每个请求连续占据 `max_draft_step + 1` 个元素，存放该请求在分数表中的槽位下标。
        req_to_next_token_scores: 二维 CUDA 浮点张量，形状 `[max_req_num, verify_width]`
            （要求列方向连续，即 `stride(1) == 1`），存放各请求的条件接受概率；函数内只读不写。
        max_draft_step: 每个请求在 `b_req_idx` 中预留的最大 draft 步数，单个请求物理行数为 `max_draft_step + 1`。
        pre_draft_step: 本轮实际参与选行的最大 draft 步数；为 `None` 时默认等于 `max_draft_step`，
            需满足 `0 <= pre_draft_step <= max_draft_step`。

    返回：
        torch.Tensor: 一维 CUDA 张量，形状与 `b_req_idx` 相同，dtype 为 `torch.int32`。
        选中行为 `1`，未选中行为 `0`，且选中总数等于 `dynamic_batch_size`。

    Demo：
        >>> import torch
        >>> # 3 个请求槽位，每个请求最大 verify 宽度为 4（max_draft_step=3）
        >>> req_to_next_token_scores = torch.tensor(
        ...     [
        ...         [1.0, 0.5, 0.4, 0.9],    # 槽位 0；pre_draft_step=2 时第 3 列 0.9 不参与选行
        ...         [1.0, 0.8, 0.8, 0.8],    # 槽位 1；本批未使用
        ...         [1.0, 0.995, 0.8, 0.7],  # 槽位 2；0.995 会被 clamp 为 0.99，第 3 列 0.7 不参与选行
        ...     ],
        ...     dtype=torch.float32,
        ...     device="cuda",
        ... )
        >>> # 本批按 [槽位 2, 槽位 0] 顺序排列，req_num = 2，共 8 个物理行
        >>> b_req_idx = torch.tensor([2, 2, 2, 2, 0, 0, 0, 0], dtype=torch.int32, device="cuda")
        >>> mask = sample_dynamic_mtp_row_mask(
        ...     dynamic_batch_size=4,
        ...     b_req_idx=b_req_idx,
        ...     req_to_next_token_scores=req_to_next_token_scores,
        ...     max_draft_step=3,
        ...     pre_draft_step=2,
        ... )
        >>> # 中间过程：
        >>> #   槽位 2 前 3 列 clamp 后 [1.0, 0.99, 0.8] -> cumprod: [1.0, 0.99, 0.792]
        >>> #   槽位 0 前 3 列 clamp 后 [1.0, 0.5, 0.4]  -> cumprod: [1.0, 0.5, 0.2]
        >>> #   packed_scores = [1.0, 0.99, 0.792, 1.0, 0.5, 0.2]（长度 2 * 3 = 6）
        >>> #   topk(k=4) 选中下标集合 {0, 1, 2, 3}
        >>> #   映射回物理行（req_offset * 4 + step_offset）：{0, 1, 2, 4}
        >>> mask.tolist()
        [1, 1, 1, 0, 1, 0, 0, 0]
        >>> # req_to_next_token_scores 保持原值未被修改
    """
    # 阶段 1：参数归一化与形状/边界校验。
    dynamic_batch_size = int(dynamic_batch_size)
    max_draft_step = int(max_draft_step)
    pre_draft_step = max_draft_step if pre_draft_step is None else int(pre_draft_step)
    assert 0 <= pre_draft_step <= max_draft_step
    assert b_req_idx.shape[0] % (max_draft_step + 1) == 0
    assert req_to_next_token_scores.is_cuda
    assert dynamic_batch_size <= b_req_idx.shape[0]
    req_num = len(b_req_idx) // (max_draft_step + 1)
    valid_row_num = req_num * (pre_draft_step + 1)
    assert 0 <= dynamic_batch_size <= valid_row_num

    packed_rows_per_req = pre_draft_step + 1
    full_rows_per_req = max_draft_step + 1

    # 阶段 2：按请求计算前 packed_rows_per_req 列的前缀生存概率并紧凑打包到 packed_scores。
    packed_scores = torch.empty(size=(valid_row_num,), dtype=req_to_next_token_scores.dtype, device=b_req_idx.device)
    _fwd_kernel_cumprod_scores[(req_num,)](
        req_to_next_token_scores=req_to_next_token_scores,
        req_to_next_token_scores_stride=req_to_next_token_scores.stride(0),
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
        packed_scores=packed_scores,
        BLOCK_SIZE=triton.next_power_of_2(packed_rows_per_req),
        PACKED_ROWS_PER_REQ=packed_rows_per_req,
        num_warps=1,
        num_stages=1,
    )

    # 阶段 3：在紧凑生存概率缓冲上做全局 top-k，选出 dynamic_batch_size 个候选行下标。
    packed_topk_indices = torch.topk(packed_scores, k=dynamic_batch_size, sorted=False).indices

    # 阶段 4：分配完整批行掩码，并将 packed 下标映射回物理行位置置 1。
    selected_row_mask = torch.zeros((len(b_req_idx),), dtype=torch.int32, device=b_req_idx.device)
    if dynamic_batch_size > 0:
        block_size = 128
        _fwd_kernel_mark_selected_row_mask[(triton.cdiv(x=dynamic_batch_size, y=block_size),)](
            packed_topk_indices=packed_topk_indices,
            selected_row_mask=selected_row_mask,
            num_selected=dynamic_batch_size,
            PACKED_ROWS_PER_REQ=packed_rows_per_req,
            FULL_ROWS_PER_REQ=full_rows_per_req,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return selected_row_mask


# 动态 ModelInput 行压缩。
@triton.jit
def _fwd_kernel_compact_dynamic_mtp_model_input(
    input_ids,
    out_input_ids,
    b_req_idx,
    out_b_req_idx,
    b_mtp_index,
    out_b_mtp_index,
    b_seq_len,
    out_b_seq_len,
    b_position_delta,
    out_b_position_delta,
    b_shared_seq_len,
    out_b_shared_seq_len,
    b_shared_radix_node_id,
    out_b_shared_radix_node_id,
    selected_mask,
    selected_dst_pos,
    batch_size,
    HAS_INPUT_IDS: tl.constexpr,
    HAS_B_POSITION_DELTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < batch_size
    selected_i32 = tl.load(selected_mask + offsets, mask=mask, other=0)
    selected = selected_i32 != 0
    dst_pos = tl.cumsum(selected_i32, axis=0) - 1
    write_mask = mask & selected

    cur_b_req_idx = tl.load(b_req_idx + offsets, mask=mask, other=0)
    cur_b_mtp_index = tl.load(b_mtp_index + offsets, mask=mask, other=0)
    cur_b_seq_len = tl.load(b_seq_len + offsets, mask=mask, other=0)

    tl.store(selected_dst_pos + offsets, dst_pos, mask=mask)
    tl.store(out_b_req_idx + dst_pos, cur_b_req_idx, mask=write_mask)
    tl.store(out_b_mtp_index + dst_pos, cur_b_mtp_index, mask=write_mask)
    tl.store(out_b_seq_len + dst_pos, cur_b_seq_len, mask=write_mask)

    if HAS_INPUT_IDS:
        input_id = tl.load(input_ids + offsets, mask=mask, other=0)
        tl.store(out_input_ids + dst_pos, input_id, mask=write_mask)

    if HAS_B_POSITION_DELTA:
        position_delta = tl.load(b_position_delta + offsets, mask=mask, other=0)
        tl.store(out_b_position_delta + dst_pos, position_delta, mask=write_mask)

    shared_seq_len = tl.load(b_shared_seq_len + offsets, mask=mask, other=0)
    shared_radix_node_id = tl.load(b_shared_radix_node_id + offsets, mask=mask, other=-1)
    tl.store(out_b_shared_seq_len + dst_pos, shared_seq_len, mask=write_mask)
    tl.store(out_b_shared_radix_node_id + dst_pos, shared_radix_node_id, mask=write_mask)

    return


@triton.jit
def _fwd_kernel_pack_selected_rows_2d(
    src,
    src_stride_0,
    src_stride_1,
    dst,
    dst_stride_0,
    dst_stride_1,
    selected_mask,
    selected_dst_pos,
    batch_size,
    hidden_size,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_block_id = tl.program_id(1)
    col_offsets = col_block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row_id < batch_size

    selected_val = tl.load(selected_mask + row_id, mask=row_mask, other=0)
    dst_row = tl.load(selected_dst_pos + row_id, mask=row_mask, other=0)
    write_row = row_mask & (selected_val != 0)
    col_mask = col_offsets < hidden_size
    src_ptrs = src + row_id * src_stride_0 + col_offsets * src_stride_1
    dst_ptrs = dst + dst_row * dst_stride_0 + col_offsets * dst_stride_1
    vals = tl.load(src_ptrs, mask=write_row & col_mask, other=0)
    tl.store(dst_ptrs, vals, mask=write_row & col_mask)


def _pack_selected_hidden(
    hidden: torch.Tensor,
    selected_row_mask: torch.Tensor,
    selected_dst_pos: torch.Tensor,
    dynamic_batch_size: int,
):
    assert hidden.is_cuda
    assert hidden.ndim == 2
    assert selected_row_mask.is_cuda
    assert selected_dst_pos.is_cuda
    assert hidden.shape[0] == selected_row_mask.shape[0]

    selected_row_mask = selected_row_mask.to(torch.int32)
    hidden_size = hidden.shape[1]
    dst = torch.empty((dynamic_batch_size, hidden_size), dtype=hidden.dtype, device=hidden.device)
    grid = (hidden.shape[0], triton.cdiv(hidden_size, 128))
    _fwd_kernel_pack_selected_rows_2d[grid](
        src=hidden,
        src_stride_0=hidden.stride(0),
        src_stride_1=hidden.stride(1),
        dst=dst,
        dst_stride_0=dst.stride(0),
        dst_stride_1=dst.stride(1),
        selected_mask=selected_row_mask,
        selected_dst_pos=selected_dst_pos,
        batch_size=hidden.shape[0],
        hidden_size=hidden_size,
        BLOCK_N=128,
        num_warps=4,
        num_stages=1,
    )
    return dst


def _compact_decode_model_input(
    model_input: ModelInput,
    selected_row_mask: torch.Tensor,
    dynamic_batch_size: int,
) -> ModelInput:
    assert not model_input.is_prefill
    assert selected_row_mask.is_cuda
    assert model_input.b_req_idx.is_cuda
    assert model_input.b_mtp_index.is_cuda
    assert model_input.b_seq_len.is_cuda
    assert model_input.b_shared_seq_len.is_cuda
    assert model_input.b_shared_radix_node_id.is_cuda

    # Dynamic scheduling guarantees exactly dynamic_batch_size selected rows.
    selected_row_mask = selected_row_mask.to(torch.int32)
    old_batch_size = model_input.b_req_idx.shape[0]
    selected_dst_pos = torch.empty((old_batch_size,), dtype=torch.int32, device=model_input.b_req_idx.device)

    out_input_ids = None
    if model_input.input_ids is not None:
        assert model_input.input_ids.is_cuda
        out_input_ids = torch.empty(
            (dynamic_batch_size,), dtype=model_input.input_ids.dtype, device=model_input.input_ids.device
        )

    out_b_shared_seq_len = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_shared_seq_len.dtype, device=model_input.b_shared_seq_len.device
    )
    out_b_shared_radix_node_id = torch.empty(
        (dynamic_batch_size,),
        dtype=model_input.b_shared_radix_node_id.dtype,
        device=model_input.b_shared_radix_node_id.device,
    )

    out_b_req_idx = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_req_idx.dtype, device=model_input.b_req_idx.device
    )
    out_b_mtp_index = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_mtp_index.dtype, device=model_input.b_mtp_index.device
    )
    out_b_seq_len = torch.empty(
        (dynamic_batch_size,), dtype=model_input.b_seq_len.dtype, device=model_input.b_seq_len.device
    )
    out_b_position_delta = None
    if model_input.b_position_delta is not None:
        assert model_input.b_position_delta.is_cuda
        out_b_position_delta = torch.empty(
            (dynamic_batch_size,),
            dtype=model_input.b_position_delta.dtype,
            device=model_input.b_position_delta.device,
        )

    dummy_1d = model_input.b_req_idx
    BLOCK_SIZE = triton.next_power_of_2(old_batch_size)
    grid = (1,)
    _fwd_kernel_compact_dynamic_mtp_model_input[grid](
        input_ids=model_input.input_ids if model_input.input_ids is not None else dummy_1d,
        out_input_ids=out_input_ids if out_input_ids is not None else dummy_1d,
        b_req_idx=model_input.b_req_idx,
        out_b_req_idx=out_b_req_idx,
        b_mtp_index=model_input.b_mtp_index,
        out_b_mtp_index=out_b_mtp_index,
        b_seq_len=model_input.b_seq_len,
        out_b_seq_len=out_b_seq_len,
        b_position_delta=model_input.b_position_delta if model_input.b_position_delta is not None else dummy_1d,
        out_b_position_delta=out_b_position_delta if out_b_position_delta is not None else dummy_1d,
        b_shared_seq_len=model_input.b_shared_seq_len,
        out_b_shared_seq_len=out_b_shared_seq_len,
        b_shared_radix_node_id=model_input.b_shared_radix_node_id,
        out_b_shared_radix_node_id=out_b_shared_radix_node_id,
        selected_mask=selected_row_mask,
        selected_dst_pos=selected_dst_pos,
        batch_size=old_batch_size,
        HAS_INPUT_IDS=model_input.input_ids is not None,
        HAS_B_POSITION_DELTA=model_input.b_position_delta is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,
        num_stages=1,
    )

    model_input.input_ids = out_input_ids
    model_input.b_req_idx = out_b_req_idx
    model_input.b_mtp_index = out_b_mtp_index
    model_input.b_seq_len = out_b_seq_len
    model_input.b_position_delta = out_b_position_delta
    model_input.b_shared_seq_len = out_b_shared_seq_len
    model_input.b_shared_radix_node_id = out_b_shared_radix_node_id

    if model_input.mtp_draft_input_hiddens is not None:
        assert model_input.mtp_draft_input_hiddens.is_cuda
        model_input.mtp_draft_input_hiddens = _pack_selected_hidden(
            model_input.mtp_draft_input_hiddens,
            selected_row_mask,
            selected_dst_pos,
            dynamic_batch_size,
        )
    model_input.batch_size = dynamic_batch_size

    return model_input


def prepare_dynamic_mtp_model_input(
    model_input: ModelInput,
    req_num: int,
    dynamic_batch_size: int,
    req_to_next_token_scores: torch.Tensor,
    pre_draft_step: Optional[int] = None,
):
    req_num = int(req_num)
    dynamic_batch_size = int(dynamic_batch_size)
    assert not model_input.is_prefill, "prepare_dynamic_mtp_model_input only supports decode inputs"
    assert req_to_next_token_scores is not None
    assert dynamic_batch_size >= req_num
    assert dynamic_batch_size <= model_input.batch_size
    max_draft_step = MtpManager.get_instance().get_decode_draft_step(is_draft_model=False)
    pre_draft_step = max_draft_step if pre_draft_step is None else int(pre_draft_step)
    assert 0 <= pre_draft_step <= max_draft_step
    assert model_input.batch_size == req_num * (max_draft_step + 1)
    assert dynamic_batch_size <= req_num * (pre_draft_step + 1)

    # All compaction work stays on the current CUDA stream and needs no host sync.
    model_input.to_cuda()

    selected_row_mask = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=dynamic_batch_size,
        b_req_idx=model_input.b_req_idx,
        req_to_next_token_scores=req_to_next_token_scores,
        max_draft_step=max_draft_step,
        pre_draft_step=pre_draft_step,
    )

    model_input = _compact_decode_model_input(
        model_input=model_input,
        selected_row_mask=selected_row_mask,
        dynamic_batch_size=dynamic_batch_size,
    )
    # Decode and draft-cache commit use the compacted b_position_delta, so
    # placeholder multimodal metadata only needs to keep ModelInput shapes
    # consistent.
    if model_input.multimodal_params is not None:
        # Read-only placeholders: avoid rebuilding hundreds of nested Python
        # objects on every compacted decode iteration.
        empty_multimodal_params = {"images": [], "audios": []}
        model_input.multimodal_params = [empty_multimodal_params] * dynamic_batch_size

    model_input.max_q_seq_len = 1
    return model_input, selected_row_mask


def pad_decode_model_input_meta(
    input_ids: Optional[torch.Tensor],
    b_req_idx: Optional[torch.Tensor],
    b_mtp_index: Optional[torch.Tensor],
    b_seq_len: Optional[torch.Tensor],
    b_position_delta: Optional[torch.Tensor],
    b_shared_seq_len: Optional[torch.Tensor],
    b_shared_radix_node_id: Optional[torch.Tensor],
    old_batch_size: int,
    new_batch_size: int,
    hold_req_id: int,
) -> Optional[tuple[torch.Tensor, ...]]:
    """在单次 Triton launch 中将 7 个连续 1D decode 元数据张量填充到 new_batch_size。

    若任一张量不满足融合前提（非空、同一 CUDA 设备、形状严格匹配 (old_batch_size,)、
    连续存储、非惰性负号视图且 dtype 为 int32/int64），或 `new_batch_size`/`hold_req_id`
    超出安全等价范围，返回 None 由调用方回退到 F.pad，避免越界读、隐式截断或索引溢出。
    """
    old_batch_size = int(old_batch_size)
    new_batch_size = int(new_batch_size)
    hold_req_id = int(hold_req_id)
    assert new_batch_size >= old_batch_size >= 0
    if new_batch_size >= (1 << 31):
        return None

    if input_ids is None or not input_ids.is_cuda:
        return None
    device = input_ids.device
    expected_meta = (device, (old_batch_size,))
    for tensor in (
        input_ids,
        b_req_idx,
        b_mtp_index,
        b_seq_len,
        b_position_delta,
        b_shared_seq_len,
        b_shared_radix_node_id,
    ):
        if (
            tensor is None
            or (tensor.device, tensor.shape) != expected_meta
            or not tensor.is_contiguous()
            or tensor.is_neg()
            or tensor.dtype not in (torch.int32, torch.int64)
        ):
            return None

    hold_min, hold_max = {
        torch.int32: (-(1 << 31), (1 << 31) - 1),
        torch.int64: (-(1 << 53), 1 << 53),
    }[b_req_idx.dtype]
    if not (hold_min <= hold_req_id <= hold_max):
        return None

    out_input_ids = torch.empty(size=(new_batch_size,), dtype=input_ids.dtype, device=device)
    out_req_idx = torch.empty(size=(new_batch_size,), dtype=b_req_idx.dtype, device=device)
    out_mtp_index = torch.empty(size=(new_batch_size,), dtype=b_mtp_index.dtype, device=device)
    out_seq_len = torch.empty(size=(new_batch_size,), dtype=b_seq_len.dtype, device=device)
    out_position_delta = torch.empty(size=(new_batch_size,), dtype=b_position_delta.dtype, device=device)
    out_shared_seq_len = torch.empty(size=(new_batch_size,), dtype=b_shared_seq_len.dtype, device=device)
    out_shared_radix_node_id = torch.empty(size=(new_batch_size,), dtype=b_shared_radix_node_id.dtype, device=device)
    outputs = (
        out_input_ids,
        out_req_idx,
        out_mtp_index,
        out_seq_len,
        out_position_delta,
        out_shared_seq_len,
        out_shared_radix_node_id,
    )
    if new_batch_size == 0:
        return outputs

    block_size = 256
    # 切换至输入张量所在 CUDA 设备上下文发射 kernel，避免非当前卡调用触发 Triton 指针校验失败，并在退出时恢复。
    with torch.cuda.device(device):
        _pad_decode_model_input_meta_kernel[(triton.cdiv(new_batch_size, block_size),)](
            in_input_ids=input_ids,
            out_input_ids=out_input_ids,
            in_req_idx=b_req_idx,
            out_req_idx=out_req_idx,
            in_mtp_index=b_mtp_index,
            out_mtp_index=out_mtp_index,
            in_seq_len=b_seq_len,
            out_seq_len=out_seq_len,
            in_position_delta=b_position_delta,
            out_position_delta=out_position_delta,
            in_shared_seq_len=b_shared_seq_len,
            out_shared_seq_len=out_shared_seq_len,
            in_shared_radix_node_id=b_shared_radix_node_id,
            out_shared_radix_node_id=out_shared_radix_node_id,
            old_batch_size=old_batch_size,
            new_batch_size=new_batch_size,
            hold_req_id=hold_req_id,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return outputs


def warmup_pad_decode_model_input_meta(
    device: Optional[torch.device] = None,
    hold_req_id: int = 0,
) -> None:
    """在 CUDA 设备上执行一次 1->2 预热以提前编译融合 padding 内核，消除首个扩批请求冷启动毛刺。

    非 CUDA 设备（CPU/Ascend NPU/MUSA）或当前流处于 CUDA Graph 捕获中时静默跳过。
    """
    if not torch.cuda.is_available():
        return
    target_device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if target_device.type != "cuda":
        return
    with torch.cuda.device(target_device):
        if torch.cuda.is_current_stream_capturing():
            return
        one_i64 = torch.ones(size=(1,), dtype=torch.int64, device=target_device)
        one_i32 = torch.ones(size=(1,), dtype=torch.int32, device=target_device)
        pad_decode_model_input_meta(
            input_ids=one_i64,
            b_req_idx=one_i32,
            b_mtp_index=one_i32,
            b_seq_len=one_i32,
            b_position_delta=one_i32,
            b_shared_seq_len=one_i32,
            b_shared_radix_node_id=one_i64,
            old_batch_size=1,
            new_batch_size=2,
            hold_req_id=hold_req_id,
        )


# 忽略 batch size 与 hold_req_id 的特化，避免 decode 步间动态 batch 尺寸触发重复编译。
@triton.jit(do_not_specialize=["old_batch_size", "new_batch_size", "hold_req_id"])
def _pad_decode_model_input_meta_kernel(
    in_input_ids: tl.tensor,
    out_input_ids: tl.tensor,
    in_req_idx: tl.tensor,
    out_req_idx: tl.tensor,
    in_mtp_index: tl.tensor,
    out_mtp_index: tl.tensor,
    in_seq_len: tl.tensor,
    out_seq_len: tl.tensor,
    in_position_delta: tl.tensor,
    out_position_delta: tl.tensor,
    in_shared_seq_len: tl.tensor,
    out_shared_seq_len: tl.tensor,
    in_shared_radix_node_id: tl.tensor,
    out_shared_radix_node_id: tl.tensor,
    old_batch_size: int,
    new_batch_size: int,
    hold_req_id: tl.int64,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_new = offs < new_batch_size
    in_old = offs < old_batch_size
    # 合并 7 个连续 1D decode 元数据张量的拷贝与尾段常量填充，替代 7 次 F.pad 的多次分配与启动。
    tl.store(out_input_ids + offs, tl.load(in_input_ids + offs, mask=in_old, other=1), mask=in_new)
    tl.store(out_req_idx + offs, tl.load(in_req_idx + offs, mask=in_old, other=hold_req_id), mask=in_new)
    tl.store(out_mtp_index + offs, tl.load(in_mtp_index + offs, mask=in_old, other=0), mask=in_new)
    tl.store(out_seq_len + offs, tl.load(in_seq_len + offs, mask=in_old, other=2), mask=in_new)
    tl.store(out_position_delta + offs, tl.load(in_position_delta + offs, mask=in_old, other=0), mask=in_new)
    tl.store(out_shared_seq_len + offs, tl.load(in_shared_seq_len + offs, mask=in_old, other=0), mask=in_new)
    tl.store(
        out_shared_radix_node_id + offs,
        tl.load(in_shared_radix_node_id + offs, mask=in_old, other=-1),
        mask=in_new,
    )
