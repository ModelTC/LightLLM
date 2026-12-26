import torch
import triton
import triton.language as tl


@triton.jit
def _gen_nsa_ks_ke(
    b_seq_len,
    b_seq_len_stride,
    b_req_idx,
    b_req_idx_stride,
    b_q_seq_len,
    b_q_seq_len_stride,
    b_same_req_mark,
    ks,
    ke,
    lengths,
    q_token_num,
    req_to_token_index,
    strided_req_to_token_index_b,
    strided_req_to_token_index_s,
    max_req_num,
    max_seq_cap,
    ragged_mem_index,
    ragged_mem_index_stride,
    ragged_mem_len,
    BLOCK_REQ: tl.constexpr,
    BLOCK_SEQ_SPLIT: tl.constexpr,
):
    cur_index = tl.program_id(0).to(tl.int64)
    # 只处理最后一个同样req_idx的req进行处理，代表seq_len最长的那个。
    # req_mark 为 0，表示不是最后一个。
    req_mark = tl.load(b_same_req_mark + cur_index)
    if req_mark == 0:
        return

    off = tl.arange(0, BLOCK_REQ).to(tl.int64)
    same_mark_vec = tl.load(b_same_req_mark + off, off < cur_index, other=0)
    pre_b_seq_len_data = tl.load(
        b_seq_len + off * tl.cast(b_seq_len_stride, tl.int64),
        (off < cur_index) & (same_mark_vec != 0),
        other=0,
    )
    pre_sum_seq_len = tl.sum(pre_b_seq_len_data).to(tl.int64)

    # 兼容 prefill 和 decode 的情况， decode 可能存在 mtp 的情况，各个请求会共享一个req对象，其处理比较特殊
    q_seq_len = tl.load(b_q_seq_len + cur_index * tl.cast(b_q_seq_len_stride, tl.int64)) + req_mark - 1
    cur_total_len = tl.load(b_seq_len + cur_index * tl.cast(b_seq_len_stride, tl.int64))
    cur_req_idx = tl.load(b_req_idx + cur_index * tl.cast(b_req_idx_stride, tl.int64)).to(tl.int64)
    valid_req = (cur_req_idx >= 0) & (cur_req_idx < max_req_num)

    b_q_seq_len_data = tl.load(
        b_q_seq_len + off * tl.cast(b_q_seq_len_stride, tl.int64),
        off < (cur_index - req_mark + 1),
        other=0,
    )
    store_start_index = tl.sum(b_q_seq_len_data).to(tl.int64)

    for block_index in range(tl.cdiv(q_seq_len, BLOCK_SEQ_SPLIT)):
        block_start = block_index * BLOCK_SEQ_SPLIT
        block_end = min(q_seq_len, (block_index + 1) * BLOCK_SEQ_SPLIT)
        block_off = block_start + tl.arange(0, BLOCK_SEQ_SPLIT)
        mask = (block_off >= 0) & (block_off < block_end)
        out_idx = store_start_index + block_off.to(tl.int64)
        out_mask = mask & (out_idx >= 0) & (out_idx < q_token_num)
        ks_data = tl.zeros((BLOCK_SEQ_SPLIT,), dtype=tl.int32)
        ke_data = (cur_total_len - q_seq_len + 1) + block_off
        pre_sum_i32 = pre_sum_seq_len.to(tl.int32)

        tl.store(
            ks + out_idx,
            ks_data + pre_sum_i32,
            mask=out_mask,
        )
        tl.store(
            ke + out_idx,
            ke_data + pre_sum_i32,
            mask=out_mask,
        )
        tl.store(
            lengths + out_idx,
            ke_data - ks_data,
            mask=out_mask,
        )

    stride_req_b = tl.cast(strided_req_to_token_index_b, tl.int64)
    stride_req_s = tl.cast(strided_req_to_token_index_s, tl.int64)
    stride_ragged = tl.cast(ragged_mem_index_stride, tl.int64)
    for block_index in range(tl.cdiv(cur_total_len, BLOCK_SEQ_SPLIT)):
        block_start = block_index * BLOCK_SEQ_SPLIT
        block_end = min(cur_total_len, (block_index + 1) * BLOCK_SEQ_SPLIT)
        seq_off = (block_start + tl.arange(0, BLOCK_SEQ_SPLIT)).to(tl.int64)
        mask = (seq_off >= 0) & (seq_off < block_end)
        src_mask = mask & valid_req & (seq_off < max_seq_cap)

        src_mem_index_ptr = req_to_token_index + stride_req_b * cur_req_idx + seq_off * stride_req_s
        src_mem_index = tl.load(src_mem_index_ptr, mask=src_mask, other=-1)
        dst_idx = pre_sum_seq_len + seq_off
        dst_mask = mask & (dst_idx >= 0) & (dst_idx < ragged_mem_len)
        tl.store(
            ragged_mem_index + dst_idx * stride_ragged,
            src_mem_index,
            mask=dst_mask,
        )
    return


@torch.no_grad()
def gen_nsa_ks_ke(
    b_seq_len: torch.Tensor,
    b_q_seq_len: torch.Tensor,
    b_req_idx: torch.Tensor,
    req_to_token_index: torch.Tensor,
    q_token_num: int,
    ragged_mem_index: torch.Tensor,
    hold_req_idx: int = -1,
):
    """
    hold_req_idx 这是一个特殊req idx，主要是用于padding 请求数量时使用，所以其处理存在特殊性。
    """
    assert b_seq_len.ndim == 1 and b_q_seq_len.ndim == 1 and b_req_idx.ndim == 1
    assert req_to_token_index.ndim == 2 and ragged_mem_index.ndim == 1
    assert q_token_num >= 0, f"q_token_num must be non-negative, got {q_token_num}"
    batch_size = b_seq_len.shape[0]
    assert b_q_seq_len.shape[0] == batch_size, f"b_q_seq_len size {b_q_seq_len.shape[0]} != {batch_size}"
    assert b_req_idx.shape[0] == batch_size, f"b_req_idx size {b_req_idx.shape[0]} != {batch_size}"
    if q_token_num == 0 or batch_size == 0 or req_to_token_index.numel() == 0 or ragged_mem_index.numel() == 0:
        ks = torch.zeros((q_token_num,), dtype=torch.int32, device=b_seq_len.device)
        ke = torch.zeros((q_token_num,), dtype=torch.int32, device=b_seq_len.device)
        lengths = torch.zeros((q_token_num,), dtype=torch.int32, device=b_seq_len.device)
        return ks, ke, lengths
    assert q_token_num >= batch_size, f"q_token_num ({q_token_num}) must be >= batch_size ({batch_size})"

    ks = torch.zeros((q_token_num,), dtype=torch.int32, device=b_seq_len.device)
    ke = torch.zeros((q_token_num,), dtype=torch.int32, device=b_seq_len.device)
    lengths = torch.zeros((q_token_num,), dtype=torch.int32, device=b_seq_len.device)
    b_same_req_mark = gen_same_req_mark(b_req_idx, hold_req_idx=hold_req_idx)

    _gen_nsa_ks_ke[(batch_size,)](
        b_seq_len=b_seq_len,
        b_seq_len_stride=b_seq_len.stride(0),
        b_req_idx=b_req_idx,
        b_req_idx_stride=b_req_idx.stride(0),
        b_q_seq_len=b_q_seq_len,
        b_q_seq_len_stride=b_q_seq_len.stride(0),
        b_same_req_mark=b_same_req_mark,
        ks=ks,
        ke=ke,
        lengths=lengths,
        q_token_num=q_token_num,
        req_to_token_index=req_to_token_index,
        strided_req_to_token_index_b=req_to_token_index.stride(0),
        strided_req_to_token_index_s=req_to_token_index.stride(1),
        max_req_num=req_to_token_index.shape[0],
        max_seq_cap=req_to_token_index.shape[1],
        ragged_mem_index=ragged_mem_index,
        ragged_mem_index_stride=ragged_mem_index.stride(0),
        ragged_mem_len=ragged_mem_index.shape[0],
        BLOCK_REQ=triton.next_power_of_2(batch_size),
        BLOCK_SEQ_SPLIT=256,
    )
    return ks, ke, lengths


@triton.jit
def _gen_same_req_mark(
    b_req_idx,
    b_req_idx_stride,
    b_same_req_mark,
    hold_req_idx,
    BLOCK_SIZE: tl.constexpr,
):
    cur_index = tl.program_id(0).to(tl.int64)
    stride = tl.cast(b_req_idx_stride, tl.int64)
    cur_req_idx = tl.load(b_req_idx + cur_index * stride)
    # hold req idx 可能重复，但是单独成组。
    if cur_req_idx == hold_req_idx:
        tl.store(b_same_req_mark + cur_index, 1)
        return

    off = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    n_progs = tl.num_programs(0)
    pre_req_idxs = tl.load(b_req_idx + off * stride, (off < cur_index) & (off < n_progs), other=-1)
    after_req_idxs = tl.load(b_req_idx + off * stride, (off > cur_index) & (off < n_progs), other=-1)

    pre_idx_count = tl.sum(pre_req_idxs == cur_req_idx)
    after_idx_count = tl.sum(after_req_idxs == cur_req_idx)

    has_mark = tl.where(after_idx_count == 0, 1, 0)
    for _ in range(has_mark):
        tl.store(b_same_req_mark + cur_index, pre_idx_count + 1)
    return


@torch.no_grad()
def gen_same_req_mark(b_req_idx: torch.Tensor, hold_req_idx: int = -1):
    """
    b_req_idx: torch.Tensor
    hold_req_idx: int default is -1, hold_req_idx is used to pad batch size to cuda graph batch size,
    so need special handle.
    out: torch.Tensor

    demo:
    b_req_idx = [1, 1, 2, 3, 3, 3]
    out = [0, 2, 1, 0, 0, 3]
    """
    assert b_req_idx.ndim == 1, f"b_req_idx must be 1D, got shape {tuple(b_req_idx.shape)}"
    batch_size = b_req_idx.shape[0]
    b_same_req_mark = torch.zeros((batch_size,), dtype=torch.int32, device=b_req_idx.device)
    if batch_size == 0:
        return b_same_req_mark
    _gen_same_req_mark[(batch_size,)](
        b_req_idx=b_req_idx,
        b_req_idx_stride=b_req_idx.stride(0),
        b_same_req_mark=b_same_req_mark,
        hold_req_idx=hold_req_idx,
        BLOCK_SIZE=triton.next_power_of_2(batch_size),
    )
    return b_same_req_mark
