import torch
import triton
import triton.language as tl

_PACK_MIN_TOKENS = 1024
_PACK_MAX_ELEMS_PER_TOKEN = 512


@triton.jit
def _fwd_kernel_destindex_copy_kv_split(
    KV,
    DestLoc,
    OutK,
    OutV,
    stride_kv_bs,
    stride_kv_h,
    stride_kv_d,
    stride_index,
    stride_k_bs,
    stride_k_h,
    stride_k_d,
    stride_v_bs,
    stride_v_h,
    stride_v_d,
    HEAD_NUM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    token = tl.program_id(0)
    heads = tl.arange(0, BLOCK_HEAD)[:, None]
    dims = (tl.arange(0, BLOCK_DMODEL) % HEAD_DIM)[None, :]
    mask = heads < HEAD_NUM
    dest = tl.load(DestLoc + token * stride_index).to(tl.int64)
    source = KV + token * stride_kv_bs + heads * stride_kv_h + dims * stride_kv_d
    k = tl.load(source, mask=mask, other=0)
    v = tl.load(source + HEAD_NUM * stride_kv_h, mask=mask, other=0)
    tl.store(OutK + dest * stride_k_bs + heads * stride_k_h + dims * stride_k_d, k, mask=mask)
    tl.store(OutV + dest * stride_v_bs + heads * stride_v_h + dims * stride_v_d, v, mask=mask)


@triton.jit
def _fwd_kernel_destindex_copy_kv_split_batched(
    KV,
    DestLoc,
    OutK,
    OutV,
    stride_kv_bs,
    stride_kv_h,
    stride_kv_d,
    stride_index,
    stride_k_bs,
    stride_k_h,
    stride_k_d,
    stride_v_bs,
    stride_v_h,
    stride_v_d,
    num_tokens,
    HEAD_NUM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tokens = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    t_mask = tokens < num_tokens
    dests = tl.load(DestLoc + tokens * stride_index, mask=t_mask, other=0).to(tl.int64)

    heads = tl.arange(0, BLOCK_HEAD)
    dims = tl.arange(0, BLOCK_DMODEL)
    mask = t_mask[:, None, None] & (heads[None, :, None] < HEAD_NUM) & (dims[None, None, :] < HEAD_DIM)

    src_base = (
        KV
        + tokens[:, None, None] * stride_kv_bs
        + heads[None, :, None] * stride_kv_h
        + dims[None, None, :] * stride_kv_d
    )
    k = tl.load(src_base, mask=mask, other=0)
    v = tl.load(src_base + HEAD_NUM * stride_kv_h, mask=mask, other=0)

    out_k_ptrs = (
        OutK
        + dests[:, None, None] * stride_k_bs
        + heads[None, :, None] * stride_k_h
        + dims[None, None, :] * stride_k_d
    )
    out_v_ptrs = (
        OutV
        + dests[:, None, None] * stride_v_bs
        + heads[None, :, None] * stride_v_h
        + dims[None, None, :] * stride_v_d
    )
    tl.store(out_k_ptrs, k, mask=mask)
    tl.store(out_v_ptrs, v, mask=mask)


@torch.no_grad()
def destindex_copy_kv_split(KV, DestLoc, OutK, OutV):
    head_num, head_dim = OutK.shape[1:]
    assert OutK.shape == OutV.shape
    num_tokens = DestLoc.numel()
    assert KV.shape == (num_tokens, 2 * head_num, head_dim)
    if not num_tokens:
        return
    block_head = triton.next_power_of_2(head_num)
    block_dmodel = triton.next_power_of_2(head_dim)
    elems_per_token = block_head * block_dmodel
    if num_tokens >= _PACK_MIN_TOKENS and elems_per_token <= _PACK_MAX_ELEMS_PER_TOKEN:
        block_tokens = max(2, 1024 // elems_per_token)
        _fwd_kernel_destindex_copy_kv_split_batched[(triton.cdiv(num_tokens, block_tokens),)](
            KV,
            DestLoc,
            OutK,
            OutV,
            *KV.stride(),
            DestLoc.stride(0),
            *OutK.stride(),
            *OutV.stride(),
            num_tokens,
            HEAD_NUM=head_num,
            HEAD_DIM=head_dim,
            BLOCK_TOKENS=block_tokens,
            BLOCK_HEAD=block_head,
            BLOCK_DMODEL=block_dmodel,
            num_warps=4,
            num_stages=1,
        )
        return
    _fwd_kernel_destindex_copy_kv_split[(num_tokens,)](
        KV,
        DestLoc,
        OutK,
        OutV,
        *KV.stride(),
        DestLoc.stride(0),
        *OutK.stride(),
        *OutV.stride(),
        HEAD_NUM=head_num,
        HEAD_DIM=head_dim,
        BLOCK_HEAD=block_head,
        BLOCK_DMODEL=block_dmodel,
        num_warps=1,
        num_stages=1,
    )


@triton.jit
def _fwd_kernel_destindex_copy_kv(
    K,
    Dest_loc,
    Out,
    stride_k_bs,
    stride_k_h,
    stride_k_d,
    stride_o_bs,
    stride_o_h,
    stride_o_d,
    head_num,
    head_dim,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
):
    cur_index = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_HEAD)
    offs_d = (tl.arange(0, BLOCK_DMODEL)) % head_dim

    dest_index = tl.load(Dest_loc + cur_index).to(tl.int64)

    k_ptrs = K + cur_index * stride_k_bs + stride_k_h * offs_h[:, None] + stride_k_d * offs_d[None, :]
    o_ptrs = Out + dest_index * stride_o_bs + stride_o_h * offs_h[:, None] + stride_o_d * offs_d[None, :]

    k = tl.load(k_ptrs, mask=offs_h[:, None] < head_num, other=0.0)
    tl.store(o_ptrs, k, mask=offs_h[:, None] < head_num)


@triton.jit
def _fwd_kernel_destindex_copy_kv_batched(
    K,
    Dest_loc,
    Out,
    stride_k_bs,
    stride_k_h,
    stride_k_d,
    stride_index,
    stride_o_bs,
    stride_o_h,
    stride_o_d,
    seq_len,
    HEAD_NUM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tokens = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    t_mask = tokens < seq_len
    dests = tl.load(Dest_loc + tokens * stride_index, mask=t_mask, other=0).to(tl.int64)

    heads = tl.arange(0, BLOCK_HEAD)
    dims = tl.arange(0, BLOCK_DMODEL)
    mask = t_mask[:, None, None] & (heads[None, :, None] < HEAD_NUM) & (dims[None, None, :] < HEAD_DIM)

    k_ptrs = (
        K
        + tokens[:, None, None] * stride_k_bs
        + heads[None, :, None] * stride_k_h
        + dims[None, None, :] * stride_k_d
    )
    o_ptrs = (
        Out
        + dests[:, None, None] * stride_o_bs
        + heads[None, :, None] * stride_o_h
        + dims[None, None, :] * stride_o_d
    )
    k = tl.load(k_ptrs, mask=mask, other=0.0)
    tl.store(o_ptrs, k, mask=mask)


@torch.no_grad()
def destindex_copy_kv(K, DestLoc, Out):
    seq_len = DestLoc.shape[0]
    if seq_len == 0:
        return
    head_num = K.shape[1]
    head_dim = K.shape[2]
    assert K.shape[1] == Out.shape[1] and K.shape[2] == Out.shape[2]
    block_head = triton.next_power_of_2(head_num)
    block_dmodel = triton.next_power_of_2(head_dim)
    elems_per_token = block_head * block_dmodel
    if seq_len >= _PACK_MIN_TOKENS and elems_per_token <= _PACK_MAX_ELEMS_PER_TOKEN:
        block_tokens = max(2, 2048 // elems_per_token)
        _fwd_kernel_destindex_copy_kv_batched[(triton.cdiv(seq_len, block_tokens),)](
            K,
            DestLoc,
            Out,
            K.stride(0),
            K.stride(1),
            K.stride(2),
            DestLoc.stride(0),
            Out.stride(0),
            Out.stride(1),
            Out.stride(2),
            seq_len,
            HEAD_NUM=head_num,
            HEAD_DIM=head_dim,
            BLOCK_TOKENS=block_tokens,
            BLOCK_HEAD=block_head,
            BLOCK_DMODEL=block_dmodel,
            num_warps=4,
            num_stages=1,
        )
        return

    grid = (seq_len,)
    num_warps = 1
    _fwd_kernel_destindex_copy_kv[grid](
        K,
        DestLoc,
        Out,
        K.stride(0),
        K.stride(1),
        K.stride(2),
        Out.stride(0),
        Out.stride(1),
        Out.stride(2),
        head_num,
        head_dim,
        BLOCK_DMODEL=block_dmodel,
        BLOCK_HEAD=block_head,
        num_warps=num_warps,
        num_stages=1,
    )
    return
