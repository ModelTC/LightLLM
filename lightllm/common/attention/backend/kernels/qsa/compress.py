import torch
import triton
import triton.language as tl


def pool_with_ring(
    raw_keys: torch.Tensor,
    indexer_tail: torch.Tensor,
    pooled_keys: torch.Tensor,
    pool_slot_stride: int,
    key_norm_weight: torch.Tensor,
    compress_ratio: int,
    eps: float,
    position_cos: torch.Tensor,
    position_sin: torch.Tensor,
    mem_index: torch.Tensor,
    q_req_idx: torch.Tensor,
    q_kv_seq_len: torch.Tensor,
    b1_cu_q_seq_len: torch.Tensor,
    active_req_idx: torch.Tensor,
    active_kv_seq_len: torch.Tensor,
) -> None:
    """Pool indexer keys per compress window and update the per-request ring tail."""
    head_dim = raw_keys.shape[1]
    tail_size = indexer_tail.shape[1]
    tail_width = indexer_tail.shape[2]
    rotary_dim = (tail_width - head_dim) // 2
    cos_width = position_cos.shape[1]
    assert rotary_dim == 0 or cos_width in (rotary_dim, rotary_dim // 2)
    _pool_ring[(raw_keys.shape[0],)](
        raw_keys_ptr=raw_keys,
        cos_ptr=position_cos,
        sin_ptr=position_sin,
        indexer_tail_ptr=indexer_tail,
        mem_index_ptr=mem_index,
        q_req_idx_ptr=q_req_idx,
        q_kv_seq_len_ptr=q_kv_seq_len,
        key_norm_weight_ptr=key_norm_weight,
        pooled_keys_ptr=pooled_keys,
        KV_SLOTS_PER_POOL_ROW=pool_slot_stride,
        MEM_INDEX_STRIDE=mem_index.stride(0),
        RAW_KEY_STRIDE=raw_keys.stride(0),
        COS_ROW_STRIDE=position_cos.stride(0),
        COS_WIDTH=max(1, cos_width),
        TAIL_SIZE=tail_size,
        TAIL_WIDTH=tail_width,
        INDEX_HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        COMPRESS_RATIO=compress_ratio,
        RMS_NORM_EPS=eps,
        BLOCK_HEAD_DIM=triton.next_power_of_2(head_dim),
        BLOCK_POOL_TOKENS=triton.next_power_of_2(compress_ratio),
        enable_fp_fusion=False,
    )
    _store_ring[(active_req_idx.numel(), tail_size)](
        raw_keys_ptr=raw_keys,
        cos_ptr=position_cos,
        sin_ptr=position_sin,
        indexer_tail_ptr=indexer_tail,
        b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
        active_req_idx_ptr=active_req_idx,
        active_kv_seq_len_ptr=active_kv_seq_len,
        RAW_KEY_STRIDE=raw_keys.stride(0),
        COS_ROW_STRIDE=position_cos.stride(0),
        COS_WIDTH=max(1, cos_width),
        TAIL_SIZE=tail_size,
        TAIL_WIDTH=tail_width,
        INDEX_HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        BLOCK_TAIL_WIDTH=triton.next_power_of_2(tail_width),
    )


@triton.jit
def _pool_ring(
    raw_keys_ptr,
    cos_ptr,
    sin_ptr,
    indexer_tail_ptr,
    mem_index_ptr,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    key_norm_weight_ptr,
    pooled_keys_ptr,
    KV_SLOTS_PER_POOL_ROW: tl.constexpr,
    MEM_INDEX_STRIDE: tl.constexpr,
    RAW_KEY_STRIDE: tl.constexpr,
    COS_ROW_STRIDE: tl.constexpr,
    COS_WIDTH: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    TAIL_WIDTH: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    RMS_NORM_EPS: tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr,
    BLOCK_POOL_TOKENS: tl.constexpr,
):
    token = tl.program_id(0)
    request = tl.load(q_req_idx_ptr + token).to(tl.int64)
    visible = tl.load(q_kv_seq_len_ptr + token)
    if (visible > 0) & (visible % COMPRESS_RATIO == 0):
        block = visible // COMPRESS_RATIO - 1
        position = block * COMPRESS_RATIO + tl.arange(0, BLOCK_POOL_TOKENS)
        col = tl.arange(0, BLOCK_HEAD_DIM)
        source = token - COMPRESS_RATIO + 1 + tl.arange(0, BLOCK_POOL_TOKENS)
        source_mask = (source >= 0) & (tl.arange(0, BLOCK_POOL_TOKENS) < COMPRESS_RATIO)
        source_request = tl.load(q_req_idx_ptr + source, source_mask, other=-1)
        source_visible = tl.load(q_kv_seq_len_ptr + source, source_mask, other=0)
        current = (source >= 0) & (source_request == request) & (source_visible == position + 1)
        values = tl.load(
            raw_keys_ptr + source[:, None].to(tl.int64) * RAW_KEY_STRIDE + col[None, :],
            current[:, None]
            & (tl.arange(0, BLOCK_POOL_TOKENS)[:, None] < COMPRESS_RATIO)
            & (col[None, :] < INDEX_HEAD_DIM),
            other=0,
        ).to(tl.float32)
        previous = tl.load(
            indexer_tail_ptr + (request * TAIL_SIZE + position[:, None] % TAIL_SIZE) * TAIL_WIDTH + col[None, :],
            ~current[:, None]
            & (tl.arange(0, BLOCK_POOL_TOKENS)[:, None] < COMPRESS_RATIO)
            & (col[None, :] < INDEX_HEAD_DIM),
            other=0,
        ).to(tl.float32)
        pooled = (tl.sum(values + previous, 0) / COMPRESS_RATIO).to(raw_keys_ptr.dtype.element_ty).to(tl.float32)
        inv = tl.rsqrt(tl.sum(pooled * pooled, 0) / INDEX_HEAD_DIM + RMS_NORM_EPS)
        weight = tl.load(key_norm_weight_ptr + col, col < INDEX_HEAD_DIM, other=0).to(tl.float32)
        normalized = ((pooled * inv) * (1 + weight)).to(raw_keys_ptr.dtype.element_ty).to(tl.float32)
        if ROTARY_DIM > 0:
            first_position = block * COMPRESS_RATIO
            current_row = (token - COMPRESS_RATIO + 1).to(tl.int64)
            first_request = tl.load(q_req_idx_ptr + current_row, current_row >= 0, other=-1)
            first_visible = tl.load(q_kv_seq_len_ptr + current_row, current_row >= 0, other=0)
            first_current = (current_row >= 0) & (first_request == request) & (first_visible == first_position + 1)
            ring_row = (request * TAIL_SIZE + first_position % TAIL_SIZE) * TAIL_WIDTH
            cos_col = tl.where(col < ROTARY_DIM, col, 0) % COS_WIDTH
            cos = tl.load(
                cos_ptr + current_row * COS_ROW_STRIDE + cos_col, first_current & (col < ROTARY_DIM), other=0
            ).to(tl.float32)
            sin = tl.load(
                sin_ptr + current_row * COS_ROW_STRIDE + cos_col, first_current & (col < ROTARY_DIM), other=0
            ).to(tl.float32)
            cos += tl.load(
                indexer_tail_ptr + ring_row + INDEX_HEAD_DIM + col, ~first_current & (col < ROTARY_DIM), other=0
            ).to(tl.float32)
            sin += tl.load(
                indexer_tail_ptr + ring_row + INDEX_HEAD_DIM + ROTARY_DIM + col,
                ~first_current & (col < ROTARY_DIM),
                other=0,
            ).to(tl.float32)
            partner = tl.where(col < ROTARY_DIM // 2, col + ROTARY_DIM // 2, col - ROTARY_DIM // 2)
            partner = tl.minimum(tl.maximum(partner, 0), BLOCK_HEAD_DIM - 1)
            other = tl.gather(normalized, partner, 0)
            other = tl.where(col < ROTARY_DIM // 2, -other, other)
            left = (normalized * cos).to(raw_keys_ptr.dtype.element_ty).to(tl.float32)
            right = (other * sin).to(raw_keys_ptr.dtype.element_ty).to(tl.float32)
            normalized = tl.where(col < ROTARY_DIM, left + right, normalized)
        pool_row = tl.load(mem_index_ptr + token * MEM_INDEX_STRIDE).to(tl.int64) // KV_SLOTS_PER_POOL_ROW
        tl.store(
            pooled_keys_ptr + pool_row * INDEX_HEAD_DIM + col,
            normalized.to(raw_keys_ptr.dtype.element_ty),
            col < INDEX_HEAD_DIM,
        )


@triton.jit
def _store_ring(
    raw_keys_ptr,
    cos_ptr,
    sin_ptr,
    indexer_tail_ptr,
    b1_cu_q_seq_len_ptr,
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    RAW_KEY_STRIDE: tl.constexpr,
    COS_ROW_STRIDE: tl.constexpr,
    COS_WIDTH: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    TAIL_WIDTH: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK_TAIL_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(active_req_idx_ptr + row).to(tl.int64)
    start = tl.load(b1_cu_q_seq_len_ptr + row)
    count = tl.load(b1_cu_q_seq_len_ptr + row + 1) - start
    length = tl.load(active_kv_seq_len_ptr + row)
    offset = tl.program_id(1)
    if (request >= 0) & (offset < count):
        source_row = start + count - 1 - offset
        position = length - 1 - offset
        col = tl.arange(0, BLOCK_TAIL_WIDTH)
        raw = tl.load(raw_keys_ptr + source_row.to(tl.int64) * RAW_KEY_STRIDE + col, col < INDEX_HEAD_DIM, other=0)
        if ROTARY_DIM > 0:
            mask_cos = (col >= INDEX_HEAD_DIM) & (col < INDEX_HEAD_DIM + ROTARY_DIM)
            mask_sin = (col >= INDEX_HEAD_DIM + ROTARY_DIM) & (col < INDEX_HEAD_DIM + 2 * ROTARY_DIM)
            cos_col = tl.where(mask_cos, col - INDEX_HEAD_DIM, 0) % COS_WIDTH
            sin_col = tl.where(mask_sin, col - INDEX_HEAD_DIM - ROTARY_DIM, 0) % COS_WIDTH
            cos = tl.load(
                cos_ptr + source_row.to(tl.int64) * COS_ROW_STRIDE + cos_col,
                mask_cos,
                other=0,
            )
            sin = tl.load(
                sin_ptr + source_row.to(tl.int64) * COS_ROW_STRIDE + sin_col,
                mask_sin,
                other=0,
            )
            raw = tl.where(col < INDEX_HEAD_DIM, raw, tl.where(mask_cos, cos, sin))
        tl.store(
            indexer_tail_ptr + (request * TAIL_SIZE + position % TAIL_SIZE) * TAIL_WIDTH + col, raw, col < TAIL_WIDTH
        )
