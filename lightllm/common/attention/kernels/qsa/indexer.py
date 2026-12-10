import torch
import triton
import triton.language as tl


QSA_QUERY_TILE = 4


@triton.jit
def _rotate_query_kernel(
    query_ptr,
    cos_ptr,
    sin_ptr,
    rotated_query_ptr,
    NUM_QUERY_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    COS_WIDTH: tl.constexpr,
    COS_ROW_STRIDE: tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    col = tl.arange(0, BLOCK_HEAD_DIM)
    x = tl.load(query_ptr + (row * NUM_QUERY_HEADS + head) * INDEX_HEAD_DIM + col, col < INDEX_HEAD_DIM, other=0)
    partner = tl.where(col < ROTARY_DIM // 2, col + ROTARY_DIM // 2, col - ROTARY_DIM // 2)
    other = tl.load(
        query_ptr + (row * NUM_QUERY_HEADS + head) * INDEX_HEAD_DIM + partner, col < ROTARY_DIM, other=0
    ).to(tl.float32)
    other = tl.where(col < ROTARY_DIM // 2, -other, other)
    cos_col = tl.where(col < ROTARY_DIM, col, 0) % COS_WIDTH
    cos = tl.load(cos_ptr + row * COS_ROW_STRIDE + cos_col, col < ROTARY_DIM, other=0).to(tl.float32)
    sin = tl.load(sin_ptr + row * COS_ROW_STRIDE + cos_col, col < ROTARY_DIM, other=0).to(tl.float32)
    left = (x.to(tl.float32) * cos).to(query_ptr.dtype.element_ty).to(tl.float32)
    right = (other * sin).to(query_ptr.dtype.element_ty).to(tl.float32)
    x = tl.where(col < ROTARY_DIM, left + right, x.to(tl.float32))
    tl.store(rotated_query_ptr + (row * NUM_QUERY_HEADS + head) * INDEX_HEAD_DIM + col, x, col < INDEX_HEAD_DIM)


@triton.jit(do_not_specialize=["query_start", "num_pool_blocks", "num_queries"])
def _compute_index_scores_kernel(
    query_ptr,
    pooled_keys_ptr,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    req_to_token_indexs_ptr,
    scores_ptr,
    query_start,
    NUM_QUERY_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    num_pool_blocks,
    REQ_TO_TOKEN_STRIDE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr,
    BLOCK_POOLS: tl.constexpr,
    MIN_VISIBLE_POOLS: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    num_queries,
    KV_SLOTS_PER_POOL_ROW: tl.constexpr,
):
    group = tl.program_id(0)
    rows = group * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    valid = rows < num_queries
    requests = tl.load(q_req_idx_ptr + query_start + rows, valid, 0).to(tl.int64)
    lengths = tl.load(q_kv_seq_len_ptr + query_start + rows, valid, 0) // COMPRESS_RATIO
    block = tl.program_id(1) * BLOCK_POOLS + tl.arange(0, BLOCK_POOLS)
    col = tl.arange(0, BLOCK_HEAD_DIM)
    kv_positions = block * COMPRESS_RATIO + COMPRESS_RATIO - 1
    shared_request = tl.min(tl.where(valid, requests, 0x7FFFFFFF)) == tl.max(tl.where(valid, requests, 0))
    if shared_request:
        request = tl.sum(tl.where(tl.arange(0, BLOCK_QUERIES) == 0, requests, 0))
        maximum = tl.max(lengths)
        scores = tl.full((BLOCK_QUERIES, BLOCK_POOLS), -float("inf"), tl.float32)
        if (tl.program_id(1) * BLOCK_POOLS < maximum) & (maximum >= MIN_VISIBLE_POOLS):
            head = tl.arange(0, BLOCK_QUERIES * NUM_QUERY_HEADS)
            query_rows = query_start + group * BLOCK_QUERIES + head // NUM_QUERY_HEADS
            q = tl.load(
                query_ptr
                + (query_rows[:, None].to(tl.int64) * NUM_QUERY_HEADS + (head % NUM_QUERY_HEADS)[:, None])
                * INDEX_HEAD_DIM
                + col[None, :],
                (query_rows[:, None] < query_start + num_queries) & (col[None, :] < INDEX_HEAD_DIM),
                0.0,
            )
            key_rows = tl.load(
                req_to_token_indexs_ptr + request * REQ_TO_TOKEN_STRIDE + kv_positions,
                (block < maximum) & (block < num_pool_blocks),
                0,
            ).to(tl.int64)
            key_rows //= KV_SLOTS_PER_POOL_ROW
            k = tl.load(
                pooled_keys_ptr + key_rows[None, :] * INDEX_HEAD_DIM + col[:, None],
                (block[None, :] < maximum) & (col[:, None] < INDEX_HEAD_DIM),
                0.0,
            )
            logits = tl.dot(q, k, input_precision="ieee")
            scores = tl.sum(tl.maximum(logits, 0).reshape(BLOCK_QUERIES, NUM_QUERY_HEADS, BLOCK_POOLS), 1) * (
                INDEX_HEAD_DIM ** -0.5
            )
            scores = tl.where(block[None, :] < lengths[:, None], scores, -float("inf"))
        tl.store(
            scores_ptr + rows[:, None].to(tl.int64) * num_pool_blocks + block[None, :],
            scores,
            valid[:, None]
            & (block[None, :] < num_pool_blocks)
            & ((MIN_VISIBLE_POOLS == 0) | (lengths[:, None] >= MIN_VISIBLE_POOLS)),
        )
    else:
        # A tile can straddle request boundaries, so these queries have different pooled keys.
        for offset in range(BLOCK_QUERIES):
            row = group * BLOCK_QUERIES + offset
            if row < num_queries:
                query_row = row + query_start
                request = tl.load(q_req_idx_ptr + query_row).to(tl.int64)
                visible = tl.load(q_kv_seq_len_ptr + query_row) // COMPRESS_RATIO

                scores = tl.full((BLOCK_POOLS,), -float("inf"), tl.float32)
                if (tl.program_id(1) * BLOCK_POOLS < visible) & (visible >= MIN_VISIBLE_POOLS):
                    head = tl.arange(0, 16)
                    q = tl.load(
                        query_ptr
                        + (query_row.to(tl.int64) * NUM_QUERY_HEADS + head[:, None]) * INDEX_HEAD_DIM
                        + col[None, :],
                        (head[:, None] < NUM_QUERY_HEADS) & (col[None, :] < INDEX_HEAD_DIM),
                        other=0.0,
                    )
                    key_rows = tl.load(
                        req_to_token_indexs_ptr + request * REQ_TO_TOKEN_STRIDE + kv_positions,
                        (block < visible) & (block < num_pool_blocks),
                        other=0,
                    ).to(tl.int64)
                    key_rows //= KV_SLOTS_PER_POOL_ROW
                    k = tl.load(
                        pooled_keys_ptr + key_rows[None, :] * INDEX_HEAD_DIM + col[:, None],
                        (block[None, :] < visible) & (col[:, None] < INDEX_HEAD_DIM),
                        other=0.0,
                    )
                    logits = tl.dot(q, k, input_precision="ieee")
                    logits = tl.where(head[:, None] < NUM_QUERY_HEADS, tl.maximum(logits, 0), 0)
                    scores = tl.sum(logits, 0) * (INDEX_HEAD_DIM ** -0.5)
                    scores = tl.where(block < visible, scores, -float("inf"))
                tl.store(
                    scores_ptr + row.to(tl.int64) * num_pool_blocks + block,
                    scores,
                    (block < num_pool_blocks) & ((MIN_VISIBLE_POOLS == 0) | (visible >= MIN_VISIBLE_POOLS)),
                )


@triton.jit(do_not_specialize=["query_start"])
def _expand_selected_pools_kernel(
    topk_pool_indices_ptr,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    req_to_token_indexs_ptr,
    topk_mem_indices_ptr,
    query_start,
    NUM_TOPK_POOLS: tl.constexpr,
    POOL_BUDGET: tl.constexpr,
    REQ_TO_TOKEN_STRIDE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MAX_SELECTED_TOKENS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.program_id(0)
    query_row = row + query_start
    request = tl.load(q_req_idx_ptr + query_row).to(tl.int64)
    visible = tl.load(q_kv_seq_len_ptr + query_row)
    complete = visible // COMPRESS_RATIO
    chosen = tl.minimum(complete, POOL_BUDGET)
    col = tl.arange(0, BLOCK_TOKENS)
    rank = col // COMPRESS_RATIO
    block = tl.full((BLOCK_TOKENS,), 0, tl.int64)
    if NUM_TOPK_POOLS > 0:
        block = tl.load(
            topk_pool_indices_ptr + row.to(tl.int64) * NUM_TOPK_POOLS + rank,
            (rank < chosen) & (col < MAX_SELECTED_TOKENS),
            other=0,
        )
    full = col < chosen * COMPRESS_RATIO
    tail_col = col - chosen * COMPRESS_RATIO
    tail = (tail_col >= 0) & (tail_col < visible % COMPRESS_RATIO)
    position = tl.where(full, block * COMPRESS_RATIO + col % COMPRESS_RATIO, complete * COMPRESS_RATIO + tail_col)
    slot = tl.load(
        req_to_token_indexs_ptr + request * REQ_TO_TOKEN_STRIDE + position,
        (col < MAX_SELECTED_TOKENS) & (full | tail),
        other=-1,
    )
    tl.store(topk_mem_indices_ptr + query_row.to(tl.int64) * MAX_SELECTED_TOKENS + col, slot, col < MAX_SELECTED_TOKENS)


def qsa_rotate_query(query, cos, sin, rotary_dim=None):
    tokens, heads, head_dim = query.shape
    cos_width = cos.shape[1]
    effective_rotary_dim = cos_width if rotary_dim is None else rotary_dim
    assert cos_width in (effective_rotary_dim, effective_rotary_dim // 2) or effective_rotary_dim == 0
    output = torch.empty_like(query)
    _rotate_query_kernel[(tokens, heads)](
        query_ptr=query,
        cos_ptr=cos,
        sin_ptr=sin,
        rotated_query_ptr=output,
        NUM_QUERY_HEADS=heads,
        INDEX_HEAD_DIM=head_dim,
        ROTARY_DIM=effective_rotary_dim,
        COS_WIDTH=max(1, cos_width),
        COS_ROW_STRIDE=cos.stride(0),
        BLOCK_HEAD_DIM=triton.next_power_of_2(head_dim),
        enable_fp_fusion=False,
    )
    return output


def qsa_compute_scores(
    query,
    pooled_keys,
    requests,
    visible_lengths,
    indices,
    scores,
    first,
    compress_ratio,
    physical_stride,
    min_visible_pools=0,
):
    count, blocks = scores.shape
    _, heads, head_dim = query.shape
    block_pools = 128
    _compute_index_scores_kernel[(triton.cdiv(count, QSA_QUERY_TILE), triton.cdiv(blocks, block_pools))](
        query_ptr=query,
        pooled_keys_ptr=pooled_keys,
        q_req_idx_ptr=requests,
        q_kv_seq_len_ptr=visible_lengths,
        req_to_token_indexs_ptr=indices,
        scores_ptr=scores,
        query_start=first,
        NUM_QUERY_HEADS=heads,
        INDEX_HEAD_DIM=head_dim,
        num_pool_blocks=blocks,
        REQ_TO_TOKEN_STRIDE=indices.shape[1],
        COMPRESS_RATIO=compress_ratio,
        BLOCK_HEAD_DIM=max(32, triton.next_power_of_2(head_dim)),
        BLOCK_POOLS=block_pools,
        MIN_VISIBLE_POOLS=min_visible_pools,
        BLOCK_QUERIES=QSA_QUERY_TILE,
        num_queries=count,
        KV_SLOTS_PER_POOL_ROW=physical_stride,
        num_warps=4,
    )


def qsa_expand_indices(selected, requests, visible_lengths, indices, output, first, block_budget, compress_ratio):
    count, topk = selected.shape
    width = output.shape[1]
    _expand_selected_pools_kernel[(count,)](
        topk_pool_indices_ptr=selected,
        q_req_idx_ptr=requests,
        q_kv_seq_len_ptr=visible_lengths,
        req_to_token_indexs_ptr=indices,
        topk_mem_indices_ptr=output,
        query_start=first,
        NUM_TOPK_POOLS=topk,
        POOL_BUDGET=block_budget,
        REQ_TO_TOKEN_STRIDE=indices.shape[1],
        COMPRESS_RATIO=compress_ratio,
        MAX_SELECTED_TOKENS=width,
        BLOCK_TOKENS=triton.next_power_of_2(width),
    )
