"""Engram hashing over KV-slot token history, based on DeepSeek's MIT-licensed implementation."""

import torch
import triton
import triton.language as tl


def restore_engram_history(
    history_rows, request_to_kv_slots, token_ids_by_slot, *, token_id_map=None, vocab_size=0, image_token_id=None
):
    history_entries = torch.tensor(history_rows, dtype=torch.int64, device="cpu", pin_memory=True).to(
        token_ids_by_slot.device, non_blocking=True
    )
    num_entries = len(history_rows)
    block_tokens = 128
    _restore_cached_token_history_kernel[(triton.cdiv(num_entries, block_tokens),)](
        history_entries,
        request_to_kv_slots,
        token_id_map,
        token_ids_by_slot,
        num_entries,
        request_to_kv_slots.stride(0),
        vocab_size,
        image_token_id,
        block_tokens,
    )


def compute_engram_row_ids(
    token_ids,
    kv_slots,
    position_ids,
    request_ids,
    request_to_kv_slots,
    token_ids_by_slot,
    hash_multipliers,
    head_bucket_counts,
    head_row_offsets,
    *,
    pad_token_id,
    num_hash_heads,
    token_id_map=None,
    vocab_size=0,
    image_token_id=None,
    positions_are_lengths=False,
    stop_at_eos=False,
):
    num_tokens = token_ids.numel()
    num_layers, num_hash_columns = head_bucket_counts.shape
    # Prefill and MTP can look back at earlier tokens in the same chunk.
    history_block_tokens = 256
    _store_token_history_kernel[(triton.cdiv(num_tokens, history_block_tokens),)](
        token_ids,
        kv_slots,
        position_ids,
        token_id_map,
        token_ids_by_slot,
        num_tokens,
        vocab_size,
        image_token_id,
        positions_are_lengths,
        history_block_tokens,
    )
    # Keep each layer's lookup rows contiguous while exposing [token, layer, head].
    row_ids = torch.empty((num_layers, num_tokens, num_hash_columns), dtype=torch.int64, device=token_ids.device)
    hash_block_tokens = 16
    _compute_engram_embedding_row_ids_kernel[(triton.cdiv(num_tokens, hash_block_tokens), num_layers)](
        position_ids,
        request_ids,
        request_to_kv_slots,
        token_ids_by_slot,
        hash_multipliers,
        head_bucket_counts,
        head_row_offsets,
        row_ids,
        num_tokens,
        request_to_kv_slots.stride(0),
        pad_token_id,
        positions_are_lengths,
        stop_at_eos,
        hash_multipliers.shape[1],
        num_hash_heads,
        hash_block_tokens,
        triton.next_power_of_2(num_hash_heads),
    )
    return row_ids.transpose(0, 1)


@triton.jit
def _map_token_ids(token_ids, valid_rows, token_id_map, VOCAB_SIZE: tl.constexpr, IMAGE_TOKEN_ID: tl.constexpr):
    if token_id_map is not None:
        if IMAGE_TOKEN_ID is not None:
            return tl.load(token_id_map + token_ids, valid_rows & (token_ids < VOCAB_SIZE), IMAGE_TOKEN_ID)
        return tl.load(token_id_map + token_ids, valid_rows, 0)
    if IMAGE_TOKEN_ID is not None:
        return tl.where(token_ids < VOCAB_SIZE, token_ids, IMAGE_TOKEN_ID).to(tl.int64)
    return token_ids.to(tl.int64)


@triton.jit
def _restore_cached_token_history_kernel(
    history_entries,
    req_to_token_indexs_ptr,
    token_id_map,
    token_ids_by_slot,
    num_entries,
    REQ_TO_TOKEN_STRIDE: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    IMAGE_TOKEN_ID: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0) * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    valid_row = row < num_entries
    entry = history_entries + row * 3
    request_slot = tl.load(entry, valid_row, 0)
    position = tl.load(entry + 1, valid_row, 0)
    token_id = tl.load(entry + 2, valid_row, 0)
    kv_slot = tl.load(req_to_token_indexs_ptr + request_slot * REQ_TO_TOKEN_STRIDE + position, valid_row, 0)
    history_token_id = _map_token_ids(token_id, valid_row, token_id_map, VOCAB_SIZE, IMAGE_TOKEN_ID)
    # Requests sharing a cached prefix may restore the same slot and token ID.
    tl.atomic_xchg(token_ids_by_slot + kv_slot, history_token_id, sem="relaxed", mask=valid_row)


@triton.jit
def _store_token_history_kernel(
    input_token_ids,
    mem_index_ptr,
    position_ids,
    token_id_map,
    token_ids_by_slot,
    num_tokens,
    VOCAB_SIZE: tl.constexpr,
    IMAGE_TOKEN_ID: tl.constexpr,
    POSITIONS_ARE_LENGTHS: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    token_row = tl.program_id(0) * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    valid_row = token_row < num_tokens
    if POSITIONS_ARE_LENGTHS:
        # QSA marks padding with a visible length of zero.
        valid_row &= tl.load(position_ids + token_row, valid_row, 0) > 0
    token_id = tl.load(input_token_ids + token_row, valid_row, 0)
    kv_slot = tl.load(mem_index_ptr + token_row, valid_row, 0).to(tl.int64)
    history_token_id = _map_token_ids(token_id, valid_row, token_id_map, VOCAB_SIZE, IMAGE_TOKEN_ID)
    tl.store(token_ids_by_slot + kv_slot, history_token_id, valid_row)


@triton.jit
def _compute_engram_embedding_row_ids_kernel(
    position_ids,
    q_req_idx_ptr,
    req_to_token_indexs_ptr,
    token_ids_by_slot,
    hash_multipliers,
    head_bucket_counts,
    head_row_offsets,
    embedding_row_ids,
    num_tokens,
    REQ_TO_TOKEN_STRIDE: tl.constexpr,
    PAD_TOKEN_ID: tl.constexpr,
    POSITIONS_ARE_LENGTHS: tl.constexpr,
    STOP_AT_EOS: tl.constexpr,
    MAX_NGRAM_SIZE: tl.constexpr,
    NUM_HASH_HEADS: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK_SIZE: tl.constexpr,
):
    token_row = tl.program_id(0) * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    layer_index = tl.program_id(1)
    head_index = tl.arange(0, HEAD_BLOCK_SIZE)
    valid_row = token_row < num_tokens
    valid_head = head_index < NUM_HASH_HEADS
    token_position = tl.load(position_ids + token_row, valid_row, 0)
    if POSITIONS_ARE_LENGTHS:
        token_position -= 1
    request_id = tl.load(q_req_idx_ptr + token_row, valid_row, 0).to(tl.int64)
    pad_remaining_history = tl.full((TOKEN_BLOCK_SIZE,), False, tl.int1)
    rolling_hash = tl.full((TOKEN_BLOCK_SIZE,), 0, tl.int64)
    NUM_HASH_COLUMNS: tl.constexpr = (MAX_NGRAM_SIZE - 1) * NUM_HASH_HEADS
    for lookback_distance in tl.static_range(MAX_NGRAM_SIZE):
        history_position = token_position - lookback_distance
        valid_history = valid_row & (history_position >= 0)
        history_kv_slot = tl.load(
            req_to_token_indexs_ptr + request_id * REQ_TO_TOKEN_STRIDE + history_position, valid_history, 0
        ).to(tl.int64)
        history_token_id = tl.load(token_ids_by_slot + history_kv_slot, valid_history, PAD_TOKEN_ID)
        if STOP_AT_EOS:
            # The current EOS token still uses its preceding context.
            stop = (lookback_distance > 0) & (history_token_id == PAD_TOKEN_ID)
        else:
            stop = history_token_id == -1
        pad_remaining_history |= stop
        token_id = tl.where(pad_remaining_history, PAD_TOKEN_ID, history_token_id)
        multiplier = tl.load(hash_multipliers + layer_index * MAX_NGRAM_SIZE + lookback_distance)
        rolling_hash = rolling_hash ^ (token_id * multiplier)
        if lookback_distance > 0:
            hash_column = (lookback_distance - 1) * NUM_HASH_HEADS + head_index
            head_offset = layer_index * NUM_HASH_COLUMNS + hash_column
            bucket_count = tl.load(head_bucket_counts + head_offset, valid_head, 1)
            row_offset = tl.load(head_row_offsets + head_offset, valid_head, 0)
            remainder = rolling_hash[:, None] % bucket_count[None, :]
            if STOP_AT_EOS:
                # Checkpoint multipliers can yield negative signed hashes.
                remainder = tl.where(remainder < 0, remainder + bucket_count[None, :], remainder)
            row_ids = remainder + row_offset[None, :]
            tl.store(
                embedding_row_ids
                + (layer_index * num_tokens + token_row[:, None]) * NUM_HASH_COLUMNS
                + hash_column[None, :],
                row_ids,
                valid_row[:, None] & valid_head[None, :],
            )
