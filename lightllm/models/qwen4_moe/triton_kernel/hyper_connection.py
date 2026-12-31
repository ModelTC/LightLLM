import torch
import triton
import triton.language as tl

from lightllm.utils.device_utils import is_hopper


@triton.jit
def _injection_gate(
    normalized_ptr,
    inject_weight_ptr,
    gates_ptr,
    token_row,
    stream_idx,
    RESIDUAL_WIDTH: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_RESIDUAL: tl.constexpr,
):
    col = tl.arange(0, BLOCK_RESIDUAL)
    x = tl.load(normalized_ptr + token_row * RESIDUAL_WIDTH + col, col < RESIDUAL_WIDTH, other=0).to(tl.float32)
    weight = tl.load(inject_weight_ptr + stream_idx * RESIDUAL_WIDTH + col, col < RESIDUAL_WIDTH, other=0).to(
        tl.float32
    )

    logits = tl.sum(x * weight, 0).to(normalized_ptr.dtype.element_ty).to(tl.float32)
    scaled = (logits / NUM_STREAMS).to(normalized_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.sigmoid(scaled).to(normalized_ptr.dtype.element_ty).to(tl.float32)
    tl.store(gates_ptr + token_row * NUM_STREAMS + stream_idx, 2 * gate)


@triton.jit
def _compute_injection_gates_kernel(
    normalized_ptr,
    inject_weight_ptr,
    gates_ptr,
    RESIDUAL_WIDTH: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_RESIDUAL: tl.constexpr,
):
    _injection_gate(
        normalized_ptr,
        inject_weight_ptr,
        gates_ptr,
        tl.program_id(0),
        tl.program_id(1),
        RESIDUAL_WIDTH,
        NUM_STREAMS,
        BLOCK_RESIDUAL,
    )


@triton.jit
def _inject_and_norm_kernel(
    residual_ptr,
    update_ptr,
    gates_ptr,
    norm_weight_ptr,
    combined_ptr,
    normalized_ptr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    RMS_NORM_EPS: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK_HIDDEN)
    offset = row * NUM_STREAMS * HIDDEN_SIZE + branch * HIDDEN_SIZE + col
    update = tl.load(update_ptr + row * HIDDEN_SIZE + col, col < HIDDEN_SIZE, other=0).to(tl.float32)
    gate = tl.load(gates_ptr + row * NUM_STREAMS + branch).to(tl.float32)
    residual = tl.load(residual_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)
    injection = (update * gate).to(residual_ptr.dtype.element_ty).to(tl.float32)
    combined = (residual + injection).to(residual_ptr.dtype.element_ty)
    tl.store(combined_ptr + offset, combined, col < HIDDEN_SIZE)
    combined = tl.where(col < HIDDEN_SIZE, combined.to(tl.float32), 0.0)
    weight = tl.load(norm_weight_ptr + branch * HIDDEN_SIZE + col, col < HIDDEN_SIZE, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(combined * combined, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
    tl.store(normalized_ptr + offset, (combined * inv) * (1.0 + weight), col < HIDDEN_SIZE)


def inject_and_norm(residual, update, gates, weight, branches, eps):
    output = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    hidden_size = update.shape[-1]
    num_tokens = update.numel() // hidden_size
    _inject_and_norm_kernel[(num_tokens, branches)](
        residual,
        update,
        gates,
        weight,
        output,
        normalized,
        hidden_size,
        branches,
        eps,
        triton.next_power_of_2(hidden_size),
        enable_fp_fusion=False,
    )
    return output, normalized


def injection_gates(normalized: torch.Tensor, weight: torch.Tensor, branches: int) -> torch.Tensor:
    output = torch.empty((*normalized.shape[:-1], branches), dtype=normalized.dtype, device=normalized.device)
    residual_width = normalized.shape[-1]
    num_tokens = normalized.numel() // residual_width
    block = triton.next_power_of_2(residual_width)
    _compute_injection_gates_kernel[(num_tokens, branches)](
        normalized,
        weight,
        output,
        residual_width,
        branches,
        block,
        num_warps=8 if block >= 8192 else 4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _activate_low_rank(value, OUTPUT_DTYPE: tl.constexpr, NUM_STREAMS: tl.constexpr):
    value = value.to(OUTPUT_DTYPE).to(tl.float32)
    value = (value / NUM_STREAMS).to(OUTPUT_DTYPE).to(tl.float32)
    return value * tl.sigmoid(value)


@triton.jit
def _project_down_tile(
    normalized_ptr,
    down_weight_ptr,
    partial_ptr,
    num_tokens,
    row_tile,
    col_tile,
    split,
    LOW_RANK_DIM: tl.constexpr,
    RESIDUAL_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    rows = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    split_width = tl.cdiv(RESIDUAL_WIDTH, BLOCK_K * SPLIT_K) * BLOCK_K
    channels = split * split_width + tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for _ in range(tl.cdiv(RESIDUAL_WIDTH, BLOCK_K * SPLIT_K)):
        x = tl.load(
            normalized_ptr + rows[:, None] * RESIDUAL_WIDTH + channels[None, :],
            (rows[:, None] < num_tokens) & (channels[None, :] < RESIDUAL_WIDTH),
            other=0,
        )
        weight = tl.load(
            down_weight_ptr + cols[None, :] * RESIDUAL_WIDTH + channels[:, None],
            (cols[None, :] < LOW_RANK_DIM) & (channels[:, None] < RESIDUAL_WIDTH),
            other=0,
        )
        acc = tl.dot(x, weight, acc, input_precision="ieee")
        channels += BLOCK_K
    valid = (rows[:, None] < num_tokens) & (cols[None, :] < LOW_RANK_DIM)
    tl.store(partial_ptr + (split * num_tokens + rows[:, None]) * LOW_RANK_DIM + cols[None, :], acc, valid)


@triton.jit(do_not_specialize=["num_tokens"])
def _project_down_kernel(
    normalized_ptr,
    down_weight_ptr,
    partial_ptr,
    num_tokens,
    LOW_RANK_DIM: tl.constexpr,
    RESIDUAL_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    _project_down_tile(
        normalized_ptr,
        down_weight_ptr,
        partial_ptr,
        num_tokens,
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
        LOW_RANK_DIM,
        RESIDUAL_WIDTH,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        SPLIT_K,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _project_down_with_gates_kernel(
    normalized_ptr,
    down_weight_ptr,
    partial_ptr,
    num_tokens,
    LOW_RANK_DIM: tl.constexpr,
    RESIDUAL_WIDTH: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    inject_weight_ptr,
    gates_ptr,
    BLOCK_RESIDUAL: tl.constexpr,
):
    block = tl.program_id(0)
    col_tiles: tl.constexpr = tl.cdiv(LOW_RANK_DIM, BLOCK_N)
    down_blocks = tl.cdiv(num_tokens, BLOCK_M) * col_tiles * SPLIT_K
    if block >= down_blocks:
        gate_block = block - down_blocks
        _injection_gate(
            normalized_ptr,
            inject_weight_ptr,
            gates_ptr,
            gate_block // NUM_STREAMS,
            gate_block % NUM_STREAMS,
            RESIDUAL_WIDTH,
            NUM_STREAMS,
            BLOCK_RESIDUAL,
        )
    else:
        tile = block // SPLIT_K
        _project_down_tile(
            normalized_ptr,
            down_weight_ptr,
            partial_ptr,
            num_tokens,
            tile // col_tiles,
            tile % col_tiles,
            block % SPLIT_K,
            LOW_RANK_DIM,
            RESIDUAL_WIDTH,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            SPLIT_K,
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _merge_down_splits_kernel(
    partial_ptr,
    low_rank_ptr,
    num_tokens,
    LOW_RANK_DIM: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.arange(0, SPLIT_K)
    value = tl.load(
        partial_ptr + (split[:, None] * num_tokens + row) * LOW_RANK_DIM + col[None, :],
        col[None, :] < LOW_RANK_DIM,
        other=0,
    )
    tl.store(
        low_rank_ptr + row * LOW_RANK_DIM + col,
        _activate_low_rank(tl.sum(value, 0), low_rank_ptr.dtype.element_ty, NUM_STREAMS),
        col < LOW_RANK_DIM,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _project_up_and_mix_kernel(
    low_rank_ptr,
    up_weight_ptr,
    normalized_ptr,
    mixed_ptr,
    num_tokens,
    HIDDEN_SIZE: tl.constexpr,
    LOW_RANK_DIM: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_STREAMS * BLOCK_HIDDEN)
    branch = n // BLOCK_HIDDEN
    col = tl.program_id(1) * BLOCK_HIDDEN + n % BLOCK_HIDDEN
    weight_row = branch * HIDDEN_SIZE + col
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_STREAMS * BLOCK_HIDDEN), 0, tl.float32)
    for _ in range(tl.cdiv(LOW_RANK_DIM, BLOCK_K)):
        x = tl.load(
            low_rank_ptr + row[:, None] * LOW_RANK_DIM + k[None, :],
            (row[:, None] < num_tokens) & (k[None, :] < LOW_RANK_DIM),
            other=0,
        )
        w = tl.load(
            up_weight_ptr + weight_row[None, :] * LOW_RANK_DIM + k[:, None],
            (branch[None, :] < NUM_STREAMS) & (col[None, :] < HIDDEN_SIZE) & (k[:, None] < LOW_RANK_DIM),
            other=0,
        )
        acc = tl.dot(x, w, acc, input_precision="ieee")
        k += BLOCK_K
    logits = acc.to(low_rank_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.sigmoid(logits).to(low_rank_ptr.dtype.element_ty).to(tl.float32)
    normalized = tl.load(
        normalized_ptr + row[:, None] * (NUM_STREAMS * HIDDEN_SIZE) + weight_row[None, :],
        (row[:, None] < num_tokens) & (branch[None, :] < NUM_STREAMS) & (col[None, :] < HIDDEN_SIZE),
        other=0,
    ).to(tl.float32)
    products = (normalized * gate).to(low_rank_ptr.dtype.element_ty).to(tl.float32)
    mixed = tl.sum(products.reshape(BLOCK_M, BLOCK_STREAMS, BLOCK_HIDDEN), 1) / NUM_STREAMS
    out_col = tl.program_id(1) * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    tl.store(
        mixed_ptr + row[:, None] * HIDDEN_SIZE + out_col[None, :],
        mixed,
        (row[:, None] < num_tokens) & (out_col[None, :] < HIDDEN_SIZE),
    )


def _select_block_m(num_tokens: int) -> int:
    if num_tokens <= 16:
        return 16
    if num_tokens <= 64:
        return 32
    return 64 if num_tokens < 128 else 128


def _project_low_rank(normalized, down_weight, branches, inject_weight):
    num_tokens, residual_width = normalized.shape
    low_rank_dim = down_weight.shape[0]
    low_rank = normalized.new_empty((num_tokens, low_rank_dim))
    splits = 16
    partial = normalized.new_empty((splits, num_tokens, low_rank_dim), dtype=torch.float32)
    block_m = _select_block_m(num_tokens)
    row_tiles, col_tiles = triton.cdiv(num_tokens, block_m), triton.cdiv(low_rank_dim, 64)
    args = (normalized, down_weight, partial, num_tokens, low_rank_dim, residual_width)
    tile_args = (block_m, 64, 64, splits)
    gates = None
    if inject_weight is not None and num_tokens <= 64:
        gates = normalized.new_empty((num_tokens, branches))
        _project_down_with_gates_kernel[(row_tiles * col_tiles * splits + num_tokens * branches,)](
            *args,
            branches,
            *tile_args,
            inject_weight,
            gates,
            triton.next_power_of_2(residual_width),
            num_warps=8,
            enable_fp_fusion=False,
        )
    else:
        _project_down_kernel[(row_tiles, col_tiles, splits)](
            *args, *tile_args, num_warps=8 if block_m == 128 else 4, enable_fp_fusion=False
        )
    _merge_down_splits_kernel[(num_tokens, triton.cdiv(low_rank_dim, 128))](
        partial,
        low_rank,
        num_tokens,
        low_rank_dim,
        branches,
        splits,
        128,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return low_rank, gates


def _up_project_and_mix(normalized, low_rank, up_weight, branches):
    num_tokens, low_rank_dim = low_rank.shape
    hidden_size = normalized.shape[1] // branches
    mixed = normalized.new_empty((num_tokens, hidden_size))
    block_m = _select_block_m(num_tokens)
    # Use 128 independent tiles instead of 64 for a single decode window on Hopper.
    block_hidden = 32
    if (
        num_tokens <= 8
        and (branches, hidden_size, low_rank_dim) == (4, 2048, 256)
        and normalized.dtype == torch.bfloat16
        and is_hopper()
    ):
        block_hidden = 16
    _project_up_and_mix_kernel[(triton.cdiv(num_tokens, block_m), triton.cdiv(hidden_size, block_hidden))](
        low_rank_ptr=low_rank,
        up_weight_ptr=up_weight,
        normalized_ptr=normalized,
        mixed_ptr=mixed,
        num_tokens=num_tokens,
        HIDDEN_SIZE=hidden_size,
        LOW_RANK_DIM=low_rank_dim,
        NUM_STREAMS=branches,
        BLOCK_STREAMS=triton.next_power_of_2(branches),
        BLOCK_M=block_m,
        BLOCK_HIDDEN=block_hidden,
        BLOCK_K=64,
        num_warps=8 if block_m == 128 else 4,
        enable_fp_fusion=False,
    )
    return mixed


def project_and_mix(
    normalized: torch.Tensor, down_weight: torch.Tensor, up_weight: torch.Tensor, branches: int, inject_weight=None
):
    rows = normalized.reshape(-1, normalized.shape[-1])
    low_rank, gates = _project_low_rank(rows, down_weight, branches, inject_weight)
    mixed = _up_project_and_mix(rows, low_rank, up_weight, branches)
    mixed = mixed.view(*normalized.shape[:-1], mixed.shape[-1])
    if inject_weight is None:
        return mixed
    if gates is None:
        gates = injection_gates(rows, inject_weight, branches)
    return mixed, gates.view(*normalized.shape[:-1], branches)
