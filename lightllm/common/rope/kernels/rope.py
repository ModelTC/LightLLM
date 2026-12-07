import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_heads(
    X,
    seq_range,
    head_range,
    seq_mask,
    stride_t,
    stride_h,
    stride_d,
    num_heads,
    cos,
    sin,
    HALF_DIM: tl.constexpr,
    IS_NEOX: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Rotates the first ``2 * HALF_DIM`` channels of a [BLOCK_SEQ, BLOCK_HEAD] tile of heads in place.

    ``cos`` / ``sin`` are float32 [BLOCK_SEQ, 1, BLOCK_HALF]; the rotation runs in float32 and is
    rounded once on store, so the result does not depend on how the compiler contracts the
    multiply-adds.
    """
    row_mask = seq_mask[:, None, None] & (head_range[None, :, None] < num_heads)
    rows = X + seq_range[:, None, None] * stride_t + head_range[None, :, None] * stride_h
    if IS_NEOX:
        # Channel i is paired with channel i + HALF_DIM.
        half_range = tl.arange(0, BLOCK_HALF)
        mask = row_mask & (half_range < HALF_DIM)[None, None, :]
        ptr0 = rows + half_range[None, None, :] * stride_d
        ptr1 = ptr0 + HALF_DIM * stride_d
        x0 = tl.load(ptr0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(ptr1, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr0, (x0 * cos - x1 * sin).to(X.dtype.element_ty), mask=mask)
        tl.store(ptr1, (x0 * sin + x1 * cos).to(X.dtype.element_ty), mask=mask)
    else:
        # GPT-J: channels 2i and 2i + 1 are paired. Load the rotated channels contiguously and split
        # the pairs in registers; strided loads of every other channel do not vectorize.
        rotary_range = tl.arange(0, 2 * BLOCK_HALF)
        mask = row_mask & (rotary_range < 2 * HALF_DIM)[None, None, :]
        ptr = rows + rotary_range[None, None, :] * stride_d
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x, (BLOCK_SEQ, BLOCK_HEAD, BLOCK_HALF, 2)))
        out = tl.join(x0 * cos - x1 * sin, x0 * sin + x1 * cos)
        tl.store(ptr, tl.reshape(out, (BLOCK_SEQ, BLOCK_HEAD, 2 * BLOCK_HALF)).to(X.dtype.element_ty), mask=mask)


@triton.jit
def _rope_kernel(
    Q,
    K,
    Cos,
    Sin,
    Positions,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_cos,
    stride_sin,
    stride_pos,
    num_tokens,
    HEAD_Q,
    HEAD_K,
    HALF_DIM: tl.constexpr,
    IS_NEOX: tl.constexpr,
    HAS_K: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    head_range = tl.program_id(0) * BLOCK_HEAD + tl.arange(0, BLOCK_HEAD)
    seq_range = tl.program_id(1) * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    half_range = tl.arange(0, BLOCK_HALF)
    seq_mask = seq_range < num_tokens

    # Each token reads the table row of its position.
    positions = tl.load(Positions + seq_range * stride_pos, mask=seq_mask, other=0)
    table_mask = seq_mask[:, None, None] & (half_range < HALF_DIM)[None, None, :]
    cos_offs = positions[:, None, None] * stride_cos + half_range[None, None, :]
    sin_offs = positions[:, None, None] * stride_sin + half_range[None, None, :]
    cos = tl.load(Cos + cos_offs, mask=table_mask, other=0.0).to(tl.float32)
    sin = tl.load(Sin + sin_offs, mask=table_mask, other=0.0).to(tl.float32)

    _rotate_heads(
        Q,
        seq_range,
        head_range,
        seq_mask,
        stride_qt,
        stride_qh,
        stride_qd,
        HEAD_Q,
        cos,
        sin,
        HALF_DIM,
        IS_NEOX,
        BLOCK_HEAD,
        BLOCK_SEQ,
        BLOCK_HALF,
    )
    if HAS_K:
        _rotate_heads(
            K,
            seq_range,
            head_range,
            seq_mask,
            stride_kt,
            stride_kh,
            stride_kd,
            HEAD_K,
            cos,
            sin,
            HALF_DIM,
            IS_NEOX,
            BLOCK_HEAD,
            BLOCK_SEQ,
            BLOCK_HALF,
        )
    return


def launch_config(num_tokens: int, num_heads: int, rotary_dim: int, block_seq: int, block_head: int, num_warps: int):
    """Grid and launch arguments of a RoPE kernel tiled ``[block_seq tokens, block_head heads]``.

    ``num_heads`` is the larger of the q and k head counts.
    """
    grid = (triton.cdiv(num_heads, block_head), triton.cdiv(num_tokens, block_seq))
    launch = dict(
        BLOCK_HEAD=block_head,
        BLOCK_SEQ=block_seq,
        BLOCK_HALF=triton.next_power_of_2(rotary_dim // 2),
        num_warps=num_warps,
        num_stages=1,
    )
    return grid, launch


@torch.no_grad()
def rope_fwd(
    q: torch.Tensor,
    k,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
):
    """Rotates the first ``rotary_dim`` channels of every head of ``q`` (and ``k``) in place.

    Args:
        q: ``[T, Hq, head_dim]``; the last dimension must be contiguous enough to address by stride.
        k: ``[T, Hk, head_dim]`` or None.
        cos, sin: ``[rows, rotary_dim // 2]`` tables in the dtype of ``q``.
        positions: integer ``[T]``, the table row of each token.
        rotary_dim: number of rotated channels per head.
        is_neox_style: rotate channel ``i`` with ``i + rotary_dim // 2`` (True) or adjacent pairs.
    """
    num_tokens, head_num_q = q.shape[0], q.shape[1]
    has_k = k is not None
    head_num_k = k.shape[1] if has_k else 0
    half_dim = rotary_dim // 2
    assert rotary_dim <= q.shape[2] and cos.shape[1] == half_dim and sin.shape == cos.shape, (q.shape, cos.shape)
    assert positions.dim() == 1 and positions.shape[0] == num_tokens, (positions.shape, q.shape)
    assert cos.stride(1) == 1 and sin.stride(1) == 1
    if has_k:
        assert k.shape[0] == num_tokens and rotary_dim <= k.shape[2], (k.shape, q.shape)
    if num_tokens == 0:
        return

    # Small batches (decode) are latency bound and use short tiles to spread over more programs.
    num_heads = max(head_num_q, head_num_k)
    if num_tokens <= 16:
        tile = (1, 4, 4)
    elif num_tokens * num_heads <= 8192:
        tile = (4, 4, 8)
    else:
        tile = (16, 4, 8 if rotary_dim >= 128 else 4)
    grid, launch = launch_config(num_tokens, num_heads, rotary_dim, *tile)
    _rope_kernel[grid](
        q,
        k if has_k else q,
        cos,
        sin,
        positions,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0) if has_k else 0,
        k.stride(1) if has_k else 0,
        k.stride(2) if has_k else 0,
        cos.stride(0),
        sin.stride(0),
        positions.stride(0),
        num_tokens,
        head_num_q,
        head_num_k,
        HALF_DIM=half_dim,
        IS_NEOX=is_neox_style,
        HAS_K=has_k,
        **launch,
    )
    return
