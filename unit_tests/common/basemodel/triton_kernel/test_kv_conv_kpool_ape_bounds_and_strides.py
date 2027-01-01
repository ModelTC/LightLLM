import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.causal_conv1d_mtp import causal_conv1d_update
from lightllm.common.attention.backend.kernels.gdn.gdn_decode_pack import conv_pack_gdn_decode_inputs
from lightllm.common.basemodel.triton_kernel.destindex_copy_kv import (
    destindex_copy_kv,
    destindex_copy_kv_split,
)
from lightllm.models.deepseek_v4.triton_kernel.compressor import apply_ape
from lightllm.models.glm5_next.triton_kernel.kpool import gather_paged_pools, gather_pools

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_destindex_copy_kv_bounds_and_source_extent():
    torch.manual_seed(0)
    heads, head_dim = 8, 80
    k = torch.randn(4, heads, head_dim, dtype=torch.float16, device="cuda")

    # Canary allocation surrounding the output view (before and after).
    parent = torch.full((72, heads, head_dim), 7777.0, dtype=torch.float16, device="cuda")
    out = parent[4:68]
    out.zero_()

    # Mix valid indices with out-of-range indices (-1, 64 == Out.shape[0], 10**9).
    dest = torch.tensor([3, -1, 64, 10**9], dtype=torch.int64, device="cuda")
    destindex_copy_kv(k, dest, out)
    torch.cuda.synchronize()

    assert torch.equal(out[3], k[0])
    assert (parent[:4] == 7777.0).all(), "negative dest clobbered preceding canary rows"
    assert (parent[68:] == 7777.0).all(), "past-end dest clobbered trailing canary rows"

    # DestLoc longer than K must be rejected on host before reading past K.
    k_parent = torch.full((16, heads, head_dim), 5555.0, dtype=torch.float16, device="cuda")
    k_short = k_parent[:2]
    with pytest.raises(AssertionError, match="DestLoc length"):
        destindex_copy_kv(k_short, torch.arange(8, dtype=torch.int64, device="cuda"), out)

    # Empty DestLoc is a clean no-op.
    before = out.clone()
    destindex_copy_kv(k[:0], torch.empty(0, dtype=torch.int64, device="cuda"), out)
    assert torch.equal(out, before)


def test_destindex_copy_kv_strided_dest_and_out_views():
    torch.manual_seed(1)
    tokens, capacity, heads, head_dim = 9, 20, 6, 80
    k_full = torch.randn(tokens * 2, heads, head_dim * 2, dtype=torch.bfloat16, device="cuda")
    k = k_full[::2, :, ::2]

    dest_storage = torch.full((tokens * 2,), 19, dtype=torch.int32, device="cuda")
    chosen = torch.tensor([18, 2, 15, 0, 11, 7, 4, 13, 9], dtype=torch.int32, device="cuda")
    dest_storage[::2] = chosen
    dest_strided = dest_storage[::2]
    assert dest_strided.stride(0) == 2

    out_parent = torch.full((capacity * 2, heads, head_dim), -3.0, dtype=torch.bfloat16, device="cuda")
    out_strided = out_parent[::2]
    assert out_strided.stride(0) == 2 * heads * head_dim

    destindex_copy_kv(k, dest_strided, out_strided)

    ref = torch.full((capacity, heads, head_dim), -3.0, dtype=torch.bfloat16, device="cuda")
    ref[chosen.long()] = k
    torch.testing.assert_close(out_strided, ref, rtol=0, atol=0)
    # Interleaved odd rows in out_parent must remain untouched.
    assert (out_parent[1::2] == -3.0).all()


def test_destindex_copy_kv_split_out_of_range_dest_leaves_canaries_clean():
    torch.manual_seed(2)
    heads, head_dim = 4, 80
    kv = torch.randn(3, 2 * heads, head_dim, dtype=torch.float16, device="cuda")
    parent_k = torch.full((12, heads, head_dim), 111.0, dtype=torch.float16, device="cuda")
    parent_v = torch.full((12, heads, head_dim), 222.0, dtype=torch.float16, device="cuda")
    out_k = parent_k[2:10]
    out_v = parent_v[2:10]
    out_k.zero_()
    out_v.zero_()

    dest = torch.tensor([-1, 5, 10**8], dtype=torch.int32, device="cuda")
    destindex_copy_kv_split(kv, dest, out_k, out_v)
    assert torch.equal(out_k[5], kv[1, :heads])
    assert torch.equal(out_v[5], kv[1, heads:])
    assert (parent_k[:2] == 111.0).all() and (parent_k[10:] == 111.0).all()
    assert (parent_v[:2] == 222.0).all() and (parent_v[10:] == 222.0).all()


def test_apply_ape_negative_and_strided_positions():
    torch.manual_seed(3)
    compress_ratio = 8
    candidate_dim = 48
    tokens = 7

    # Surround APE table with large sentinel rows so any pre-table read is obvious.
    ape_parent = torch.full((compress_ratio + 4, candidate_dim * 2), 9999.0, dtype=torch.float32, device="cuda")
    ape = ape_parent[2 : 2 + compress_ratio, ::2]
    ape.copy_(torch.randn(compress_ratio, candidate_dim, device="cuda"))

    kv_score = torch.randn(tokens, candidate_dim * 2, dtype=torch.float32, device="cuda")
    kv_before = kv_score.clone()

    pos_parent = torch.zeros(tokens * 2, dtype=torch.int32, device="cuda")
    raw_pos = torch.tensor([-1, -8, -9, 0, 7, 15, -100], dtype=torch.int32, device="cuda")
    pos_parent[::2] = raw_pos
    pos_strided = pos_parent[::2]
    assert pos_strided.stride(0) == 2

    apply_ape(
        kv_score=kv_score,
        position_ids=pos_strided,
        ape=ape,
        compress_ratio=compress_ratio,
    )

    expected = kv_before.clone()
    floored_rows = torch.remainder(raw_pos.long(), compress_ratio)
    expected[:, candidate_dim:] += ape[floored_rows]
    torch.testing.assert_close(kv_score, expected, rtol=1e-5, atol=1e-5)

    # Empty token batch is a safe no-op.
    apply_ape(
        kv_score=kv_score[:0],
        position_ids=pos_strided[:0],
        ape=ape,
        compress_ratio=compress_ratio,
    )


def test_causal_conv1d_update_out_of_range_slots_and_offsets():
    torch.manual_seed(4)
    batch, dim, width, mtp_step = 4, 64, 4, 1
    state_len = width - 1 + mtp_step
    seqlen = mtp_step + 1

    # Allocate conv_state as a middle slice of a canary buffer.
    state_parent = torch.full((10, dim, state_len), 4321.0, dtype=torch.float16, device="cuda")
    conv_state = state_parent[2:6]
    conv_state.copy_(torch.randn_like(conv_state))
    state_snapshot = conv_state.clone()

    x = torch.randn(batch * seqlen, dim, dtype=torch.float16, device="cuda")
    x_orig = x.clone()
    weight = torch.randn(dim, width, dtype=torch.float16, device="cuda")
    bias = torch.randn(dim, dtype=torch.float16, device="cuda")

    # Request 0: valid slot 1; Request 1: negative non-pad (-5); Request 2: one past end (4); Request 3: far OOB.
    indices = torch.tensor([1, -5, 4, 10**7], dtype=torch.int32, device="cuda")
    accepted = torch.ones(batch, dtype=torch.int32, device="cuda")
    qsl = torch.arange(0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device="cuda")

    out = causal_conv1d_update(
        x,
        conv_state,
        weight,
        mtp_step=mtp_step,
        bias=bias,
        activation="silu",
        conv_state_indices=indices,
        num_accepted_tokens=accepted,
        query_start_loc=qsl,
        pad_slot_id=-1,
    )
    torch.cuda.synchronize()

    assert (state_parent[:2] == 4321.0).all(), "negative slot clobbered preceding state pool memory"
    assert (state_parent[6:] == 4321.0).all(), "past-end slot clobbered trailing state pool memory"
    # Unreferenced valid slots 0, 2, 3 remain untouched; out-of-range requests leave x untouched.
    for untouched_slot in (0, 2, 3):
        assert torch.equal(conv_state[untouched_slot], state_snapshot[untouched_slot])
    assert torch.equal(out[seqlen:], x_orig[seqlen:])


def test_gather_paged_pools_bounds_and_indirection_validation():
    torch.manual_seed(5)
    pool_slots = 16
    num_reqs = 4
    max_pools = 65

    packed = torch.zeros((pool_slots, 1, 132), dtype=torch.uint8, device="cuda")
    source_keys = torch.randint(1, 200, (pool_slots, 128), dtype=torch.uint8, device="cuda")
    source_scales = torch.full((pool_slots,), 2.0, dtype=torch.float32, device="cuda")
    packed[:, 0, :128] = source_keys
    packed[:, 0, 128:132] = source_scales.view(torch.uint8).view(pool_slots, 4)

    # Deliberately smaller page-table width than max_pools * 4, plus OOB & negative slot entries.
    table = torch.full((num_reqs, 32), -1, dtype=torch.int32, device="cuda")
    table[0, 3] = 5
    table[0, 7] = 999999  # OOB pool slot
    table[0, 11] = -7  # negative pool slot

    # Row 0: valid req 0 with over-range q_pool_seq_len (10_000 > max_pools);
    # Row 1: negative req (-3); Row 2: OOB req (999); Row 3: negative pool len (-5).
    b_req_idx = torch.tensor([0, -3, 999, 1], dtype=torch.int32, device="cuda")
    q_pool_seq_len = torch.tensor([10000, 10, 10, -5], dtype=torch.int32, device="cuda")

    pages, block_table = gather_paged_pools(
        packed,
        table,
        b_req_idx,
        q_pool_seq_len,
        max_pools=max_pools,
        reuse_group=2,
    )
    torch.cuda.synchronize()

    page_bytes = pages.view(pages.shape[0], -1)
    row0_page0 = page_bytes[block_table[0, 0].long()]
    row0_keys = row0_page0[: 64 * 128].view(64, 128)
    row0_scales = row0_page0[64 * 128 :].contiguous().view(torch.float32)
    # Pool 0 is valid slot 5; pools 1+ have invalid/OOB slots or exceed table width -> zero key, 1.0 scale.
    assert torch.equal(row0_keys[0], source_keys[5])
    assert row0_scales[0].item() == 2.0
    assert not row0_keys[1:].any()
    assert (row0_scales[1:] == 1.0).all()

    # Rows 1, 2, 3 must all receive clean zero keys and unit scales with no OOB reads/writes.
    for row in (1, 2, 3):
        p0 = page_bytes[block_table[row, 0].long()]
        assert not p0[: 64 * 128].any()
        assert (p0[64 * 128 :].contiguous().view(torch.float32) == 1.0).all()

    # Zero-batch and zero-pool calls return empty shapes without dividing by zero.
    empty_pages, empty_bt = gather_paged_pools(packed, table, b_req_idx[:0], q_pool_seq_len[:0], max_pools=64)
    assert empty_pages.shape == (0, 64, 1, 132) and empty_bt.shape == (0, 1)
    zero_pages, zero_bt = gather_paged_pools(packed, table, b_req_idx, q_pool_seq_len, max_pools=0)
    assert zero_pages.shape == (4, 64, 1, 132)[:0] or zero_pages.shape == (0, 64, 1, 132)
    assert zero_bt.shape == (4, 0)
    empty_k, empty_s = gather_pools(packed, table, b_req_idx[:0], q_pool_seq_len[:0], max_pools=16)
    assert empty_k.shape == (0, 128) and empty_s.shape == (0,)


def test_conv_pack_gdn_decode_inputs_slot_bounds_and_head_validation():
    torch.manual_seed(6)
    batch = 3
    num_k_heads, head_k_dim = 2, 16
    num_v_heads, head_v_dim = 4, 16
    conv_size = 4
    conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim

    mixed_qkv = torch.randn(batch, conv_dim, dtype=torch.float16, device="cuda")
    a_raw = torch.randn(batch, num_v_heads, dtype=torch.float32, device="cuda")
    b_raw = torch.randn(batch, num_v_heads, dtype=torch.float32, device="cuda")

    state_parent = torch.full((8, conv_dim, conv_size - 1), 8888.0, dtype=torch.float16, device="cuda")
    conv_state = state_parent[2:5]
    conv_state.copy_(torch.randn_like(conv_state))
    state_before = conv_state.clone()

    conv_weight = torch.randn(conv_dim, conv_size, dtype=torch.float16, device="cuda")
    conv_bias = torch.randn(conv_dim, dtype=torch.float16, device="cuda")

    idx_parent = torch.zeros(batch * 2, dtype=torch.int32, device="cuda")
    idx_parent[::2] = torch.tensor([1, -1, 10**8], dtype=torch.int32, device="cuda")
    indices_strided = idx_parent[::2]

    q, k, v, a, b = conv_pack_gdn_decode_inputs(
        mixed_qkv,
        a_raw,
        b_raw,
        conv_state,
        conv_weight,
        conv_bias,
        indices_strided,
        "silu",
        conv_size,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
    )
    torch.cuda.synchronize()

    assert q.shape == (batch, 1, num_k_heads, head_k_dim)
    assert v.shape == (batch, 1, num_v_heads, head_v_dim)
    assert torch.isfinite(q).all() and torch.isfinite(k).all() and torch.isfinite(v).all()
    assert (state_parent[:2] == 8888.0).all() and (state_parent[5:] == 8888.0).all()
    # Slots 0 and 2 were not targeted by valid row 0 (slot 1), so they stay unchanged.
    assert torch.equal(conv_state[0], state_before[0])
    assert torch.equal(conv_state[2], state_before[2])

    # Inflated or non-positive head counts must fail host validation before launch.
    with pytest.raises(AssertionError):
        conv_pack_gdn_decode_inputs(
            mixed_qkv,
            a_raw,
            b_raw,
            conv_state,
            conv_weight,
            conv_bias,
            indices_strided,
            "silu",
            conv_size,
            num_k_heads=0,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
        )
    with pytest.raises(AssertionError, match="a_raw shape mismatch"):
        conv_pack_gdn_decode_inputs(
            mixed_qkv,
            a_raw[:, :2],
            b_raw,
            conv_state,
            conv_weight,
            conv_bias,
            indices_strided,
            "silu",
            conv_size,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
        )
