import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.kda import (
    chunk_gla_fwd_o_gk,
)
from lightllm.common.attention.backend.kernels.kda.kda_state_io import (
    gather_kda_state,
    scatter_kda_state,
)
from lightllm.common.basemodel.triton_kernel.gather_token_id import (
    gather_token,
    gather_token_prefill_decode_mixed,
    scatter_token,
)
from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import (
    gen_nsa_ks_ke,
    gen_same_req_mark,
)
from lightllm.server.embed_cache.copy_to_cache import offload_embed_tensor_to_cache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _as_column_major_2d(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2
    col_major = x.t().contiguous().t()
    assert col_major.stride() == (1, x.shape[0])
    assert torch.equal(col_major, x)
    return col_major


def test_scatter_and_gather_token_column_major_and_oob_bounds():
    max_req, max_mtp = 8, 4
    base_table = torch.arange(1, max_req * max_mtp + 1, dtype=torch.int64, device="cuda").reshape(max_req, max_mtp)
    col_table = _as_column_major_2d(base_table)

    req_idx_full = torch.tensor([0, 7, 3, 5], dtype=torch.int32, device="cuda")
    mtp_idx_full = torch.tensor([0, 3, 2, 1], dtype=torch.int32, device="cuda")

    ref_out = gather_token(base_table, req_idx_full, mtp_idx_full)
    col_out = gather_token(col_table, req_idx_full, mtp_idx_full)
    assert torch.equal(col_out, ref_out)

    # Strided 1D indices + column-major table scatter -> gather roundtrip
    scatter_base = torch.zeros_like(base_table)
    scatter_col = _as_column_major_2d(torch.zeros_like(base_table))
    vals = torch.tensor([101, 0, 202, 0, 303, 0, 404, 0], dtype=torch.int64, device="cuda")[::2]
    scatter_token(vals, scatter_base, req_idx_full, mtp_idx_full)
    scatter_token(vals, scatter_col, req_idx_full, mtp_idx_full)
    assert torch.equal(scatter_col, scatter_base)

    # Out-of-bounds and negative request / mtp indices must not read/write past view bounds
    parent = torch.full((12, max_mtp), 7777, dtype=torch.int64, device="cuda")
    table_view = parent[:4]
    table_view.zero_()
    scatter_token(
        torch.tensor([42, 43, 44], dtype=torch.int64, device="cuda"),
        table_view,
        torch.tensor([5, 0, -2], dtype=torch.int64, device="cuda"),
        torch.tensor([0, 99, 0], dtype=torch.int64, device="cuda"),
    )
    assert torch.all(parent[4:] == 7777)
    assert torch.all(table_view == 0)

    parent_read = torch.full((12, max_mtp), 9999, dtype=torch.int64, device="cuda")
    read_view = parent_read[:4]
    read_view.fill_(33)
    got = gather_token(
        read_view,
        torch.tensor([0, 5, 2, -3], dtype=torch.int64, device="cuda"),
        torch.tensor([1, 0, 99, 0], dtype=torch.int64, device="cuda"),
    )
    assert got.tolist() == [33, 0, 0, 0]

    # Mixed prefill+decode with column-major table and OOB start_loc/slot guards
    inp = torch.tensor([10, 20, 30], dtype=torch.int64, device="cuda")
    gather_token_prefill_decode_mixed(
        inp,
        col_table,
        torch.tensor([7, 99, 3], dtype=torch.int32, device="cuda"),
        torch.tensor([3, 0, 2], dtype=torch.int32, device="cuda"),
        torch.tensor([True, True, True], dtype=torch.bool, device="cuda"),
        torch.tensor([1, 0, 99], dtype=torch.int32, device="cuda"),
    )
    assert inp.tolist() == [10, int(base_table[7, 3].item()), 30]


def test_gen_same_req_mark_and_gen_nsa_ks_ke_strides_and_extents():
    # Strided 1D view for gen_same_req_mark; 2D input must raise AssertionError
    padded_reqs = torch.tensor([1, 9, 1, 9, 2, 9, 3, 9, 3, 9, 3, 9], dtype=torch.int32, device="cuda")
    strided_reqs = padded_reqs[::2]
    assert not strided_reqs.is_contiguous()
    marks = gen_same_req_mark(strided_reqs)
    assert marks.tolist() == [0, 2, 1, 0, 0, 3]

    with pytest.raises(AssertionError):
        gen_same_req_mark(torch.zeros((4, 2), dtype=torch.int32, device="cuda"))

    # Column-major req_to_token_index and strided 1D metadata in gen_nsa_ks_ke
    b_seq_full = torch.tensor([6, 0, 8, 0], dtype=torch.int32, device="cuda")
    b_q_full = torch.tensor([2, 0, 3, 0], dtype=torch.int32, device="cuda")
    b_req_full = torch.tensor([1, 0, 3, 0], dtype=torch.int32, device="cuda")
    req_table = torch.arange(640, dtype=torch.int32, device="cuda").reshape(8, 80)
    req_table_col = _as_column_major_2d(req_table)

    ragged_ref = torch.full((14,), -1, dtype=torch.int32, device="cuda")
    ks_ref, ke_ref, len_ref = gen_nsa_ks_ke(
        b_seq_full[::2].contiguous(),
        b_q_full[::2].contiguous(),
        b_req_full[::2].contiguous(),
        req_table,
        5,
        ragged_ref,
    )

    ragged_strided_parent = torch.full((28,), -77, dtype=torch.int32, device="cuda")
    ks_s, ke_s, len_s = gen_nsa_ks_ke(
        b_seq_full[::2],
        b_q_full[::2],
        b_req_full[::2],
        req_table_col,
        5,
        ragged_strided_parent[::2],
    )
    assert torch.equal(ks_s, ks_ref)
    assert torch.equal(ke_s, ke_ref)
    assert torch.equal(len_s, len_ref)
    assert torch.equal(ragged_strided_parent[::2], ragged_ref)
    assert torch.all(ragged_strided_parent[1::2] == -77)

    # Shape-inconsistent metadata or under-range q_token_num must raise
    with pytest.raises(AssertionError):
        gen_nsa_ks_ke(
            torch.tensor([4, 4, 4, 4], dtype=torch.int32, device="cuda"),
            torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda"),
            req_table,
            4,
            torch.empty((16,), dtype=torch.int32, device="cuda"),
        )
    with pytest.raises(AssertionError):
        gen_nsa_ks_ke(
            torch.ones(8, dtype=torch.int32, device="cuda"),
            torch.ones(8, dtype=torch.int32, device="cuda"),
            torch.arange(8, dtype=torch.int32, device="cuda"),
            req_table,
            3,
            torch.empty((16,), dtype=torch.int32, device="cuda"),
        )

    # Over-range q_token_num or short ragged_mem_index must not write OOB
    canary_ragged = torch.full((16,), 5555, dtype=torch.int32, device="cuda")
    short_ragged = canary_ragged[:4]
    ks_over, ke_over, _ = gen_nsa_ks_ke(
        torch.tensor([10], dtype=torch.int32, device="cuda"),
        torch.tensor([5], dtype=torch.int32, device="cuda"),
        torch.tensor([1], dtype=torch.int32, device="cuda"),
        req_table,
        129,
        short_ragged,
    )
    assert ks_over.shape == (129,) and ke_over.shape == (129,)
    assert torch.all(canary_ragged[4:] == 5555)


def test_offload_embed_tensor_to_cache_strided_and_bounds():
    gpu_parent = torch.randn(12, 64, device="cuda", dtype=torch.float16)
    gpu_strided = gpu_parent[::2, ::2]  # (6, 32), non-contiguous in both dims
    cache_parent = torch.full((20, 4, 64), -9.0, device="cuda", dtype=torch.float16)
    cache_view = cache_parent[::2, :, ::2]  # (10, 4, 32)

    offload_embed_tensor_to_cache(gpu_strided, cache_view, start_index_in_cache=2)
    assert torch.equal(cache_view[2:8, 0, :], gpu_strided)
    assert torch.all(cache_view[2:8, 1:, :] == 0)
    assert torch.all(cache_parent[1::2] == -9.0)

    # Out-of-range start_index_in_cache or mismatched hidden_size must raise
    with pytest.raises(AssertionError):
        offload_embed_tensor_to_cache(gpu_strided, cache_view, start_index_in_cache=6)
    with pytest.raises(AssertionError):
        offload_embed_tensor_to_cache(gpu_strided, cache_view, start_index_in_cache=-1)
    with pytest.raises(AssertionError):
        offload_embed_tensor_to_cache(gpu_parent[:4], cache_view, start_index_in_cache=0)


def test_kda_state_io_oob_slots_and_cu_seqlens_length():
    parent_pool = torch.full((12, 2, 128, 128), 666.0, device="cuda", dtype=torch.float32)
    states = parent_pool[:8]
    states.copy_(torch.randn_like(states))
    before_parent = parent_pool.clone()

    # Valid negative index (-1 -> 7), positive OOB (9), and far-negative (-20)
    idx = torch.tensor([-1, 9, -20], device="cuda", dtype=torch.int32)
    packed = gather_kda_state(states, idx)
    assert torch.equal(packed[0], states[-1].transpose(-1, -2))
    assert torch.all(packed[1] == 0)
    assert torch.all(packed[2] == 0)

    scatter_pack = torch.full((3, 2, 128, 128), 42.0, device="cuda", dtype=torch.float32)
    cu_ok = torch.tensor([0, 4, 8, 12], device="cuda", dtype=torch.int32)
    scatter_kda_state(
        scatter_pack,
        states,
        torch.tensor([1, 11, -20], device="cuda", dtype=torch.int32),
        cu_ok,
    )
    assert torch.all(states[1] == 42.0)
    assert torch.equal(parent_pool[8:], before_parent[8:])

    # Short cu_seqlens must raise AssertionError instead of reading OOB neighbors
    with pytest.raises(AssertionError):
        scatter_kda_state(
            scatter_pack[:2],
            states,
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            torch.tensor([0], device="cuda", dtype=torch.int32),
        )

    # Strided + transposed state pool roundtrip with empty and unselected slots
    pool = torch.randn(10, 3, 128, 128, device="cuda", dtype=torch.bfloat16)
    strided_states = pool[::2].transpose(-1, -2)
    indices = torch.tensor([3, 1, -1], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 7, 7, 10], device="cuda", dtype=torch.int64)
    before = pool.clone()
    packed_strided = gather_kda_state(strided_states, indices)
    assert torch.equal(packed_strided, strided_states[indices].transpose(-1, -2))
    packed_strided.add_(0.125)
    expected = strided_states.clone()
    expected[indices[[0, 2]]] = packed_strided[[0, 2]].transpose(-1, -2)
    scatter_kda_state(packed_strided, strided_states, indices, cu)
    assert torch.equal(strided_states, expected)
    assert torch.equal(pool[1::2], before[1::2])


def test_chunk_gla_fwd_o_gk_empty_tensors():
    H, D, V, C = 2, 64, 64, 64
    q = torch.randn(1, 16, H, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 16, H, V, device="cuda", dtype=torch.bfloat16)
    g = torch.zeros(1, 16, H, D, device="cuda", dtype=torch.float32)
    Aqk = torch.randn(1, 16, H, C, device="cuda", dtype=torch.float32)
    h = torch.randn(1, 1, H, D, V, device="cuda", dtype=torch.float32)
    o = torch.zeros(1, 16, H, V, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 16], device="cuda", dtype=torch.int32)

    for idx_empty in range(6):
        args = [q, v, g, Aqk, h, o]
        t = args[idx_empty]
        empty_shape = list(t.shape)
        empty_shape[1] = 0
        args[idx_empty] = torch.empty(empty_shape, device="cuda", dtype=t.dtype)
        res = chunk_gla_fwd_o_gk(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            scale=0.125,
            cu_seqlens=cu,
            chunk_size=C,
        )
        assert res.shape == args[5].shape
