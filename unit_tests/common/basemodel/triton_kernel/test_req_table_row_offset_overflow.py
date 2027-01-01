import pytest
import torch

from lightllm.common.attention.backend.kernels.gqa.bf16.decode.flash_decoding_stage1 import flash_decode_stage1
from lightllm.common.attention.backend.kernels.gqa.bf16.decode.gqa_decode_flashattention_nopad import (
    gqa_decode_attention_fwd,
)
from lightllm.common.attention.backend.kernels.gqa.bf16.prefill.context_flashattention_nopad import (
    context_attention_fwd,
)
from lightllm.common.attention.backend.kernels.mla.decode.gqa_flash_decoding_stage1 import (
    flash_decode_stage1 as mla_flash_decode_stage1,
)
from lightllm.common.basemodel.triton_kernel.fa3_utils import page_table_copy
from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import gen_nsa_ks_ke
from lightllm.common.basemodel.triton_kernel.repack_kv_index import repack_kv_index
from lightllm.models.deepseek2.triton_kernel.sample_kv import sample_kv
from lightllm.models.deepseek3_2.triton_kernel.extract_indexer_ks import extract_indexer_ks
from lightllm.models.glm5_next.triton_kernel.kpool import gather_paged_pools, gather_pools


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.fixture(scope="module")
def req_table_at_int32_limit():
    if torch.cuda.mem_get_info()[0] < 18 * 1024 ** 3:
        pytest.skip("The request table and its guard need 18 GiB of free GPU memory")

    # Row 2048 starts at element 2**31. Keep the wrapped offset (-2**31) inside
    # the allocation so a regression reads guard slots instead of unrelated memory.
    storage = torch.empty((4097, 1 << 20), dtype=torch.int32, device="cuda")
    table = storage[2048:]
    guard = storage[0]
    row = table[2048]
    yield table, row, guard
    del storage
    torch.cuda.empty_cache()


def test_page_table_copy_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    page_size = 4
    num_pages = 8
    guard[: num_pages * page_size].fill_(0)
    expected_pages = torch.arange(10, 10 + num_pages, dtype=torch.int32, device="cuda")
    row[: num_pages * page_size : page_size] = expected_pages * page_size

    out = torch.empty((1, num_pages), dtype=torch.int32, device="cuda")
    req_idx = torch.tensor([2048], dtype=torch.int32, device="cuda")
    page_table_copy(out, table, req_idx, page_size=page_size)

    assert torch.equal(out[0], expected_pages)


def test_repack_kv_index_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    seq_len = 16
    guard[:seq_len].fill_(0)
    expected = torch.arange(100, 100 + seq_len, dtype=torch.int32, device="cuda")
    row[:seq_len] = expected

    out = torch.empty((seq_len,), dtype=torch.int32, device="cuda")
    repack_kv_index(
        req_to_token_indexs=table,
        b_req_idx=torch.tensor([2048], dtype=torch.int32, device="cuda"),
        b_token_len=torch.tensor([seq_len], dtype=torch.int32, device="cuda"),
        b_page_start_loc=torch.tensor([0], dtype=torch.int32, device="cuda"),
        max_token_len=seq_len,
        out_page_indices=out,
        page_size=1,
    )

    assert torch.equal(out, expected)


def test_gen_nsa_ks_ke_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    seq_len = 8
    guard[:seq_len].fill_(0)
    expected = torch.arange(20, 20 + seq_len, dtype=torch.int32, device="cuda")
    row[:seq_len] = expected

    ragged_mem_index = torch.empty((seq_len,), dtype=torch.int32, device="cuda")
    gen_nsa_ks_ke(
        b_seq_len=torch.tensor([seq_len], dtype=torch.int32, device="cuda"),
        b_q_seq_len=torch.tensor([seq_len], dtype=torch.int32, device="cuda"),
        b_req_idx=torch.tensor([2048], dtype=torch.int32, device="cuda"),
        req_to_token_index=table,
        q_token_num=seq_len,
        ragged_mem_index=ragged_mem_index,
    )

    assert torch.equal(ragged_mem_index, expected)


def test_gqa_prefill_and_decode_attention_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    seq_len = 4
    heads = 4
    head_dim = 64
    # Point guard slots to zeroed KV entries [0..3] and target row to non-zero KV entries [4..7].
    guard[:seq_len] = torch.arange(0, seq_len, dtype=torch.int32, device="cuda")
    row[:seq_len] = torch.arange(seq_len, 2 * seq_len, dtype=torch.int32, device="cuda")

    k = torch.zeros((2 * seq_len, heads, head_dim), dtype=torch.bfloat16, device="cuda")
    v = torch.zeros((2 * seq_len, heads, head_dim), dtype=torch.bfloat16, device="cuda")
    k[seq_len:] = 1.0
    v[seq_len:] = 2.0
    q = torch.ones((seq_len, heads, head_dim), dtype=torch.bfloat16, device="cuda")
    req_idx = torch.tensor([2048], dtype=torch.int32, device="cuda")
    b_seq_len = torch.tensor([seq_len], dtype=torch.int32, device="cuda")

    prefill_out = torch.empty_like(q)
    context_attention_fwd(
        q,
        k,
        v,
        prefill_out,
        req_idx,
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        b_seq_len,
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        seq_len,
        table,
    )
    assert torch.allclose(prefill_out, torch.full_like(prefill_out, 2.0), atol=1e-2, rtol=1e-2)

    q_decode = torch.ones((1, heads, head_dim), dtype=torch.bfloat16, device="cuda")
    decode_out = torch.empty_like(q_decode)
    gqa_decode_attention_fwd(q_decode, k, v, decode_out, table, req_idx, b_seq_len)
    assert torch.allclose(decode_out, torch.full_like(decode_out, 2.0), atol=1e-2, rtol=1e-2)

    mid_out = torch.empty((1, heads, 1, head_dim), dtype=torch.float32, device="cuda")
    mid_lse = torch.empty((1, heads, 1), dtype=torch.float32, device="cuda")
    flash_decode_stage1(q_decode, k, v, table, req_idx, b_seq_len, seq_len, mid_out, mid_lse, block_seq=16)
    assert torch.allclose(mid_out, torch.full_like(mid_out, 2.0), atol=1e-2, rtol=1e-2)


def test_sample_kv_and_extract_indexer_ks_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    seq_len = 4
    guard[:seq_len] = torch.arange(0, seq_len, dtype=torch.int32, device="cuda")
    row[:seq_len] = torch.arange(seq_len, 2 * seq_len, dtype=torch.int32, device="cuda")
    req_idx = torch.tensor([2048], dtype=torch.int32, device="cuda")
    b_seq_len = torch.tensor([seq_len], dtype=torch.int32, device="cuda")

    nope_dim, rope_dim = 64, 64
    all_kv = torch.zeros((2 * seq_len, 1, nope_dim + rope_dim), dtype=torch.bfloat16, device="cuda")
    all_kv[seq_len:, :, :nope_dim] = 3.0
    all_kv[seq_len:, :, nope_dim:] = 5.0
    sampled_nope = torch.empty((seq_len, nope_dim), dtype=torch.bfloat16, device="cuda")
    sampled_rope = torch.empty((seq_len, rope_dim), dtype=torch.bfloat16, device="cuda")
    sample_kv(
        all_kv,
        sampled_nope,
        sampled_rope,
        req_idx,
        table,
        b_seq_len,
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        seq_len,
    )
    assert torch.equal(sampled_nope, torch.full_like(sampled_nope, 3.0))
    assert torch.equal(sampled_rope, torch.full_like(sampled_rope, 5.0))

    i_buffer = torch.zeros((2 * seq_len, 1, 132), dtype=torch.uint8, device="cuda")
    i_buffer[seq_len:, :, :128] = torch.full((seq_len, 1, 128), 1.0, dtype=torch.float8_e4m3fn, device="cuda").view(
        torch.uint8
    )
    i_buffer[seq_len:, :, 128:132] = torch.full((seq_len, 1, 1), 2.5, dtype=torch.float32, device="cuda").view(
        torch.uint8
    )
    out_fp8, out_scale = extract_indexer_ks(i_buffer, b_seq_len, req_idx, table, seq_len, seq_len, mtp_step=0)
    assert torch.equal(out_fp8.to(torch.float32), torch.ones((seq_len, 128), dtype=torch.float32, device="cuda"))
    assert torch.equal(out_scale, torch.full((seq_len,), 2.5, dtype=torch.float32, device="cuda"))


def test_glm5_kpool_gather_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    seq_len = 8
    max_pools = seq_len // 4
    guard[:seq_len] = torch.arange(0, seq_len, dtype=torch.int32, device="cuda")
    row[:seq_len] = torch.arange(seq_len, 2 * seq_len, dtype=torch.int32, device="cuda")

    indexer_k = torch.zeros((2 * seq_len, 132), dtype=torch.uint8, device="cuda")
    indexer_k[seq_len:, :128] = torch.full((seq_len, 128), 1.5, dtype=torch.float8_e4m3fn, device="cuda").view(
        torch.uint8
    )
    indexer_k[seq_len:, 128:132] = torch.full((seq_len, 1), 4.0, dtype=torch.float32, device="cuda").view(torch.uint8)

    req_idx = torch.tensor([2048], dtype=torch.int32, device="cuda")
    k_fp8, k_scale = gather_pools(
        indexer_k, table, req_idx, torch.tensor([seq_len], dtype=torch.int32, device="cuda"), max_pools
    )
    assert torch.equal(k_fp8.to(torch.float32), torch.full((max_pools, 128), 1.5, dtype=torch.float32, device="cuda"))
    assert torch.equal(k_scale, torch.full((max_pools,), 4.0, dtype=torch.float32, device="cuda"))

    pages, _ = gather_paged_pools(
        indexer_k, table, req_idx, torch.tensor([max_pools], dtype=torch.int32, device="cuda"), max_pools
    )
    page0 = pages[0].reshape(-1)
    page_keys = page0[: max_pools * 128].view(max_pools, 128).view(torch.float8_e4m3fn).to(torch.float32)
    page_scales = page0[64 * 128 : 64 * 128 + max_pools * 4].view(torch.float32)
    assert torch.equal(page_keys, torch.full((max_pools, 128), 1.5, dtype=torch.float32, device="cuda"))
    assert torch.equal(page_scales, torch.full((max_pools,), 4.0, dtype=torch.float32, device="cuda"))


def test_mla_flash_decode_stage1_at_int32_row_offset_limit(req_table_at_int32_limit):
    table, row, guard = req_table_at_int32_limit
    seq_len = 4
    heads = 16
    nope_dim = 64
    rope_dim = 64
    guard[:seq_len] = torch.arange(0, seq_len, dtype=torch.int32, device="cuda")
    row[:seq_len] = torch.arange(seq_len, 2 * seq_len, dtype=torch.int32, device="cuda")

    kv_nope = torch.zeros((2 * seq_len, 1, nope_dim), dtype=torch.bfloat16, device="cuda")
    kv_rope = torch.zeros((2 * seq_len, 1, rope_dim), dtype=torch.bfloat16, device="cuda")
    kv_nope[seq_len:] = 2.0
    kv_rope[seq_len:] = 1.0
    q_nope = torch.ones((1, heads, nope_dim), dtype=torch.bfloat16, device="cuda")
    q_rope = torch.ones((1, heads, rope_dim), dtype=torch.bfloat16, device="cuda")
    req_idx = torch.tensor([2048], dtype=torch.int32, device="cuda")
    b_seq_len = torch.tensor([seq_len], dtype=torch.int32, device="cuda")

    num_sm = 1
    in_block_seq = torch.tensor([16], dtype=torch.int64, device="cuda")
    mid_out = torch.zeros((heads, num_sm * 4 + 1, nope_dim), dtype=torch.float32, device="cuda")
    mid_lse = torch.zeros((heads, num_sm * 4 + 1), dtype=torch.float32, device="cuda")
    mla_flash_decode_stage1(
        in_block_seq,
        q_nope,
        q_rope,
        kv_nope,
        kv_rope,
        table,
        req_idx,
        b_seq_len,
        mid_out,
        mid_lse,
        softmax_scale=1.0 / ((nope_dim + rope_dim) ** 0.5),
        num_sm=num_sm,
        BLOCK_N=16,
        BLOCK_Q_HEAD=16,
        stage1_num_warps=4,
        stage1_num_stages=2,
    )
    assert torch.allclose(mid_out[:, 0, :], torch.full((heads, nope_dim), 2.0, device="cuda"), atol=1e-2, rtol=1e-2)
