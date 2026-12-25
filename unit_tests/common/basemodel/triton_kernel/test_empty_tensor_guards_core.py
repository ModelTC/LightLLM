import pytest
import torch

from lightllm.common.attention.backend.kernels.gqa.alibi.token_attention_nopad_softmax import (
    token_softmax_fwd as alibi_token_softmax_fwd,
)
from lightllm.common.attention.backend.kernels.gqa.bf16.decode.token_attention_nopad_softmax import (
    token_softmax_fwd as bf16_token_softmax_fwd,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_build_m_indices,
    ep_gather_chunk,
    ep_reduce_decode_output,
    ep_zero_padding,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.gather_token_id import (
    gather_token,
    gather_token_prefill_decode_mixed,
    scatter_token,
)
from lightllm.common.basemodel.triton_kernel.logprobs_capture import (
    capture_output_logprobs,
    scatter_prompt_logprobs_to_cpu,
)
from lightllm.common.basemodel.triton_kernel.multimodal_emb import mark_multimodal_obj, multimodal_emb
from lightllm.common.basemodel.triton_kernel.repack_kv_index import repack_kv_index
from lightllm.common.basemodel.triton_kernel.select_mtp_rows import select_accepted_tail_rows
from lightllm.models.deepseek_v4.triton_kernel.indexer_topk import indexer_topk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _empty_first_dim(tensor: torch.Tensor) -> torch.Tensor:
    shape = (0,) + tuple(tensor.shape[1:])
    return torch.empty(shape, dtype=tensor.dtype, device=tensor.device)


def _run_per_tensor_empty_variants(fn, args):
    # Control run must succeed
    fn(*[a.clone() if isinstance(a, torch.Tensor) else a for a in args])
    torch.cuda.synchronize()
    # Each tensor argument emptied one at a time must also succeed without illegal memory access
    for idx, arg in enumerate(args):
        if not isinstance(arg, torch.Tensor):
            continue
        variant = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
        variant[idx] = _empty_first_dim(arg)
        fn(*variant)
        torch.cuda.synchronize()


@pytest.mark.parametrize("softmax_fn", [bf16_token_softmax_fwd, alibi_token_softmax_fwd])
def test_token_softmax_fwd_empty_tensors(softmax_fn):
    h, b, n_ctx = 4, 2, 16
    logics = torch.randn((h, b * n_ctx), dtype=torch.float16, device="cuda")
    prob_out = torch.empty_like(logics)
    b_start_loc = torch.tensor([0, n_ctx], dtype=torch.int32, device="cuda")
    b_seq_len = torch.tensor([n_ctx, n_ctx], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(softmax_fn, [logics, b_start_loc, b_seq_len, prob_out, n_ctx])


def test_multimodal_emb_and_mark_empty_tensors():
    out = torch.zeros((4, 32), dtype=torch.float16, device="cuda")
    prompt_ids = torch.tensor([1, 2, 100, 101], dtype=torch.int32, device="cuda")
    text_embs = torch.randn((16, 32), dtype=torch.float16, device="cuda")
    embed_cache = torch.randn((8, 1, 32), dtype=torch.float16, device="cuda")
    img_lens = torch.tensor([2], dtype=torch.int32, device="cuda")
    img_starts = torch.tensor([100], dtype=torch.int32, device="cuda")
    img_locs = torch.tensor([0], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        multimodal_emb,
        [out, prompt_ids, text_embs, embed_cache, img_lens, img_starts, img_locs, 0, 16, 1],
    )
    _run_per_tensor_empty_variants(mark_multimodal_obj, [img_starts, img_lens, prompt_ids])


def test_silu_and_mul_empty_tensors():
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda")
    _run_per_tensor_empty_variants(silu_and_mul_fwd, [x, out])
    q, s = silu_and_mul_quant_fp8(torch.empty((0, 256), dtype=torch.bfloat16, device="cuda"), 128, torch.float8_e4m3fn)
    assert q.shape == (0, 128)
    assert s.shape == (0, 1)


def test_indexer_topk_empty_tensors():
    scores = torch.randn((2, 32), dtype=torch.float32, device="cuda")
    valid_lengths = torch.tensor([16, 16], dtype=torch.int32, device="cuda")
    page_table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    compressed_kv_indices = torch.empty((2, 8), dtype=torch.int32, device="cuda")
    out_logical = torch.empty((2, 8), dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        indexer_topk,
        [scores, valid_lengths, page_table, compressed_kv_indices, 8, out_logical],
    )


def test_select_accepted_tail_rows_empty_tensors():
    start_loc = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
    accept_len = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    input_ids = torch.arange(6, dtype=torch.int64, device="cuda")
    hidden = torch.randn((6, 16), dtype=torch.bfloat16, device="cuda")
    b_req_idx = torch.arange(6, dtype=torch.int32, device="cuda")
    b_mtp_index = torch.zeros(6, dtype=torch.int32, device="cuda")
    b_seq_len = torch.ones(6, dtype=torch.int32, device="cuda")
    b_shared_seq_len = torch.zeros(6, dtype=torch.int32, device="cuda")
    b_shared_radix = torch.zeros(6, dtype=torch.int64, device="cuda")
    b_pos_delta = torch.zeros(6, dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        select_accepted_tail_rows,
        [
            start_loc,
            accept_len,
            input_ids,
            hidden,
            b_req_idx,
            b_mtp_index,
            b_seq_len,
            b_shared_seq_len,
            b_shared_radix,
            b_pos_delta,
        ],
    )


def test_repack_kv_index_and_scatter_gather_token_empty_tensors():
    req_to_token = torch.zeros((4, 32), dtype=torch.int32, device="cuda")
    b_req_idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    b_token_len = torch.tensor([8, 8], dtype=torch.int32, device="cuda")
    b_page_start = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    out_pages = torch.empty((16,), dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        repack_kv_index,
        [req_to_token, b_req_idx, b_token_len, b_page_start, 8, out_pages],
    )

    next_ids = torch.tensor([11, 22], dtype=torch.int64, device="cuda")
    req_next_table = torch.zeros((8, 2), dtype=torch.int64, device="cuda")
    b_mtp_idx = torch.zeros(2, dtype=torch.int32, device="cuda")
    b_has_out = torch.ones(2, dtype=torch.bool, device="cuda")
    _run_per_tensor_empty_variants(scatter_token, [next_ids, req_next_table, b_req_idx, b_mtp_idx, b_has_out])
    _run_per_tensor_empty_variants(gather_token, [req_next_table, b_req_idx, b_mtp_idx])
    input_ids = torch.zeros(2, dtype=torch.int64, device="cuda")
    b_prefill_start = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        gather_token_prefill_decode_mixed,
        [input_ids, req_next_table, b_req_idx, b_mtp_idx, b_has_out, b_prefill_start],
    )


def test_logprobs_capture_empty_tensors():
    logits = torch.randn((3, 64), dtype=torch.float32, device="cuda")
    sampled_ids = torch.tensor([1, 2, 3], dtype=torch.int64, device="cuda")
    sampled_logprobs = torch.tensor([-0.5, -1.0, -0.2], dtype=torch.float32, device="cuda")
    rows = torch.tensor([[0, 2, 0], [2, 2, 2]], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        capture_output_logprobs,
        [logits, sampled_ids, sampled_logprobs, rows, 2, 4],
    )

    dst_ids = torch.zeros((8, 4), dtype=torch.int32, device="cuda")
    dst_lps = torch.zeros((8, 4), dtype=torch.float32, device="cuda")
    ptr_ids = torch.tensor([dst_ids.data_ptr()], dtype=torch.int64, device="cuda")
    ptr_lps = torch.tensor([dst_lps.data_ptr()], dtype=torch.int64, device="cuda")
    mem_idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    top_ids = torch.ones((2, 2), dtype=torch.int32, device="cuda")
    top_lps = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
    _run_per_tensor_empty_variants(
        scatter_prompt_logprobs_to_cpu,
        [mem_idx, top_ids, top_lps, ptr_ids, ptr_lps, 8, 4],
    )


def test_deepep_expanded_layout_kernels_empty_tensors():
    recv_x = torch.randn((8, 64), dtype=torch.bfloat16, device="cuda")
    recv_x_scale = torch.ones((8, 1), dtype=torch.float32, device="cuda")
    recv_weights = torch.ones((8,), dtype=torch.float32, device="cuda")
    padding_mask = torch.zeros((8,), dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(ep_zero_padding, [recv_x, recv_x_scale, recv_weights, padding_mask])

    unaligned = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
    m_indices = torch.empty((16,), dtype=torch.int32, device="cuda")
    pad_mask_16 = torch.empty((16,), dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(ep_build_m_indices, [unaligned, m_indices, pad_mask_16, 8])

    chunk = torch.randn((4, 64), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones((8,), dtype=torch.float32, device="cuda")
    metadata = torch.tensor([[0, 0, 0, 2], [0, 1, 1, -1]], dtype=torch.int32, device="cuda")
    output = torch.zeros((2, 64), dtype=torch.bfloat16, device="cuda")
    _run_per_tensor_empty_variants(
        lambda c, w, m, o: ep_gather_chunk(c, 0, w, m, o, init_output=True),
        [chunk, weights, metadata, output],
    )

    num_valid = torch.tensor([2], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        ep_reduce_decode_output,
        [recv_x, recv_weights, metadata, num_valid],
    )
