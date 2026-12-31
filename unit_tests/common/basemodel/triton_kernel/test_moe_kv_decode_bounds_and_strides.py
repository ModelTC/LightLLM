import pytest
import torch

from lightllm.common.attention.backend.kernels.gqa.int8kv.int8kv_flash_decoding_stage2 import flash_decode_stage2
from lightllm.common.basemodel.triton_kernel.copy_kv_index_to_req import (
    copy_kv_index_to_req,
    copy_kv_index_to_req_prefill,
    select_kv_index_from_req,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe import moe_align1
from lightllm.common.basemodel.triton_kernel.gen_sampling_params import (
    token_id_counter,
    update_req_to_token_id_counter,
)
from lightllm.common.basemodel.triton_kernel.mtp_utils import (
    build_mtp_shared_group_markers,
    gen_b_req_mtp_start_loc,
    mtp_scatter_next_token_ids,
    mtp_verify,
)
from lightllm.common.kv_trans_kernel.kv_trans import kv_trans

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_moe_align1_bounds_and_compaction():
    expert_num, token_num, topk = 4, 3, 2
    experts_info = torch.tensor(
        [
            [1, 0, 0, 1, 0, 0],
            [0, 1, 1, 0, 0, 1],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    topk_weights = torch.tensor([[0.3, 0.7], [0.2, 0.8], [0.4, 0.6]], dtype=torch.float32, device="cuda")
    canary_buf = torch.full((expert_num, token_num * topk + 8), -7.0, dtype=torch.float32, device="cuda")
    experts_weight_info = canary_buf[:, : token_num * topk].contiguous()
    exports_token_num = torch.zeros((expert_num,), dtype=torch.int32, device="cuda")

    moe_align1(experts_info, topk_weights, experts_weight_info, exports_token_num, topk)
    torch.cuda.synchronize()
    assert exports_token_num.tolist() == [2, 3, 1, 0]
    assert torch.allclose(experts_weight_info[0, :2], torch.tensor([0.3, 0.8], device="cuda"))
    assert torch.allclose(experts_weight_info[1, :3], torch.tensor([0.7, 0.2, 0.6], device="cuda"))

    # Reject inflated topk scalar or mismatched destination width (#1967)
    with pytest.raises(AssertionError, match="topk"):
        moe_align1(experts_info.clone(), topk_weights, experts_weight_info, exports_token_num, topk + 1)

    narrow_weights = torch.zeros((expert_num, token_num * topk - 2), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="experts_weight_info.shape"):
        moe_align1(experts_info.clone(), topk_weights, narrow_weights, exports_token_num, topk)


def test_token_id_counter_bounds_and_strides():
    vocab_size = 16
    raw_ids = torch.tensor([3, 999, -1, 3, 15, 16, 0, 777], dtype=torch.int32, device="cuda")
    strided_ids = raw_ids[::2]  # [3, -1, 15, 0]
    canary = torch.zeros((vocab_size + 4,), dtype=torch.int32, device="cuda")
    counter = canary[2 : 2 + vocab_size]

    token_id_counter(strided_ids, counter)
    torch.cuda.synchronize()
    assert counter[0].item() == 1
    assert counter[3].item() == 1
    assert counter[15].item() == 1
    assert canary[:2].sum().item() == 0
    assert canary[2 + vocab_size :].sum().item() == 0

    # Halved dim1 on req_to_out_token_id_counter must not corrupt adjacent rows (#1947)
    table = torch.zeros((3, 8), dtype=torch.int32, device="cuda")
    b_req_idx_full = torch.tensor([0, 99, 1, 99, 0, 99], dtype=torch.int32, device="cuda")
    next_tok_full = torch.tensor([2, 99, 12, 99, 7, 99], dtype=torch.int32, device="cuda")
    update_req_to_token_id_counter(b_req_idx_full[::2], next_tok_full[::2], table)
    torch.cuda.synchronize()
    assert table[0, 2].item() == 1
    assert table[0, 7].item() == 1
    assert table[1].sum().item() == 0
    assert table[2].sum().item() == 0


def test_mtp_utils_start_loc_and_shared_group_markers():
    # Strided 1D view for build_mtp_shared_group_markers (#1953) and gen_b_req_mtp_start_loc (#1946)
    base_req = torch.tensor([7, 99, 7, 99, 11, 99, -1, 99], dtype=torch.int32, device="cuda")
    strided_req = base_req[::2]
    contig_req = strided_req.contiguous()
    assert torch.equal(
        build_mtp_shared_group_markers(strided_req, hold_req_id=-1),
        build_mtp_shared_group_markers(contig_req, hold_req_id=-1),
    )

    base_mtp = torch.tensor([0, 88, 1, 88, 0, 88, 1, 88, 2, 88], dtype=torch.int32, device="cuda")
    strided_mtp = base_mtp[::2]  # [0, 1, 0, 1, 2]
    starts = gen_b_req_mtp_start_loc(strided_mtp, num_reqs=2)
    assert starts.tolist() == [0, 2]

    with pytest.raises(AssertionError):
        gen_b_req_mtp_start_loc(torch.zeros((2, 2), dtype=torch.int32, device="cuda"), num_reqs=2)

    # Transposed column-major req_to_next_token_ids in mtp_verify & narrow scores rejection
    req_table_c = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32, device="cuda")
    req_table_f = req_table_c.t().contiguous().t()
    assert not req_table_f.is_contiguous()
    new_next = torch.tensor([11, 99, 13, 21, 22, 99], dtype=torch.int32, device="cuda")
    b_req = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device="cuda")
    b_start = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
    acc_c, idx_c = mtp_verify(req_table_c, b_start, new_next, b_req)
    acc_f, idx_f = mtp_verify(req_table_f, b_start, new_next, b_req)
    assert torch.equal(acc_c, acc_f) and torch.equal(idx_c, idx_f)

    draft = torch.ones((2, 2), dtype=torch.int32, device="cuda")
    narrow_scores = torch.zeros((2, 1), dtype=torch.float32, device="cuda")
    sched_scores = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError):
        mtp_scatter_next_token_ids(
            req_table_c.clone(),
            b_start,
            new_next,
            draft,
            b_req,
            acc_c,
            req_to_next_token_scores=narrow_scores,
            schedule_scores=sched_scores,
        )


def test_int8kv_flash_decode_stage2_extent_and_strides():
    batch, heads, blocks, lk = 2, 4, 4, 32
    mid_out = torch.randn((batch, heads, blocks, lk), dtype=torch.float32, device="cuda")
    mid_lse = torch.randn((batch, heads, blocks), dtype=torch.float32, device="cuda")
    b_seqlen = torch.tensor([48, 64], dtype=torch.int32, device="cuda")
    out_c = torch.empty((batch, heads, lk), dtype=torch.float32, device="cuda")
    flash_decode_stage2(mid_out, mid_lse, b_seqlen, out_c, block_seq=16)

    # Non-contiguous / strided views produce identical output
    mid_lse_padded = torch.zeros((batch, heads, blocks * 2), dtype=torch.float32, device="cuda")
    mid_lse_padded[:, :, ::2] = mid_lse
    b_seqlen_padded = torch.tensor([48, 999, 64, 999], dtype=torch.int32, device="cuda")
    out_s = torch.empty((batch, heads, lk), dtype=torch.float32, device="cuda")
    flash_decode_stage2(mid_out, mid_lse_padded[:, :, ::2], b_seqlen_padded[::2], out_s, block_seq=16)
    torch.cuda.synchronize()
    assert torch.allclose(out_c, out_s, atol=1e-5)

    # Halved dim2 on mid_out_logexpsum is rejected before launch (#1945)
    with pytest.raises(AssertionError, match="mid_out_logexpsum"):
        flash_decode_stage2(mid_out, mid_lse[:, :, : blocks // 2], b_seqlen, out_c, block_seq=16)


def test_copy_kv_index_to_req_strided_views():
    # Strided [::2] views backed by poisoned odd slots (#1941)
    req_table_c = torch.full((4, 8), -1, dtype=torch.int32, device="cuda")
    req_table_s = req_table_c.clone()

    b_req_backing = torch.tensor([1, 999999, 3, 999999], dtype=torch.int32, device="cuda")
    b_seq_backing = torch.tensor([2, 999999, 5, 999999], dtype=torch.int32, device="cuda")
    mem_backing = torch.tensor([42, -999, 77, -999], dtype=torch.int32, device="cuda")

    copy_kv_index_to_req(
        req_table_c,
        b_req_backing[::2].contiguous(),
        b_seq_backing[::2].contiguous(),
        mem_backing[::2].contiguous(),
    )
    copy_kv_index_to_req(req_table_s, b_req_backing[::2], b_seq_backing[::2], mem_backing[::2])
    torch.cuda.synchronize()
    assert torch.equal(req_table_c, req_table_s)
    assert torch.equal(
        select_kv_index_from_req(req_table_s, b_req_backing[::2], b_seq_backing[::2]),
        torch.tensor([42, 77], dtype=torch.int32, device="cuda"),
    )

    # Prefill strided views
    prefill_c = torch.full((4, 8), -1, dtype=torch.int32, device="cuda")
    prefill_s = prefill_c.clone()
    ready_backing = torch.tensor([0, 999999, 1, 999999], dtype=torch.int32, device="cuda")
    start_backing = torch.tensor([0, 999999, 2, 999999], dtype=torch.int32, device="cuda")
    prefill_mem_backing = torch.tensor([10, -1, 11, -1, 20, -1, 21, -1, 22, -1], dtype=torch.int32, device="cuda")
    copy_kv_index_to_req_prefill(
        prefill_c,
        b_req_backing[::2].contiguous(),
        torch.tensor([2, 4], dtype=torch.int32, device="cuda"),
        ready_backing[::2].contiguous(),
        start_backing[::2].contiguous(),
        prefill_mem_backing[::2].contiguous(),
        max_q_seq_len=3,
    )
    copy_kv_index_to_req_prefill(
        prefill_s,
        b_req_backing[::2],
        torch.tensor([2, 999999, 4, 999999], dtype=torch.int32, device="cuda")[::2],
        ready_backing[::2],
        start_backing[::2],
        prefill_mem_backing[::2],
        max_q_seq_len=3,
    )
    torch.cuda.synchronize()
    assert torch.equal(prefill_c, prefill_s)


def test_kv_trans_contiguity_and_bounds():
    src = torch.randn((8, 4, 16), dtype=torch.float16, device="cuda")
    dst = torch.zeros((8, 4, 16), dtype=torch.float16, device="cuda")
    in_idx_backing = torch.tensor([1, 999999, 3, 999999], dtype=torch.int32, device="cuda")
    out_idx = torch.tensor([0, 2], dtype=torch.int32, device="cuda")

    # Strided input_idx rejected cleanly on host (#1939)
    with pytest.raises(AssertionError):
        kv_trans(src, in_idx_backing[::2], dst, out_idx)

    # Valid contiguous transfer succeeds
    kv_trans(src, in_idx_backing[::2].contiguous(), dst, out_idx)
    torch.cuda.synchronize()
    assert torch.equal(dst[0], src[1])
    assert torch.equal(dst[2], src[3])
