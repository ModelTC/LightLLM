import pytest
import torch

from lightllm.common.kv_trans_kernel.kv_trans_v2 import (
    kv_trans_for_dp,
    kv_trans_v2_for_d_node,
    kv_trans_v2_for_p_node,
)
from lightllm.common.kv_trans_kernel.nixl_kv_trans import mla_page_io, page_io

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton kernels")


def test_nixl_page_io_and_mla_page_io_slot_bounds_and_empty():
    device = "cuda"
    L, SIZE, KH, D, PS, PH = 2, 8, 2, 16, 4, 2

    kv_storage = torch.full((L, SIZE + 16, KH, D), 77.0, device=device, dtype=torch.float16)
    kv_view = kv_storage[:, :SIZE, :, :].contiguous()
    kv_storage[:, :SIZE].copy_(kv_view)

    # Carve logical buffer inside sentinel-filled backing storage via slice?
    # Note page_io requires kv_buffer.is_contiguous(), so allocate contiguous logical buffer
    # and also test far/negative slot indexes under compute-sanitizer memcheck.
    kv_buf = torch.arange(L * SIZE * KH * D, device=device, dtype=torch.float16).reshape(L, SIZE, KH, D)
    page = torch.full((PS, L, PH, D), -33.0, device=device, dtype=torch.float16)

    # OOB & negative slot indexes in write mode must not read OOB or overwrite page slots.
    oob_idx = torch.tensor([0, 20, -1, 100000], device=device, dtype=torch.int64)
    page_io(oob_idx, page, kv_buf, tp_index=0, tp_world_size=1, mode="write")
    assert torch.equal(page[0, :, 0:1, :], kv_buf[:, 0, 0:1, :])
    assert torch.equal(page[0, :, 1:2, :], kv_buf[:, 0, 1:2, :])
    assert torch.all(page[1:] == -33.0)

    # OOB & negative slot indexes in read mode must not write past kv_buf.
    dst_kv = torch.full((L, SIZE, KH, D), -9.0, device=device, dtype=torch.float16)
    src_page = torch.full((PS, L, PH, D), 5.0, device=device, dtype=torch.float16)
    page_io(oob_idx, src_page, dst_kv, tp_index=0, tp_world_size=1, mode="read")
    assert torch.all(dst_kv[:, 0] == 5.0)
    assert torch.all(dst_kv[:, 1:] == -9.0)

    # Strided mem_indexes and empty mem_indexes
    strided_idx = torch.tensor([1, 99, 3, -5], device=device, dtype=torch.int64)[::2]
    assert not strided_idx.is_contiguous()
    page_io(strided_idx, src_page[:2].contiguous(), dst_kv, tp_index=0, tp_world_size=1, mode="read")
    assert torch.all(dst_kv[:, 1] == 5.0)
    assert torch.all(dst_kv[:, 3] == 5.0)
    page_io(torch.empty(0, device=device, dtype=torch.int64), src_page, dst_kv, 0, 1, "write")

    # MLA twin: mla_page_io write/read bounds + empty
    mla_kv = torch.arange(L * SIZE * 1 * 24, device=device, dtype=torch.float16).reshape(L, SIZE, 1, 24)
    mla_page = torch.full((PS, L, 1, 24), -11.0, device=device, dtype=torch.float16)
    mla_page_io(oob_idx, mla_page, mla_kv, mode="write")
    assert torch.equal(mla_page[0], mla_kv[:, 0])
    assert torch.all(mla_page[1:] == -11.0)

    mla_dst = torch.full((L, SIZE, 1, 24), -4.0, device=device, dtype=torch.float16)
    mla_src_page = torch.full((PS, L, 1, 24), 6.0, device=device, dtype=torch.float16)
    mla_page_io(oob_idx, mla_src_page, mla_dst, mode="read")
    assert torch.all(mla_dst[:, 0] == 6.0)
    assert torch.all(mla_dst[:, 1:] == -4.0)
    mla_page_io(torch.empty(0, device=device, dtype=torch.int64), mla_src_page, mla_dst, mode="read")


def test_kv_trans_v2_pointer_table_and_token_bounds():
    device = "cuda"
    OUT_P, H, D = 4, 2, 64

    # Carve two 4-row peer buffers consecutively so an overread of src0 would hit src1 (5.0).
    big_src = torch.empty((2 * OUT_P, H, D), device=device, dtype=torch.float16)
    src0 = big_src[:OUT_P]
    src1 = big_src[OUT_P:]
    src0.fill_(1.25)
    src1.fill_(5.0)

    # Carve pointer table with a poisonous 3rd entry past dp_size_in_node=2.
    table_backing = torch.tensor([src0.data_ptr(), src1.data_ptr(), 0xDEADBEEF0000], device=device, dtype=torch.uint64)
    table = table_backing[:2]

    out_backing = torch.full((OUT_P + 4, H, D), -88.0, device=device, dtype=torch.float16)
    out = out_backing[:OUT_P]

    # Test p_node: valid idx 0, OOB dp_idx (2, -1), negative/OOB input_idx (-1, 4), OOB output_idx (4, -1)
    kv_trans_v2_for_p_node(
        table,
        torch.tensor([0, 0, 0, -1, 4, 0, 0], device=device, dtype=torch.int32),
        torch.tensor([0, 2, -1, 0, 0, 0, 0], device=device, dtype=torch.int32),
        out,
        torch.tensor([0, 1, 1, 2, 2, 4, -1], device=device, dtype=torch.int32),
        dp_size_in_node=2,
        input_token_num=OUT_P,
    )
    assert torch.all(out[0] == 1.25)
    assert torch.all(out[1:] == -88.0)
    assert torch.all(out_backing[OUT_P:] == -88.0)

    # Test d_node: OOB dp_idx must not dereference cell past output_mems table
    big_dst = torch.full((2 * OUT_P, H, D), -22.0, device=device, dtype=torch.float16)
    dst0 = big_dst[:OUT_P]
    dst1 = big_dst[OUT_P:]
    dst_table_backing = torch.tensor(
        [dst0.data_ptr(), dst1.data_ptr(), dst0.data_ptr()], device=device, dtype=torch.uint64
    )
    dst_table = dst_table_backing[:2]
    inp = torch.full((OUT_P, H, D), 3.5, device=device, dtype=torch.float16)

    kv_trans_v2_for_d_node(
        dst_table,
        torch.tensor([0, 1, 2, 4, -1], device=device, dtype=torch.int32),
        torch.tensor([0, 2, -1, 0, 0], device=device, dtype=torch.int32),
        inp,
        torch.tensor([0, 0, 0, 0, 0], device=device, dtype=torch.int32),
        dp_size_in_node=2,
        output_token_num=OUT_P,
    )
    assert torch.all(dst0[0] == 3.5)
    assert torch.all(dst0[1:] == -22.0)
    assert torch.all(dst1 == -22.0)

    # Test kv_trans_for_dp: bounds on dp_idx, input_idx, output_idx + empty guard
    L = 2
    dp_src0 = torch.full((L, OUT_P, H, D), 2.0, device=device, dtype=torch.float16)
    dp_src1 = torch.full((L, OUT_P, H, D), 9.0, device=device, dtype=torch.float16)
    dp_table_backing = torch.tensor(
        [dp_src0.data_ptr(), dp_src1.data_ptr(), 0xCAFEBABE0000], device=device, dtype=torch.uint64
    )
    dp_table = dp_table_backing[:2]
    dp_out = torch.full((L, OUT_P, H, D), -5.0, device=device, dtype=torch.float16)

    kv_trans_for_dp(
        dp_table,
        torch.tensor([1, 4, -1, 0, 0], device=device, dtype=torch.int32),
        torch.tensor([0, 0, 0, 2, -1], device=device, dtype=torch.int32),
        dp_out,
        torch.tensor([0, 1, 2, 3, 3], device=device, dtype=torch.int32),
        dp_size_in_node=2,
        rank_in_dp=0,
    )
    assert torch.all(dp_out[:, 0] == 2.0)
    assert torch.all(dp_out[:, 1:] == -5.0)

    empty_i32 = torch.empty(0, device=device, dtype=torch.int32)
    kv_trans_v2_for_p_node(table, empty_i32, empty_i32, out, empty_i32, dp_size_in_node=2)
    kv_trans_v2_for_d_node(dst_table, empty_i32, empty_i32, inp, empty_i32, dp_size_in_node=2)
    kv_trans_for_dp(dp_table, empty_i32, empty_i32, dp_out, empty_i32, dp_size_in_node=2, rank_in_dp=0)
