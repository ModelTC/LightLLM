import pytest
import torch
from types import SimpleNamespace

from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.triton_kernel.copy_kv_index_to_req import (
    copy_kv_index_to_req,
    copy_kv_index_to_req_prefill,
    select_kv_index_from_req,
    select_kv_index_from_req_prefill,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_select_kv_index_from_req_for_decode():
    req_to_token_indexs = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, 16, 17],
            [20, 21, 22, 23, 24, 25, 26, 27],
        ],
        dtype=torch.int32,
        device="cuda",
    )

    mem_indexes = select_kv_index_from_req(
        req_to_token_indexs=req_to_token_indexs,
        b_req_idx=torch.tensor([1, 0], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([3, 6], dtype=torch.int32, device="cuda"),
    )

    assert mem_indexes.cpu().tolist() == [22, 15]


def test_select_kv_index_from_req_for_prefill():
    req_to_token_indexs = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, 16, 17],
            [20, 21, 22, 23, 24, 25, 26, 27],
        ],
        dtype=torch.int32,
        device="cuda",
    )

    mem_indexes = select_kv_index_from_req_prefill(
        req_to_token_indexs=req_to_token_indexs,
        b_req_idx=torch.tensor([1, 0], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([4, 7], dtype=torch.int32, device="cuda"),
        b_ready_cache_len=torch.tensor([2, 3], dtype=torch.int32, device="cuda"),
        b_start_loc=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        max_q_seq_len=4,
        token_num=6,
    )

    assert mem_indexes.cpu().tolist() == [22, 23, 13, 14, 15, 16]


@pytest.mark.parametrize("count", [1, 257], ids=["decode", "prefill"])
def test_kv_index_at_int32_row_offset_limit(count):
    if torch.cuda.mem_get_info()[0] < 18 * 1024 ** 3:
        pytest.skip("The request table and its guard need 18 GiB of free GPU memory")

    # Row 2048 starts at element 2**31. Keep the wrapped offset (-2**31) inside
    # the allocation so a regression hits the guard instead of unrelated memory.
    storage = torch.empty((4097, 1 << 20), dtype=torch.int32, device="cuda")
    table = storage[2048:]
    guard = storage[0, : count + 2].fill_(-1)
    row = table[2048, : count + 2].fill_(-2)
    expected = torch.arange(count, dtype=torch.int32, device="cuda")
    row[1:-1] = expected
    req_idx = torch.tensor([2048], dtype=torch.int32, device="cuda")
    seq_len = torch.tensor([count + 1], dtype=torch.int32, device="cuda")

    # Seed the read independently so matching bugs in copy and select cannot cancel out.
    if count == 1:
        selected = select_kv_index_from_req(table, req_idx, seq_len)
        copy_kv_index_to_req(table, req_idx, seq_len, expected + 1)
    else:
        ready = torch.ones_like(req_idx)
        start = torch.zeros_like(req_idx)
        selected = select_kv_index_from_req_prefill(table, req_idx, seq_len, ready, start, count, count)
        copy_kv_index_to_req_prefill(table, req_idx, seq_len, ready, start, expected + 1, count)

    assert torch.equal(selected, expected)
    assert torch.equal(row[1:-1], expected + 1)
    assert row[0].item() == row[-1].item() == -2
    assert torch.all(guard == -1)


def test_model_selects_reserved_indexes_when_execution_starts():
    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.args = SimpleNamespace(page_size=4)
    model.req_manager = SimpleNamespace(
        req_to_token_indexs=torch.tensor(
            [[10, 11, 12, 13], [20, 21, 22, 23]],
            dtype=torch.int32,
            device="cuda",
        )
    )
    model_input = SimpleNamespace(
        is_prefill=False,
        b_req_idx=torch.tensor([1, 0], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([3, 4], dtype=torch.int32, device="cuda"),
    )

    mem_indexes = model._select_mem_indexes(model_input)

    assert mem_indexes.cpu().tolist() == [22, 13]
