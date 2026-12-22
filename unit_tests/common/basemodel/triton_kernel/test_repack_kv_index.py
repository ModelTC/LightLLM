import torch
import pytest
from lightllm.utils.log_utils import init_logger
from lightllm.common.basemodel.triton_kernel.repack_kv_index import repack_kv_index

logger = init_logger(__name__)

seed = 42
torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@pytest.mark.parametrize(
    "batch, max_seq_len",
    [(a, b) for a in [1, 16, 32, 128, 512] for b in [16, 32, 512, 2048]],
)
def test_repack_kv_index(batch, max_seq_len):
    def repack_kv_ref(req_to_token_indexs, b_req_idx, b_seq_len, b_start_loc, output):
        for b, sl, start in zip(b_req_idx, b_seq_len, b_start_loc):
            output[start : start + sl] = req_to_token_indexs[b][:sl]

    BATCH, MAX_SEQ_LEN = batch, max_seq_len
    rand_idx = torch.randperm(2 * MAX_SEQ_LEN * BATCH).cuda().int()
    b_req_idx = torch.randperm(BATCH).cuda().int()
    b_seq_len = torch.randint(1, MAX_SEQ_LEN, (BATCH,)).cuda().int()
    req_to_token_indexs = torch.zeros((2 * BATCH, 2 * MAX_SEQ_LEN)).cuda().int()
    b_start_loc = (
        torch.cat([torch.zeros([1], device=b_seq_len.device, dtype=b_seq_len.dtype), b_seq_len[0:-1].cumsum(0)])
        .cuda()
        .int()
    )

    output = torch.zeros((b_seq_len.sum(),)).cuda().int()
    ref = torch.zeros((b_seq_len.sum(),)).cuda().int()
    for b, sl, start in zip(b_req_idx, b_seq_len, b_start_loc):
        req_to_token_indexs[b][:sl] = rand_idx[start : start + sl]

    repack_kv_ref(req_to_token_indexs, b_req_idx, b_seq_len, b_start_loc, ref)
    repack_kv_index(
        req_to_token_indexs=req_to_token_indexs,
        b_req_idx=b_req_idx,
        b_token_len=b_seq_len,
        b_page_start_loc=b_start_loc,
        max_token_len=MAX_SEQ_LEN,
        out_page_indices=output,
    )
    assert torch.allclose(output.float(), ref.float())


@pytest.mark.parametrize("page_size", [1, 16])
def test_repack_offsets_across_int32_limit(page_size: int):
    # Keep each operand int32 and the first overflowing row exactly at 2**31 elements.
    stride = 131072
    row = 2 ** 31 // stride
    if torch.cuda.mem_get_info()[0] < 9 * 1024 ** 3:
        pytest.skip("An int32 request table crossing 2**31 entries needs just over 8 GiB")
    table = torch.empty((row + 1, stride), device="cuda", dtype=torch.int32)
    ids = torch.tensor([row, row - 1], device="cuda", dtype=torch.int32)
    expected = torch.tensor([17, 24, 31, 45], device="cuda", dtype=torch.int32)
    table[ids, 0] = expected[::2] * page_size
    table[ids, page_size] = expected[1::2] * page_size
    result = torch.full_like(expected, -1)
    repack_kv_index(
        req_to_token_indexs=table,
        b_req_idx=ids,
        b_token_len=torch.full_like(ids, page_size + 1),
        b_page_start_loc=torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        max_token_len=page_size + 1,
        out_page_indices=result,
        page_size=page_size,
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
