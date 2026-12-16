import torch
import pytest
from lightllm.common.basemodel.triton_kernel.gen_decode_params import gen_decode_params


def test_gen_decode_params_basic():
    b_seq_len = torch.ones((9,), dtype=torch.int64, device="cuda") * 8192
    (
        b_q_seq_len,
        b1_cu_q_seq_len,
        b_kv_seq_len,
        b1_cu_kv_seq_len,
        position_ids,
    ) = gen_decode_params(b_seq_len)

    true_b_q_seq_len = torch.ones_like(b_seq_len)

    assert torch.equal(b_q_seq_len, true_b_q_seq_len)
    assert torch.equal(b1_cu_q_seq_len, torch.nn.functional.pad(torch.cumsum(true_b_q_seq_len, dim=0), (1, 0), value=0))
    assert torch.equal(b_kv_seq_len, b_seq_len)
    assert torch.equal(b1_cu_kv_seq_len, torch.nn.functional.pad(torch.cumsum(b_seq_len, dim=0), (1, 0), value=0))
    assert torch.equal(position_ids, b_seq_len - 1)


@pytest.mark.parametrize("rows", [0, 1, 33, 1024, 1025, 2051])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_decode_params_strided_and_partial_blocks(rows, dtype):
    seq = torch.arange(1, rows * 2 + 1, dtype=dtype, device="cuda")[::2]
    q, cu_q, kv, cu_kv, pos = gen_decode_params(seq)
    assert kv is seq
    assert q.dtype == cu_q.dtype == cu_kv.dtype == torch.int32
    assert pos.dtype == dtype
    assert torch.equal(q, torch.ones_like(q))
    assert torch.equal(cu_q, torch.arange(rows + 1, dtype=torch.int32, device="cuda"))
    assert torch.equal(cu_kv, torch.nn.functional.pad(seq.cumsum(0, dtype=torch.int32), (1, 0)))
    assert torch.equal(pos, seq - 1)


if __name__ == "__main__":
    pytest.main()
