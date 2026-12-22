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


@pytest.mark.parametrize("rows", [0, 1, 32, 33, 1024, 1025, 2051])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("stride", [0, 1, 2])
def test_decode_params_strided_and_partial_blocks(rows: int, dtype: torch.dtype, stride: int):
    if stride == 0:
        seq = torch.full(size=(1,), fill_value=7, dtype=dtype, device="cuda").expand(rows)
    else:
        seq = torch.arange(start=1, end=rows * stride + 1, dtype=dtype, device="cuda")[::stride]
    q, cu_q, kv, cu_kv, pos = gen_decode_params(b_kv_seq_len=seq)
    assert kv is seq
    assert q.dtype == cu_q.dtype == cu_kv.dtype == torch.int32
    assert pos.dtype == dtype
    assert pos.is_contiguous()
    assert torch.equal(input=q, other=torch.ones_like(input=q))
    assert torch.equal(input=cu_q, other=torch.arange(start=0, end=rows + 1, dtype=torch.int32, device="cuda"))
    expected_cu_kv = torch.nn.functional.pad(
        input=seq.cumsum(dim=0, dtype=torch.int32),
        pad=(1, 0),
        value=0,
    )
    assert torch.equal(input=cu_kv, other=expected_cu_kv)
    assert torch.equal(input=pos, other=seq - 1)


def test_decode_params_int32_wraparound_and_large_int64():
    seq_wrap = torch.full(size=(1025,), fill_value=2 ** 22, dtype=torch.int32, device="cuda")
    _, _, _, cu_kv_wrap, pos_wrap = gen_decode_params(b_kv_seq_len=seq_wrap)
    expected_wrap = torch.nn.functional.pad(
        input=seq_wrap.cumsum(dim=0, dtype=torch.int32),
        pad=(1, 0),
        value=0,
    )
    assert torch.equal(input=cu_kv_wrap, other=expected_wrap)
    assert torch.equal(input=pos_wrap, other=seq_wrap - 1)

    seq_large = torch.tensor(data=[2 ** 31 - 1, 2 ** 32 + 5, 10], dtype=torch.int64, device="cuda")
    _, _, _, cu_kv_large, pos_large = gen_decode_params(b_kv_seq_len=seq_large)
    expected_large = torch.nn.functional.pad(
        input=seq_large.cumsum(dim=0, dtype=torch.int32),
        pad=(1, 0),
        value=0,
    )
    assert torch.equal(input=cu_kv_large, other=expected_large)
    assert pos_large.dtype == torch.int64
    assert torch.equal(input=pos_large, other=seq_large - 1)


def test_decode_params_invalid_inputs():
    with pytest.raises(expected_exception=AssertionError, match="1D"):
        gen_decode_params(b_kv_seq_len=torch.ones(size=(2, 3), dtype=torch.int32, device="cuda"))
    with pytest.raises(expected_exception=AssertionError, match="CUDA"):
        gen_decode_params(b_kv_seq_len=torch.ones(size=(4,), dtype=torch.int32, device="cpu"))
    with pytest.raises(expected_exception=AssertionError, match="int32 or int64"):
        gen_decode_params(b_kv_seq_len=torch.ones(size=(4,), dtype=torch.float32, device="cuda"))


if __name__ == "__main__":
    pytest.main()
