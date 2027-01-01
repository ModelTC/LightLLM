import pytest
import torch
import triton

from lightllm.common.basemodel.triton_kernel.local_vocab_topk import (
    _transpose_vocab_logits_kernel,
    local_vocab_topk,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("local_vocab_size, token_num, top_k", [(129, 16, 8), (513, 65, 32)])
def test_local_vocab_topk_tiled_transpose_matches_torch_topk(local_vocab_size, token_num, top_k):
    torch.manual_seed(0)
    logits = torch.randn((local_vocab_size, token_num), dtype=torch.bfloat16, device="cuda")

    values, token_ids = local_vocab_topk(logits, top_k=top_k)
    ref_values, ref_ids = torch.topk(logits.T.contiguous(), k=top_k, dim=1, sorted=True)

    sorted_values, order = torch.sort(values, dim=1, descending=True)
    sorted_ids = torch.gather(token_ids, 1, order)
    torch.testing.assert_close(sorted_values, ref_values)
    # Validate gathered logits match ref values in case of BF16 ties
    gathered = torch.gather(logits.T, 1, sorted_ids)
    torch.testing.assert_close(gathered, ref_values)
    assert sorted_ids.dtype == torch.int64
    assert ref_ids.shape == sorted_ids.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_transpose_vocab_logits_kernel_int64_offsets():
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 10 * 1024 ** 3:
        pytest.skip("requires at least 10 GiB free GPU memory")

    # V * T = 2,147,767,296 > 2^31 crosses signed int32 input and output offsets.
    V, T = 151936, 14136
    logits = torch.ones((V, T), dtype=torch.bfloat16, device="cuda")
    logits[0, 0] = 2.0
    logits[-1, 0] = 3.0
    logits[0, -1] = 4.0
    logits[-1, -1] = 5.0

    out = torch.zeros((T, V), dtype=torch.bfloat16, device="cuda")
    _transpose_vocab_logits_kernel[(triton.cdiv(V, 64), triton.cdiv(T, 64))](
        logits,
        out,
        T,
        local_vocab_size=V,
        BLOCK_VOCAB=64,
        BLOCK_TOKEN=64,
        num_warps=8,
    )
    torch.cuda.synchronize()

    assert out[0, 0].item() == 2.0
    assert out[0, -1].item() == 3.0
    assert out[-1, 0].item() == 4.0
    assert out[-1, -1].item() == 5.0
    assert out[T // 2, V // 2].item() == 1.0
