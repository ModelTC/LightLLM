import pytest
import torch

from lightllm.common.basemodel.triton_kernel.quantization.q_per_head_fp8_quant import q_per_head_fp8_quant


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9), reason="FP8 required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [128, 448, 896, 1024])
@pytest.mark.parametrize("lengths", [(1,), (0, 3, 1, 0, 13), (32,), (1, 32)])
def test_per_head_quant_matches_explicit_ids(dtype: torch.dtype, dim: int, lengths: tuple[int, ...]) -> None:
    """显式 token 映射走分步量化，与默认调用逐位比较，覆盖空请求、零头和分支边界。"""
    heads = 4
    tokens = sum(lengths)
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    starts = torch.zeros(len(lengths) + 1, device="cuda", dtype=torch.int32)
    starts[1:] = lens.cumsum(dim=0)
    ids = torch.repeat_interleave(torch.arange(len(lengths), device="cuda"), lens, output_size=tokens)
    q = torch.randn((tokens, heads + 1, dim), dtype=dtype, device="cuda")[:, :heads]
    q[:, 0] = 0
    expected, scales = q_per_head_fp8_quant(q=q, seq_lens=lens, b1_start_loc=starts, token_batch_ids=ids)
    storage = torch.full((len(lengths), heads + 1), -1.0, device="cuda")
    supplied = storage[:, :heads]
    actual, actual_scales = q_per_head_fp8_quant(q=q, seq_lens=lens, b1_start_loc=starts, scale_out=supplied)

    assert actual_scales is supplied
    assert torch.equal(storage[:, -1], torch.full_like(storage[:, -1], -1.0))
    assert torch.equal(actual_scales[:, 0], torch.ones_like(actual_scales[:, 0]))
    assert torch.equal(actual_scales, scales)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9), reason="FP8 required")
def test_per_head_quant_replay_reads_new_offsets() -> None:
    """固定总 token 数，重放时从设备读取变化后的请求边界。"""
    q = torch.randn((16, 4, 128), device="cuda", dtype=torch.bfloat16)
    starts = torch.tensor([0, 2, 16], device="cuda", dtype=torch.int32)
    lens = starts[1:] - starts[:-1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        q_per_head_fp8_quant(q=q, seq_lens=lens, b1_start_loc=starts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, scales = q_per_head_fp8_quant(q=q, seq_lens=lens, b1_start_loc=starts)
    starts[1] = 11
    lens.copy_(starts[1:] - starts[:-1])
    q.normal_()
    ids = torch.repeat_interleave(torch.arange(2, device="cuda"), lens, output_size=16)
    expected, expected_scales = q_per_head_fp8_quant(q=q, seq_lens=lens, b1_start_loc=starts, token_batch_ids=ids)
    graph.replay()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scales, expected_scales)
