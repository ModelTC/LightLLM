import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_fused_moe_ep as ep
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import decode_fp8


@pytest.mark.skipif(
    condition=not torch.cuda.is_available() or not ep.HAS_DEEPGEMM or torch.cuda.get_device_capability()[0] != 9,
    reason="Requires Hopper and DeepGEMM",
)
def test_compact_decode_graph_handles_empty_experts_and_partial_tiles():
    torch.manual_seed(seed=117)
    experts, k, n = 7, 512, 512
    block = 128
    fp8 = torch.float8_e4m3fn
    w = torch.randn(size=(experts, n, k), device="cuda", dtype=torch.bfloat16).to(dtype=fp8)
    sw = torch.rand(size=(experts, n // 128, k // 128), device="cuda")
    ends = torch.zeros(size=(experts,), dtype=torch.int32, device="cuda")
    x = torch.empty(size=(12 * block, k), device="cuda", dtype=fp8)
    sx = torch.empty(size=(k // 128, x.shape[0] + 4), device="cuda")[:, : x.shape[0]].T
    out = torch.empty(size=(x.shape[0], n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(stream=torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream=stream):
        decode_fp8.CompactDecodeGemm.run(inputs=(x, sx), weights=(w, sw), out=out, expert_ends=ends, alignment=block)
        with torch.cuda.graph(cuda_graph=graph, stream=stream):
            decode_fp8.CompactDecodeGemm.run(
                inputs=(x, sx), weights=(w, sw), out=out, expert_ends=ends, alignment=block
            )
    torch.cuda.current_stream().wait_stream(stream=stream)
    for counts in (
        [0, 1, 0, 15, 16, 17, 0],
        [129, 0, block - 1, 64, 0, 0, 3],
        [1, 33, 65, 97, 129, 0, 191],
        [0, 32, 64, 96, 128, 0, 192],
        [0] * experts,
    ):
        x.fill_(value=float("nan"))
        sx.fill_(value=float("nan"))
        out.fill_(value=float("nan"))
        valid = torch.zeros(size=(x.shape[0],), device="cuda", dtype=torch.bool)
        expected = torch.empty_like(input=out)
        start = 0
        for expert, count in enumerate(counts):
            stop = start + count
            ends[expert] = stop
            if count:
                valid[start:stop] = True
                x[start:stop].copy_(other=torch.randn(size=(count, k), device="cuda").to(dtype=fp8))
                sx[start:stop].uniform_()
                # Compare exactly against the original 128-row-aligned expert GEMM.
                rows = (count + 127) // 128 * 128
                inputs = x[start : start + rows], sx[start : start + rows]
                weights = w[expert : expert + 1], sw[expert : expert + 1]
                ref = torch.empty(size=(rows, n), device="cuda", dtype=out.dtype)
                ep.deepgemm_grouped_fp8_nt_contiguous(
                    input_tuple=inputs,
                    w_tuple=weights,
                    out=ref,
                    m_indices=torch.tensor(data=[count], dtype=torch.int32, device="cuda"),
                    use_psum_layout=True,
                    expected_m_for_psum_layout=4,
                )
                expected[start:stop] = ref[:count]
            start = (stop + block - 1) // block * block
        graph.replay()
        assert torch.isnan(input=out[~valid]).all()
        torch.testing.assert_close(actual=out[valid], expected=expected[valid], rtol=0, atol=0)


@pytest.mark.parametrize(
    argnames="experts,n,k,eligible",
    argvalues=[
        (31, 4096, 2048, False),
        (32, 4096, 2048, True),
        (48, 3072, 1920, False),
        (48, 3072, 2304, True),
        (128, 6144, 3072, True),
        (129, 6144, 3072, False),
    ],
)
def test_compact_grid_limits(experts: int, n: int, k: int, eligible: bool):
    w = torch.empty(size=(experts, n, k), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty(size=(experts, n // 128, k // 128), device="meta")
    assert decode_fp8.CompactDecodeGemm.supports(weight=w, scale=scale) is eligible
    assert not decode_fp8.CompactDecodeGemm.supports(weight=w, scale=scale.int())
