import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_fused_moe_ep as ep
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import decode_fp8


def test_compact_layout_uses_dispatch_capacity_and_supported_formats(monkeypatch):
    monkeypatch.setattr(decode_fp8, "_supports_compact_decode", lambda _device: True)
    monkeypatch.setattr(decode_fp8, "enable_env_vars", lambda name: name == "LIGHTLLM_ENABLE_COMPACT_EP_DECODE")
    with torch.device("meta"):
        x = torch.empty((1, 4096), dtype=torch.bfloat16)
        w1 = torch.empty((72, 4096, 4096), dtype=torch.float8_e4m3fn)
        w2 = torch.empty((72, 4096, 2048), dtype=torch.float8_e4m3fn)
        s1 = torch.empty((72, 32, 32))
        s2 = torch.empty((72, 32, 16))
    layout = decode_fp8.select_compact_decode_layout(x, w1, s1, w2, s2, 2560, serial=True)
    assert layout.expert_alignment == 32
    assert not layout.do_zero_padding
    assert decode_fp8.select_compact_decode_layout(x, w1, s1, w2, s2, 2560, serial=False) is None
    assert decode_fp8.select_compact_decode_layout(x[:0], w1, s1, w2, s2, 2560, serial=False) is None
    assert decode_fp8.select_compact_decode_layout(x[:0], w1, s1, w2, s2, 2560, serial=True)
    assert not decode_fp8.select_compact_decode_layout(x, w1, s1, w2, s2, 8192, serial=True)
    assert not decode_fp8.select_compact_decode_layout(x, w1, s1.int(), w2, s2, 2560, serial=True)
    assert not decode_fp8.select_compact_decode_layout(x, w1, s1.transpose(1, 2), w2, s2, 2560, serial=True)
    with monkeypatch.context() as disabled:
        disabled.setattr(decode_fp8, "enable_env_vars", lambda name: False)
        assert not decode_fp8.select_compact_decode_layout(x, w1, s1, w2, s2, 2560, serial=True)
        assert not decode_fp8.select_compact_decode_layout(x[:0], w1, s1, w2, s2, 2560, serial=True)
    monkeypatch.setattr(decode_fp8, "_supports_compact_decode", lambda _device: False)
    assert not decode_fp8.select_compact_decode_layout(x, w1, s1, w2, s2, 2560, serial=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not ep.HAS_DEEPGEMM or torch.cuda.get_device_capability()[0] != 9,
    reason="Requires Hopper and DeepGEMM",
)
def test_compact_decode_graph_handles_empty_experts_and_partial_tiles():
    torch.manual_seed(117)
    experts, k, n = 7, 512, 512
    block = decode_fp8.DECODE_BLOCK_M
    fp8 = torch.float8_e4m3fn
    w = torch.randn((experts, n, k), device="cuda", dtype=torch.bfloat16).to(fp8)
    sw = torch.rand((experts, n // 128, k // 128), device="cuda")
    ends = torch.zeros(experts, dtype=torch.int32, device="cuda")
    # An odd tile count also covers the final unpaired CTA.
    x = torch.empty((31 * block, k), device="cuda", dtype=fp8)
    sx = torch.empty((k // 128, x.shape[0] + 4), device="cuda")[:, : x.shape[0]].T
    out = torch.empty((x.shape[0], n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        decode_fp8.compact_decode_gemm((x, sx), (w, sw), out, ends)
        with torch.cuda.graph(graph, stream=stream):
            decode_fp8.compact_decode_gemm((x, sx), (w, sw), out, ends)
    torch.cuda.current_stream().wait_stream(stream)
    for counts in (
        [0, 1, 0, 0, block, block + 1, 0],
        [129, 0, block - 1, 64, 0, 0, 3],
        [1, 33, 65, 97, 129, 0, 191],
        [0, 32, 64, 96, 128, 0, 192],
        [0] * experts,
    ):
        x.fill_(float("nan"))
        sx.fill_(float("nan"))
        out.fill_(float("nan"))
        valid = torch.zeros(x.shape[0], device="cuda", dtype=torch.bool)
        expected = torch.empty_like(out)
        start = 0
        for expert, count in enumerate(counts):
            stop = start + count
            ends[expert] = stop
            if count:
                valid[start:stop] = True
                x[start:stop].copy_(torch.randn((count, k), device="cuda").to(fp8))
                sx[start:stop].uniform_()
                # Compare exactly against the original 128-row-aligned expert GEMM.
                rows = (count + 127) // 128 * 128
                inputs = x[start : start + rows], sx[start : start + rows]
                weights = w[expert : expert + 1], sw[expert : expert + 1]
                ref = torch.empty((rows, n), device="cuda", dtype=out.dtype)
                ep.deepgemm_grouped_fp8_nt_contiguous(
                    inputs,
                    weights,
                    ref,
                    torch.tensor([count], dtype=torch.int32, device="cuda"),
                    use_psum_layout=True,
                    expected_m_for_psum_layout=4,
                )
                expected[start:stop] = ref[:count]
            start = (stop + block - 1) // block * block
        graph.replay()
        assert torch.isnan(out[~valid]).all()
        torch.testing.assert_close(out[valid], expected[valid], rtol=0, atol=0)


@pytest.mark.parametrize(
    "experts,hidden,intermediate", [(18, 4096, 2048), (24, 1024, 512), (64, 2048, 1408), (144, 6144, 3072)]
)
def test_compact_capacity_bound_is_rank_independent(monkeypatch, experts, hidden, intermediate):
    monkeypatch.setattr(decode_fp8, "_supports_compact_decode", lambda _device: True)
    monkeypatch.setattr(decode_fp8, "enable_env_vars", lambda name: name == "LIGHTLLM_ENABLE_COMPACT_EP_DECODE")
    with torch.device("meta"):
        x = torch.empty((13, hidden), dtype=torch.bfloat16)
        w1 = torch.empty((experts, 2 * intermediate, hidden), dtype=torch.float8_e4m3fn)
        w2 = torch.empty((experts, hidden, intermediate), dtype=torch.float8_e4m3fn)
        s1 = torch.empty((experts, 2 * intermediate // 128, hidden // 128))
        s2 = torch.empty((experts, hidden // 128, intermediate // 128))
    capacity = experts * (128 - decode_fp8.DECODE_BLOCK_M)
    for rows in [x, x[:0]]:
        assert decode_fp8.select_compact_decode_layout(rows, w1, s1, w2, s2, capacity, serial=True)
        assert not decode_fp8.select_compact_decode_layout(rows, w1, s1, w2, s2, capacity + 1, serial=True)
        assert not decode_fp8.select_compact_decode_layout(rows, w1, s1, w2, s2, 26624, serial=True)
        assert not decode_fp8.select_compact_decode_layout(rows, w1, s1, w2, s2[:, :, :-1], capacity, serial=True)
        assert not decode_fp8.select_compact_decode_layout(rows, w1, None, w2, s2, capacity, serial=True)
