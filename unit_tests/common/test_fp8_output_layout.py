import pytest
import torch

from lightllm.common.basemodel.triton_kernel.quantization import (
    fp8w8a8_block_gemm_kernel as fp8_gemm_module,
)


def _make_fp8_gemm_inputs(M: int, N: int, K: int, block_k: int, block_n: int, device: str = "cpu"):
    A = torch.zeros((M, K), dtype=torch.float8_e4m3fn, device=device)
    B = torch.zeros((K, N), dtype=torch.float8_e4m3fn, device=device)
    Ascale = torch.ones((M, (K + block_k - 1) // block_k), dtype=torch.float32, device=device)
    Bscale = torch.ones(
        ((K + block_k - 1) // block_k, (N + block_n - 1) // block_n), dtype=torch.float32, device=device
    )
    return A, B, Ascale, Bscale


@pytest.mark.parametrize("block_size", [[128, 128], [32, 32]])
def test_w8a8_block_fp8_matmul_accepts_row_padded_output_and_passes_strides(monkeypatch, block_size):
    captured = {}

    class FakeKernel:
        def __getitem__(self, grid):
            captured["grid"] = grid

            def launch(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs

            return launch

    monkeypatch.setattr(fp8_gemm_module, "_block_scaled_block_gemm", FakeKernel())

    T, local_heads, padded_heads, head_dim = 4, 16, 64, 128
    M = T
    N = local_heads * head_dim
    K = 512
    A, B, Ascale, Bscale = _make_fp8_gemm_inputs(M, N, K, block_size[0], block_size[1])

    q_padded = torch.empty((T, padded_heads, head_dim), dtype=torch.bfloat16)
    C = q_padded[:, :local_heads, :].flatten(1)
    assert C.shape == (M, N)
    assert not C.is_contiguous()
    assert C.stride() == (padded_heads * head_dim, 1)

    out = fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, C, block_size, dtype=torch.bfloat16)

    assert out is C
    # args order: A, B, C, Ascale, Bscale, M, N, K, block_n, block_k,
    #             A.s0, A.s1, B.s0, B.s1, C.s0, C.s1, ...
    assert captured["args"][14] == padded_heads * head_dim
    assert captured["args"][15] == 1
    assert captured["kwargs"]["BLOCK_K"] <= block_size[0]


def test_w8a8_block_fp8_matmul_accepts_contiguous_output(monkeypatch):
    captured = {}

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured["args"] = args

            return launch

    monkeypatch.setattr(fp8_gemm_module, "_block_scaled_block_gemm", FakeKernel())

    M, N, K = 3, 256, 256
    A, B, Ascale, Bscale = _make_fp8_gemm_inputs(M, N, K, 128, 128)
    C = torch.empty((M, N), dtype=torch.bfloat16)

    out = fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, C, [128, 128], dtype=torch.bfloat16)
    assert out is C
    assert captured["args"][14] == N
    assert captured["args"][15] == 1


@pytest.mark.parametrize(
    "make_bad_c",
    [
        lambda M, N: torch.empty((N, M), dtype=torch.bfloat16).T,
        lambda M, N: torch.empty((M, 2 * N), dtype=torch.bfloat16)[:, ::2],
        lambda M, N: torch.as_strided(torch.empty((M * N,), dtype=torch.bfloat16), (M, N), (N // 2, 1)),
        lambda M, N: torch.empty((1, N), dtype=torch.bfloat16).expand(M, N),
    ],
)
def test_w8a8_block_fp8_matmul_rejects_invalid_output_layouts(monkeypatch, make_bad_c):
    monkeypatch.setattr(fp8_gemm_module, "_block_scaled_block_gemm", pytest.fail)
    M, N, K = 4, 128, 128
    A, B, Ascale, Bscale = _make_fp8_gemm_inputs(M, N, K, 128, 128)
    bad_c = make_bad_c(M, N)

    with pytest.raises(AssertionError):
        fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, bad_c, [128, 128], dtype=torch.bfloat16)


def test_w8a8_block_fp8_matmul_rejects_non_contiguous_a():
    M, N, K = 4, 128, 128
    A = torch.zeros((K, M), dtype=torch.float8_e4m3fn).T
    B = torch.zeros((K, N), dtype=torch.float8_e4m3fn)
    Ascale = torch.ones((M, 1), dtype=torch.float32)
    Bscale = torch.ones((1, 1), dtype=torch.float32)
    C = torch.empty((M, N), dtype=torch.bfloat16)

    with pytest.raises(AssertionError):
        fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, C, [128, 128], dtype=torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size", [[128, 128], [32, 32]])
def test_w8a8_block_fp8_matmul_row_padded_output_cuda(block_size):
    torch.manual_seed(0)
    block_k, block_n = block_size
    T, local_heads, padded_heads, head_dim = 4, 2, 4, 128
    M, N, K = T, local_heads * head_dim, 256
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    B_row = torch.randn((N, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    B = B_row.T
    Ascale = (torch.rand((M, K // block_k), device="cuda", dtype=torch.float32) + 0.5) * 0.1
    Bscale = (torch.rand((K // block_k, N // block_n), device="cuda", dtype=torch.float32) + 0.5) * 0.1

    q_padded = torch.full((T, padded_heads, head_dim), float("nan"), device="cuda", dtype=torch.bfloat16)
    C = q_padded[:, :local_heads, :].flatten(1)
    assert C.stride() == (padded_heads * head_dim, 1)

    run_config = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": block_k, "GROUP_M": 8, "num_warps": 4, "num_stages": 3}
    out = fp8_gemm_module.w8a8_block_fp8_matmul.fn(
        A, B, Ascale, Bscale, C, block_size, dtype=torch.bfloat16, run_config=run_config
    )

    assert out is C
    a_deq = A.float() * Ascale.repeat_interleave(block_k, dim=1)
    b_deq = B.float() * Bscale.repeat_interleave(block_k, dim=0).repeat_interleave(block_n, dim=1)
    expected = (a_deq @ b_deq).to(torch.bfloat16)
    torch.testing.assert_close(C, expected, rtol=0.02, atol=0.02)
    assert q_padded[:, local_heads:, :].isnan().all()
