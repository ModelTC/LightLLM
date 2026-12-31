import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fa3_utils import page_table_copy
from lightllm.common.basemodel.triton_kernel.kv_move import copy_kv_buffer_to_kv_buffer
from lightllm.common.basemodel.triton_kernel.linear_att_copy import copy_linear_att_state_to_kv_buffer
from lightllm.common.basemodel.triton_kernel.mamba_buffer_copy import copy_mamba_buffer, fork_mamba_buffer
from lightllm.common.basemodel.triton_kernel.quantization.scaled_mm_per_token_kernel import scaled_mm_per_token

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


def _strided_1d(t: torch.Tensor, step: int = 2) -> torch.Tensor:
    base = torch.full((t.numel() * step,), -999.0, device=t.device, dtype=t.dtype)
    base[::step] = t
    return base[::step]


def test_scaled_mm_per_token_strided_scales_and_empty():
    torch.manual_seed(0)
    M, K, N = 16, 64, 32
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    B = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    Ascale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.1 + 0.9
    Bscale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.1 + 0.9

    out_ref = torch.empty((M, N), device="cuda", dtype=torch.float16)
    scaled_mm_per_token(A, B, Ascale, Bscale, torch.float16, out_ref)

    out_bs = torch.empty((M, N), device="cuda", dtype=torch.float16)
    scaled_mm_per_token(A, B, Ascale, _strided_1d(Bscale, 2), torch.float16, out_bs)
    assert torch.equal(out_bs, out_ref)

    out_as = torch.empty((M, N), device="cuda", dtype=torch.float16)
    scaled_mm_per_token(A, B, _strided_1d(Ascale, 3), Bscale, torch.float16, out_as)
    assert torch.equal(out_as, out_ref)

    # 2D strided scale views [M, 1] and [1, N] plus per-tensor [1] scale view
    Ascale_2d = _strided_1d(Ascale, 2).unsqueeze(1)
    Bscale_2d = _strided_1d(Bscale, 2).unsqueeze(0)
    out_2d = torch.empty((M, N), device="cuda", dtype=torch.float16)
    scaled_mm_per_token(A, B, Ascale_2d, Bscale_2d, torch.float16, out_2d)
    assert torch.equal(out_2d, out_ref)

    scalar_scale = torch.tensor([999.0, 1.25], device="cuda", dtype=torch.float32)[1::2]
    out_scalar_ref = torch.empty((M, N), device="cuda", dtype=torch.float16)
    out_scalar_strided = torch.empty((M, N), device="cuda", dtype=torch.float16)
    scaled_mm_per_token(A, B, Ascale, scalar_scale.contiguous(), torch.float16, out_scalar_ref)
    scaled_mm_per_token(A, B, _strided_1d(Ascale, 2), scalar_scale, torch.float16, out_scalar_strided)
    assert torch.equal(out_scalar_strided, out_scalar_ref)

    # Empty M=0 guard
    empty_out = torch.empty((0, N), device="cuda", dtype=torch.float16)
    scaled_mm_per_token(
        torch.empty((0, K), device="cuda", dtype=torch.float16),
        B,
        torch.empty((0,), device="cuda", dtype=torch.float32),
        Bscale,
        torch.float16,
        empty_out,
    )


def test_mamba_buffer_copy_and_fork_bounds_and_dst_strides():
    torch.manual_seed(1)
    L, S, D = 2, 8, 64
    src_big = torch.full((L, S + 4, D), 555.0, device="cuda", dtype=torch.float32)
    src = src_big[:, :S, :]
    src.copy_(torch.arange(L * S * D, device="cuda", dtype=torch.float32).reshape(L, S, D))

    # Padded-slot destination layout: stride(1) = D + 8 while shape is (L, S, D)
    dst_storage = torch.full((L, S + 4, D + 8), -777.0, device="cuda", dtype=torch.float32)
    dst_padded = dst_storage[:, :S, :D]
    assert dst_padded.stride(1) == D + 8 != src.stride(1)

    src_idx = torch.tensor([0, 3, 9, -2], device="cuda", dtype=torch.int32)
    dst_idx = torch.tensor([1, 4, 2, 5], device="cuda", dtype=torch.int32)
    copy_mamba_buffer(src, dst_padded, src_idx, dst_idx)

    assert torch.equal(dst_padded[:, 1, :], src[:, 0, :])
    assert torch.equal(dst_padded[:, 4, :], src[:, 3, :])
    # Out-of-bounds src_idx (9, -2) must not overwrite dst slots 2 or 5 with canary 555.0
    assert (dst_padded[:, 2, :] == -777.0).all()
    assert (dst_padded[:, 5, :] == -777.0).all()
    # Neighboring pad columns and canary tail slots must remain intact
    assert (dst_storage[:, :, D:] == -777.0).all()
    assert (dst_storage[:, S:, :] == -777.0).all()

    # dst-slot OOB write guard for copy & fork
    copy_mamba_buffer(
        src,
        dst_padded,
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        torch.tensor([10, -1], device="cuda", dtype=torch.int32),
    )
    assert (dst_storage[:, S:, :] == -777.0).all()

    dst_fork_storage = torch.full((L, S + 4, D + 8), -333.0, device="cuda", dtype=torch.float32)
    dst_fork = dst_fork_storage[:, :S, :D]
    fork_mamba_buffer(
        src,
        dst_fork,
        torch.tensor([0, 2, 99], device="cuda", dtype=torch.int32),
        torch.tensor([[0, 11], [2, 5], [6, 7]], device="cuda", dtype=torch.int32),
    )
    assert torch.equal(dst_fork[:, 0, :], src[:, 0, :])
    assert torch.equal(dst_fork[:, 2, :], src[:, 2, :])
    assert torch.equal(dst_fork[:, 5, :], src[:, 2, :])
    assert (dst_fork[:, 6, :] == -333.0).all()
    assert (dst_fork[:, 7, :] == -333.0).all()
    assert (dst_fork_storage[:, S:, :] == -333.0).all()
    assert (dst_fork_storage[:, :, D:] == -333.0).all()


def test_linear_att_copy_bounds_and_sentinel():
    torch.manual_seed(2)
    layers, reqs, conv_dim, k_wide, k_narrow = 2, 4, 16, 6, 4
    mtp_step = 1
    buf_num = 3
    ssm_dim = 32

    gpu_conv_big = torch.full((layers, reqs + 2, conv_dim, k_wide), 99.0, device="cuda", dtype=torch.float16)
    gpu_conv = gpu_conv_big[:, :reqs]
    gpu_conv.copy_(torch.randn_like(gpu_conv))

    gpu_ssm_big = torch.full((layers, (reqs + 2) * (mtp_step + 1), ssm_dim), 88.0, device="cuda", dtype=torch.float32)
    gpu_ssm = gpu_ssm_big[:, : reqs * (mtp_step + 1)]
    gpu_ssm.copy_(torch.randn_like(gpu_ssm))

    cpu_conv_big = torch.full((buf_num + 3, layers, conv_dim, k_narrow), -55.0, device="cuda", dtype=torch.float16)
    cpu_ssm_big = torch.full((buf_num + 3, layers, ssm_dim), -66.0, device="cuda", dtype=torch.float32)
    cpu_conv = cpu_conv_big[:buf_num]
    cpu_ssm = cpu_ssm_big[:buf_num]

    # Batch mixes: valid (req=2 -> page=1), sentinel (-1), OOB page (buf_num, -2), OOB req (reqs, -1)
    b_req_idx = torch.tensor([2, 1, 0, 0, reqs, -1], device="cuda", dtype=torch.int32)
    big_page_ids = torch.tensor([1, -1, buf_num, -2, 0, 2], device="cuda", dtype=torch.int32)

    copy_linear_att_state_to_kv_buffer(
        b_req_idx=b_req_idx,
        big_page_buffer_ids=big_page_ids,
        gpu_conv_state=gpu_conv,
        gpu_ssm_state=gpu_ssm,
        cpu_kv_conv_state=cpu_conv,
        cpu_kv_ssm_state=cpu_ssm,
        mtp_step=mtp_step,
    )

    assert torch.equal(cpu_conv[1], gpu_conv[:, 2, :, :k_narrow])
    assert torch.equal(cpu_ssm[1], gpu_ssm[:, 2 * (mtp_step + 1), :])
    # Untouched valid slots and canary slots past buf_num must remain unmodified
    assert (cpu_conv[0] == -55.0).all() and (cpu_ssm[0] == -66.0).all()
    assert (cpu_conv[2] == -55.0).all() and (cpu_ssm[2] == -66.0).all()
    assert (cpu_conv_big[buf_num:] == -55.0).all()
    assert (cpu_ssm_big[buf_num:] == -66.0).all()


def test_page_table_copy_bounds_and_wide_page_table():
    R, T, page_size = 4, 32, 4
    req_storage = torch.full((R + 3, T + 16), 909, device="cuda", dtype=torch.int32)
    req_to_token = req_storage[:R, :T]
    for r in range(R):
        req_to_token[r] = torch.arange(T, device="cuda", dtype=torch.int32) + r * 100

    # Wider page table (12 pages * 4 = 48 > 32) and OOB request indices (R+1, -1)
    page_table = torch.full((4, 12), -7, device="cuda", dtype=torch.int32)
    b_req_idx = torch.tensor([0, 2, R + 1, -1], device="cuda", dtype=torch.int32)
    page_table_copy(page_table, req_to_token, b_req_idx, page_size=page_size)

    assert torch.equal(page_table[0, :8], req_to_token[0, ::page_size] // page_size)
    assert torch.equal(page_table[1, :8], req_to_token[2, ::page_size] // page_size)
    # Tail columns beyond max_token_num and OOB request rows must not read canary 909 // 4 = 227
    assert (page_table[0, 8:] == -7).all()
    assert (page_table[1, 8:] == -7).all()
    assert (page_table[2] == -7).all()
    assert (page_table[3] == -7).all()


def test_kv_move_bounds_and_negative_index_isolation():
    L, S, D = 2, 8, 64
    carved = torch.full((L, S + 4, D), 666.0, device="cuda", dtype=torch.float16)
    # Put distinct padding between layer 0 and layer 1 so negative slot on layer 1 would hit 777.0
    carved[0, S:, :] = 777.0
    kv_view = carved[:, :S, :]
    for layer in range(L):
        for slot in range(S):
            kv_view[layer, slot] = float(layer * 100 + slot + 1)

    src_idx = torch.tensor([1, 9, -1, 3], device="cuda", dtype=torch.int32)
    dst_idx = torch.tensor([5, 2, 4, 10], device="cuda", dtype=torch.int32)
    copy_kv_buffer_to_kv_buffer(src_idx, dst_idx, kv_view)

    # Valid pair (1 -> 5) copied
    assert torch.equal(kv_view[:, 5, :], kv_view[:, 1, :])
    # OOB src (9, -1) did not overwrite dst slots 2 or 4 with 666.0 / 777.0
    assert (kv_view[0, 2, :] == 3.0).all() and (kv_view[1, 2, :] == 103.0).all()
    assert (kv_view[0, 4, :] == 5.0).all() and (kv_view[1, 4, :] == 105.0).all()
    # OOB dst (10) did not clobber canary slot 10
    assert (carved[0, S:, :] == 777.0).all()
    assert (carved[1, S:, :] == 666.0).all()
