# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import os

import torch

import triton
import triton.language as tl
from lightllm.common.triton_utils.autotuner import autotune

BT_LIST = [8, 16, 32, 64, 128]

USE_DEFAULT_FLA_NORM = int(os.getenv("USE_DEFAULT_FLA_NORM", "0"))


@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    stride_x_row,
    stride_x_col,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0).to(tl.int64)
    x += i_t * stride_x_row
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD).to(tl.int64)
    mask = cols < D
    b_x = tl.load(x + cols * stride_x_col, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    # tl.store(Rstd + i_t, rstd)
    # Normalize and apply linear transformation
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


@triton.jit(do_not_specialize=["NB"])
def l2norm_fwd_kernel(
    x,
    y,
    stride_x_row,
    stride_x_col,
    eps,
    NB,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    p_x = tl.make_block_ptr(x, (T, D), (stride_x_row, stride_x_col), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def l2norm_fwd_kernel2(X, Y, stride_x_row, stride_x_col, eps, M, N, BD: tl.constexpr, MBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * MBLOCK
    row_idx = (xoffset + tl.arange(0, MBLOCK)[:, None]).to(tl.int64)
    xmask = row_idx < M
    rindex = tl.arange(0, BD)[None, :].to(tl.int64)
    mask = xmask & (rindex < N)
    xs = tl.load(X + (row_idx * stride_x_row + rindex * stride_x_col), mask, other=0.0).to(tl.float32)
    square_sum = tl.sum(xs * xs, 1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    tl.store(Y + (row_idx * N + rindex), xs * rsqrt, mask)


def _get_l2norm_kernel1_configs():
    return [{"num_warps": num_warps} for num_warps in [1, 2, 4, 8, 16, 32]]


def _get_l2norm_kernel1_static_key(x):
    D = x.shape[-1]
    return {"D": D}


def _get_l2norm_kernel1_run_key(x):
    return x.shape[0]  # T


@autotune(
    kernel_name="l2norm_fwd_kernel1",
    configs_gen_func=_get_l2norm_kernel1_configs,
    static_key_func=_get_l2norm_kernel1_static_key,
    run_key_func=_get_l2norm_kernel1_run_key,
)
def _l2norm_fwd_kernel1_wrapper(x, y, eps, D, BD, run_config=None):
    if run_config is None:
        run_config = {"num_warps": 4}

    num_warps = run_config.get("num_warps", 4)
    T = x.shape[0]
    stride_x_row, stride_x_col = x.stride()

    l2norm_fwd_kernel1[(T,)](x, y, stride_x_row, stride_x_col, eps=eps, D=D, BD=BD, num_warps=num_warps)


def _get_l2norm_kernel_configs():
    return [{"BT": BT, "num_warps": num_warps} for num_warps in [1, 2, 4, 8, 16] for BT in BT_LIST]


def _get_l2norm_kernel_static_key(x):
    D = x.shape[-1]
    return {"D": D}


def _get_l2norm_kernel_run_key(x):
    return x.shape[0]  # T


@autotune(
    kernel_name="l2norm_fwd_kernel",
    configs_gen_func=_get_l2norm_kernel_configs,
    static_key_func=_get_l2norm_kernel_static_key,
    run_key_func=_get_l2norm_kernel_run_key,
)
def _l2norm_fwd_kernel_wrapper(x, y, eps, T, D, BD, NB, run_config=None):
    if run_config is None:
        run_config = {"BT": 32, "num_warps": 4}

    BT = run_config.get("BT", 32)
    num_warps = run_config.get("num_warps", 4)
    stride_x_row, stride_x_col = x.stride()

    grid = (triton.cdiv(T, BT),)
    l2norm_fwd_kernel[grid](x, y, stride_x_row, stride_x_col, eps, NB=NB, T=T, D=D, BT=BT, BD=BD, num_warps=num_warps)


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
    x_shape_og = x.shape
    D = x.shape[-1]
    x = x if x.ndim == 2 else x.reshape(-1, D)
    T = x.shape[0]
    out_dtype = x.dtype if output_dtype is None else output_dtype
    y = torch.empty((T, D), dtype=out_dtype, device=x.device)
    if T == 0 or D == 0:
        return y.view(x_shape_og)

    assert y.stride(-1) == 1
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if not USE_DEFAULT_FLA_NORM:
        MBLOCK = 32
        stride_x_row, stride_x_col = x.stride()
        l2norm_fwd_kernel2[(triton.cdiv(T, MBLOCK),)](
            x,
            y,
            stride_x_row,
            stride_x_col,
            eps,
            T,
            D,
            BD,
            MBLOCK,
        )
    else:
        if D <= 512:
            NB = triton.cdiv(T, 2048)
            _l2norm_fwd_kernel_wrapper(x, y, eps, T, D, BD, NB)
        else:
            _l2norm_fwd_kernel1_wrapper(x, y, eps, D, BD)

    return y.view(x_shape_og)
