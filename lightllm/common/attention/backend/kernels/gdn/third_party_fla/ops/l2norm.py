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
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0).to(tl.int64)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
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
    eps,
    NB,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def l2norm_fwd_kernel2(X, Y, eps, M, N: tl.constexpr, BN: tl.constexpr, MBLOCK: tl.constexpr):
    xoffset = tl.program_id(0).to(tl.int64) * MBLOCK
    row_idx = xoffset + tl.arange(0, MBLOCK)[:, None]
    rindex = tl.arange(0, BN)[None, :]
    mask = (row_idx < M) & (rindex < N)
    offsets = rindex + N * row_idx
    xs = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    square = xs * xs
    square_sum = tl.sum(tl.where(mask, square, 0.0), axis=1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    tl.store(Y + offsets, (xs * rsqrt).to(Y.dtype.element_ty), mask=mask)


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

    l2norm_fwd_kernel1[(T,)](x, y, eps=eps, D=D, BD=BD, num_warps=num_warps)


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

    grid = (triton.cdiv(T, BT),)
    l2norm_fwd_kernel[grid](x, y, eps, NB=NB, T=T, D=D, BT=BT, BD=BD, num_warps=num_warps)


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    # rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if not USE_DEFAULT_FLA_NORM:
        MBLOCK = 32
        # M, N = x.shape
        l2norm_fwd_kernel2[(triton.cdiv(T, MBLOCK),)](
            x,
            y,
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
