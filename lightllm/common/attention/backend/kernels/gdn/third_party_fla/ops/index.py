# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
import torch

import triton

from .utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


@tensor_cache
def prepare_chunk_indices(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    # TODO: tolist() 会把 chunk 数同步回 CPU。以后改成在设备上构造索引，去掉这次同步。
    counts = triton.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()
    if not counts:
        return cu_seqlens.new_empty((0, 2))
    indices = torch.cat([torch.arange(n) for n in counts])
    seq_ids = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    return torch.stack([seq_ids, indices], 1).to(cu_seqlens)


@tensor_cache
def prepare_chunk_offsets(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    return torch.cat([cu_seqlens.new_tensor([0]), triton.cdiv(prepare_lens(cu_seqlens), chunk_size)]).cumsum(-1)


def validate_cu_seqlens(
    cu_seqlens: torch.Tensor,
    total_tokens: int,
    batch_size: int = 1,
) -> torch.Tensor:
    """Validate varlen ``cu_seqlens`` coverage and return a contiguous 1D view."""
    if batch_size != 1:
        raise ValueError(f"Expected batch size 1 when cu_seqlens is provided, got {batch_size}")
    min_len = 1 if total_tokens == 0 else 2
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < min_len:
        raise ValueError(
            f"cu_seqlens must be a 1D tensor with at least {min_len} elements, got shape {tuple(cu_seqlens.shape)}"
        )
    if not cu_seqlens.is_contiguous():
        cu_seqlens = cu_seqlens.contiguous()
    if not torch.cuda.is_current_stream_capturing():
        cu_list = cu_seqlens.tolist()
        if cu_list[0] != 0:
            raise ValueError(f"cu_seqlens[0] must be 0, got {cu_list[0]}")
        if cu_list[-1] != total_tokens:
            raise ValueError(f"cu_seqlens[-1] ({cu_list[-1]}) must equal total tokens T ({total_tokens})")
        if any(b < a for a, b in zip(cu_list, cu_list[1:])):
            raise ValueError("cu_seqlens must be non-decreasing")
    return cu_seqlens
