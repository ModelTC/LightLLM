# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
from contextlib import contextmanager
import threading
import torch

import triton

from .utils import tensor_cache

_GRAPH_CHUNK_META = threading.local()


@contextmanager
def override_chunk_meta(
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
    chunk_size: int = 64,
):
    """Temporarily bind precomputed static chunk metadata for CUDA Graph capture/replay.

    Thread-local and zero-overhead when inactive; checked before ``@tensor_cache`` so
    all FLA GDN kernels (and fused Decision GDN kernels) reuse static GPU buffers
    without triggering GPU->CPU ``.tolist()`` syncs during graph capture.
    """
    prev = getattr(_GRAPH_CHUNK_META, "entry", None)
    _GRAPH_CHUNK_META.entry = (cu_seqlens, chunk_size, chunk_indices, chunk_offsets)
    try:
        yield
    finally:
        _GRAPH_CHUNK_META.entry = prev


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


@tensor_cache
def _prepare_chunk_indices_cached(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    # TODO: tolist() 会把 chunk 数同步回 CPU。以后改成在设备上构造索引，去掉这次同步。
    counts = triton.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()
    if not counts:
        return cu_seqlens.new_empty((0, 2))
    indices = torch.cat([torch.arange(n) for n in counts])
    seq_ids = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    return torch.stack([seq_ids, indices], 1).to(cu_seqlens)


def prepare_chunk_indices(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    entry = getattr(_GRAPH_CHUNK_META, "entry", None)
    if entry is not None and entry[0] is cu_seqlens and entry[1] == chunk_size:
        return entry[2]
    return _prepare_chunk_indices_cached(cu_seqlens, chunk_size)


@tensor_cache
def _prepare_chunk_offsets_cached(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    return torch.cat([cu_seqlens.new_tensor([0]), triton.cdiv(prepare_lens(cu_seqlens), chunk_size)]).cumsum(-1)


def prepare_chunk_offsets(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    entry = getattr(_GRAPH_CHUNK_META, "entry", None)
    if entry is not None and entry[0] is cu_seqlens and entry[1] == chunk_size:
        return entry[3]
    return _prepare_chunk_offsets_cached(cu_seqlens, chunk_size)
