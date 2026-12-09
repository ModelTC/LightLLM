"""CxSWA backends 共用的辅助函数。"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from inspect import signature

import torch


def write_flashmla_swa(
    *,
    kernel: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: object,
    softmax_scale: float,
    indices: torch.Tensor,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor,
    extra_k_cache: torch.Tensor | None,
    extra_indices_in_kvcache: torch.Tensor | None,
    extra_topk_length: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """把 FlashMLA 的结果写进 out。q 是 [rows, 1, heads, dim]，out 是 [rows, heads, dim]。

    接受 out 的版本直接写入连续 buffer。否则 kernel 返回自己的输出，再拷进来。

    CxSWA 把每个 query token 做成 batch 里的一行，seq_len_q 固定为 1。FlashMLA 在第一次
    flash_mla_with_kvcache 里用 q.shape[0] 当 scheduler 的 batch。scheduler 在
    get_decoding_sched_meta.cu 里申请动态共享内存，大小是 int32 * (5 * batch + 1)，
    再交给 cudaFuncSetAttribute。超过本卡 opt-in 共享内存时，这个调用返回 invalid argument，
    进程直接退出，Python 收不到异常。H200 的上限是 232448 字节，大约 11622 行。
    warmup 按 --batch_max_tokens 做一段 prefill，设成 16384 时就会撞上。

    这条公式从 2025-04-22 的 c2067be 就有。更早的 kernel 用编译期 MaxBatchSize=4096，
    但那时 batch 是请求数（seqlens_k 的长度），query 长度在 seqlen_q 里，不进这块共享内存。
    2026-01-16 的 #150 改成用 q.shape[0]。旧的稀疏 prefill 走 flash_mla_sparse_fwd，不经过这个 scheduler。

    行数不超过上限时仍用调用方传入的 scheduler，CUDA graph 捕获和回放依赖这份固定形状的缓冲。
    超过时按行切开。每一段的 batch 不同，FlashMLASchedMeta 第一次调用会记下 batch，
    之后形状不一致会断言失败，所以每段单独要一份 get_mla_metadata()。
    k_cache、extra_k_cache、attn_sink 不按行切，它们不是每个 query 一行。
    切开会在调用里分配新的 scheduler 张量，不能放进 CUDA graph 捕获；
    decode 和短 prefill 不会走到这个分支。
    """
    rows = q.shape[0]
    device_index = q.device.index if q.device.index is not None else torch.cuda.current_device()
    limit = _flashmla_scheduler_batch_limit(device_index=device_index)
    if rows <= limit:
        _write_flashmla_swa_rows(
            kernel=kernel,
            q=q,
            k_cache=k_cache,
            head_dim_v=head_dim_v,
            tile_scheduler_metadata=tile_scheduler_metadata,
            softmax_scale=softmax_scale,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out,
        )
        return
    from flash_mla import get_mla_metadata

    # 按 scheduler 一次能放下的行数切开。q、下标、长度和 out 都取 [start:end]，
    # cache 和 sink 整段共用。每一段的 batch 不同，单独要一份还没填过的 scheduler。
    for start in range(0, rows, limit):
        end = min(start + limit, rows)
        _write_flashmla_swa_rows(
            kernel=kernel,
            q=q[start:end],
            k_cache=k_cache,
            head_dim_v=head_dim_v,
            tile_scheduler_metadata=get_mla_metadata()[0],
            softmax_scale=softmax_scale,
            indices=indices[start:end],
            attn_sink=attn_sink,
            topk_length=topk_length[start:end],
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=(
                None if extra_indices_in_kvcache is None else extra_indices_in_kvcache[start:end]
            ),
            extra_topk_length=None if extra_topk_length is None else extra_topk_length[start:end],
            out=out[start:end],
        )


def _write_flashmla_swa_rows(
    *,
    kernel: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: object,
    softmax_scale: float,
    indices: torch.Tensor,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor,
    extra_k_cache: torch.Tensor | None,
    extra_indices_in_kvcache: torch.Tensor | None,
    extra_topk_length: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    if _supports_flashmla_out(kernel=kernel) and out.is_contiguous():
        kernel(
            q=q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=head_dim_v,
            tile_scheduler_metadata=tile_scheduler_metadata,
            num_splits=None,
            softmax_scale=softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out.unsqueeze(1),
        )
        return
    result, _lse = kernel(
        q=q,
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=head_dim_v,
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=None,
        softmax_scale=softmax_scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        topk_length=topk_length,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices_in_kvcache,
        extra_topk_length=extra_topk_length,
    )
    out.copy_(result.squeeze(1))


@lru_cache(maxsize=8)
def _flashmla_scheduler_batch_limit(device_index: int) -> int:
    """一次 scheduler launch 能容纳的 query 行数。

    与 get_decoding_sched_meta.cu 里的 smem_size = sizeof(int) * (b * 5 + 1) 对齐。
    用的是 opt-in 共享内存，不是默认的 48KB。结果按设备缓存。
    """
    max_smem = torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin
    return max(1, (max_smem // 4 - 1) // 5)


@lru_cache(maxsize=2)
def _supports_flashmla_out(kernel: Callable[..., tuple[torch.Tensor, torch.Tensor]]) -> bool:
    """这个 FlashMLA kernel 是否把结果写进调用方的 out。旧版本会自己返回一块输出。"""
    return "out" in signature(kernel).parameters
