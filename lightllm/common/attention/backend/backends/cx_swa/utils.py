"""CxSWA backends 共用的辅助函数。"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from inspect import signature
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from lightllm.common.attention.backend.backend import (
        AttentionBackend,
        AttentionBuildInfo,
    )
    from . import NVFP4CxSWAAttConfig


def write_flashmla_swa(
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


# --- NVFP4 CxSWA 无状态辅助函数 ---


def require_nvfp4_cx_swa_device() -> None:
    """确认当前运行在支持 Hopper FA3 的 NVIDIA SM90 GPU 上（排除 ROCm 与非 Hopper 设备）。"""
    if torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise NotImplementedError("NVFP4 CxSWA requires Hopper FA3")


def check_nvfp4_cx_swa_config(
    att_config: NVFP4CxSWAAttConfig,
    build_info: AttentionBuildInfo,
) -> None:
    """纯 CPU 静态校验：确认有界临时区至少能容纳单条 query 的滑窗与最宽压缩索引。"""
    staged_capacity = att_config.staged_bytes // (att_config.v_head_dim * torch.bfloat16.itemsize)
    if att_config.has_compressed_cache:
        entries = max(1, build_info.max_seq_len // att_config.compress_ratio)
        # 全量索引按 64 对齐。TopK 的短序列也可能使用全量索引。
        if att_config.index_topk is not None:
            entries = min(entries, att_config.index_topk)
        width = ((entries + 63) // 64) * 64
        if width + 128 > staged_capacity:
            raise NotImplementedError(
                f"NVFP4 CxSWA staged capacity {staged_capacity} cannot fit SWA + compressed width {128 + width} "
                f"for max_seq_len={build_info.max_seq_len}"
            )


def build_nvfp4_cx_swa_workspace(
    scratch_buffer: torch.Tensor,
    staged_bytes: int,
    capacity: int,
    kv_dim: int,
    pages: torch.Tensor,
    cu_q: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """将共享 scratch buffer 切分为反量化 KV 区与紧凑选择缓冲视图。"""
    temporary = scratch_buffer[staged_bytes:].view(torch.int32)
    return dict(
        kv=scratch_buffer[:staged_bytes].view(torch.bfloat16).view(-1, 1, kv_dim),
        selected=temporary[:capacity],
        lengths=temporary[capacity:],
        pages=pages,
        cu_q=cu_q,
    )


# TODO: NVFP4 CxSWA 的 prefill 和 decode 性能仍有很大提升空间。
# 当前 prefill 与 decode 均先将 NVFP4 KV 反量化到有界 BF16 scratch 临时区，再调用
# FA3 only_qv（num_splits=1）并额外启动 apply_sink kernel：
# 1. prefill 在短输入/小批量下存在额外的反量化、页表构建与多 kernel 启动开销；
#    超长上下文超出工作区容量时会回退到逐行分块反量化；
# 2. decode 仍沿用按 query_tile=32 切分的逐行分块反量化路径，缺少跨行页共享与
#    split-KV 并行，在较大批量下需多轮循环启动反量化与 FA3。
# 后续可通过融合 NVFP4 在线反量化与注意力/sink 计算（如定制 NVFP4 注意力内核）、
# 优化 decode 批处理切分以及降低小批量/超长上下文路径开销来进一步提升性能。
def packed_sparse_attention(
    q: torch.Tensor,
    first: torch.Tensor,
    extra: torch.Tensor | None,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    first_page: int,
    extra_page: int,
    rope_dim: int,
    scale: float,
    sink: torch.Tensor | None,
    workspace: dict[str, torch.Tensor],
    shared_lengths: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    """在有界临时区解码选中的 NVFP4 KV 并用 Hopper FA3 only_qv 计算稀疏注意力，原地写回 out。"""
    from lightllm.common.attention.backend.kernels.mla.packed_sparse import stage_selected_kv

    rows = q.shape[0]
    indices = indices[:, 0] if indices.ndim == 3 else indices
    width = indices.shape[1]
    extra_width = 0
    if extra is not None:
        extra_indices = extra_indices[:, 0] if extra_indices.ndim == 3 else extra_indices
        extra_width = extra_indices.shape[1]
    total_width = width + extra_width
    capacity = min(workspace["lengths"].numel(), workspace["kv"].shape[0] // total_width)
    assert capacity > 0, "Reserved selected-KV workspace must fit at least one query"
    staged = workspace["kv"][: capacity * total_width]
    selected = workspace["selected"][: capacity * total_width]
    page_table = workspace["pages"][: capacity * total_width].view(capacity, total_width)
    for begin in range(0, rows, capacity):
        count = min(capacity, rows - begin)
        counts = workspace["lengths"][:count] if shared_lengths is None else shared_lengths[begin : begin + count]
        stage_selected_kv(
            first=first,
            extra=extra,
            indices=indices,
            extra_indices=extra_indices,
            lengths=lengths,
            extra_lengths=extra_lengths,
            selected=selected if shared_lengths is None else None,
            counts=counts,
            staged=staged,
            begin=begin,
            count=count,
            first_page=first_page,
            extra_page=extra_page,
            rope_dim=rope_dim,
        )
        run_nvfp4_fa3(
            q=q[begin : begin + count],
            staged=staged,
            page_table=page_table[:count],
            counts=counts,
            cu_q=workspace["cu_q"][: count + 1],
            scale=scale,
            sink=sink,
            out=out[begin : begin + count],
        )
    return out


def run_nvfp4_fa3(
    q: torch.Tensor,
    staged: torch.Tensor,
    page_table: torch.Tensor,
    counts: torch.Tensor,
    cu_q: torch.Tensor,
    scale: float,
    sink: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """每页一个 BF16 KV。页表既可指向逐行展开的 KV，也可让多行引用同一槽。"""
    from lightllm.common.attention.backend.kernels.mla.packed_sparse import apply_sink
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    # only_qv 忽略 Q/K，使用已有切片避免分配占位张量。
    values = staged.unsqueeze(2)
    _, lse, *_ = flash_attn_with_kvcache(
        q=q[..., :64],
        qv=q,
        k_cache=values[..., :64],
        v_cache=values,
        page_table=page_table,
        cache_seqlens=counts,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        softmax_scale=scale,
        causal=False,
        only_qv=True,
        num_splits=1,
        return_softmax_lse=True,
        out=out,
    )
    apply_sink(out=out, lse=lse, sink=sink, counts=counts)


def check_nvfp4_cx_swa_runtime(backend: AttentionBackend) -> None:
    """在子进程内检查 Hopper FA3 only_qv 支持并用 1 行全零 query 验证端到端探针。"""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache, is_fa3_supported
    from . import CxSWAAttInputs

    if not is_fa3_supported():
        raise NotImplementedError("NVFP4 CxSWA requires Hopper FA3")
    if "only_qv" not in signature(flash_attn_with_kvcache).parameters:
        raise NotImplementedError("NVFP4 CxSWA requires sgl_kernel FA3 with only_qv support")

    att_config = backend.att_config
    scratch = torch.empty(backend.get_scratch_buffer_bytes(), dtype=torch.uint8, device="cuda")
    infer = SimpleNamespace(attention_backend_manager=SimpleNamespace(scratch_tensor=lambda nbytes: scratch[:nbytes]))
    q = torch.zeros(1, att_config.num_heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
    pages = torch.zeros(1, 1, 1, att_config.entry_bytes, dtype=torch.uint8, device="cuda")
    indices = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    lengths = torch.ones(1, dtype=torch.int32, device="cuda")
    infer.get_cx_swa_shared_lengths = lambda compress_ratio: lengths + lengths
    inputs = CxSWAAttInputs(
        q=q,
        swa_cache=pages,
        swa_indices=indices,
        swa_lengths=lengths,
        compressed_cache=pages if att_config.has_compressed_cache else None,
        compressed_indices=indices if att_config.has_compressed_cache else None,
        compressed_lengths=lengths if att_config.has_compressed_cache else None,
        sink_logits=(
            torch.zeros(att_config.num_heads, dtype=torch.float32, device="cuda") if att_config.has_sinks else None
        ),
    )
    out = backend.forward(
        infer_state=infer,
        att_metadata=backend.create_att_metadata(infer_state=infer),
        att_inputs=inputs,
        out=torch.empty_like(q),
    )
    if not torch.isfinite(out).all():
        raise RuntimeError(f"{type(backend).__name__} runtime check produced a non-finite output")
