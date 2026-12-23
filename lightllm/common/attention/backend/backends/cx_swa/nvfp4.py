"""Hopper FA3 attention over selected NVFP4 CxSWA pages."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

from collections.abc import Callable

import torch

from lightllm.common.attention.backend.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.attention.state.packed_kv_layout import PackedKVLayout
from . import CxSWAAttConfig, CxSWAAttInputs


if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4CxSWAAttConfig(CxSWAAttConfig):
    # 滑窗和压缩页共用的 KV 字节布局，页内 token 数可以不同。
    layout: PackedKVLayout | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.layout is None or self.layout.format != "nvfp4_block16":
            raise ValueError("NVFP4 CxSWA requires an NVFP4 page layout")
        self.layout.check_nvfp4_dimensions(kv_dim=self.layout.kv_dim, rope_dim=self.layout.rope_dim)
        if self.compress_ratio not in (0, 4, 128):
            raise ValueError("V4 NVFP4 supports only SWA, C4 and C128")
        if self.dtype != torch.bfloat16 or self.layout.kv_dim != self.v_head_dim:
            raise ValueError("NVFP4 CxSWA requires BF16 computation with matching KV and value dimensions")


@dataclass(frozen=True)
class NVFP4CxSWAMetadata:
    # C128 各层共用的有效前缀总长度。纯 SWA 直接读取输入，C4 每层重新选择。
    shared_lengths: torch.Tensor | None


class _NVFP4CxSWABackend:
    def __init__(
        self, role: str, microbatch_index: int, att_config: NVFP4CxSWAAttConfig, build_info: AttentionBuildInfo
    ):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        if torch.cuda.get_device_capability() != (9, 0):
            raise NotImplementedError("NVFP4 CxSWA requires Hopper FA3")
        self.staged_bytes = 64 * 1024 * 1024
        self.capacity = self.staged_bytes // (att_config.layout.kv_dim * torch.bfloat16.itemsize)
        self.workspace = None
        self.query_tile = 32
        device = torch.cuda.current_device()
        self.pages = torch.arange(self.capacity, dtype=torch.int32, device=device)
        self.cu_q = torch.arange(self.query_tile + 1, dtype=torch.int32, device=device)

    @property
    def requires_cpu_cache_sync(self) -> bool:
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars(args="LIGHTLLM_FA3_CPU_CACHE_SYNC")

    def get_scratch_buffer_bytes(self) -> int:
        return self.staged_bytes + (self.capacity + self.query_tile) * torch.int32.itemsize

    def create_att_metadata(self, infer_state: "InferStateInfo"):
        # The manager owns this single-stream scratch range. Graph replay only copies lengths.
        if self.workspace is None:
            packed = infer_state.attention_backend_manager.scratch_tensor(nbytes=self.get_scratch_buffer_bytes())
            temporary = packed[self.staged_bytes :].view(torch.int32)
            self.workspace = dict(
                kv=packed[: self.staged_bytes].view(torch.bfloat16).view(-1, 1, self.att_config.layout.kv_dim),
                selected=temporary[: self.capacity],
                lengths=temporary[self.capacity :],
                pages=self.pages,
                cu_q=self.cu_q,
            )
        if self.att_config.compress_ratio != 128:
            return NVFP4CxSWAMetadata(shared_lengths=None)
        # The shared builder represents an empty C128 history as one -1 sentinel.
        extra = torch.where(infer_state.dsv4_c128_indices[:, 0] >= 0, infer_state.dsv4_c128_lengths, 0)
        return NVFP4CxSWAMetadata(shared_lengths=infer_state.dsv4_swa_lengths + extra)

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: NVFP4CxSWAMetadata,
        att_inputs: CxSWAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
        config = self.att_config
        # SWA 和 C128 的索引沿最后一维连续，有效项从列 0 开始。C128 空行由首列 -1 标记。
        first = att_inputs.swa_cache
        extra = att_inputs.compressed_cache
        return packed_sparse_attention(
            q=att_inputs.q,
            first=first.flatten(1),
            extra=extra.flatten(1) if extra is not None else None,
            indices=att_inputs.swa_indices,
            lengths=att_inputs.swa_lengths,
            extra_indices=att_inputs.compressed_indices,
            extra_lengths=att_inputs.compressed_lengths,
            layout=config.layout,
            first_page=first.shape[1],
            extra_page=extra.shape[1] if extra is not None else 1,
            scale=config.softmax_scale,
            sink=att_inputs.sink_logits,
            workspace=self.workspace,
            shared_lengths=att_inputs.swa_lengths if config.compress_ratio == 0 else att_metadata.shared_lengths,
            out=out,
        )

    @classmethod
    def check_runtime_available(cls, role: str, att_config: NVFP4CxSWAAttConfig, build_info: AttentionBuildInfo):
        from sgl_kernel.flash_attn import is_fa3_supported

        if torch.cuda.get_device_capability() != (9, 0) or not is_fa3_supported():
            raise NotImplementedError("NVFP4 CxSWA requires Hopper FA3")
        backend = cls(role=role, microbatch_index=0, att_config=att_config, build_info=build_info)
        scratch = torch.empty(backend.get_scratch_buffer_bytes(), dtype=torch.uint8, device="cuda")
        infer = SimpleNamespace(attention_backend_manager=SimpleNamespace(scratch_tensor=lambda nbytes: scratch))
        layout = att_config.layout
        q = torch.zeros(1, att_config.num_heads, layout.kv_dim, dtype=att_config.dtype, device="cuda")
        pages = torch.zeros(1, 1, 1, layout.entry_bytes, dtype=torch.uint8, device="cuda")
        indices = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
        lengths = torch.ones(1, dtype=torch.int32, device="cuda")
        infer.dsv4_swa_lengths = lengths
        infer.dsv4_c128_indices = indices
        infer.dsv4_c128_lengths = lengths
        inputs = CxSWAAttInputs(
            q=q,
            swa_cache=pages,
            swa_indices=indices,
            swa_lengths=lengths,
            compressed_cache=pages if att_config.compress_ratio else None,
            compressed_indices=indices if att_config.compress_ratio else None,
            compressed_lengths=lengths if att_config.compress_ratio else None,
            sink_logits=torch.zeros(att_config.num_heads, dtype=torch.float32, device="cuda")
            if att_config.has_sinks
            else None,
        )
        out = backend.forward(
            infer_state=infer,
            att_metadata=backend.create_att_metadata(infer_state=infer),
            att_inputs=inputs,
            out=torch.empty_like(q),
        )
        if not torch.isfinite(out).all() or torch.count_nonzero(out).item():
            raise RuntimeError("NVFP4 CxSWA runtime probe returned invalid output")


class NVFP4CxSWAPrefillBackend(_NVFP4CxSWABackend, PrefillAttentionBackend):
    pass


class NVFP4CxSWADecodeBackend(_NVFP4CxSWABackend, DecodeAttentionBackend):
    pass


def packed_sparse_attention(
    q: torch.Tensor,
    first: torch.Tensor,
    extra: torch.Tensor | None,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    # 滑窗和压缩页共用的 KV 字节布局，页内 token 数可以不同。
    layout: PackedKVLayout,
    first_page: int,
    extra_page: int,
    scale: float,
    sink: torch.Tensor | None,
    workspace: dict[str, torch.Tensor],
    shared_lengths: torch.Tensor | None,
    out: torch.Tensor,
):
    """Attend to the selected entries without a persistent dequantized cache."""
    from lightllm.common.attention.backend.kernels.mla.packed_sparse import apply_sink, stage_selected_kv
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    rows, _, dim = q.shape
    assert q.dtype == torch.bfloat16 and layout.format == "nvfp4_block16"
    assert layout.kv_dim == dim and out.shape == q.shape
    assert first.dtype == torch.uint8 and first.ndim == 2 and first.stride(1) == 1
    assert first.shape[1] == first_page * layout.entry_bytes
    indices = indices[:, 0] if indices.ndim == 3 else indices
    width = indices.shape[1]
    extra_width = 0
    if extra is not None:
        assert extra.shape[1] == extra_page * layout.entry_bytes
        assert extra.dtype == torch.uint8 and extra.ndim == 2 and extra.stride(1) == 1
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
            rope_dim=layout.rope_dim,
        )
        # only_qv ignores Q/K. Pass existing views so FA3 does not allocate placeholders.
        query = q[begin : begin + count]
        values = staged.view(-1, 1, 1, dim)
        result, lse, *_ = flash_attn_with_kvcache(
            q=query[..., :64],
            qv=query,
            k_cache=values[..., :64],
            v_cache=values,
            page_table=page_table[:count],
            cache_seqlens=counts,
            cu_seqlens_q=workspace["cu_q"][: count + 1],
            max_seqlen_q=1,
            softmax_scale=scale,
            causal=False,
            only_qv=True,
            num_splits=1,
            return_softmax_lse=True,
        )
        apply_sink(result=result, lse=lse, sink=sink, counts=counts, out=out, begin=begin)
    return out
