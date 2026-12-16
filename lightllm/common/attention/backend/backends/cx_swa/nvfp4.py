"""Hopper FA3 attention over selected NVFP4 CxSWA pages."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import triton

from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.attention.state.packed_kv_layout import PackedKVLayout
from . import CxSWAAttConfig, CxSWAAttInputs


STAGED_KV_BYTES = 64 * 1024 * 1024
QUERY_TILE_SIZE = 32


@dataclass(frozen=True)
class NVFP4CxSWAAttConfig(CxSWAAttConfig):
    layout: PackedKVLayout | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.layout is None or self.layout.format != "nvfp4_block16":
            raise ValueError("NVFP4 CxSWA requires an NVFP4 page layout")
        if self.dtype != torch.bfloat16 or self.layout.kv_dim != self.v_head_dim:
            raise ValueError("NVFP4 CxSWA requires BF16 computation with matching KV and value dimensions")


class _NVFP4CxSWABackend:
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role, microbatch_index, att_config, build_info)
        self.staged_bytes = STAGED_KV_BYTES
        self.capacity = STAGED_KV_BYTES // (att_config.layout.kv_dim * torch.bfloat16.itemsize)
        self.query_tile = QUERY_TILE_SIZE
        device = torch.cuda.current_device()
        self.pages = torch.arange(self.capacity, dtype=torch.int32, device=device)
        self.cu_q = torch.arange(self.query_tile + 1, dtype=torch.int32, device=device)

    def get_scratch_buffer_bytes(self):
        return self.staged_bytes + (self.capacity + self.query_tile) * torch.int32.itemsize

    def create_att_metadata(self, infer_state):
        return None

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        config = self.att_config
        first = att_inputs.swa_cache
        extra = att_inputs.compressed_cache
        packed = infer_state.attention_backend_manager.scratch_tensor(self.get_scratch_buffer_bytes())
        temporary = packed[self.staged_bytes :].view(torch.int32)
        workspace = dict(
            kv=packed[: self.staged_bytes].view(torch.bfloat16).view(-1, 1, config.layout.kv_dim),
            selected=temporary[: self.capacity],
            lengths=temporary[self.capacity :],
            pages=self.pages,
            cu_q=self.cu_q,
        )
        return _packed_sparse_attention(
            att_inputs.q,
            first.flatten(1),
            extra.flatten(1) if extra is not None else None,
            att_inputs.swa_indices,
            att_inputs.swa_lengths,
            att_inputs.compressed_indices,
            att_inputs.compressed_lengths,
            config.layout,
            config.layout if extra is not None else None,
            first.shape[1],
            extra.shape[1] if extra is not None else 1,
            config.softmax_scale,
            att_inputs.sink_logits,
            workspace,
            out,
        )

    @classmethod
    def check_runtime_available(cls, role, att_config, build_info):
        from sgl_kernel.flash_attn import is_fa3_supported

        if torch.cuda.get_device_capability() != (9, 0) or not is_fa3_supported():
            raise NotImplementedError("NVFP4 CxSWA requires Hopper FA3")
        backend = cls(role, 0, att_config, build_info)
        scratch = torch.empty(backend.get_scratch_buffer_bytes(), dtype=torch.uint8, device="cuda")
        infer = SimpleNamespace(attention_backend_manager=SimpleNamespace(scratch_tensor=lambda nbytes: scratch))
        layout = att_config.layout
        q = torch.zeros(1, att_config.num_heads, layout.kv_dim, dtype=att_config.dtype, device="cuda")
        pages = torch.zeros(1, 1, 1, layout.entry_bytes, dtype=torch.uint8, device="cuda")
        indices = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
        lengths = torch.ones(1, dtype=torch.int32, device="cuda")
        inputs = CxSWAAttInputs(
            q,
            pages,
            indices,
            lengths,
            compressed_cache=pages if att_config.compress_ratio else None,
            compressed_indices=indices if att_config.compress_ratio else None,
            compressed_lengths=lengths if att_config.compress_ratio else None,
            sink_logits=torch.zeros(att_config.num_heads, dtype=torch.float32, device="cuda")
            if att_config.has_sinks
            else None,
        )
        out = backend.forward(infer, None, inputs, torch.empty_like(q))
        if not torch.isfinite(out).all() or torch.count_nonzero(out).item():
            raise RuntimeError("NVFP4 CxSWA runtime probe returned invalid output")


class NVFP4CxSWAPrefillBackend(_NVFP4CxSWABackend, PrefillAttentionBackend):
    pass


class NVFP4CxSWADecodeBackend(_NVFP4CxSWABackend, DecodeAttentionBackend):
    pass


def _packed_sparse_attention(
    q,
    first,
    extra,
    indices,
    lengths,
    extra_indices,
    extra_lengths,
    first_layout,
    extra_layout,
    first_page,
    extra_page,
    scale,
    sink,
    workspace,
    out,
):
    """Attend to the selected entries without a persistent dequantized cache."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from lightllm.common.attention.backend.kernels.mla.packed_sparse import (
        _apply_sink,
        _compact_two_sources,
        _gather_packed_nvfp4,
    )

    rows, heads, dim = q.shape
    assert q.dtype == torch.bfloat16 and first_layout.format == "nvfp4_block16"
    assert first_layout.kv_dim == dim and out.shape == q.shape
    assert first.dtype == torch.uint8 and first.ndim == 2 and first.stride(1) == 1
    indices = indices[:, 0] if indices.ndim == 3 else indices
    width = indices.shape[1]
    extra_width = 0
    if extra is not None:
        assert extra_layout == first_layout
        assert extra.dtype == torch.uint8 and extra.ndim == 2 and extra.stride(1) == 1
        extra_indices = extra_indices[:, 0] if extra_indices.ndim == 3 else extra_indices
        extra_width = extra_indices.shape[1]
    total_width = width + extra_width
    capacity = min(QUERY_TILE_SIZE, workspace["kv"].shape[0] // total_width)
    assert capacity > 0, "Reserved selected-KV workspace must fit at least one query"
    staged = workspace["kv"][: capacity * total_width]
    selected = workspace["selected"][: capacity * total_width]
    page_table = workspace["pages"][: capacity * total_width].view(capacity, total_width)
    for begin in range(0, rows, capacity):
        count = min(capacity, rows - begin)
        _compact_two_sources[(count,)](
            indices,
            extra_indices,
            lengths,
            extra_lengths,
            selected,
            workspace["lengths"],
            begin,
            indices.stride(0),
            extra_indices.stride(0) if extra is not None else 0,
            indices.stride(1),
            extra_indices.stride(1) if extra is not None else 0,
            width,
            extra_width,
            extra is not None,
            first.shape[0] * first_page,
            extra.shape[0] * extra_page if extra is not None else 0,
            triton.next_power_of_2(total_width),
        )
        _gather_packed_nvfp4[(count, triton.cdiv(total_width, 4))](
            first,
            extra,
            selected,
            workspace["lengths"],
            staged,
            total_width,
            first.shape[0] * first_page,
            first_page,
            extra_page,
            first.stride(0),
            extra.stride(0) if extra is not None else 0,
            dim,
            first_layout.rope_dim,
            extra is not None,
            4,
            num_warps=4,
        )
        result, lse, *_ = flash_attn_with_kvcache(
            q=None,
            qv=q[begin : begin + count],
            k_cache=None,
            v_cache=staged.view(-1, 1, 1, dim),
            page_table=page_table[:count],
            cache_seqlens=workspace["lengths"][:count],
            cu_seqlens_q=workspace["cu_q"][: count + 1],
            max_seqlen_q=1,
            softmax_scale=scale,
            causal=False,
            only_qv=True,
            num_splits=1,
            return_softmax_lse=True,
        )
        _apply_sink[(count, heads)](
            result,
            lse,
            sink,
            workspace["lengths"],
            out,
            begin,
            result.stride(),
            lse.stride(0),
            lse.stride(1),
            out.stride(),
            heads,
            dim,
            sink is not None,
            triton.next_power_of_2(dim),
            num_warps=4,
        )
    return out
