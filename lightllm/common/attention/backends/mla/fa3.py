"""FA3 MLA. Decode reuses the FA3 GQA decode state: its row grouping and page table are the same."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dataclasses import dataclass

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from ..gqa.fa3 import (
    FA3DecodeMetadata,
    build_fa3_decode_metadata,
    FA3_CPU_CACHE_SYNC,
    _fa3_decode_page_table,
    fa3_decode_readonly_bytes,
)
from . import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
    MLAPrefillAttConfig,
    MLAPrefillAttInputs,
    expand_mla_keys,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FA3MLAPrefillMetadata:
    """int32 cumulative query and kv offsets of the step's packed, expanded keys and values."""

    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


class FA3MLAPrefillBackend(PrefillAttentionBackend[MLAPrefillAttConfig, FA3MLAPrefillMetadata, MLAPrefillAttInputs]):
    # --- 类方法 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        from lightllm.utils.backend_validator import (
            _validate_fa3,
            raise_unless_available,
        )

        raise_unless_available(*_validate_fa3())

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "fa3_mla_prefill"

    @property
    def requires_cpu_cache_sync(self) -> bool:
        return FA3_CPU_CACHE_SYNC

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3MLAPrefillMetadata:
        return FA3MLAPrefillMetadata(
            cu_seqlens_q=infer_state.b1_cu_q_seq_len.int(),
            cu_seqlens_k=infer_state.b1_cu_kv_seq_len.int(),
            max_seqlen_q=infer_state.max_q_seq_len,
            max_seqlen_k=infer_state.max_kv_seq_len,
        )

    def forward(
        self,
        att_metadata: FA3MLAPrefillMetadata,
        att_inputs: MLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [query_tokens, num_heads, v_head_dim]; keys are expanded into alloc_func scratch.

        FA3 aligns the causal mask to each request's last key, so cached prefixes stay visible.
        """
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        config = self.att_config
        flash_attn_varlen_func(
            q=att_inputs.q,
            k=expand_mla_keys(att_inputs, alloc_func),
            v=att_inputs.v,
            cu_seqlens_q=att_metadata.cu_seqlens_q,
            cu_seqlens_k=att_metadata.cu_seqlens_k,
            max_seqlen_q=att_metadata.max_seqlen_q,
            max_seqlen_k=att_metadata.max_seqlen_k,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            return_softmax_lse=False,
            out=out,
        )
        return out


class FA3MLADecodeBackend(DecodeAttentionBackend[MLADecodeAttConfig, FA3DecodeMetadata, MLADecodeAttInputs]):
    # --- 类方法 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo) -> None:
        from lightllm.utils.backend_validator import (
            _validate_fa3,
            raise_unless_available,
        )

        raise_unless_available(*_validate_fa3())

    # --- 构造函数 ---
    def __init__(self, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo) -> None:
        super().__init__(role=role, att_config=att_config, build_info=build_info)
        # The latent cache is paged like an unquantized GQA cache.
        self.page_size = build_info.page_size
        self._max_seq_len = build_info.max_seq_len
        self.max_decode_rows = build_info.max_decode_rows
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request
        self.dynamic_verify = build_info.dynamic_verify

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "fa3_mla_decode"

    @property
    def requires_cpu_cache_sync(self) -> bool:
        return FA3_CPU_CACHE_SYNC

    # --- 缓冲 ---
    def get_reused_buffer_bytes(self) -> int:
        return fa3_decode_readonly_bytes(self)

    # --- 每步 ---
    def get_page_table(self, infer_state: InferStateInfo) -> torch.Tensor:
        """This microbatch's page table, cut from the reused buffer."""
        return _fa3_decode_page_table(self, infer_state)

    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3DecodeMetadata:
        return build_fa3_decode_metadata(self, infer_state)

    def forward(
        self,
        att_metadata: FA3DecodeMetadata,
        att_inputs: MLADecodeAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q_nope's shape. The rotary part is FA3's q/k and the latent part its qv/v."""
        from lightllm.utils.sgl_utils import flash_attn_with_kvcache

        config = self.att_config
        kv, rank, page_size = (
            att_inputs.kv_cache,
            config.kv_lora_rank,
            att_metadata.page_size,
        )
        flash_attn_with_kvcache(
            q=att_inputs.q_rope,
            k_cache=kv[:, :, rank:].view(-1, page_size, 1, config.qk_rope_head_dim),
            v_cache=kv[:, :, :rank].view(-1, page_size, 1, rank),
            qv=att_inputs.q_nope,
            page_table=att_metadata.page_table,
            cache_seqlens=att_metadata.cache_seqlens,
            cu_seqlens_q=att_metadata.cu_seqlens_q,
            cu_seqlens_k_new=att_metadata.cu_seqlens_k,
            max_seqlen_q=att_metadata.max_seqlen_q,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            window_size=(-1, -1),
            softcap=0.0,
            k_descale=None,
            v_descale=None,
            return_softmax_lse=False,
            out=out,
        )
        return out
