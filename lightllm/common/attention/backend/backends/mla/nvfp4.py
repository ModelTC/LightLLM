"""Triton MLA backends for NVFP4 latents and full-precision RoPE."""

from dataclasses import dataclass, field

import torch

from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.types import GraphMode
from . import MLADecodeAttConfig, MLADecodeAttInputs


@dataclass(frozen=True)
class NVFP4MLAAttConfig(MLADecodeAttConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.kv_lora_rank % 32 or self.qk_rope_head_dim % 16 or self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("NVFP4 MLA requires aligned latent and RoPE dimensions and FP16 or BF16 computation")


@dataclass(frozen=True)
class NVFP4MLAPrefillInputs(MLADecodeAttInputs):
    current_kv: torch.Tensor


@dataclass(frozen=True)
class NVFP4MLAMetadata:
    table: torch.Tensor
    query_req: torch.Tensor
    lengths: torch.Tensor
    max_seq_len: int


@dataclass(frozen=True)
class NVFP4MLAPrefillMetadata(NVFP4MLAMetadata):
    current_rows: dict[int, torch.Tensor] = field(default_factory=dict)


def current_slot_rows(packed_kv, mem_index, cached):
    """Build the physical-slot to current-token map once per eager step."""
    capacity = packed_kv.shape[0]
    rows = cached.get(capacity)
    if rows is None:
        rows = torch.full((capacity,), -1, dtype=torch.int32, device=mem_index.device)
        rows.scatter_(0, mem_index.long(), torch.arange(mem_index.numel(), dtype=torch.int32, device=rows.device))
        if not torch.cuda.is_current_stream_capturing():
            cached[capacity] = rows
    return rows


class NVFP4MLADeviceBackend:
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role, microbatch_index, att_config, build_info)
        if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 9):
            raise NotImplementedError("NVFP4 MLA requires NVIDIA compute capability 8.9 or newer")


class NVFP4MLAPrefillBackend(NVFP4MLADeviceBackend, PrefillAttentionBackend):
    def create_att_metadata(self, infer_state):
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import prepare_prefill_queries

        requests, lengths = prepare_prefill_queries(
            infer_state.b_req_idx,
            infer_state.b1_cu_q_seq_len,
            infer_state.b_seq_len,
            infer_state.input_ids.numel(),
            infer_state.max_q_seq_len,
            self.att_config.causal,
        )
        table = infer_state.req_manager.req_to_token_indexs
        return NVFP4MLAPrefillMetadata(table, requests, lengths, min(infer_state.max_kv_seq_len, table.shape[1]))

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention

        return nvfp4_mla_attention(
            att_inputs.q_nope,
            att_inputs.kv_cache,
            att_metadata.table,
            self.att_config.softmax_scale,
            q_rope=att_inputs.q_rope,
            current_kv=att_inputs.current_kv,
            row_table=current_slot_rows(att_inputs.kv_cache, infer_state.mem_index, att_metadata.current_rows),
            query_req=att_metadata.query_req,
            lengths=att_metadata.lengths,
            max_seq_len=att_metadata.max_seq_len,
            out=out,
        )


class NVFP4MLADecodeBackend(NVFP4MLADeviceBackend, DecodeAttentionBackend):
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role, microbatch_index, att_config, build_info)
        self.graph_max_seq_len = build_info.graph_max_kv_seq_len

    @classmethod
    def check_att_config_supported(cls, role, att_config, build_info):
        if not att_config.causal:
            raise NotImplementedError("NVFP4 MLA decode requires causal attention")

    def create_att_metadata(self, infer_state):
        table = infer_state.req_manager.req_to_token_indexs
        bound = infer_state.max_kv_seq_len
        if infer_state.graph_mode is not GraphMode.EAGER and self.graph_max_seq_len is not None:
            bound = self.graph_max_seq_len
        return NVFP4MLAMetadata(table, infer_state.b_req_idx, infer_state.b_seq_len, min(bound, table.shape[1]))

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention

        return nvfp4_mla_attention(
            att_inputs.q_nope,
            att_inputs.kv_cache,
            att_metadata.table,
            self.att_config.softmax_scale,
            q_rope=att_inputs.q_rope,
            query_req=att_metadata.query_req,
            lengths=att_metadata.lengths,
            max_seq_len=att_metadata.max_seq_len,
            out=out,
        )
