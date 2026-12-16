"""Tile-local NVFP4 dequantization for GQA prefill and decode."""

from dataclasses import dataclass

import torch

from . import NVFP4DeviceBackend

from ..gqa_noquant.triton_decode import TritonGQADecodeBackend, TritonGQADecodeMetadata
from ..gqa_noquant.triton_prefill import TritonGQAPrefillBackend


def nvfp4_prefill(att_config, att_metadata, att_inputs, out):
    from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import context_attention_nvfp4

    context_attention_nvfp4(
        att_inputs.q,
        att_inputs.k_cache,
        att_inputs.v_cache,
        out,
        att_metadata.b_req_idx,
        att_metadata.b_q_start_loc,
        att_metadata.b_seq_len,
        att_metadata.b_ready_cache_len,
        att_metadata.req_to_token_indexs,
        att_metadata.max_q_seq_len,
        causal=att_config.causal,
        sliding_window=att_config.sliding_window,
    )
    return out


class NVFP4TritonPrefillBackend(NVFP4DeviceBackend, TritonGQAPrefillBackend):
    @classmethod
    def check_att_config_supported(cls, role, att_config, build_info):
        # NVFP4AttConfig validates the layout shared by all NVFP4 kernels.
        return

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        return nvfp4_prefill(self.att_config, att_metadata, att_inputs, out)


@dataclass(frozen=True)
class NVFP4DecodeMetadata(TritonGQADecodeMetadata):
    # Decode graph replay refreshes the top-level tensors of this metadata.
    visible_lengths: torch.Tensor | None = None


class NVFP4TritonDecodeBackend(NVFP4DeviceBackend, TritonGQADecodeBackend):
    @classmethod
    def check_att_config_supported(cls, role, att_config, build_info):
        if not att_config.causal and build_info.dynamic_verify:
            raise NotImplementedError("NVFP4 noncausal decode requires fixed-size query blocks")

    def create_att_metadata(self, infer_state):
        metadata = super().create_att_metadata(infer_state)
        visible_lengths = metadata.b_seq_len
        block = self.max_decode_rows_per_request
        if not self.att_config.causal and block > 1:
            visible_lengths = visible_lengths.view(-1, block).amax(1).repeat_interleave(block)
        return NVFP4DecodeMetadata(**vars(metadata), visible_lengths=visible_lengths)

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import decode_attention_nvfp4

        return decode_attention_nvfp4(
            att_inputs.q,
            att_inputs.k_cache,
            att_inputs.v_cache,
            att_metadata.req_to_token_indexs,
            att_metadata.b_req_idx,
            att_metadata.visible_lengths,
            att_metadata.b_seq_len,
            att_metadata.kv_seq_len_bound,
            markers=att_metadata.b_mark_shared_group,
            max_group_size=self.max_decode_rows_per_request,
            sliding_window=self.att_config.sliding_window,
            alloc_func=alloc_func,
            out=out,
        )
