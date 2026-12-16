"""FA3 prefill with bounded, temporary NVFP4 dequantization."""

from dataclasses import dataclass

import torch

from ..gqa_noquant.triton_prefill import TritonGQAPrefillMetadata
from .triton import NVFP4TritonPrefillBackend, nvfp4_prefill


@dataclass(frozen=True)
class NVFP4FA3PrefillMetadata(TritonGQAPrefillMetadata):
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    max_kv_len: int
    total_kv_tokens: int


class NVFP4FA3PrefillBackend(NVFP4TritonPrefillBackend):
    max_dequant_workspace_bytes = 256 * 1024 * 1024

    @classmethod
    def check_runtime_available(cls, role, att_config, build_info):
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        if flash_attn_varlen_func is None:
            raise NotImplementedError("NVFP4 FA3 prefill requires the SGL varlen attention kernel")
        from sgl_kernel.flash_attn import is_fa3_supported

        if not is_fa3_supported():
            raise NotImplementedError("SGL FA3 varlen attention is unavailable on this GPU")
        q = torch.zeros(1, att_config.num_heads, att_config.head_dim, dtype=att_config.dtype, device="cuda")
        kv = torch.zeros(1, att_config.num_kv_heads, att_config.head_dim, dtype=att_config.dtype, device="cuda")
        starts = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        out = flash_attn_varlen_func(
            q, kv, kv, starts, starts, 1, 1, causal=att_config.causal, window_size=att_config.sliding_window
        )
        if not torch.isfinite(out).all():
            raise RuntimeError("NVFP4 FA3 prefill runtime check returned a non-finite value")

    def create_att_metadata(self, infer_state):
        return NVFP4FA3PrefillMetadata(
            **vars(super().create_att_metadata(infer_state)),
            cu_q=infer_state.b1_cu_q_seq_len.int(),
            cu_kv=infer_state.b1_cu_kv_seq_len.int(),
            max_kv_len=infer_state.max_kv_seq_len,
            total_kv_tokens=infer_state.total_token_num,
        )

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        from lightllm.common.basemodel.triton_kernel.kv_copy.dequantize_nvfp4 import dequantize_nvfp4_kv
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        config = self.att_config
        q, k, v = att_inputs.q, att_inputs.k_cache, att_inputs.v_cache
        shape = (att_metadata.total_kv_tokens, config.num_kv_heads, config.head_dim)
        workspace_bytes = 2 * shape[0] * shape[1] * shape[2] * q.element_size()
        if workspace_bytes > self.max_dequant_workspace_bytes:
            return nvfp4_prefill(config, att_metadata, att_inputs, out)
        kd = alloc_func(shape, dtype=q.dtype, device=q.device)
        vd = alloc_func(shape, dtype=q.dtype, device=q.device)
        dequantize_nvfp4_kv(
            k,
            v,
            att_metadata.req_to_token_indexs,
            att_metadata.b_req_idx,
            att_metadata.b_seq_len,
            att_metadata.cu_kv,
            att_metadata.max_kv_len,
            kd,
            vd,
        )
        flash_attn_varlen_func(
            q,
            kd,
            vd,
            att_metadata.cu_q,
            att_metadata.cu_kv,
            max_seqlen_q=att_metadata.max_q_seq_len,
            max_seqlen_k=att_metadata.max_kv_len,
            causal=config.causal,
            window_size=config.sliding_window,
            out=out,
        )
        return out
