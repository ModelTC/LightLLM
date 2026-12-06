"""GDN prefill with the FlashQLA chunk kernel; decode uses the Triton implementations."""

import torch

from lightllm.common.attention.backend import AttentionBuildInfo
from .. import GDNAttConfig
from .triton import TritonGDNPrefillBackend


class FlashQLAGDNPrefillBackend(TritonGDNPrefillBackend):
    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GDNAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one short sequence through FlashQLA and compare it with the vendored chunk kernel."""
        from flash_qla import chunk_gated_delta_rule as flashqla_chunk_gated_delta_rule

        from lightllm.common.attention.kernels.gdn.third_party_fla.ops.chunk import (
            chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
        )

        tokens = 4
        q = torch.randn(1, tokens, att_config.num_k_heads, att_config.k_head_dim, dtype=att_config.dtype, device="cuda")
        k = torch.randn_like(q)
        v = torch.randn(1, tokens, att_config.num_v_heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        g = -torch.rand(1, tokens, att_config.num_v_heads, dtype=torch.float32, device="cuda")
        beta = torch.rand(1, tokens, att_config.num_v_heads, dtype=torch.float32, device="cuda")
        initial_state = torch.randn(
            1,
            att_config.num_v_heads,
            att_config.k_head_dim,
            att_config.v_head_dim,
            dtype=torch.float32,
            device="cuda",
        )
        cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
        expected_out, expected_state = fla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
        )
        out, final_state = flashqla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()
        for name, actual, expected in (
            ("output", out, expected_out),
            ("final state", final_state, expected_state),
        ):
            if not torch.allclose(actual, expected, rtol=1e-2, atol=1e-2):
                diff = (actual - expected).abs().max().item()
                raise RuntimeError(f"{cls.__name__} runtime check {name} mismatch: max diff {diff:.6f}")
