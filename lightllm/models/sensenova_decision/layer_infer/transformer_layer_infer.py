"""Transformer layer inference for SenseNova-Decision-4B.

Key optimizations over reference PyTorch / GGUF implementations:
  1. Zero KV Cache on the 8 Full-Attention layers: runs varlen bidirectional FlashAttention
     (``causal=False``) directly on ``(q, k, v)`` without allocating or writing paged KV cache.
  2. Zero persistent SSM/conv state on the 24 GDN layers: runs stateless varlen
     ``causal_conv1d_fn`` + ``chunk_gated_delta_rule(initial_state=None, output_final_state=False)``.
  3. Token-chunked SwiGLU MLP for long contexts (>16K tokens) so 256K prefill peak MLP
     activation stays under ~1.5 GB on a single 80GB H100/H800.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_fwd
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import Qwen35TransformerLayerWeight
from lightllm.models.sensenova_decision.infer_struct import SenseNovaDecisionInferStateInfo
from lightllm.models.sensenova_decision.triton_kernel import (
    fused_add_rmsnorm_fwd,
    fused_causal_conv1d_split_qk_l2norm_v,
    rmsnorm_single_pass_fwd,
)
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

DEFAULT_FFN_CHUNK_SIZE = 16384


def _resolve_silu_and_mul():
    try:
        from sgl_kernel import silu_and_mul as sgl_silu_and_mul

        return sgl_silu_and_mul
    except Exception:
        return silu_and_mul_fwd


_GDN_OPS = None


def _get_gdn_ops():
    global _GDN_OPS
    if _GDN_OPS is None:
        from lightllm.common.attention.backend.kernels.gdn.fused_gdn_gating import fused_gdn_gating
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_h,
        )
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_o import chunk_fwd_o
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.chunk_scaled_dot_kkt import (
            chunk_scaled_dot_kkt_fwd,
        )
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.cumsum import chunk_local_cumsum
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.solve_tril import solve_tril
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.wy_fast import recompute_w_u_fwd

        _GDN_OPS = (
            fused_gdn_gating,
            getattr(chunk_local_cumsum, "__wrapped__", chunk_local_cumsum),
            chunk_scaled_dot_kkt_fwd,
            getattr(solve_tril, "__wrapped__", solve_tril),
            recompute_w_u_fwd,
            chunk_gated_delta_rule_fwd_h,
            chunk_fwd_o,
        )
    return _GDN_OPS


def _resolve_varlen_fa():
    """Return the fastest available varlen FlashAttention callable (FA3/sgl_kernel > flash_attn > None)."""
    from lightllm.utils.sgl_utils import flash_attn_varlen_func

    if flash_attn_varlen_func is not None:
        return flash_attn_varlen_func
    try:
        from flash_attn import flash_attn_varlen_func as fa2_varlen_func

        return fa2_varlen_func
    except Exception:
        return None


def _sdpa_varlen_bidirectional(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Fallback per-sequence bidirectional SDPA when FlashAttention varlen is unavailable."""
    out = torch.empty_like(q)
    cu_cpu = cu_seqlens.tolist()
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    enable_gqa = num_q_heads != num_kv_heads
    for i in range(len(cu_cpu) - 1):
        s, e = cu_cpu[i], cu_cpu[i + 1]
        if e <= s:
            continue
        qi = q[s:e].transpose(0, 1).unsqueeze(0)  # [1, Hq, L, D]
        ki = k[s:e].transpose(0, 1).unsqueeze(0)  # [1, Hkv, L, D]
        vi = v[s:e].transpose(0, 1).unsqueeze(0)
        if enable_gqa:
            repeat = num_q_heads // num_kv_heads
            ki = ki.repeat_interleave(repeat, dim=1)
            vi = vi.repeat_interleave(repeat, dim=1)
        oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=None, is_causal=False)
        out[s:e] = oi.squeeze(0).transpose(0, 1)
    return out


class SenseNovaDecisionTransformerLayerInfer(Qwen35TransformerLayerInfer):
    """Stateless prefill-only layer inference: bidirectional Full Attention + causal GDN + chunked MLP."""

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.hidden_act_ = network_config.get("hidden_act", "silu")
        self.num_layers_ = network_config["num_hidden_layers"]
        self.linear_k_head_num_ = network_config["linear_num_key_heads"] // self.tp_world_size_
        self.linear_k_head_dim_ = network_config["linear_key_head_dim"]
        self.ffn_chunk_size_ = int(os.getenv("LIGHTLLM_DECISION_FFN_CHUNK_SIZE", str(DEFAULT_FFN_CHUNK_SIZE)))
        self._fa_varlen_fn = _resolve_varlen_fa()
        self._silu_and_mul_fn = _resolve_silu_and_mul()

    def attention_config(self, model) -> LayerAttentionConfig:
        # Stateless prefill-only attention does not register paged KV or persistent GDN backends.
        return LayerAttentionConfig(prefill=None, decode=None)

    def _post_cache_kv(self, cache_kv, infer_state: SenseNovaDecisionInferStateInfo, layer_weight):
        # Zero KV cache: never persist K/V across forward steps.
        return

    def _context_attention_wrapper_run(
        self,
        q: torch.Tensor,
        cache_kv: torch.Tensor,
        infer_state: SenseNovaDecisionInferStateInfo,
        layer_weight: Qwen35TransformerLayerWeight,
    ) -> torch.Tensor:
        # Stateless bidirectional FA3 runs directly inside full 32-layer CUDA graph capture
        # without splitting or exiting capture for paged-KV wrappers.
        return self._context_attention_kernel(q, cache_kv, infer_state, layer_weight)

    def context_forward(self, input_embdings, infer_state: SenseNovaDecisionInferStateInfo, layer_weight):
        """Fused residual-add + single-pass RMSNorm across all 32 layers."""
        pending_delta = infer_state.pending_residual_delta
        if pending_delta is not None:
            infer_state.pending_residual_delta = None
            input1 = fused_add_rmsnorm_fwd(
                pending_delta,
                input_embdings,
                layer_weight.att_norm_weight_.weight,
                self.eps_,
                out=pending_delta,
            )
        else:
            input1 = rmsnorm_single_pass_fwd(
                input_embdings,
                layer_weight.att_norm_weight_.weight,
                self.eps_,
            )

        o = self.context_attention_forward(input1, infer_state, layer_weight)
        input1 = fused_add_rmsnorm_fwd(
            o,
            input_embdings,
            layer_weight.ffn_norm_weight_.weight,
            self.eps_,
            out=o,
        )
        o = None

        ffn_out = yield from self.ffn(input1, infer_state, layer_weight)
        input1 = None

        if self.layer_num_ + 1 < self.num_layers_:
            infer_state.pending_residual_delta = ffn_out.view(-1, self.embed_dim_)
        else:
            input_embdings.add_(ffn_out.view(-1, self.embed_dim_))
        return input_embdings

    def _context_attention_kernel(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        infer_state: SenseNovaDecisionInferStateInfo,
        layer_weight: Qwen35TransformerLayerWeight,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bidirectional (non-causal) varlen Full Attention directly on (q, k, v)."""
        q_3d = q.view(-1, self.tp_q_head_num_, self.head_dim_)
        # FA3 varlen accepts strided K/V as long as the last dimension is contiguous (stride(-1) == 1),
        # avoiding 16 full-tensor .contiguous() copies per forward pass across the 8 full-attention layers.
        k_3d = kv[:, : self.tp_k_head_num_, :]
        v_3d = kv[:, self.tp_k_head_num_ :, :]
        cu_seqlens = infer_state.cu_seqlens_int32
        max_seqlen = int(infer_state.max_q_seq_len)

        if self._fa_varlen_fn is not None:
            attn_out = self._fa_varlen_fn(
                q_3d,
                k_3d,
                v_3d,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                causal=False,
            )
            if isinstance(attn_out, tuple):
                attn_out = attn_out[0]
        else:
            attn_out = _sdpa_varlen_bidirectional(q_3d, k_3d.contiguous(), v_3d.contiguous(), cu_seqlens)
        return attn_out.view(q.shape)

    def context_attention_forward(
        self,
        input_embdings: torch.Tensor,
        infer_state: SenseNovaDecisionInferStateInfo,
        layer_weight: Qwen35TransformerLayerWeight,
    ) -> torch.Tensor:
        if not self.is_linear_attention_layer:
            # Full-attention layers use parent Qwen35 _get_qkv + our no-op _post_cache_kv + bidirectional FA.
            return super(Qwen35TransformerLayerInfer, self).context_attention_forward(
                input_embdings, infer_state, layer_weight
            )

        # Stateless causal Gated DeltaNet prefill (no persistent conv/SSM state allocated or mutated).
        mixed_qkvzba = self._linear_in_proj(input_embdings, layer_weight)
        qkv_dim = self.tp_linear_key_dim * 2 + self.tp_linear_num_v_heads * self.linear_head_v_dim
        z_end = qkv_dim + self.tp_linear_num_v_heads * self.linear_head_v_dim
        b_end = z_end + self.tp_linear_num_v_heads

        mixed_qkv = mixed_qkvzba[:, :qkv_dim]
        z = mixed_qkvzba[:, qkv_dim:z_end].view(-1, self.tp_linear_num_v_heads, self.linear_head_v_dim)
        b = mixed_qkvzba[:, z_end:b_end]
        a = mixed_qkvzba[:, b_end:]

        cu_seqlens = infer_state.cu_seqlens_int32
        core_attn_out = self._stateless_gdn_prefill(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            cu_seqlens=cu_seqlens,
            layer_weight=layer_weight,
        )
        gdn_out = self._linear_post(core_attn_out, z, layer_weight)
        return self._reduce_linear_output(gdn_out, infer_state)

    def _stateless_gdn_prefill(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layer_weight: Qwen35TransformerLayerWeight,
    ) -> torch.Tensor:
        (
            fused_gdn_gating,
            chunk_local_cumsum,
            chunk_scaled_dot_kkt_fwd,
            solve_tril,
            recompute_w_u_fwd,
            chunk_gated_delta_rule_fwd_h,
            chunk_fwd_o,
        ) = _get_gdn_ops()

        g, beta = fused_gdn_gating(
            layer_weight.linear_A_log.weight,
            a,
            b,
            layer_weight.linear_dt_bias.weight,
        )

        conv_w = layer_weight.linear_conv1d.mm_param.weight
        conv_b = layer_weight.linear_conv1d.bias
        tokens = mixed_qkv.shape[0]

        if (
            conv_w.shape[1] == 4
            and self.linear_k_head_dim_ == self.linear_head_v_dim
            and (self.linear_k_head_dim_ & (self.linear_k_head_dim_ - 1)) == 0
        ):
            # Single fused Triton kernel: strided read from mixed_qkvzba[:, :qkv_dim],
            # varlen depthwise causal_conv1d(W=4) + SiLU + split(Q,K,V) + L2Norm(Q,K).
            q, k, v = fused_causal_conv1d_split_qk_l2norm_v(
                mixed_qkv=mixed_qkv,
                weight=conv_w,
                bias=conv_b,
                cu_seqlens=cu_seqlens,
                num_k_heads=self.linear_k_head_num_,
                num_v_heads=self.tp_linear_num_v_heads,
                head_dim=self.linear_k_head_dim_,
                activation=self.hidden_act_,
            )
        else:
            from lightllm.common.attention.backend.kernels.gdn.causal_conv1d import causal_conv1d_fn
            from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.l2norm import l2norm_fwd

            conv_out = (
                causal_conv1d_fn(
                    mixed_qkv.transpose(0, 1),
                    conv_w,
                    bias=conv_b,
                    query_start_loc=cu_seqlens,
                    cache_indices=None,
                    has_initial_state=None,
                    conv_states=None,
                    activation=self.hidden_act_,
                )
                .transpose(0, 1)
                .contiguous()
            )
            key_dim = self.tp_linear_key_dim
            value_dim = self.tp_linear_num_v_heads * self.linear_head_v_dim
            query, key, value = torch.split(conv_out, [key_dim, key_dim, value_dim], dim=-1)
            q = l2norm_fwd(query.contiguous().view(1, tokens, self.linear_k_head_num_, self.linear_k_head_dim_))
            k = l2norm_fwd(key.contiguous().view(1, tokens, self.linear_k_head_num_, self.linear_k_head_dim_))
            v = value.contiguous().view(1, tokens, self.tp_linear_num_v_heads, self.linear_head_v_dim)

        scale = self.linear_k_head_dim_ ** -0.5
        g_3d = chunk_local_cumsum(g.unsqueeze(0), chunk_size=64, cu_seqlens=cu_seqlens)
        beta_3d = beta.unsqueeze(0)
        A = chunk_scaled_dot_kkt_fwd(
            k=k, beta=beta_3d, g=g_3d, cu_seqlens=cu_seqlens, chunk_size=64, output_dtype=torch.float32
        )
        # Disabling TMA descriptor overhead + num_warps=1 yields ~6x speedup on H200
        # while preserving full IEEE FP32 precision. Enable split_diagonal only for
        # medium/large batches (>= 1024 tokens) to avoid 24 extra kernel launches on small requests.
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            output_dtype=k.dtype,
            split_diagonal=(tokens >= 1024),
            use_tma=False,
            num_warps=1,
        )
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta_3d,
            A=A,
            g_cumsum=g_3d,
            cu_seqlens=cu_seqlens,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_3d,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
        )
        core = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_3d,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
        )
        return core.to(q.dtype, copy=False).view(tokens, self.tp_linear_num_v_heads, self.linear_head_v_dim)

    def _ffn_tp(
        self,
        input: torch.Tensor,
        infer_state: SenseNovaDecisionInferStateInfo,
        layer_weight: Qwen35TransformerLayerWeight,
    ) -> torch.Tensor:
        """Token-chunked SwiGLU MLP to bound peak activation VRAM at 128K-256K context."""
        x = input.view(-1, self.embed_dim_)
        total_tokens = x.shape[0]
        chunk_size = self.ffn_chunk_size_
        if chunk_size <= 0 or total_tokens <= chunk_size:
            up_gate_out = layer_weight.gate_up_proj.mm(x)
            ffn1_out = self.alloc_tensor((total_tokens, up_gate_out.size(1) // 2), x.dtype)
            self._silu_and_mul_fn(up_gate_out, ffn1_out)
            del up_gate_out
            return layer_weight.down_proj.mm(ffn1_out)

        out = self.alloc_tensor((total_tokens, self.embed_dim_), x.dtype)
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            x_chunk = x[start:end]
            up_gate_out = layer_weight.gate_up_proj.mm(x_chunk)
            ffn1_out = self.alloc_tensor((end - start, up_gate_out.size(1) // 2), x.dtype)
            self._silu_and_mul_fn(up_gate_out, ffn1_out)
            del up_gate_out
            out[start:end] = layer_weight.down_proj.mm(ffn1_out)
            del ffn1_out
        return out

    def token_attention_forward(self, input_embdings, infer_state, layer_weight):
        raise RuntimeError("SenseNova-Decision-4B is prefill-only and does not support decode steps")
