"""Opt-in Selective W8A8 FP8 acceleration for SenseNova-Decision-4B on Hopper+ GPUs.

Enabled via ``LIGHTLLM_DECISION_FP8_MLP_ATTN=1`` (default off -> lossless BF16).

Following the sensitivity profile documented in SenseNova-Decision-4B's release notes:
  - Quantized to per-channel W8A8 FP8 (``float8_e4m3fn``):
      * 32x Dense MLP projections (``gate_up_proj``, ``down_proj``)
      * 8x Full-Attention projections (``qkvo_gate_proj``, ``o_proj``)
    These account for ~72% of total linear GEMM FLOPs while remaining quantization-robust.
  - Kept strictly in BF16:
      * 24x GDN recurrent projections (``linear_in_proj``, ``linear_out_proj``, ``linear_conv1d``)
      * Vision encoder (``visual``), ``embed_tokens``, ``lm_head``, ``bbox_head``,
        ``bbox_confidence_head``, and all normalization layers.
"""

from __future__ import annotations

import types
from typing import Optional

import torch

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def _make_fp8_mm(w_fp8_col_major: torch.Tensor, w_scale: torch.Tensor, bias: Optional[torch.Tensor]):
    from sgl_kernel import fp8_scaled_mm, sgl_per_token_quant_fp8

    def _fp8_mm(
        self,
        input_tensor: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
    ) -> torch.Tensor:
        x = input_tensor.contiguous() if not input_tensor.is_contiguous() else input_tensor
        M, K = x.shape
        x_q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
        x_s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
        sgl_per_token_quant_fp8(x, x_q, x_s)
        res = fp8_scaled_mm(x_q, w_fp8_col_major, x_s, w_scale, x.dtype, bias=bias)
        if out is not None:
            out.copy_(res)
            return out
        return res

    return _fp8_mm


def apply_selective_fp8_mlp_attn(trans_layers_weight) -> int:
    """Convert MLP + Full-Attention MMWeights in-place to static per-channel FP8."""
    try:
        import sgl_kernel  # noqa: F401
    except Exception as exc:
        logger.warning(f"LIGHTLLM_DECISION_FP8_MLP_ATTN=1 requested but sgl_kernel unavailable: {exc}")
        return 0

    converted = 0
    saved_bytes = 0
    for layer_weight in trans_layers_weight:
        targets = ["gate_up_proj", "down_proj"]
        if not getattr(layer_weight, "is_linear_attention_layer", True):
            targets.extend(["qkvo_gate_proj", "o_proj"])

        for attr in targets:
            mm_w = getattr(layer_weight, attr, None)
            if mm_w is None or getattr(mm_w, "mm_param", None) is None:
                continue
            w_nk = mm_w.mm_param.weight
            if w_nk is None or w_nk.dtype not in (torch.bfloat16, torch.float16):
                continue

            # w_nk has shape [N, K] (out_dim, in_dim); compute per-output-channel FP8 scale [N]
            orig_bytes = w_nk.numel() * w_nk.element_size()
            w_max = w_nk.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)
            w_scale = (w_max / 448.0).squeeze(1).contiguous()
            w_fp8_nk = (w_nk.float() / w_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            # sgl_kernel.fp8_scaled_mm expects B as [K, N] column-major (i.e. [N, K].t())
            w_fp8_kn = w_fp8_nk.t()

            mm_w.mm_param.weight = w_fp8_nk
            mm_w.mm_param.weight_scale = w_scale
            # Drop slice views referencing the original BF16 tensor so CUDA memory is actually freed
            if hasattr(mm_w, "mm_param_list"):
                mm_w.mm_param_list = []
            mm_w.mm = types.MethodType(_make_fp8_mm(w_fp8_kn, w_scale, mm_w.bias), mm_w)
            saved_bytes += orig_bytes - (w_fp8_nk.numel() + w_scale.numel() * 4)
            converted += 1

    if converted > 0:
        torch.cuda.empty_cache()
        logger.info(
            f"Applied Selective W8A8 FP8 to {converted} MLP/Full-Attn projections "
            f"(GDN/ViT/Heads kept BF16, saved {saved_bytes / (1024 ** 3):.2f} GiB VRAM)"
        )
    return converted
