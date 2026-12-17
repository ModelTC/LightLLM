from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch

_SO_PATH = Path(__file__).resolve().parent / "dsv4_sm103_kernels.so"


@lru_cache(maxsize=1)
def _load_module():
    if os.getenv("LIGHTLLM_DISABLE_DSV4_SM103_KERNELS", "0").strip().lower() in ("1", "true", "yes", "on"):
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return None
    if not _SO_PATH.is_file():
        return None
    try:
        import tvm_ffi

        return tvm_ffi.load_module(str(_SO_PATH))
    except Exception:
        return None


def is_dsv4_sm103_available() -> bool:
    return _load_module() is not None


@lru_cache(maxsize=16)
def _get_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def mhc_post_combine_norm_sm103(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    residual_out: torch.Tensor,
    output: torch.Tensor,
    eps: float,
    *,
    q: Optional[torch.Tensor] = None,
    sf: Optional[torch.Tensor] = None,
    moe_x: Optional[torch.Tensor] = None,
    moe_sf: Optional[torch.Tensor] = None,
    moe_shared_sf: Optional[torch.Tensor] = None,
    moe_shared_block_m: int = 0,
    quant: bool = False,
    prefetch_residual: bool = True,
) -> None:
    mod = _load_module()
    assert mod is not None, "dsv4_sm103_kernels.so not available"
    num_sms = _get_num_sms(x.device.index or 0)
    mod.mhc_post_combine_norm_sm103(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        residual_out,
        output,
        q,
        sf,
        moe_x,
        moe_sf,
        moe_shared_sf,
        int(moe_shared_block_m),
        float(eps),
        bool(quant),
        bool(prefetch_residual),
        int(num_sms),
    )


def wo_a_fused_bf16(
    x: torch.Tensor,
    weight_nk: torch.Tensor,
    freqs_f32: torch.Tensor,
    positions: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused inverse-RoPE + grouped BF16 WO-A GEMM on SM100/SM103.

    x: [T, G, 4096] (may be strided along dim 0, e.g. from [T, 64, 512])
    weight_nk: [G, 1024, 4096] contiguous bf16
    freqs_f32: [max_pos, 64] interleaved (cos, sin) float32
    positions: [T] int32 or int64
    """
    mod = _load_module()
    assert mod is not None, "dsv4_sm103_kernels.so not available"
    T = x.shape[0]
    G = weight_nk.shape[0]
    n_out = G * 1024
    if out is None:
        out = torch.empty((T, n_out), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out

    if G == 8:
        fn16, fn32 = mod.wo_a_fused_g8_m16, mod.wo_a_fused_g8_m32
    elif G == 4:
        fn16, fn32 = mod.wo_a_fused_g4_m16, mod.wo_a_fused_g4_m32
    elif G == 2:
        fn16, fn32 = mod.wo_a_fused_g2_m16, mod.wo_a_fused_g2_m32
    else:
        raise ValueError(f"Unsupported groups={G} for wo_a_fused")

    if T <= 16:
        fn16(x, weight_nk, freqs_f32, positions, None, None, out)
    elif T <= 32:
        fn32(x, weight_nk, freqs_f32, positions, None, None, out)
    else:
        for st in range(0, T, 32):
            ed = min(st + 32, T)
            fn = fn16 if (ed - st) <= 16 else fn32
            fn(x[st:ed], weight_nk, freqs_f32, positions[st:ed], None, None, out[st:ed])
    return out


def mega_moe_pre_dispatch_32(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    buf_topk_idx: torch.Tensor,
    buf_topk_weights: torch.Tensor,
    *,
    topk_weight_scale: float = 1.0,
) -> None:
    mod = _load_module()
    assert mod is not None, "dsv4_sm103_kernels.so not available"
    ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.int()
    w_f32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    mod.mega_moe_pre_dispatch_32(
        x,
        ids_i32,
        w_f32,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        None,
        0,
        float(topk_weight_scale),
        None,
    )


_PAGED_MQA_WS_CACHE: dict[int, torch.Tensor] = {}


def get_paged_mqa_logits_metadata_sm103(
    context_lens: torch.Tensor,
    block_kv: int,
    num_sms: int,
) -> torch.Tensor:
    """Drop-in zero-JIT SM100/SM103 replacement for deep_gemm.get_paged_mqa_logits_metadata."""
    import deep_gemm

    is_1d_or_n1 = context_lens.ndim == 1 or (context_lens.ndim == 2 and context_lens.shape[1] == 1)
    if (
        block_kv == 64
        and is_1d_or_n1
        and context_lens.dtype == torch.int32
        and context_lens.is_cuda
        and 1 <= num_sms <= 1024
        and context_lens.shape[0] > 0
    ):
        mod = _load_module()
        if mod is not None and hasattr(mod, "paged_mqa_metadata"):
            lens_1d = context_lens.reshape(-1)
            if not lens_1d.is_contiguous():
                lens_1d = lens_1d.contiguous()
            B = int(lens_1d.shape[0])
            req_ws = max(1, B + (B + 4095) // 4096)
            dev_idx = lens_1d.device.index if lens_1d.device.index is not None else torch.cuda.current_device()
            ws = _PAGED_MQA_WS_CACHE.get(dev_idx)
            if ws is None or ws.numel() < req_ws:
                ws = torch.empty((max(req_ws, 16384 + 8),), dtype=torch.int32, device=lens_1d.device)
                _PAGED_MQA_WS_CACHE[dev_idx] = ws
            meta = torch.empty((num_sms + 1, 2), dtype=torch.int32, device=lens_1d.device)
            mod.paged_mqa_metadata(lens_1d, meta, ws)
            return meta
    return deep_gemm.get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms)
