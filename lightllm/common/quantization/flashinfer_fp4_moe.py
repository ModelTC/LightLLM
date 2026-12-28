"""SM90 FlashInfer MegaMoE FP4 (MXFP4 / NVFP4) quantization & load-time converter.

Converts FP8 block-128 routed expert weights into compact packed E2M1 FP4
storage directly during checkpoint loading (one expert at a time under a bounded
GPU scratch lock) so 8x H100 80GB EP8 never allocates the 68 GB/card FP8 routed
expert footprint.

Supports both:
- ``mxfp4`` (recommended for DeepSeek-V4.1 FP8-B128 checkpoints: K=32 UE8M0
  scales, ~36.1 GB/card at EP8, ~0.5% weight error on v56/v62 and 0.0000% exact
  on DSpark draft).
- ``nvfp4`` (K=16 E4M3 scales + per-expert FP32 global scale, ~38.2 GB/card at
  EP8, with kperm=64 layout).

All SM90 mixed-input weight interleaving and Humming MXFP4 preprocessing are
self-contained in pure PyTorch/CUDA with zero dependency on missing
``flashinfer.fused_moe.prepare``.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from lightllm.common.quantization.quantize_method import QuantizationMethod, WeightPack
from lightllm.common.quantization.registry import QUANTMETHODS
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

FLASHINFER_SM90_MXFP4_MOE_METHOD = "flashinfer-sm90-mxfp4-moe"
FLASHINFER_SM90_NVFP4_MOE_METHOD = "flashinfer-sm90-nvfp4-moe"
FLASHINFER_SM90_FP4_MOE_METHODS = frozenset((FLASHINFER_SM90_MXFP4_MOE_METHOD, FLASHINFER_SM90_NVFP4_MOE_METHOD))

NVFP4_DEFAULT_KPERM = 64
HUMMING_MAX_EXP_RANGE = 11

# Serialize GPU dequant/quant scratch across multi-threaded safetensors workers
# (LOADWORKER=16) so temporary VRAM stays bounded (< 160 MB).
_FP4_CONVERT_GPU_LOCK = threading.Lock()

_E2M1_LUT_BY_DEVICE: Dict[torch.device, torch.Tensor] = {}


def get_flashinfer_gin_fp4_mode() -> Optional[str]:
    """Parse LIGHTLLM_FLASHINFER_GIN_FP4 env var -> 'mxfp4', 'nvfp4', or None."""
    raw = os.getenv("LIGHTLLM_FLASHINFER_GIN_FP4", "").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return None
    if raw in ("mxfp4", "1", "true", "on"):
        return "mxfp4"
    if raw == "nvfp4":
        return "nvfp4"
    raise ValueError(f"Unsupported LIGHTLLM_FLASHINFER_GIN_FP4={raw!r}; expected one of 'mxfp4', 'nvfp4', or unset.")


def _e2m1_lut(device: torch.device) -> torch.Tensor:
    t = _E2M1_LUT_BY_DEVICE.get(device)
    if t is None:
        t = torch.tensor(
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
            dtype=torch.float32,
            device=device,
        )
        _E2M1_LUT_BY_DEVICE[device] = t
    return t


@torch.no_grad()
def _quantize_normalized_to_e2m1_codes(normalized: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even quantization into 4-bit E2M1 codes (uint8 0..15) with zero int64 scratch."""
    mag = normalized.abs()
    # Midpoints between E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
    # even targets (0, 2, 4, 6) absorb ties; odd targets (1, 3, 5) yield ties to neighbors.
    codes = (mag > 0.25).to(torch.uint8)
    codes += mag >= 0.75
    codes += mag > 1.25
    codes += mag >= 1.75
    codes += mag > 2.5
    codes += mag >= 3.5
    codes += mag > 5.0
    del mag
    codes |= torch.signbit(normalized).to(torch.uint8) << 3
    return codes


@torch.no_grad()
def dequant_fp8_b128(weight_fp8: torch.Tensor, scale: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Dequantize a single 2D FP8 block-128 matrix [M, K] -> float32 [M, K]."""
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e8m0fnu)
    m, k = weight_fp8.shape
    w = weight_fp8.float().reshape(m // block_size, block_size, k // block_size, block_size)
    s = scale.float()[:, None, :, None]
    return (w * s).reshape(m, k)


@torch.no_grad()
def quantize_mxfp4_matrix(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D float32 [M, K] -> packed E2M1 uint8 [M, K//2] and E8M0 uint8 [M, K//32]."""
    m, k = w_f32.shape
    blocks = w_f32.reshape(m, k // 32, 32)
    amax = blocks.abs().amax(-1)
    ratio = (amax / 6.0).clamp_min(2.0 ** -127)
    exp = torch.ceil(torch.log2(ratio)).clamp(-127.0, 127.0)
    scale_e8m0 = (exp + 127.0).to(torch.uint8)
    scale_f32 = torch.exp2(scale_e8m0.float() - 127.0)
    codes = _quantize_normalized_to_e2m1_codes(blocks / scale_f32.unsqueeze(-1)).reshape(m, k)
    payload = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return payload, scale_e8m0.contiguous()


@torch.no_grad()
def quantize_nvfp4_matrix(
    w_f32: torch.Tensor, global_scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D float32 [M, K] -> packed E2M1 uint8 [M, K//2], E4M3 uint8 [M, K//16], FP32 scalar G."""
    m, k = w_f32.shape
    blocks = w_f32.reshape(m, k // 16, 16)
    amax = blocks.abs().amax(-1)
    if global_scale is None:
        global_scale = (amax.amax() / (6.0 * 448.0)).clamp_min(1e-30).to(torch.float32)
    else:
        global_scale = global_scale.to(device=w_f32.device, dtype=torch.float32).clamp_min(1e-30)
    scale = (amax / (6.0 * global_scale)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    denom = (scale.float() * global_scale).clamp_min(1e-30).unsqueeze(-1)
    codes = _quantize_normalized_to_e2m1_codes(blocks / denom).reshape(m, k)
    payload = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return payload, scale.view(torch.uint8).contiguous(), global_scale


@torch.no_grad()
def interleave_gate_up_8(tensor: torch.Tensor, intermediate: int) -> torch.Tensor:
    """Canonical [E, 2*I, C] (gate || up) -> [E, 2*I, C] (gate8, up8) groups."""
    e, _, cols = tensor.shape
    pairs = intermediate // 8
    gate = tensor[:, :intermediate, :].reshape(e, pairs, 8, cols)
    up = tensor[:, intermediate:, :].reshape(e, pairs, 8, cols)
    return torch.stack((gate, up), dim=2).reshape(e, 2 * intermediate, cols).contiguous()


@torch.no_grad()
def interleave_fp4_fp8(payload: torch.Tensor) -> torch.Tensor:
    """Exact SM90 mixed-input fp4_fp8 payload layout matching mxfp4_cutedsl / nvfp4_conversion.

    Reorders each M16 x K32 tile for ``LdMatrix8x8x16bOp`` and places E2M1 sign
    bits for the paired PRMT converter (``0x80808080`` / ``(src << 4) & 0x80808080``).

    Args:
        payload: uint8 ``[E, M, K // 2]`` (two E2M1 nibbles per byte, low first).
    Returns:
        uint8 ``[E, M, K // 2]`` contiguous (caller transposes dims (1, 2) for storage-K stride 1).
    """
    e, m, half_k = payload.shape
    k = half_k * 2
    codes = torch.empty((e, m, k), dtype=torch.uint8, device=payload.device)
    codes[..., 0::2] = payload & 0x0F
    codes[..., 1::2] = payload >> 4
    # [E, M//16, row_half(2), r(8), K//32, k_half(2), c(4), j(4)]
    c = codes.view(e, m // 16, 2, 8, k // 32, 2, 4, 4)
    # Swap row_half <-> k_half and group (row_half, j) into 8 nibbles per uint32 word.
    w = c.permute(0, 1, 5, 3, 4, 6, 2, 7).contiguous()
    lo = w[..., 0, :]
    hi = w[..., 1, :]
    all8 = w.reshape(*w.shape[:-2], 8)
    even_mag = all8[..., 0::2] & 7
    odd_mag = all8[..., 1::2] & 7
    lo_sign = lo & 8
    hi_sign = hi & 8
    packed = (even_mag | hi_sign) | ((odd_mag | lo_sign) << 4)
    return packed.reshape(e, m, half_k).contiguous()


@torch.no_grad()
def preprocess_humming_mxfp4_chunk(
    payload: torch.Tensor, raw_e8m0: torch.Tensor, max_range: int = HUMMING_MAX_EXP_RANGE
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM90 Humming MXFP4 preprocessing on a small expert chunk [E_chunk, M, K//2].

    Returns:
        interleaved: uint8 ``[E_chunk, M, K // 2]``
        folded_offset: uint8 ``[E_chunk, M // 64, K // 128, 16, 16]``
        residual_x64: float32 ``[E_chunk]`` (= per-expert Humming residual * 64.0)
    """
    e, m, half_k = payload.shape
    k = half_k * 2
    s_flat = raw_e8m0.reshape(e, -1)
    s_max = s_flat.amax(-1, keepdim=True)
    s_min = s_flat.amin(-1, keepdim=True)
    s_range = (s_max - s_min).clamp_max(max_range)
    s_min_new = (s_max - s_range).reshape(e, 1, 1)
    delta = raw_e8m0.maximum(s_min_new) - raw_e8m0
    offset = (raw_e8m0.maximum(s_min_new) - s_min_new) + 1  # in [1, 12]

    codes = torch.empty((e, m, k), dtype=torch.uint8, device=payload.device)
    codes[..., 0::2] = payload & 0x0F
    codes[..., 1::2] = payload >> 4
    codes.masked_fill_(codes == 8, 0)
    nz = delta > 0
    if bool(nz.any()):
        lut = _e2m1_lut(payload.device)
        codes_blk = codes.view(e, m, k // 32, 32)
        idx32 = codes_blk[nz].to(torch.int32)
        vals = lut[idx32]
        del idx32
        vals.mul_(torch.exp2(-delta[nz].float()).unsqueeze(-1))
        new_codes = _quantize_normalized_to_e2m1_codes(vals)
        del vals
        new_codes.masked_fill_(new_codes == 8, 0)
        codes_blk[nz] = new_codes
        del new_codes
    del nz

    rewritten_payload = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    del codes
    interleaved = interleave_fp4_fp8(rewritten_payload)
    del rewritten_payload
    folded_offset = (
        offset.reshape(e, m // 64, 4, 16, k // 128, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, m // 64, k // 128, 16, 16)
    )
    # residual = 2^(s_min_new - 127) / 2; epilogue compensation = 64 = 2^6 -> 2^(s_min_new - 122)
    residual_x64 = torch.exp2(s_min_new.reshape(e).float() - 122.0).contiguous()
    return interleaved, folded_offset, residual_x64


_NVFP4_KPERM_FACTORS = {
    32: ((2, 2, 2, 4), (2, 0, 1, 3)),
    64: ((4, 2, 2, 4), (1, 2, 0, 3)),
}


@torch.no_grad()
def nvfp4_kperm_tensor(tensor: torch.Tensor, dim: int, kperm: int) -> torch.Tensor:
    if kperm == 0:
        return tensor
    sizes, order = _NVFP4_KPERM_FACTORS[kperm]
    dim %= tensor.ndim
    length = tensor.shape[dim]
    split = tensor.reshape(*tensor.shape[:dim], length // kperm, *sizes, *tensor.shape[dim + 1 :])
    first = dim + 1
    dims = list(range(split.ndim))
    dims[first : first + 4] = [first + f for f in order]
    return split.permute(dims).contiguous().reshape(tensor.shape)


@torch.no_grad()
def nvfp4_kperm_payload(payload: torch.Tensor, kperm: int) -> torch.Tensor:
    if kperm == 0:
        return payload
    e, m, half_k = payload.shape
    codes = torch.empty((e, m, half_k * 2), dtype=torch.uint8, device=payload.device)
    codes[..., 0::2] = payload & 0x0F
    codes[..., 1::2] = payload >> 4
    codes = nvfp4_kperm_tensor(codes, -1, kperm)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()


@torch.no_grad()
def nvfp4_swap_kperm_scale_pairs(scale: torch.Tensor) -> torch.Tensor:
    e, rows, groups = scale.shape
    s = scale.reshape(e, rows // 16, 2, 8, groups // 2, 2)
    out = s.clone()
    out[:, :, 0, :, :, 1] = s[:, :, 1, :, :, 0]
    out[:, :, 1, :, :, 0] = s[:, :, 0, :, :, 1]
    return out.reshape(e, rows, groups)


@torch.no_grad()
def fold_nvfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    e, rows, groups = scales.shape
    return (
        scales.reshape(e, rows // 64, 4, 16, groups // 8, 4, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .contiguous()
        .reshape(e, rows // 64, groups // 8, 32, 16)
    )


class FlashInferSm90Fp4MoeQuantizationMethod(QuantizationMethod):
    """Base quantization method for SM90 FlashInfer FP4 MegaMoE routed experts."""

    fp4_mode: str = "mxfp4"
    block_size: int = 32

    def __init__(self):
        super().__init__()
        self.weight_suffix = "weight"
        self.weight_scale_suffix = "scale"
        self.weight_zero_point_suffix = None
        self.has_weight_scale = True
        self.has_weight_zero_point = False
        self.group_size = self.block_size
        self.pack_factor = 2
        self.mega_moe_mma_type = None

    def quantize(self, weight: torch.Tensor, output: WeightPack):
        raise NotImplementedError(f"{self.method_name} quantizes FP8-B128 weights via load-time converter")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError(f"{self.method_name} only supports routed MoE execution via FlashInfer MegaMoE")

    def _check_weight_need_quanted(self, weight: torch.Tensor) -> bool:
        return False

    def load_weight(self, weight: torch.Tensor, weight_pack: WeightPack) -> None:
        if weight.dtype == torch.int8:
            weight = weight.view(torch.uint8)
        if weight.dtype != torch.uint8 or weight.shape != weight_pack.weight.shape:
            raise ValueError(
                f"{self.method_name} expects uint8/int8 weight {tuple(weight_pack.weight.shape)}, "
                f"got {weight.dtype} {tuple(weight.shape)}"
            )
        super().load_weight(weight, weight_pack)

    def load_weight_scale(self, weight_scale: torch.Tensor, weight_pack: WeightPack) -> None:
        if weight_scale is None:
            return
        if weight_scale.dtype == torch.float8_e8m0fnu:
            weight_scale = weight_scale.view(torch.uint8)
        if weight_scale.dtype != torch.uint8 or weight_scale.shape != weight_pack.weight_scale.shape:
            raise ValueError(
                f"{self.method_name} expects uint8/e8m0 scale {tuple(weight_pack.weight_scale.shape)}, "
                f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
            )
        super().load_weight_scale(weight_scale, weight_pack)

    def _create_weight(
        self,
        out_dims: Union[int, List[int]],
        in_dim: int,
        dtype: torch.dtype,
        device_id: int,
        num_experts: int = 1,
    ) -> Tuple[WeightPack, List[WeightPack]]:
        if isinstance(out_dims, int):
            out_dims = [out_dims]
        out_dim = sum(out_dims)
        if in_dim % self.block_size != 0 or in_dim % 2 != 0:
            raise ValueError(f"{self.method_name} requires in_dim divisible by {self.block_size}, got {in_dim}")
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        device = f"cuda:{device_id}"
        weight = torch.empty(expert_prefix + (out_dim, in_dim // 2), dtype=torch.uint8, device=device)
        weight_scale = torch.empty(
            expert_prefix + (out_dim, in_dim // self.block_size), dtype=torch.uint8, device=device
        )
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        if self.fp4_mode == "nvfp4":
            # Secondary per-expert global scale MUST live directly on WeightPack so it is never dropped.
            mm_param.global_scale = torch.zeros((num_experts,), dtype=torch.float32, device=device)
            mm_param._global_scale_loaded = [False] * num_experts
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list

    @torch.no_grad()
    def convert_fp8_b128_expert_weights(
        self,
        experts_weight: Any,
        weight_prefix: str,
        weights: Dict[str, torch.Tensor],
        pending: Dict[str, torch.Tensor],
        lock: threading.Lock,
        fp8_block_size: int = 128,
    ) -> List[str]:
        """Intercept local FP8-B128 expert tensors in ``weights`` and quantize to compact FP4.

        Returns the list of GPU-resident keys inserted into ``weights`` so the
        caller can release them immediately after ``super().load_hf_weights()``.
        """
        owned_experts = experts_weight.get_hf_expert_ids()
        idx_map = experts_weight.expert_idx_to_local_idx
        redundant_map = getattr(experts_weight, "_initial_redundant_expert_idx_to_local_idx", {})
        device = experts_weight.w13.weight.device
        prefix_dot = weight_prefix + "."

        touched_experts = set()
        for key in tuple(weights.keys()):
            if not key.startswith(prefix_dot):
                continue
            rest = key[len(prefix_dot) :]
            dot = rest.find(".")
            if dot <= 0:
                continue
            try:
                eid = int(rest[:dot])
            except ValueError:
                continue
            if eid not in owned_experts:
                continue
            if key.endswith(".weight") and weights[key].dtype in (torch.uint8, torch.int8):
                continue
            if self.fp4_mode == "mxfp4" and key.endswith(".scale"):
                parts = rest.split(".")
                if len(parts) == 3 and parts[1] in ("w1", "w2", "w3"):
                    sample_pack = experts_weight.w2_list[0] if parts[1] == "w2" else experts_weight.w1_list[0]
                    if weights[key].shape == sample_pack.weight_scale.shape:
                        continue
            touched_experts.add(eid)

        if not touched_experts:
            return []

        experts_lock = getattr(experts_weight, "lock", lock)
        row_slicer = getattr(experts_weight, "row_slicer", None)
        col_slicer = getattr(experts_weight, "col_slicer", None)
        proj_lists = {
            "w1": experts_weight.w1_list,
            "w3": experts_weight.w3_list,
            "w2": experts_weight.w2_list,
        }

        def _local_slots(eid: int) -> List[int]:
            slots = []
            if eid in idx_map:
                slots.append(idx_map[eid])
            if eid in redundant_map:
                slots.append(redundant_map[eid])
            return slots

        def _store_expert_direct(eid: int, proj: str, payload: torch.Tensor, scale: torch.Tensor) -> None:
            slicer = col_slicer if proj == "w2" else row_slicer
            p_sliced = slicer._slice_weight(payload) if slicer is not None else payload
            s_sliced = slicer._slice_weight_scale(scale) if slicer is not None else scale
            plist = proj_lists[proj]
            with experts_lock:
                for local_idx in _local_slots(eid):
                    self.load_weight(p_sliced, plist[local_idx])
                    self.load_weight_scale(s_sliced, plist[local_idx])

        def _pop_pair(eid: int, proj: str) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
            wk = f"{prefix_dot}{eid}.{proj}.weight"
            sk = f"{prefix_dot}{eid}.{proj}.scale"
            if wk in weights and weights[wk].dtype in (torch.uint8, torch.int8):
                return None
            if self.fp4_mode == "mxfp4" and sk in weights:
                sample_pack = experts_weight.w2_list[0] if proj == "w2" else experts_weight.w1_list[0]
                if weights[sk].shape == sample_pack.weight_scale.shape:
                    return None
            with lock:
                if wk in weights:
                    pending[wk] = weights.pop(wk)
                if sk in weights:
                    pending[sk] = weights.pop(sk)
                if wk in pending and sk in pending:
                    return pending.pop(wk), pending.pop(sk)
            return None

        if self.fp4_mode == "mxfp4":
            for eid in sorted(touched_experts):
                for proj in ("w1", "w3", "w2"):
                    pair = _pop_pair(eid, proj)
                    if pair is None:
                        continue
                    w_cpu, s_cpu = pair
                    with _FP4_CONVERT_GPU_LOCK:
                        w_f32 = dequant_fp8_b128(
                            w_cpu.to(device, non_blocking=True),
                            s_cpu.to(device, non_blocking=True),
                            block_size=fp8_block_size,
                        )
                        payload, scale_e8m0 = quantize_mxfp4_matrix(w_f32)
                        del w_f32
                        _store_expert_direct(eid, proj, payload, scale_e8m0)
                        del payload, scale_e8m0
            return []

        # NVFP4: w2 has its own per-expert global scale; (w1, w3) share one per-expert global scale.
        for eid in sorted(touched_experts):
            slots = _local_slots(eid)
            pair_w2 = _pop_pair(eid, "w2")
            if pair_w2 is not None:
                w_cpu, s_cpu = pair_w2
                with _FP4_CONVERT_GPU_LOCK:
                    w_f32 = dequant_fp8_b128(
                        w_cpu.to(device, non_blocking=True),
                        s_cpu.to(device, non_blocking=True),
                        block_size=fp8_block_size,
                    )
                    payload, scale_e4m3, g = quantize_nvfp4_matrix(w_f32)
                    del w_f32
                    with experts_lock:
                        for local_idx in slots:
                            experts_weight.w2.global_scale[local_idx] = g
                            experts_weight.w2._global_scale_loaded[local_idx] = True
                    _store_expert_direct(eid, "w2", payload, scale_e4m3)
                    del payload, scale_e4m3, g

            k1w, k1s = f"{prefix_dot}{eid}.w1.weight", f"{prefix_dot}{eid}.w1.scale"
            k3w, k3s = f"{prefix_dot}{eid}.w3.weight", f"{prefix_dot}{eid}.w3.scale"
            quad = None
            with lock:
                for k in (k1w, k1s, k3w, k3s):
                    if k in weights and not (k.endswith(".weight") and weights[k].dtype == torch.uint8):
                        pending[k] = weights.pop(k)
                if all(k in pending for k in (k1w, k1s, k3w, k3s)):
                    quad = tuple(pending.pop(k) for k in (k1w, k1s, k3w, k3s))
            if quad is not None:
                w1_cpu, s1_cpu, w3_cpu, s3_cpu = quad
                with _FP4_CONVERT_GPU_LOCK:
                    w1_f32 = dequant_fp8_b128(
                        w1_cpu.to(device, non_blocking=True),
                        s1_cpu.to(device, non_blocking=True),
                        block_size=fp8_block_size,
                    )
                    w3_f32 = dequant_fp8_b128(
                        w3_cpu.to(device, non_blocking=True),
                        s3_cpu.to(device, non_blocking=True),
                        block_size=fp8_block_size,
                    )
                    shared_amax = torch.maximum(w1_f32.abs().amax(), w3_f32.abs().amax())
                    shared_g = (shared_amax / (6.0 * 448.0)).clamp_min(1e-30).to(torch.float32)
                    p1, sc1, _ = quantize_nvfp4_matrix(w1_f32, global_scale=shared_g)
                    del w1_f32
                    _store_expert_direct(eid, "w1", p1, sc1)
                    del p1, sc1
                    p3, sc3, _ = quantize_nvfp4_matrix(w3_f32, global_scale=shared_g)
                    del w3_f32
                    _store_expert_direct(eid, "w3", p3, sc3)
                    del p3, sc3
                    with experts_lock:
                        for local_idx in slots:
                            experts_weight.w13.global_scale[local_idx] = shared_g
                            experts_weight.w13._global_scale_loaded[local_idx] = True
                    del shared_amax, shared_g

        return []

    def finalize_moe_weight(self, moe_weight):
        if self.fp4_mode == "nvfp4":
            for label, wp in (("w13", moe_weight.w13), ("w2", moe_weight.w2)):
                loaded = getattr(wp, "_global_scale_loaded", None)
                if not loaded or not all(loaded):
                    raise RuntimeError(
                        f"NVFP4 {label}.global_scale incomplete on layer {moe_weight.layer_num_}: {loaded}"
                    )
                g = wp.global_scale
                if not bool((torch.isfinite(g) & (g > 0)).all()):
                    raise RuntimeError(
                        f"NVFP4 {label}.global_scale contains invalid values on layer {moe_weight.layer_num_}"
                    )
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
            prepare_ep_moe_weights,
        )

        prepare_ep_moe_weights(moe_weight.w13, moe_weight.w2, self)


@QUANTMETHODS.register(FLASHINFER_SM90_MXFP4_MOE_METHOD, platform="cuda")
class FlashInferSm90Mxfp4MoeQuantizationMethod(FlashInferSm90Fp4MoeQuantizationMethod):
    fp4_mode = "mxfp4"
    block_size = 32

    @property
    def method_name(self):
        return FLASHINFER_SM90_MXFP4_MOE_METHOD


@QUANTMETHODS.register(FLASHINFER_SM90_NVFP4_MOE_METHOD, platform="cuda")
class FlashInferSm90Nvfp4MoeQuantizationMethod(FlashInferSm90Fp4MoeQuantizationMethod):
    fp4_mode = "nvfp4"
    block_size = 16

    @property
    def method_name(self):
        return FLASHINFER_SM90_NVFP4_MOE_METHOD
