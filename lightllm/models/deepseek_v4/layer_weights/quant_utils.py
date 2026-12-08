"""V4 权重加载时的 FP8 格式适配。"""

import torch


def _dequant_fp8_block_to_bf16(weight_e4m3: torch.Tensor, scale_e8m0: torch.Tensor, block_size: int = 128):
    """De-quantize an FP8 e4m3 weight [out, in] with block-[bs,bs] ue8m0 scale to bf16."""
    from lightllm.models.deepseek2.triton_kernel.weight_dequant import weight_dequant

    w = weight_e4m3.cuda().contiguous()
    s = scale_e8m0.to(dtype=torch.float32, device=w.device).contiguous()
    return weight_dequant(w, s, block_size)


def requant_fp8_block_to_block(
    weight_e4m3: torch.Tensor,
    scale: torch.Tensor,
    src_block_size: int,
    dst_block_size: int,
    use_ue8m0_scales: bool = True,
):
    """Re-quantize a 2D block-scaled FP8 e4m3 weight from src_block_size to dst_block_size.

    Used on Hopper SM90 when opt-in LIGHTLLM_DSPARK_DENSE_B128=1 upgrades 32x32 UE8M0 DSpark
    dense weights to 128x128 DeepGEMM tiles in memory at load time without touching checkpoint files.
    """
    if dst_block_size <= src_block_size or dst_block_size % src_block_size != 0:
        raise ValueError(f"unsupported FP8 block requantization: {src_block_size} -> {dst_block_size}")
    if weight_e4m3.ndim != 2:
        raise ValueError(f"expected 2D FP8 weight, got shape {tuple(weight_e4m3.shape)}")
    n, k = weight_e4m3.shape
    if n % dst_block_size != 0 or k % dst_block_size != 0:
        raise ValueError(
            f"weight shape {(n, k)} must be divisible by dst_block_size={dst_block_size} for B{src_block_size}->B{dst_block_size}"
        )
    expected_scale_shape = (n // src_block_size, k // src_block_size)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(f"expected scale shape {expected_scale_shape}, got {tuple(scale.shape)}")

    compute_device = (
        torch.device("cuda", torch.cuda.current_device())
        if (not weight_e4m3.is_cuda and torch.cuda.is_available())
        else weight_e4m3.device
    )

    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e8m0fnu)
    ratio = dst_block_size // src_block_size
    n_dst = n // dst_block_size
    k_dst = k // dst_block_size

    w_f32 = weight_e4m3.to(device=compute_device, dtype=torch.float32).reshape(
        n_dst, ratio, src_block_size, k_dst, ratio, src_block_size
    )
    s_f32 = scale.to(device=compute_device, dtype=torch.float32).reshape(n_dst, ratio, 1, k_dst, ratio, 1)
    dequant = w_f32 * s_f32

    amax = dequant.abs().amax(dim=(1, 2, 4, 5))
    max_fp8 = 448.0
    if use_ue8m0_scales:
        dst_scale = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax, min=1e-4) / max_fp8)))
        denom = dst_scale
    else:
        dst_scale = amax / max_fp8
        denom = dst_scale + 1e-6

    q_weight = (
        torch.clamp(dequant / denom.reshape(n_dst, 1, 1, k_dst, 1, 1), -max_fp8, max_fp8)
        .to(torch.float8_e4m3fn)
        .reshape(n, k)
        .contiguous()
    )
    return q_weight, dst_scale.to(torch.float32).contiguous()


def prepare_fp8_weights(
    weights: dict, matrix_weights, data_type: torch.dtype, block_size: int = 128, *, mxfp8: bool = False
) -> None:
    """Prepare checkpoint FP8 weights and scales for each matrix's runtime format in place."""
    for matrix_weight in matrix_weights:
        weight_names = matrix_weight.weight_names
        # BMM weights have no quantization scale names and always load dense values.
        scale_names = (
            [None] * len(weight_names) if matrix_weight.quant_method is None else matrix_weight.weight_scale_names
        )
        dst_block_size = getattr(matrix_weight.quant_method, "block_size", None)
        use_ue8m0_scales = bool(getattr(matrix_weight.quant_method, "use_ue8m0_scales", True))
        for weight_name, scale_name in zip(weight_names, scale_names):
            checkpoint_scale_name = weight_name.removesuffix(".weight") + (".weight_scale" if mxfp8 else ".scale")
            if checkpoint_scale_name not in weights:
                continue
            if checkpoint_scale_name == scale_name and (dst_block_size is None or dst_block_size == block_size):
                continue
            scale = weights[checkpoint_scale_name]
            if scale_name is None:
                weight = weights[weight_name]
                if mxfp8:
                    n, k = weight.shape
                    scale = scale.view(torch.float8_e8m0fnu).to(device="cuda", dtype=torch.float32)
                    weights[weight_name] = (
                        (weight.cuda().float().reshape(n, k // 32, 32) * scale[..., None]).reshape(n, k).to(data_type)
                    )
                else:
                    weights[weight_name] = _dequant_fp8_block_to_bf16(weight, scale, block_size).to(data_type)
            elif not mxfp8 and dst_block_size is not None and dst_block_size != block_size:
                if weight_name not in weights:
                    raise KeyError(
                        f"expected weight {weight_name!r} co-located with {checkpoint_scale_name!r} "
                        f"for B{block_size}->B{dst_block_size} requantization"
                    )
                q_weight, q_scale = requant_fp8_block_to_block(
                    weights[weight_name],
                    scale,
                    src_block_size=block_size,
                    dst_block_size=dst_block_size,
                    use_ue8m0_scales=use_ue8m0_scales,
                )
                weights[weight_name] = q_weight
                weights[scale_name] = q_scale
            else:
                # Quantized paths can load scales before the weight's shard arrives.
                if mxfp8:
                    scale = scale.view(torch.float8_e8m0fnu)
                weights[scale_name] = scale.to(torch.float32)
            if scale_name != checkpoint_scale_name:
                del weights[checkpoint_scale_name]
