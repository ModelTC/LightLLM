"""归一化（Normalization）公共算子契约与跨平台基础实现（``lightllm/platform/ops/norm.py``）。

设计初衷：
1. 作为全仓归一化算子签名的唯一真源，覆盖 LightLLM 当前生产路径使用的全部归一化原语：
   - ``rms_norm``：标准 / 无权重 RMSNorm（含原位 ``out is x`` 与非连续切片输入）；
   - ``grouped_gemma_rms_norm``：分组 Gemma 风格 ``(1 + weight)`` RMSNorm；
   - ``gated_rms_norm``：带 SiLU / Sigmoid 门控与分组支持的 RMSNorm；
   - ``layer_norm``：标准 LayerNorm；
   - ``qk_rms_norm``：单张量按 head_dim 原位 QK RMSNorm；
   - ``fused_qk_rms_norm``：Q/K 融合按 head_dim 原位 RMSNorm（支持 Llama/Qwen 与 Gemma 乘权精度）。
2. 所有算子均以 ``@platform_op(register_as_all=True)`` 注册纯 PyTorch 跨平台基础实现作为 ``"all"``
   通用回退，确保任意新硬件在尚未编写专属算子前即可正确跑通；各硬件后端通过
   ``@<op>.register(platforms=(...,))`` 注入定制 kernel 覆写。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from lightllm.platform.ops import platform_op


@platform_op(register_as_all=True)
def rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """沿最后一维执行 RMSNorm（``weight=None`` 时执行无权重归一化）。

    数学定义（FP32 归约）：``y = x / sqrt(mean(x^2) + eps)``，当 ``weight`` 非 ``None`` 时再乘 ``weight``。

    Args:
        x: 输入张量，形状 ``(..., N)``（支持非连续切片）。
        weight: 可选缩放权重，非 ``None`` 时形状为 ``(N,)``；为 ``None`` 时执行无权重 RMSNorm。
        eps: 方差数值稳定项。
        out: 可选输出缓冲区，形状须与 ``x`` 一致（支持原地 ``out is x``）；
            非 ``None`` 时写入并返回 ``out``（输出 dtype 取 ``out.dtype``）。

    Returns:
        与 ``x`` 同形状的归一化结果张量；若传入 ``out`` 则直接返回 ``out``。
    """
    if weight is not None:
        assert (
            weight.ndim == 1 and weight.shape[0] == x.shape[-1]
        ), f"weight shape {tuple(weight.shape)} must match x.shape[-1]={x.shape[-1]}"
    if out is not None:
        assert out.shape == x.shape, f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"
    if x.numel() == 0:
        return torch.empty_like(x) if out is None else out

    x_fp32: torch.Tensor = x.to(torch.float32)
    var: torch.Tensor = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    y_fp32: torch.Tensor = x_fp32 * torch.rsqrt(var + eps)
    if weight is not None:
        y_fp32 = y_fp32 * weight.to(torch.float32)

    out_dtype: torch.dtype = x.dtype if out is None else out.dtype
    res: torch.Tensor = y_fp32.to(out_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


@platform_op(register_as_all=True)
def grouped_gemma_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    branches: int,
    eps: float,
) -> torch.Tensor:
    """将最后一维按 ``branches`` 组切分后分别执行 Gemma 风格 RMSNorm。

    数学定义（组大小 ``D = N / branches``，FP32 归约）：
    ``y_b = (x_b / sqrt(mean(x_b^2) + eps)) * (1 + weight_b)``。

    Args:
        x: 输入张量，形状 ``(..., N)``，末维 ``N`` 须整除 ``branches``。
        weight: 缩放权重，元素总数须等于 ``N``（支持 1D ``(N,)`` 或 2D ``(branches, D)``）。
        branches: 分组数量，须为正整数。
        eps: 方差数值稳定项。

    Returns:
        与 ``x`` 同形状、同 dtype 的分组归一化结果张量。
    """
    assert branches > 0, f"branches must be positive, got {branches}"
    assert x.shape[-1] % branches == 0, f"x.shape[-1]={x.shape[-1]} must be divisible by branches={branches}"
    assert weight.numel() == x.shape[-1], f"weight numel {weight.numel()} must match x.shape[-1]={x.shape[-1]}"

    if x.numel() == 0:
        return torch.empty_like(x)

    dim: int = x.shape[-1] // branches
    x_fp32: torch.Tensor = x.to(torch.float32).reshape((-1, branches, dim))
    w_fp32: torch.Tensor = weight.to(torch.float32).reshape((1, branches, dim))
    inv: torch.Tensor = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    res: torch.Tensor = ((x_fp32 * inv) * (1.0 + w_fp32)).to(x.dtype).reshape(x.shape)
    return res


@platform_op(register_as_all=True)
def gated_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    z: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    gate_type: str = "silu",
    round_before_gate: bool = False,
) -> torch.Tensor:
    """执行带门控与可选分组的 RMSNorm。

    数学定义（按组大小 ``G = group_size or N`` 在 FP32 下计算
    ``RMSNorm_G(u) = u / sqrt(mean(u^2) + eps)``，门控 ``g = silu(z)`` 或 ``sigmoid(z)``）：
    - ``norm_before_gate=True``：``y = (RMSNorm_G(x) * weight + bias) * g``；
    - ``norm_before_gate=False``：``y = RMSNorm_G(x * g) * weight + bias``；
    - ``round_before_gate=True``：在乘 ``weight`` 前（以及 ``norm_before_gate=True`` 时乘 ``g`` 前）
      按 ``x.dtype`` 舍入以对齐 Qwen4 Triton 实现。

    Args:
        x: 输入张量，末维为 ``N``（支持 2D/3D 与非连续切片）。
        weight: 缩放权重，形状 ``(N,)``。
        bias: 可选偏置，非 ``None`` 时形状为 ``(N,)``。
        eps: 方差数值稳定项。
        z: 门控张量，与 ``x`` 元素总数一致且末维为 ``N``（支持 2D/3D 与非连续切片）。
        out: 可选输出缓冲区，形状须与 ``x`` 一致（支持原地 ``out is x``）；
            非 ``None`` 时写入并返回 ``out``（输出 dtype 取 ``out.dtype``）。
        group_size: 分组归一化大小，须整除 ``N``；为 ``None`` 时按整维 ``N`` 归一化。
        norm_before_gate: ``True`` 表示先归一化再乘门控，``False`` 表示先乘门控再归一化。
        gate_type: 门控激活类型，仅支持 ``"silu"`` 或 ``"sigmoid"``。
        round_before_gate: 是否按 ``x.dtype`` 执行中间舍入（对齐 Qwen4 Triton 语义）。

    Returns:
        与 ``x`` 同形状的归一化结果张量；若传入 ``out`` 则直接返回 ``out``，空张量直接返回空输出。
    """
    n: int = x.shape[-1]
    effective_group_size: int = n if group_size is None else group_size
    assert (
        effective_group_size > 0 and n % effective_group_size == 0
    ), f"x.shape[-1]={n} must be divisible by group_size={effective_group_size}"
    assert gate_type in ("silu", "sigmoid"), f"unsupported gate_type={gate_type!r}"
    assert weight.shape == (n,), f"weight shape {tuple(weight.shape)} must be ({n},)"
    if bias is not None:
        assert bias.shape == (n,), f"bias shape {tuple(bias.shape)} must be ({n},)"
    assert (
        z.shape[-1] == n and z.numel() == x.numel()
    ), f"z shape {tuple(z.shape)} must match x numel={x.numel()} and last dim={n}"
    if out is not None:
        assert out.shape == x.shape, f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"

    if x.numel() == 0:
        return torch.empty_like(x) if out is None else out

    ngroups: int = n // effective_group_size
    x_fp32: torch.Tensor = x.to(torch.float32).reshape((-1, ngroups, effective_group_size))
    z_fp32: torch.Tensor = z.to(torch.float32).reshape((-1, ngroups, effective_group_size))
    w_fp32: torch.Tensor = weight.to(torch.float32).reshape((1, ngroups, effective_group_size))

    gate: torch.Tensor = torch.sigmoid(z_fp32)
    if gate_type == "silu":
        gate = z_fp32 * gate

    if not norm_before_gate:
        x_fp32 = x_fp32 * gate

    var: torch.Tensor = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_hat: torch.Tensor = x_fp32 * torch.rsqrt(var + eps)
    if round_before_gate:
        x_hat = x_hat.to(x.dtype).to(torch.float32)

    y_fp32: torch.Tensor = x_hat * w_fp32
    if bias is not None:
        y_fp32 = y_fp32 + bias.to(torch.float32).reshape((1, ngroups, effective_group_size))

    if norm_before_gate:
        if round_before_gate:
            y_fp32 = y_fp32.to(x.dtype).to(torch.float32)
        y_fp32 = y_fp32 * gate

    out_dtype: torch.dtype = x.dtype if out is None else out.dtype
    res: torch.Tensor = y_fp32.to(out_dtype).reshape(x.shape)
    if out is not None:
        out.copy_(res)
        return out
    return res


@platform_op(register_as_all=True)
def layer_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """沿最后一维执行标准 LayerNorm，支持可选 ``out`` 缓冲写入。

    Args:
        x: 输入张量，形状 ``(..., N)``。
        weight: 可选缩放权重，非 ``None`` 时形状为 ``(N,)`` 且与 ``x`` dtype 一致。
        bias: 可选偏置，非 ``None`` 时形状为 ``(N,)`` 且与 ``x`` dtype 一致。
        eps: 方差数值稳定项。
        out: 可选输出缓冲区，形状须与 ``x`` 一致（支持原地 ``out is x``）；非 ``None`` 时写入并返回 ``out``。

    Returns:
        与 ``x`` 同形状的归一化结果张量；若传入 ``out`` 则直接返回 ``out``。
    """
    if weight is not None:
        assert weight.shape == (x.shape[-1],), f"weight shape {tuple(weight.shape)} must be ({x.shape[-1]},)"
    if bias is not None:
        assert bias.shape == (x.shape[-1],), f"bias shape {tuple(bias.shape)} must be ({x.shape[-1]},)"
    if out is not None:
        assert out.shape == x.shape, f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"
    if x.numel() == 0:
        return torch.empty_like(x) if out is None else out

    res: torch.Tensor = F.layer_norm(
        input=x,
        normalized_shape=(x.shape[-1],),
        weight=weight,
        bias=bias,
        eps=eps,
    )
    if out is not None:
        out.copy_(res)
        return out
    return res


@platform_op(register_as_all=True)
def qk_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """按 ``head_dim = weight.shape[0]`` 对 ``x`` 执行原地逐头 RMSNorm 并返回 ``x``。

    Args:
        x: 输入张量（原地修改，兼容非连续切片），末维须整除 ``weight.shape[0]``。
        weight: 逐头共享的 1D 缩放权重，形状 ``(head_dim,)``（FP32 乘权后转回 ``x.dtype``）。
        eps: 方差数值稳定项。

    Returns:
        原地更新后的输入张量 ``x`` 本身。
    """
    return _head_rms_norm_inplace(x=x, weight=weight, eps=eps, fp32_multiply=True)


@platform_op(register_as_all=True)
def fused_qk_rms_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    eps: float = 1e-6,
    fp32_multiply: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 Q 与 K 同步执行按 ``head_dim`` 切分的原地逐头 RMSNorm（支持 GQA 不同头数）。

    精度与副作用约定：
    - 校验全部在修改前完成，任一入参不合法时不产生部分原地修改；
    - ``fp32_multiply=False``：``(x_hat.to(x.dtype) * w).to(x.dtype)``（Llama/Qwen 语义）；
    - ``fp32_multiply=True``：``(x_hat_fp32 * w_fp32).to(x.dtype)``（Gemma 语义）。

    Args:
        q: Query 张量（原地修改），形状 ``(..., H_q * head_dim)``，与 ``k`` 前置 token 总数一致。
        k: Key 张量（原地修改），形状 ``(..., H_k * head_dim)``，与 ``q`` 前置 token 总数一致。
        w_q: Query 逐头共享的 1D 权重，形状 ``(head_dim,)``。
        w_k: Key 逐头共享的 1D 权重，形状 ``(head_dim,)``，长度须与 ``w_q`` 相同。
        eps: 方差数值稳定项。
        fp32_multiply: 是否在 FP32 精度下完成乘权后再转回输入 dtype。

    Returns:
        原地更新后的 ``(q, k)`` 元组。
    """
    assert w_q.ndim == 1 and w_k.ndim == 1, f"w_q/w_k must be 1D, got {tuple(w_q.shape)} and {tuple(w_k.shape)}"
    assert w_q.shape[0] == w_k.shape[0], f"head_dim mismatch: w_q={w_q.shape[0]} vs w_k={w_k.shape[0]}"
    head_dim: int = w_q.shape[0]
    assert head_dim > 0, f"head_dim must be positive, got {head_dim}"
    assert q.shape[-1] % head_dim == 0, f"q.shape[-1]={q.shape[-1]} must be divisible by head_dim={head_dim}"
    assert k.shape[-1] % head_dim == 0, f"k.shape[-1]={k.shape[-1]} must be divisible by head_dim={head_dim}"
    q_rows: int = math.prod(q.shape[:-1])
    k_rows: int = math.prod(k.shape[:-1])
    assert q_rows == k_rows, f"Q and K must have the same number of tokens, got {q_rows} vs {k_rows}"

    _head_rms_norm_inplace(x=q, weight=w_q, eps=eps, fp32_multiply=fp32_multiply)
    _head_rms_norm_inplace(x=k, weight=w_k, eps=eps, fp32_multiply=fp32_multiply)
    return q, k


def _head_rms_norm_inplace(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fp32_multiply: bool,
) -> torch.Tensor:
    """按 ``weight.shape[0]`` 作为 ``head_dim`` 对张量执行原地逐头 RMSNorm（兼容非连续切片）。"""
    assert weight.ndim == 1, f"weight must be 1D, got {tuple(weight.shape)}"
    head_dim: int = weight.shape[0]
    assert head_dim > 0, f"head_dim must be positive, got {head_dim}"
    assert x.shape[-1] % head_dim == 0, f"x.shape[-1]={x.shape[-1]} must be divisible by head_dim={head_dim}"

    if x.numel() == 0:
        return x

    x_fp32: torch.Tensor = x.to(torch.float32).reshape(-1, head_dim)
    var: torch.Tensor = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_hat: torch.Tensor = x_fp32 * torch.rsqrt(var + eps)
    if fp32_multiply:
        y: torch.Tensor = (x_hat * weight.to(torch.float32)).to(x.dtype)
    else:
        y = (x_hat.to(x.dtype) * weight).to(x.dtype)
    x.copy_(y.reshape(x.shape))
    return x


__all__ = [
    "fused_qk_rms_norm",
    "gated_rms_norm",
    "grouped_gemma_rms_norm",
    "layer_norm",
    "qk_rms_norm",
    "rms_norm",
]
