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
   通用回退，确保任意新硬件在尚未编写专属算子前即可正确跑通；各硬件后端与加速插件通过
   ``@<op>.register(platforms=(...,))`` 注入定制 kernel 覆写。
"""

from __future__ import annotations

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
    """沿最后一维执行 RMSNorm；``weight`` 为 ``None`` 时执行无权重归一化，``out`` 支持原位写入。"""
    if weight is not None:
        assert (
            weight.ndim == 1 and weight.shape[0] == x.shape[-1]
        ), f"weight shape {tuple(weight.shape)} must match x.shape[-1]={x.shape[-1]}"
    if out is not None:
        assert out.shape == x.shape, f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"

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
    """将最后一维按 ``branches`` 组切分后分别执行 Gemma 风格 ``(1 + weight)`` RMSNorm。"""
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
    """执行带门控（``silu`` / ``sigmoid``）与可选分组的 RMSNorm。

    支持 ``z`` 为与 ``x`` 同元素数的 2D ``[M, N]`` 或 3D ``[tokens, heads, N]``（含非连续切片），
    并保留 ``norm_before_gate`` 与 ``round_before_gate``（Qwen4 舍入语义）以对齐 Triton 实现。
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
    """沿最后一维执行标准 LayerNorm，支持可选 ``out`` 缓冲写入。"""
    if weight is not None:
        assert weight.shape == (x.shape[-1],), f"weight shape {tuple(weight.shape)} must be ({x.shape[-1]},)"
    if bias is not None:
        assert bias.shape == (x.shape[-1],), f"bias shape {tuple(bias.shape)} must be ({x.shape[-1]},)"
    if out is not None:
        assert out.shape == x.shape, f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"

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
    """按 ``head_dim = weight.shape[0]`` 对 ``x`` 执行原位 RMSNorm 并返回 ``x``。"""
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
    """对 Q 与 K 同步执行按 ``head_dim`` 切分的原位 RMSNorm（支持 GQA 不同头数）并返回 ``(q, k)``。

    Args:
        fp32_multiply: 为 ``False`` 时先将归一化结果转回输入精度再乘权重（Llama/Qwen 语义）；
            为 ``True`` 时在 FP32 下完成乘权后再转回输入精度（Gemma 语义）。
    """
    assert w_q.ndim == 1 and w_k.ndim == 1, f"w_q/w_k must be 1D, got {tuple(w_q.shape)} and {tuple(w_k.shape)}"
    assert w_q.shape[0] == w_k.shape[0], f"head_dim mismatch: w_q={w_q.shape[0]} vs w_k={w_k.shape[0]}"
    q_rows: int = q.numel() // q.shape[-1] if q.shape[-1] else 0
    k_rows: int = k.numel() // k.shape[-1] if k.shape[-1] else 0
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
    """按 ``weight.shape[0]`` 作为 ``head_dim`` 对张量执行原位逐头 RMSNorm（兼容非连续切片）。"""
    assert weight.ndim == 1, f"weight must be 1D, got {tuple(weight.shape)}"
    head_dim: int = weight.shape[0]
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
