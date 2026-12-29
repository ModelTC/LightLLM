"""KDA backends 共用的辅助函数。"""

from __future__ import annotations

import torch

from lightllm.utils.log_utils import init_logger
from . import KDAAttConfig, KDAAttInputs

logger = init_logger(__name__)


def conv_update(att_inputs: KDAAttInputs, conv_idx: torch.Tensor) -> torch.Tensor:
    """没有投机时更新 conv，返回 conv 之后的 mixed_qkv。"""
    from lightllm.common.attention.backend.kernels.gdn.causal_conv1d import causal_conv1d_update

    from lightllm.utils.sgl_utils import HAS_SGL_KERNEL

    if not HAS_SGL_KERNEL:
        # 仅有 Triton 时，单 token 更新等价于没有额外草稿且每行接受一个 token。
        return mtp_conv_update(
            att_inputs=att_inputs,
            conv_idx=conv_idx,
            max_draft_tokens=0,
            num_accepted_tokens=torch.ones_like(conv_idx),
            cu_seqlens=torch.arange(conv_idx.numel() + 1, dtype=torch.int32, device=conv_idx.device),
        )
    return causal_conv1d_update(
        x=att_inputs.mixed_qkv,
        conv_state=att_inputs.conv_states,
        weight=att_inputs.conv_weight,
        bias=None,
        activation="silu",
        conv_state_indices=conv_idx,
    )


def mtp_conv_update(
    att_inputs: KDAAttInputs,
    conv_idx: torch.Tensor,
    max_draft_tokens: int,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """按投机步更新 conv，返回 conv 之后的 mixed_qkv。"""
    from lightllm.common.attention.backend.kernels.gdn.causal_conv1d_mtp import (
        causal_conv1d_update,
    )

    return causal_conv1d_update(
        x=att_inputs.mixed_qkv,
        conv_state=att_inputs.conv_states,
        weight=att_inputs.conv_weight,
        mtp_step=max_draft_tokens,
        bias=None,
        activation="silu",
        conv_state_indices=conv_idx,
        num_accepted_tokens=num_accepted_tokens,
        query_start_loc=cu_seqlens,
    )


def check_flashkda_prefill_available(backend_name: str, att_config: KDAAttConfig) -> None:
    """用固定随机种子的短序列实跑一次 FlashKDA，校验环境与 Triton chunk kernel 的大致一致性。"""
    from lightllm.common.attention.backend.kernels.kda.kda_prefill import flash_kda_prefill, triton_kda_prefill

    if att_config.dtype != torch.bfloat16 or att_config.ssm_dtype != torch.bfloat16:
        raise RuntimeError("FlashKDA requires a BF16 model and a BF16 SSM state")
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("FlashKDA requires CUDA")
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("FlashKDA requires an SM90 GPU")
    try:
        from flash_kda import fwd as flash_kda_fwd
    except (ImportError, OSError) as exc:
        message = (
            "The flashkda prefill backend requires FlashKDA. Install it with "
            "`pip install --no-build-isolation git+https://github.com/MoonshotAI/FlashKDA.git` "
            "and build it for the current GPU and PyTorch/CUDA versions."
        )
        logger.error(message)
        raise ImportError(message) from exc

    tokens, heads, dim = 4, att_config.num_heads, att_config.head_dim
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn((1, tokens, heads, dim), dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    k = torch.randn(q.shape, dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    v = torch.randn(q.shape, dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    raw_g = torch.randn(q.shape, dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    raw_beta = torch.randn((1, tokens, heads), dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    A_log = torch.randn((heads,), dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    g_bias = torch.randn((heads * dim,), dtype=att_config.dtype, device="cuda", generator=generator) * 0.1
    initial_state = (
        torch.randn((1, heads, dim, dim), dtype=att_config.ssm_dtype, device="cuda", generator=generator) * 0.1
    )
    b1_cu_q_seq_len = torch.tensor(data=[0, tokens], dtype=torch.int32, device="cuda")
    state_indices = torch.zeros(1, dtype=torch.int32, device="cuda")
    triton_state = initial_state.clone()
    flash_state = initial_state.clone()
    triton_out = triton_kda_prefill(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        ssm_states=triton_state,
        state_indices=state_indices,
        cu_seqlens=b1_cu_q_seq_len,
        lower_bound=att_config.gate_lower_bound,
        qk_normalized=False,
        # 省略 out 时 chunk kernel 会原地复用 v；后续 FlashKDA 仍需读取原始 v。
        out=torch.empty_like(v),
    )
    flash_out = flash_kda_prefill(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        ssm_states=flash_state,
        state_indices=state_indices,
        cu_seqlens=b1_cu_q_seq_len.to(dtype=torch.int64),
        lower_bound=att_config.gate_lower_bound,
        flash_kda_fwd=flash_kda_fwd,
        qk_normalized=False,
    )
    torch.cuda.synchronize()
    for name, actual, expected, atol in (
        ("output", flash_out, triton_out, 2e-2),
        ("final state", flash_state, triton_state, 3e-2),
    ):
        if not torch.isfinite(actual).all():
            raise RuntimeError(f"{backend_name} runtime check produced non-finite {name}")
        if not torch.allclose(actual.float(), expected.float(), atol=atol, rtol=5e-2):
            diff = (actual.float() - expected.float()).abs().max().item()
            raise RuntimeError(f"{backend_name} runtime check {name} mismatch: max diff {diff:.6f}")
