"""QSA。未量化和 FP8 KV 各放在自己的子目录里。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from .qsa_fp8kv import FP8QSAAttConfig, FP8QSAAttInputs
    from .qsa_noquant import QSAAttConfig, QSAAttInputs


def qsa_att_config(
    *,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    llm_kv_type: str,
    compress_ratio: int,
    token_budget: int,
) -> QSAAttConfig | FP8QSAAttConfig:
    """按启动配置里的 KV 存储构造未量化或 FP8 的配置。"""
    if llm_kv_type == "fp8kv_spt":
        from .qsa_fp8kv import FP8QSAAttConfig

        return FP8QSAAttConfig(
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            compress_ratio=compress_ratio,
            token_budget=token_budget,
        )
    if llm_kv_type == "None":
        from .qsa_noquant import QSAAttConfig

        return QSAAttConfig(
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            compress_ratio=compress_ratio,
            token_budget=token_budget,
        )
    raise ValueError(f"--llm_kv_type {llm_kv_type!r} has no QSA KV cache layout; choose from ('None', 'fp8kv_spt')")


def qsa_att_inputs(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_descales: Optional[torch.Tensor] = None,
) -> QSAAttInputs | FP8QSAAttInputs:
    """按有没有 KV descale 组装未量化或 FP8 的一次调用输入。"""
    if kv_descales is None:
        from .qsa_noquant import QSAAttInputs

        return QSAAttInputs(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
        )
    from .qsa_fp8kv import FP8QSAAttInputs

    return FP8QSAAttInputs(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        kv_descales=kv_descales,
    )
