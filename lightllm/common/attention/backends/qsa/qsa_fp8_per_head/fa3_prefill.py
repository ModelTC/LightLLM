"""静态 per-head FP8 FA3 QSA prefill。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, PrefillAttentionBackend

from . import FP8PerHeadQSAAttConfig, FP8PerHeadQSAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FP8PerHeadFA3QSAPrefillMetadata:
    """这一步所有静态 per-head FP8 QSA prefill 层共用的步级 metadata。"""

    # 每个 query token 经 QSA 预算裁剪后的 KV 长度（含未凑满一组的尾巴），形状 [num_tokens]。
    q_att_seq_len: torch.Tensor


class FP8PerHeadFA3QSAPrefillBackend(
    PrefillAttentionBackend[
        FP8PerHeadQSAAttConfig,
        FP8PerHeadFA3QSAPrefillMetadata,
        FP8PerHeadQSAAttInputs,
    ]
):
    """静态 per-head FP8 FA3 QSA prefill。"""

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FP8PerHeadFA3QSAPrefillMetadata:
        from ..utils import build_qsa_prefill_att_seq_len

        return FP8PerHeadFA3QSAPrefillMetadata(
            q_att_seq_len=build_qsa_prefill_att_seq_len(
                infer_state=infer_state,
                compress_ratio=self.att_config.compress_ratio,
                token_budget=self.att_config.token_budget,
            )
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FP8PerHeadFA3QSAPrefillMetadata,
        att_inputs: FP8PerHeadQSAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func: Callable[..., torch.Tensor] = torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状与 q 相同。"""
        from .utils import qsa_fp8_per_head_fa3_attention

        del infer_state
        assert (
            att_inputs.q_scale is not None
        ) == self.att_config.has_q_scale, "q_scale presence in att_inputs must match att_config.has_q_scale"
        return qsa_fp8_per_head_fa3_attention(
            query=att_inputs.q,
            key=att_inputs.k_cache,
            value=att_inputs.v_cache,
            page_table=att_inputs.page_table,
            cache_seqlens=att_metadata.q_att_seq_len,
            kv_descales=att_inputs.kv_descales,
            q_scale=att_inputs.q_scale,
            out=out,
            alloc_func=alloc_func,
        )

    # --- 机器检查 ---
    @classmethod
    def check_att_config_supported(
        cls,
        role: str,
        att_config: FP8PerHeadQSAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        from ..utils import check_qsa_fa3_config_supported

        del role, build_info
        check_qsa_fa3_config_supported(head_dim=att_config.head_dim)

    @classmethod
    def check_runtime_available(
        cls,
        role: str,
        att_config: FP8PerHeadQSAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        from ..utils import check_qsa_fa3_available

        del role, build_info
        check_qsa_fa3_available(head_dim=att_config.head_dim)
