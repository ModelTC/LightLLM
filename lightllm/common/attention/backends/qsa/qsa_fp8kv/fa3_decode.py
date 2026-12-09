"""FP8 FA3 QSA decode。选页张量在 metadata 里，图内由 prepare_decode 写回同一块。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, DecodeAttentionBackend

from . import FP8QSAAttConfig, FP8QSAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    from ..utils import QSABatch


@dataclass
class FP8FA3QSADecodeMetadata:
    """这一步所有 FP8 QSA decode 层共用的选页信息。

    decode CUDA graph 把建 batch 的 kernel 录进图里。捕获时 prepare_decode 把 QSABatch 放到这里，
    回放时 kernel 仍写这个 batch 里的张量。
    """

    # 这一步的选页 batch。图捕获前可能还是空的。
    batch: Optional[QSABatch] = None


class FP8FA3QSADecodeBackend(DecodeAttentionBackend[FP8QSAAttConfig, FP8FA3QSADecodeMetadata, FP8QSAAttInputs]):
    """Qwen4 全注意力层的 FP8 decode。"""

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        # 设为 1 / TRUE / ON 时，FA3 与 CPU cache 搬运在 GPU 上互相等待。
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FP8FA3QSADecodeMetadata:
        """用这一步的 packed metadata 和 RoPE 初始化 QSABatch。图捕获时这些还没有，稍后由 prepare_decode 放入。"""
        from ..utils import qsa_batch_from_infer_state

        return FP8FA3QSADecodeMetadata(batch=qsa_batch_from_infer_state(infer_state=infer_state))

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FP8FA3QSADecodeMetadata,
        att_inputs: FP8QSAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状与 q 相同。"""
        from .utils import run_qsa

        return run_qsa(att_inputs=att_inputs, out=out)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: FP8QSAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Hopper 上要有 FlashAttention-3。"""
        from .utils import check_qsa_fa3_available

        check_qsa_fa3_available()
