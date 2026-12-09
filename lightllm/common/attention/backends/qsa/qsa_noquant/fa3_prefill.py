"""未量化 FA3 QSA prefill。选页张量在 metadata 里，图内由 prepare_decode 写回同一块。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, PrefillAttentionBackend

from . import QSAAttConfig, QSAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    from ..utils import QSABatch


@dataclass
class FA3QSAPrefillMetadata:
    """这一步所有未量化 QSA prefill 层共用的选页信息。

    batch 在 create_att_metadata 里初始化。CUDA graph 捕获时 packed metadata 还没有，
    prepare_decode 建好后再把同一个 QSABatch 放到这里，attention 读到的地址被录进图。
    """

    # 这一步的选页 batch。图捕获前可能还是空的。
    batch: Optional[QSABatch] = None
    # 这一步最长的 kv。比一个 pool 短时用来收紧 score block。
    max_kv_seq_len: Optional[int] = None


class FA3QSAPrefillBackend(PrefillAttentionBackend[QSAAttConfig, FA3QSAPrefillMetadata, QSAAttInputs]):
    """Qwen4 全注意力层的未量化 prefill。"""

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        # 设为 1 / TRUE / ON 时，FA3 与 CPU cache 搬运在 GPU 上互相等待。
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3QSAPrefillMetadata:
        """用这一步的 packed metadata 和 RoPE 初始化 QSABatch。图捕获时这些还没有，稍后由 prepare_decode 放入。"""
        from ..utils import qsa_batch_from_infer_state

        batch = qsa_batch_from_infer_state(infer_state=infer_state)
        return FA3QSAPrefillMetadata(batch=batch, max_kv_seq_len=infer_state.max_kv_seq_len)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3QSAPrefillMetadata,
        att_inputs: QSAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状与 q 相同。"""
        from .utils import run_qsa

        return run_qsa(att_inputs=att_inputs, out=out)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: QSAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Hopper 上要有 FlashAttention-3。"""
        from .utils import check_qsa_fa3_available

        check_qsa_fa3_available()
