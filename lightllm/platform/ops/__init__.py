from dataclasses import dataclass

from lightllm.platform.ops.act import ActOps
from lightllm.platform.ops.embedding import EmbeddingOps
from lightllm.platform.ops.norm import NormOps
from lightllm.platform.ops.rotary import RotaryOps
from lightllm.platform.ops.sampling import SamplingOps


@dataclass(frozen=True)
class PlatformOps:
    # 归一化算子组（RMSNorm / GatedRMSNorm / LayerNorm / QK RMSNorm），由模型各层推理调用
    norm: NormOps
    # 激活函数算子组（SiLU-and-Mul），由模型 FFN 层调用
    act: ActOps
    # 采样与惩罚后处理算子组，由推理后端 post_process 与采样参数管理调用
    sampling: SamplingOps
    # 词表与多模态嵌入算子组，由模型 pre_layer 推理与 embed cache 调用
    embedding: EmbeddingOps
    # 旋转位置编码算子组，由 RoPE 层调用
    rotary: RotaryOps


__all__ = ["ActOps", "EmbeddingOps", "NormOps", "PlatformOps", "RotaryOps", "SamplingOps"]
