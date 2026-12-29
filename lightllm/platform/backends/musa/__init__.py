"""摩尔线程 MUSA 硬件后端实现包（``lightllm/platform/backends/musa/``）。

设计初衷：MUSA 通过 ``torchada`` 提供完全兼容 ``torch.cuda`` 的运行时与图捕获语义，按 S-10 规范
在独立目录 ``musa/`` 下分别继承 ``CudaBackend``、``CudaRuntime``、``CudaGraph`` 并仅做小幅覆写
（平台名与能力画像探测）；后续如有 MUSA 专属算子或局部运行时/图差异，可直接就近在对应模块扩展。
"""

from __future__ import annotations

from typing import ClassVar

import torch

from lightllm.platform.backend import DeviceCapabilities
from lightllm.platform.backends.cuda import CudaBackend
from lightllm.platform.backends.cuda.graph import CudaGraph
from lightllm.platform.backends.cuda.runtime import CudaRuntime
from lightllm.platform.backends.musa.graph import MusaGraph
from lightllm.platform.backends.musa.runtime import MusaRuntime


class MusaBackend(CudaBackend):
    """摩尔线程 MUSA 平台后端实现（关闭 NVIDIA 专属 FP8/NVFP4/TMA 能力标记）。"""

    platform_name: ClassVar[str] = "musa"
    runtime_cls: ClassVar[type[CudaRuntime]] = MusaRuntime
    graph_cls: ClassVar[type[CudaGraph]] = MusaGraph

    def _detect_capabilities(self, runtime: CudaRuntime) -> DeviceCapabilities:
        """探测 MUSA 设备能力画像，仅保留通用 BF16 与设备图能力。"""
        if not runtime.is_available():
            return DeviceCapabilities(
                supports_bf16=False,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
                default_pd_trans_mode="nccl",
            )
        return DeviceCapabilities(
            supports_bf16=bool(torch.cuda.is_bf16_supported()),
            supports_fp8=False,
            supports_nvfp4=False,
            supports_tma=False,
            supports_graph=True,
            default_pd_trans_mode="nccl",
        )
