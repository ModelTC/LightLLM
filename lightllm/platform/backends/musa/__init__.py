"""摩尔线程 MUSA 硬件后端实现包（``lightllm/platform/backends/musa/``）。

MUSA 通过 ``torchada`` 复用 CUDA 运行时和图捕获接口，单独处理设备类型、可用性和能力探测。
"""

from __future__ import annotations

from typing import ClassVar

import torch

from lightllm.platform.backend import DeviceCapabilities, HardwareBackendRuntime
from lightllm.platform.backends.cuda import CudaBackend
from lightllm.platform.backends.musa.graph import MusaGraph
from lightllm.platform.backends.musa.runtime import MusaRuntime


class MusaBackend(CudaBackend):
    """摩尔线程 MUSA 平台后端实现（关闭 NVIDIA 专属 FP8/NVFP4/TMA 能力标记）。"""

    platform_name: ClassVar[str] = "musa"
    runtime_cls: ClassVar[type[MusaRuntime]] = MusaRuntime
    graph_cls: ClassVar[type[MusaGraph]] = MusaGraph

    def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
        """探测 MUSA 设备能力画像，仅保留通用 BF16 与设备图能力。"""
        if not runtime.is_available():
            return DeviceCapabilities(
                supports_bf16=False,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
                supports_host_memory_register=False,
                default_pd_trans_mode="nccl",
            )
        return DeviceCapabilities(
            supports_bf16=bool(torch.cuda.is_bf16_supported()),
            supports_fp8=False,
            supports_nvfp4=False,
            supports_tma=False,
            supports_graph=True,
            supports_host_memory_register=True,
            default_pd_trans_mode="nccl",
        )
