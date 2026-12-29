"""NVIDIA CUDA 硬件后端实现。

设计初衷：封装基于 ``torch.cuda`` 的运行时、设备图与能力画像探测，作为 ``cuda`` 平台的标准后端实现；
完全兼容 ``torch.cuda`` 生态的硬件（如 MUSA）按 S-10 规范可直接继承本模块中的 CUDA 类做小幅覆写，
其余异构硬件后端（如 Ascend NPU）须独立解耦实现，禁止继承 CUDA 或相互继承。
"""

from __future__ import annotations

from typing import ClassVar

import torch

from lightllm.platform.backend import DeviceCapabilities, HardwareBackend
from lightllm.platform.backends.cuda.graph import CudaGraph
from lightllm.platform.backends.cuda.runtime import CudaRuntime


class CudaBackend(HardwareBackend):
    """NVIDIA CUDA 平台后端实现，构造时自动探测当前设备的能力画像。"""

    platform_name: ClassVar[str] = "cuda"
    runtime_cls: ClassVar[type[CudaRuntime]] = CudaRuntime
    graph_cls: ClassVar[type[CudaGraph]] = CudaGraph

    def __init__(self) -> None:
        runtime: CudaRuntime = self.runtime_cls()
        capabilities: DeviceCapabilities = self._detect_capabilities(runtime=runtime)
        super().__init__(
            runtime=runtime,
            graph=self.graph_cls(),
            capabilities=capabilities,
        )

    def _detect_capabilities(self, runtime: CudaRuntime) -> DeviceCapabilities:
        """按计算能力与显卡型号探测 NVIDIA GPU 能力画像；设备不可用或 HIP 环境安全保守降级。"""
        if not runtime.is_available():
            return DeviceCapabilities(
                supports_bf16=False,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
                default_pd_trans_mode="nccl",
            )
        major, minor = torch.cuda.get_device_capability()
        is_nvidia: bool = torch.version.hip is None
        device_name: str = runtime.get_device_name()
        # 与 lightllm/utils/device_utils.py 保持一致：RTX 5090 关闭 TMA 特性
        is_rtx_5090: bool = "5090" in device_name
        return DeviceCapabilities(
            supports_bf16=bool(torch.cuda.is_bf16_supported()),
            supports_fp8=is_nvidia and (major, minor) >= (8, 9),
            supports_nvfp4=is_nvidia and major >= 10,
            supports_tma=is_nvidia and (major, minor) >= (9, 0) and not is_rtx_5090,
            supports_graph=True,
            default_pd_trans_mode="nccl",
        )
