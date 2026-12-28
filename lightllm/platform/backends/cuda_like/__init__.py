"""内置 CUDA-like（CUDA / MUSA）硬件后端实现。

设计初衷：CUDA 与 MUSA（通过 torch_musa 兼容层）共享 ``torch.cuda`` 运行时与图捕获语义，
但硬件能力画像（FP8、TMA、NVFP4）不同；因此复用同一套 Runtime/Graph，按子类覆写能力探测逻辑。
"""

from typing import ClassVar

import torch

from lightllm.platform.backend import DeviceCapabilities, HardwareBackend
from lightllm.platform.backends.cuda_like.graph import CudaLikeGraph
from lightllm.platform.backends.cuda_like.runtime import CudaLikeRuntime


class CudaLikeBackend(HardwareBackend):
    """基于 ``torch.cuda`` 接口族的后端基类，构造时自动探测当前设备的能力画像。"""

    def __init__(self) -> None:
        runtime = CudaLikeRuntime()
        super().__init__(
            runtime=runtime,
            graph=CudaLikeGraph(),
            capabilities=self._detect_capabilities(runtime),
        )

    def _detect_capabilities(self, runtime: CudaLikeRuntime) -> DeviceCapabilities:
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
        is_nvidia = torch.version.hip is None
        device_name = runtime.get_device_name()
        # 与 lightllm/utils/device_utils.py 保持一致：RTX 5090 关闭 TMA 特性
        is_rtx_5090 = "5090" in device_name
        return DeviceCapabilities(
            supports_bf16=bool(torch.cuda.is_bf16_supported()),
            supports_fp8=is_nvidia and (major, minor) >= (8, 9),
            supports_nvfp4=is_nvidia and major >= 10,
            supports_tma=is_nvidia and (major, minor) >= (9, 0) and not is_rtx_5090,
            supports_graph=True,
            default_pd_trans_mode="nccl",
        )


class CudaBackend(CudaLikeBackend):
    """NVIDIA CUDA 平台后端实现。"""

    platform_name: ClassVar[str] = "cuda"


class MusaBackend(CudaLikeBackend):
    """摩尔线程 MUSA 平台后端实现（关闭 NVIDIA 专属 FP8/NVFP4/TMA 能力标记）。"""

    platform_name: ClassVar[str] = "musa"

    def _detect_capabilities(self, runtime: CudaLikeRuntime) -> DeviceCapabilities:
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
