"""昇腾 Ascend NPU 硬件后端占位实现。

设计初衷：预先保留 ``lightllm/platform/backends/ascend/`` 目录结构与最小 ``HardwareBackend`` 骨架，
便于后续逐步补齐 NPU 能力探测、算子覆写与 Attention 后端；仅在 ``--hardware_platform ascend``
时按需导入，不影响 CUDA 环境启动。
"""

from __future__ import annotations

from typing import ClassVar

from lightllm.platform.backend import DeviceCapabilities, HardwareBackend, HardwareBackendRuntime
from lightllm.platform.backends.ascend.graph import AscendGraph
from lightllm.platform.backends.ascend.runtime import AscendRuntime


class AscendBackend(HardwareBackend):
    """华为昇腾 Ascend NPU 平台后端骨架实现。"""

    platform_name: ClassVar[str] = "ascend"
    runtime_cls: ClassVar[type[AscendRuntime]] = AscendRuntime
    graph_cls: ClassVar[type[AscendGraph]] = AscendGraph

    def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
        """保守探测 Ascend NPU 能力画像；驱动或 ``torch_npu`` 不可用时安全降级为全 False。"""
        if not runtime.is_available():
            return DeviceCapabilities(
                supports_bf16=False,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
                supports_host_memory_register=False,
                default_pd_trans_mode="hccl",
            )
        return DeviceCapabilities(
            supports_bf16=True,
            supports_fp8=False,
            supports_nvfp4=False,
            supports_tma=False,
            supports_graph=True,
            supports_host_memory_register=False,
            default_pd_trans_mode="hccl",
        )
