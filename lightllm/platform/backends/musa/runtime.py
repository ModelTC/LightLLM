"""摩尔线程 MUSA 设备运行时，通过 torchada 复用 CUDA 的流、事件和通信接口。"""

from __future__ import annotations

import torch

from lightllm.platform.backends.cuda.runtime import CudaRuntime


class MusaRuntime(CudaRuntime):
    """设备归属和可用性以 PyTorch 注册的 MUSA 后端为准。"""

    # --- 平台标识与分布式通信 ---
    @property
    def device_type(self) -> str:
        # torchada 将 CUDA 设备构造请求映射为 musa，张量的 device.type 也为 musa。
        return "musa"

    @property
    def visible_devices_env(self) -> str:
        return "MUSA_VISIBLE_DEVICES"

    # --- 设备探测与上下文管理 ---
    def is_available(self) -> bool:
        # torchada 默认保留 torch.cuda.is_available() 的原始结果。
        return hasattr(torch, "musa") and bool(torch.musa.is_available())
