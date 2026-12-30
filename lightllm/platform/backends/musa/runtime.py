"""摩尔线程 MUSA 设备运行时实现。

设计初衷：MUSA 通过 ``torchada`` 完全兼容 ``torch.cuda`` 运行时接口，按 S-10 规范直接继承
``CudaRuntime``；保留独立子类与模块以对齐 ``cuda/``、``ascend/`` 目录结构，便于后续就近覆写
MUSA 专属的设备/通信运行时细节。
"""

from __future__ import annotations

from lightllm.platform.backends.cuda.runtime import CudaRuntime


class MusaRuntime(CudaRuntime):
    """MUSA 平台运行时实现，默认继承 ``CudaRuntime``。

    接口分组与 ``HardwareBackendRuntime`` / ``CudaRuntime`` 保持一致：
    - 平台标识与分布式通信
    - 设备探测与上下文管理
    - 显存与锁页主机内存
    - 流、事件与同步
    - 随机数状态
    后续如需针对 MUSA 覆写单项方法，按对应分块注释就近放入即可。
    """

    # --- 平台标识与分布式通信 ---
    @property
    def visible_devices_env(self) -> str:
        return "MUSA_VISIBLE_DEVICES"
