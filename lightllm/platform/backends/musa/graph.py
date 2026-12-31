"""摩尔线程 MUSA 设备图实现。

设计初衷：MUSA 通过 ``torchada`` 完全兼容 ``torch.cuda`` 设备图捕获与回放接口，按 S-10 规范直接继承
``CudaGraph``；保留独立子类与模块以对齐 ``cuda/``、``ascend/`` 目录结构，便于后续就近覆写 MUSA 专属
图捕获细节。
"""

from __future__ import annotations

from lightllm.platform.backends.cuda.graph import CudaGraph


class MusaGraph(CudaGraph):
    """MUSA 平台设备图实现，默认继承 ``CudaGraph``。"""
