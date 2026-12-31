"""昇腾 Ascend NPU 设备图捕获与回放适配器占位实现（基于 ``torch.npu.NPUGraph``）。"""

from __future__ import annotations

from typing import ContextManager, Optional

from lightllm.platform.backend import DeviceGraph, DeviceStream, HardwareBackendGraph
from lightllm.platform.backends.ascend.runtime import AscendRuntime


class AscendGraph(HardwareBackendGraph):
    """基于 ``torch.npu.NPUGraph`` 的设备图捕获/回放适配骨架。"""

    def create_graph(self) -> DeviceGraph:
        return AscendRuntime._npu().NPUGraph()

    def graph(
        self,
        graph_obj: DeviceGraph,
        pool: Optional[object] = None,
        stream: Optional[DeviceStream] = None,
    ) -> ContextManager[None]:
        return AscendRuntime._npu().graph(graph_obj, pool=pool, stream=stream)

    def graph_pool_handle(self) -> object:
        return AscendRuntime._npu().graph_pool_handle()

    def is_capturing(self) -> bool:
        return bool(AscendRuntime._npu().is_current_stream_capturing())
