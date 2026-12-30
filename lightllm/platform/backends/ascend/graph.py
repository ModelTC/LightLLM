"""昇腾 Ascend NPU 设备图捕获与回放适配器占位实现（基于 ``torch.npu.NPUGraph``）。"""

from __future__ import annotations

from typing import ContextManager, Optional

import torch

from lightllm.platform.backend import DeviceGraph, DeviceStream, HardwareBackendGraph


class AscendGraph(HardwareBackendGraph):
    """基于 ``torch.npu.NPUGraph`` 的设备图捕获/回放适配骨架。"""

    def create_graph(self) -> DeviceGraph:
        return torch.npu.NPUGraph()

    def graph(
        self,
        graph_obj: DeviceGraph,
        pool: Optional[object] = None,
        stream: Optional[DeviceStream] = None,
    ) -> ContextManager[None]:
        if stream is None:
            return torch.npu.graph(graph_obj, pool=pool)
        return torch.npu.graph(graph_obj, pool=pool, stream=stream)

    def graph_pool_handle(self) -> object:
        return torch.npu.graph_pool_handle()

    def is_capturing(self) -> bool:
        return bool(torch.npu.is_current_stream_capturing())
