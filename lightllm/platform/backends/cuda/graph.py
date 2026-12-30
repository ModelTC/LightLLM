"""NVIDIA CUDA 设备图捕获与回放适配器实现（基于 ``torch.cuda.CUDAGraph``）。"""

from __future__ import annotations

from typing import ContextManager, Optional

import torch

from lightllm.platform.backend import DeviceGraph, DeviceStream, HardwareBackendGraph


class CudaGraph(HardwareBackendGraph):
    """基于 ``torch.cuda.CUDAGraph`` 的设备图捕获/回放适配实现。"""

    def create_graph(self) -> torch.cuda.CUDAGraph:
        return torch.cuda.CUDAGraph()

    def graph(
        self,
        graph_obj: DeviceGraph,
        pool: Optional[object] = None,
        stream: Optional[DeviceStream] = None,
    ) -> ContextManager[None]:
        # 第一参数保持位置传参以兼容 torchada 等 CUDA 兼容层对形参名的差异；stream 为 None 时省略以匹配默认签名
        if stream is None:
            return torch.cuda.graph(graph_obj, pool=pool)
        return torch.cuda.graph(graph_obj, pool=pool, stream=stream)

    def graph_pool_handle(self) -> tuple[int, int]:
        return torch.cuda.graph_pool_handle()

    def is_capturing(self) -> bool:
        return bool(torch.cuda.is_current_stream_capturing())
