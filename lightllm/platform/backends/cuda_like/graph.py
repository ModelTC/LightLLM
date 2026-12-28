from typing import Any, ContextManager, Optional

import torch

from lightllm.platform.backend import HardwareBackendGraph


class CudaLikeGraph(HardwareBackendGraph):
    def create_graph(self) -> torch.cuda.CUDAGraph:
        return torch.cuda.CUDAGraph()

    def graph(
        self,
        graph_obj: Any,
        pool: Optional[Any] = None,
        stream: Optional[Any] = None,
    ) -> ContextManager[None]:
        return torch.cuda.graph(cuda_graph=graph_obj, pool=pool, stream=stream)

    def graph_pool_handle(self) -> Any:
        return torch.cuda.graph_pool_handle()

    def is_capturing(self) -> bool:
        return torch.cuda.is_current_stream_capturing()
