from abc import abstractmethod

import torch

from ..platform_op import PlatformAwareOp
from .kernels.lookup import gather_dense, gather_mxfp8


class EngramLookupOp(PlatformAwareOp):
    """Define the table layout and dispatch local lookup for an Engram format."""

    @abstractmethod
    def tensor_layout(self, dim: int, output_dtype: torch.dtype) -> tuple[tuple[int, torch.dtype], ...]:
        """Return the row width and dtype of each tensor in the table."""

    def __call__(
        self,
        row_ids: torch.Tensor,
        tables: tuple[torch.Tensor, ...],
        start_id: int,
        end_id: int,
        out: torch.Tensor,
    ) -> None:
        self._forward(row_ids, tables, start_id, end_id, out)


class DenseLookupOp(EngramLookupOp):
    def tensor_layout(self, dim: int, output_dtype: torch.dtype):
        return ((dim, output_dtype),)

    def _triton_forward(self, row_ids, tables, start_id, end_id, out) -> None:
        (weight,) = tables
        gather_dense(row_ids, weight, start_id, end_id, out)

    _cuda_forward = _triton_forward
    _musa_forward = _triton_forward

    def _native_forward(self, row_ids, tables, start_id, end_id, out) -> None:
        (weight,) = tables
        local_ids = (row_ids - start_id).clamp(0, end_id - start_id - 1)
        vectors = torch.nn.functional.embedding(local_ids, weight)
        out.copy_(vectors.masked_fill(((row_ids < start_id) | (row_ids >= end_id))[:, None], 0))


class MXFP8LookupOp(EngramLookupOp):
    def tensor_layout(self, dim: int, output_dtype: torch.dtype):
        if dim % 32:
            raise ValueError("MXFP8 Engram embedding width must be divisible by 32")
        return ((dim, torch.float8_e4m3fn), (dim // 32, torch.float8_e8m0fnu))

    def _triton_forward(self, row_ids, tables, start_id, end_id, out) -> None:
        weight, scale = tables
        gather_mxfp8(row_ids, weight, scale, start_id, end_id, out)

    _cuda_forward = _triton_forward
    _musa_forward = _triton_forward

    def _native_forward(self, row_ids, tables, start_id, end_id, out) -> None:
        raise NotImplementedError("MXFP8 Engram embedding lookup requires Triton")
