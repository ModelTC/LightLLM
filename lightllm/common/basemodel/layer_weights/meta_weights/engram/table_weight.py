from abc import abstractmethod
from threading import Lock

import numpy as np
import torch

from lightllm.distributed.communication_op import all_reduce
from lightllm.platform import get_device
from lightllm.utils.dist_utils import get_dp_size
from lightllm.utils.log_utils import init_logger

from ..base_weight import BaseWeightTpl
from .lookup import EngramLookupOp
from .storage import EngramHostStorage

logger = init_logger(__name__)


class EngramTableWeight(BaseWeightTpl):
    """Manage a TP shard of an n-gram embedding table.

    The full table has shape ``(table_rows, dim)`` and at least one row per TP rank.
    The lookup op defines the tensor layout and row decoding for the table format.
    """

    def __init__(
        self,
        weight_name: str,
        table_rows: int,
        dim: int,
        output_dtype: torch.dtype,
        lookup_op: EngramLookupOp,
        offload: bool = False,
    ):
        super().__init__(data_type=output_dtype)
        self.weight_name = weight_name
        self.table_rows = table_rows
        self.dim = dim
        self.offload = offload
        self._lookup_op = lookup_op
        if table_rows < self.tp_world_size_:
            raise ValueError(
                f"Engram needs at least one row per TP rank, got {table_rows} rows for TP {self.tp_world_size_}"
            )
        self.tp_vocab_start_id = table_rows * self.tp_rank_ // self.tp_world_size_
        self.tp_vocab_end_id = table_rows * (self.tp_rank_ + 1) // self.tp_world_size_
        self._rows = self.tp_vocab_end_id - self.tp_vocab_start_id

    @abstractmethod
    def _create_weight(self) -> None:
        """Allocate the local table tensors for this checkpoint format."""

    @abstractmethod
    def load_hf_weights(self, weights) -> None:
        """Load the checkpoint tensors into the local TP shard."""

    def _allocate_table(self, load_flag_count: int) -> tuple[torch.Tensor, ...]:
        tensor_layout = self._lookup_op.tensor_layout(self.dim, self.data_type_)
        self._host = None
        if not self.offload:
            self._load_lock = Lock()
            self._load_flags = np.zeros(load_flag_count, dtype=np.uint8)
            device: torch.device = get_device(device=self.device_id_)
            self._tables = tuple(
                torch.empty((self._rows, width), dtype=dtype, device=device) for width, dtype in tensor_layout
            )
            return self._tables

        shared_name = f"engram_{self.weight_name}_tp{self.tp_rank_}" if get_dp_size() > 1 else None
        self._host = EngramHostStorage(self._rows, tensor_layout, load_flag_count, shared_name)
        logger.info(
            f"Host Engram embedding {self.weight_name} rank={self.tp_rank_} "
            f"bytes={self._host.buffer.nbytes} shared={self._host.shared}"
        )
        self._load_lock = self._host.load_lock
        self._load_flags = self._host.load_flags
        self._tables = self._host.tensors
        return self._tables

    def _load_rows(self, target, source, row_range, flag_index) -> None:
        """Copy a checkpoint row range that overlaps this TP shard under the load lock."""
        if self._host is not None and self._host.shared and self._load_flags[flag_index]:
            return
        start, end = row_range
        begin = max(start, self.tp_vocab_start_id)
        stop = min(end, self.tp_vocab_end_id)
        target[begin - self.tp_vocab_start_id : stop - self.tp_vocab_start_id].copy_(
            source[begin - start : stop - start]
        )
        self._load_flags[flag_index] = True

    def verify_load(self) -> bool:
        with self._load_lock:
            loaded = bool(self._load_flags.all())
        if loaded and self._host is not None:
            self._host.register()
        return loaded

    def lookup(self, row_ids: torch.Tensor, tp_group, prefetched_shard: torch.Tensor | None = None) -> torch.Tensor:
        """Get this rank's embeddings, sum across TP, and return a flat embedding per token."""
        embedding_shard = self._lookup_shard(row_ids) if prefetched_shard is None else prefetched_shard
        if self.tp_world_size_ > 1:
            all_reduce(embedding_shard, group=tp_group)
        return embedding_shard.flatten(1)

    def _lookup_shard(self, row_ids: torch.Tensor) -> torch.Tensor:
        """Look up this shard and fill rows owned by other ranks with zeros."""
        assert row_ids.is_contiguous(), "engram lookup expects contiguous [tokens, heads] row_ids"
        out = torch.empty((*row_ids.shape, self.dim), dtype=self.data_type_, device=row_ids.device)
        self._lookup_op(
            row_ids.view(-1), self._tables, self.tp_vocab_start_id, self.tp_vocab_end_id, out.view(-1, self.dim)
        )
        return out
