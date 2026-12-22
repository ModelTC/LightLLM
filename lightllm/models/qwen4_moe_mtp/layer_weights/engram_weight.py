import torch

from lightllm.common.basemodel.layer_weights.meta_weights.engram import DenseLookupOp, EngramTableWeight


class Qwen4MoeMTPEngramWeight(EngramTableWeight):
    """Load the Qwen4 n-gram table from checkpoint tensors in row order."""

    def __init__(
        self,
        weight_names: list[str],
        table_rows: int,
        dim: int,
        output_dtype: torch.dtype,
        offload: bool = False,
    ):
        super().__init__(weight_names[0], table_rows, dim, output_dtype, lookup_op=DenseLookupOp(), offload=offload)
        rows_per_weight = table_rows // len(weight_names)
        first = self.tp_vocab_start_id // rows_per_weight
        last = (self.tp_vocab_end_id - 1) // rows_per_weight
        self._checkpoint_parts = tuple(
            (weight_names[index], (index * rows_per_weight, (index + 1) * rows_per_weight))
            for index in range(first, last + 1)
        )
        self._create_weight()

    def _create_weight(self) -> None:
        (self.weight,) = self._allocate_table(len(self._checkpoint_parts))

    def load_hf_weights(self, weights) -> None:
        for flag_index, (name, row_range) in enumerate(self._checkpoint_parts):
            source = weights.get(name)
            if source is not None:
                with self._load_lock:
                    self._load_rows(self.weight, source, row_range, flag_index)

    def _lookup_shard(self, row_ids: torch.Tensor) -> torch.Tensor:
        # Qwen4 reduces the shard in the flat layout used by the PLE projections.
        return super()._lookup_shard(row_ids).flatten(1)
