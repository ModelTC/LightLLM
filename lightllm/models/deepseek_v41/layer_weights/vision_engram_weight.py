import torch

from lightllm.common.basemodel.layer_weights.meta_weights.engram import EngramTableWeight, MXFP8LookupOp


class DeepseekV41VisionEngramWeight(EngramTableWeight):
    """Load DeepSeek V4.1 MXFP8 rows and their E8M0 scales.

    Reduce in the hash-head layout to keep FlashInfer's workspace sized for the residual.
    """

    def __init__(
        self,
        weight_name: str,
        scale_name: str,
        table_rows: int,
        dim: int,
        output_dtype: torch.dtype,
        offload: bool = False,
    ):
        super().__init__(weight_name, table_rows, dim, output_dtype, lookup_op=MXFP8LookupOp(), offload=offload)
        self.scale_name = scale_name
        self._create_weight()

    def _create_weight(self) -> None:
        self.weight, self.scale = self._allocate_table(load_flag_count=2)

    def load_hf_weights(self, weights) -> None:
        row_range = (0, self.table_rows)
        tensors = ((self.weight_name, self.weight), (self.scale_name, self.scale))
        for flag_index, (name, target) in enumerate(tensors):
            source = weights.get(name)
            if source is not None:
                with self._load_lock:
                    self._load_rows(target, source, row_range, flag_index)
