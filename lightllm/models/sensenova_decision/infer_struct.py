import torch
from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo


class SenseNovaDecisionInferStateInfo(Qwen35InferStateInfo):
    """InferStateInfo for SenseNova-Decision-4B.

    Precomputes a single shared int32 ``cu_seqlens`` tensor per forward step so
    ``@tensor_cache`` inside FLA GDN kernels (``prepare_chunk_indices`` /
    ``prepare_chunk_offsets``) hits across all 24 GDN layers instead of triggering
    24 redundant device-to-host syncs per forward pass.
    """

    def __init__(self):
        super().__init__()
        self.cu_seqlens_int32: torch.Tensor = None
        self.pending_residual_delta: torch.Tensor = None
        self.decision_cpu_meta = None

    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        self.pending_residual_delta = None
        if self.is_prefill and self.b1_cu_q_seq_len is not None:
            self.cu_seqlens_int32 = (
                self.b1_cu_q_seq_len
                if self.b1_cu_q_seq_len.dtype == torch.int32
                else self.b1_cu_q_seq_len.int()
            )
