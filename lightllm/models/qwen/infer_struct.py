import torch

from lightllm.models.llama.infer_struct import LlamaInferStateInfo


class QwenInferStateInfo(LlamaInferStateInfo):
    def __init__(self):
        super().__init__()
        self.logn_values = None

    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        if model.logn_tensor is not None:
            self.logn_values = model.logn_tensor.index_select(0, self.position_ids)

        config = model.config
        if not config.get("use_dynamic_ntk", False):
            return

        # Each NTK alpha has one block of max_seq_length rows.
        lengths = self.b_seq_len.clamp_max(config["max_position_embeddings"])
        ntk_indices = torch.ceil(torch.log2(lengths / config["seq_length"])).clamp_min(0).long()
        if self.is_prefill:
            ntk_indices = torch.repeat_interleave(ntk_indices, self.b_q_seq_len, output_size=self.position_ids.numel())
        self.position_ids = self.position_ids + ntk_indices * config["max_seq_length"]
