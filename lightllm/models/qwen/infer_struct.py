import torch
from lightllm.models.llama.infer_struct import LlamaInferStateInfo


class QwenInferStateInfo(LlamaInferStateInfo):
    def __init__(self):
        super().__init__()
        self.logn_values = None
        # With dynamic NTK the RoPE table stacks one block per NTK alpha; this is the table row of each
        # token (block of its request's alpha, then its position). None means use position_ids.
        self.rope_position_ids = None

    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        if model.config.get("use_dynamic_ntk", False) and model.config.get("use_logn_attn", False):
            max_position = max(model.max_seq_length, model.config.get("max_position_embeddings", 0))
            ntk_ids = torch.clamp(
                torch.ceil(torch.log2(self.b_seq_len / model.config.get("seq_length", 2048)) + 1),
                0,
                model.max_ntk_alpha,
            ).long()
            token_ntk_ids = (
                torch.repeat_interleave(ntk_ids, self.b_q_seq_len, output_size=self.position_ids.shape[0])
                if self.is_prefill
                else ntk_ids
            )
            self.rope_position_ids = token_ntk_ids * max_position + self.position_ids
        if model.logn_tensor is not None:
            self.logn_values = torch.index_select(model.logn_tensor, 0, self.position_ids).view(-1)
        return
