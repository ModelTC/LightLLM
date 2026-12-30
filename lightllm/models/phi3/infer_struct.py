import torch

from lightllm.models.llama.infer_struct import LlamaInferStateInfo


class Phi3InferStateInfo(LlamaInferStateInfo):
    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        original = model.longrope_threshold
        if original is None:
            return

        # The long table follows the short table and starts at position zero.
        use_long = self.b_seq_len > original
        if self.is_prefill:
            use_long = torch.repeat_interleave(use_long, self.b_q_seq_len, output_size=self.position_ids.numel())
        self.position_ids = self.position_ids + use_long.to(self.position_ids.dtype) * original
