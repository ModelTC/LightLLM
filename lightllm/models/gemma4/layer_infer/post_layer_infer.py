import torch
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer


class Gemma4PostLayerInfer(LlamaPostLayerInfer):
    """
    Same final RMSNorm + tied lm_head path as Llama, with an extra tanh-based
    logit softcap at the end: logits = softcap * tanh(logits / softcap).
    """

    def __init__(self, network_config):
        super().__init__(network_config)
        self.final_logit_softcapping = float(network_config.get("final_logit_softcapping"))
        if self.final_logit_softcapping is not None and self.final_logit_softcapping > 0:
            self.enable_bf16_logits_ = False

    def token_forward(self, input_embdings, infer_state, layer_weight):
        post_output = super().token_forward(input_embdings, infer_state, layer_weight)
        if self.final_logit_softcapping is not None and self.final_logit_softcapping > 0:
            cap = self.final_logit_softcapping
            post_output.logits = torch.tanh(post_output.logits / cap) * cap
            if infer_state.prompt_logics is not None:
                infer_state.prompt_logics = torch.tanh(infer_state.prompt_logics / cap) * cap
        return post_output
