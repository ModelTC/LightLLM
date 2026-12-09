from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm
from lightllm.models.llama.layer_infer.pre_layer_infer import LlamaPreLayerInfer


class Qwen4MoeMTPPreLayerInfer(LlamaPreLayerInfer):
    def __init__(self, network_config):
        super().__init__(network_config)
        self.vocab_size = network_config["vocab_size"]
        self.image_token_id = network_config.get("image_token_id")
        self.hc_count = network_config["hc_count"]
        self.eps = network_config["rms_norm_eps"]

    def context_forward(self, input_ids, infer_state, layer_weight):
        if self.image_token_id is not None:
            input_ids = input_ids.masked_fill(input_ids >= self.vocab_size, self.image_token_id)
        return self.token_forward(input_ids, infer_state, layer_weight)

    def token_forward(self, input_ids, infer_state, layer_weight):
        embedding = super().token_forward(input_ids, infer_state, layer_weight)
        rows, width = embedding.shape
        hidden = infer_state.mtp_draft_input_hiddens.view(rows, self.hc_count * width)
        embedding = grouped_gemma_rmsnorm(embedding, layer_weight.embedding_norm.weight, 1, self.eps)
        hidden = grouped_gemma_rmsnorm(hidden, layer_weight.hidden_norm.weight, 1, self.eps)
        embedding = layer_weight.embedding_proj.mm(embedding, use_custom_tensor_mananger=False)
        hidden = layer_weight.hidden_proj.mm(hidden.view(-1, width), use_custom_tensor_mananger=False)
        return (hidden.view(rows, self.hc_count, width) + embedding[:, None]).flatten(1)
