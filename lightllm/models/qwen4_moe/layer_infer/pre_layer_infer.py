from lightllm.common.basemodel.triton_kernel.mhc import hc_expand
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer


class Qwen4MoePreLayerInfer(Qwen3VLMultimodalPreLayerInfer):
    def __init__(self, network_config):
        super().__init__(network_config)
        self.branches = network_config["hc_count"]

    def context_forward(self, input_ids, infer_state, layer_weight):
        if not any(params.get("images") for params in (infer_state.multimodal_params or ())):
            return self.token_forward(input_ids, infer_state, layer_weight)
        embeddings = super().context_forward(input_ids, infer_state, layer_weight)
        return hc_expand(embeddings, self.branches)

    def token_forward(self, input_ids, infer_state, layer_weight):
        embeddings = super().token_forward(input_ids, infer_state, layer_weight)
        return hc_expand(embeddings, self.branches)
