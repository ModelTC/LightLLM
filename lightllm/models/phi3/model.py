from lightllm.common.rope import resolve_rope_params
from lightllm.models.phi3.layer_weights.transformer_layer_weight import Phi3TransformerLayerWeight
from lightllm.models.phi3.layer_weights.pre_and_post_layer_weight import Phi3PreAndPostLayerWeight
from lightllm.models.phi3.layer_infer.transformer_layer_infer import Phi3TransformerLayerInfer
from lightllm.models.phi3.infer_struct import Phi3InferStateInfo
from lightllm.models.llama.model import LlamaTpPartModel


class Phi3TpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = Phi3PreAndPostLayerWeight
    transformer_weight_class = Phi3TransformerLayerWeight

    transformer_layer_infer_class = Phi3TransformerLayerInfer
    infer_state_class = Phi3InferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)

    def _init_custom(self):
        params = resolve_rope_params(self.config)
        rope_type = params.get("rope_type") or params.get("type")
        original = params["original_max_position_embeddings"]
        self.longrope_threshold = None
        if rope_type in ("longrope", "su") and self.config["max_seq_length"] > original:
            self.longrope_threshold = original
