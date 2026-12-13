from lightllm.models.qwen4_moe.layer_weights.transformer_layer_weight import Qwen4MoeTransformerLayerWeight


class Qwen4MoeMTPTransformerLayerWeight(Qwen4MoeTransformerLayerWeight):
    def load_hf_weights(self, weights):
        prefix = "mtp.layers.0."
        mapped = {
            "model.layers.0." + name[len(prefix) :]: value for name, value in weights.items() if name.startswith(prefix)
        }
        super().load_hf_weights(mapped)
