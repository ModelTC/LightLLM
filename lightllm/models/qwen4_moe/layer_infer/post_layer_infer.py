from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from ..triton_kernel.hyper_connection import project_and_mix


class Qwen4MoePostLayerInfer(LlamaPostLayerInfer):
    def __init__(self, network_config):
        super().__init__(network_config)
        self.hc_count = network_config["hc_count"]

    def _norm(self, input, infer_state, layer_weight):
        normalized = grouped_gemma_rmsnorm(input, layer_weight.hc_mixer_norm.weight, self.hc_count, self.eps_)
        return project_and_mix(
            normalized, layer_weight.hc_mixer_down.weight, layer_weight.hc_mixer_up.weight, self.hc_count
        )
