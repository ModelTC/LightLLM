from typing import Optional

import torch

from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import EmbeddingWeight, LMHeadWeight, ParameterWeight


def normalize_text_weight_names(weights: dict):
    prefix = "model.language_model."
    for name in tuple(weights):
        if name.startswith(prefix):
            weights["model." + name[len(prefix) :]] = weights.pop(name)


class Qwen4MoeLMHeadWeight(LMHeadWeight):
    def _cuda_forward(
        self, input: torch.Tensor, out: Optional[torch.Tensor] = None, alloc_func=torch.empty
    ) -> torch.Tensor:
        rows = input.shape[1]
        if rows <= 1 or rows % 8 == 0:
            return super()._cuda_forward(input, out=out, alloc_func=alloc_func)

        # Align the token dimension to keep batched cuBLAS accumulation stable.
        tokens = input.transpose(0, 1)
        padded = torch.cat((tokens, tokens[:1].expand((-rows) % 8, -1)), dim=0)
        scores = super()._cuda_forward(padded.transpose(0, 1), alloc_func=alloc_func)
        if out is None:
            out = alloc_func((self.weight.shape[0], rows), dtype=input.dtype, device=input.device)
        out.copy_(scores[:, :rows])
        return out


class Qwen4MoePreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        hidden, vocab = network_config["hidden_size"], network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(hidden, vocab, "model.embed_tokens.weight", data_type)
        self.lm_head_weight_ = Qwen4MoeLMHeadWeight(
            hidden,
            vocab,
            "lm_head.weight",
            data_type,
            self.wte_weight_ if network_config.get("tie_word_embeddings", False) else None,
        )
        prefix = "model.hyper_connection_mixer"
        width, rank = hidden * network_config["hc_count"], network_config["hc_lowrank"]
        self.hc_mixer_norm = ParameterWeight(f"{prefix}.hc_norm.weight", data_type, (width,))
        self.hc_mixer_down = ParameterWeight(f"{prefix}.input_mix_weight_down.weight", data_type, (rank, width))
        self.hc_mixer_up = ParameterWeight(f"{prefix}.input_mix_weight_up.weight", data_type, (width, rank))

    def load_hf_weights(self, weights):
        normalize_text_weight_names(weights)
        super().load_hf_weights(weights)
