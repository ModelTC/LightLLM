import torch

from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from .layer_infer.pre_layer_infer import Qwen4MoeMTPPreLayerInfer
from .layer_weights.pre_and_post_layer_weight import Qwen4MoeMTPPreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import Qwen4MoeMTPTransformerLayerWeight


class Qwen4MoeMTPModel(Qwen4MoeTpPartModel):
    pre_and_post_weight_class = Qwen4MoeMTPPreAndPostLayerWeight
    transformer_weight_class = Qwen4MoeMTPTransformerLayerWeight
    pre_layer_infer_class = Qwen4MoeMTPPreLayerInfer
    is_mtp_draft_model = True

    def __init__(self, kvargs):
        self.main_model = kvargs.pop("main_model")
        self.mtp_previous_draft_models = kvargs.pop("mtp_previous_draft_models")
        super().__init__(kvargs)

    def _init_custom(self):
        # Skip the target's model-wide setup (e.g. the DeepEP group).
        return

    @classmethod
    def normalize_model_config(cls, model_config):
        config = super().normalize_model_config(model_config)
        config.update(
            full_attention_interval=1, num_hidden_layers=1, n_layer=1, ple_layer_ids=[], layer_types=["full_attention"]
        )
        return config

    def _verify_params(self):
        super()._verify_params()
        assert not self.mtp_previous_draft_models, "Qwen4-MoE MTP uses one recurrent predictor"
        for key in ("hidden_size", "hc_count", "vocab_size"):
            if self.config[key] != self.main_model.config[key]:
                raise ValueError(f"Qwen4 MTP {key} must match the target model")

    def _filter_hf_weight_keys(self, keys: list[str]) -> list[str]:
        """只加载预测头，保留目标模型共享的词嵌入和输出头。"""
        return [key for key in keys if key.startswith("mtp.")]

    def _init_weights(self):
        self.pre_post_weight = self.pre_and_post_weight_class(self.data_type, self.config)
        self.pre_post_weight.wte_weight_ = self.main_model.pre_post_weight.wte_weight_
        self.pre_post_weight.lm_head_weight_ = self.main_model.pre_post_weight.lm_head_weight_
        self.trans_layers_weight = [self.transformer_weight_class(0, self.data_type, self.config, self.quant_cfg)]

    def _init_infer_layer(self):
        super()._init_infer_layer(start_layer_index=len(self.main_model.layers_infer))

    def _gen_special_model_input(self, token_num):
        return {
            "mtp_draft_input_hiddens": torch.randn(
                token_num, self.config["hidden_size"] * self.config["hc_count"], dtype=self.data_type, device="cuda"
            )
        }
