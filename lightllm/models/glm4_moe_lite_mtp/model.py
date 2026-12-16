from typing import List
from lightllm.models.deepseek_mtp.layer_infer.pre_layer_infer import Deepseek3MTPPreLayerInfer
from lightllm.models.glm4_moe_lite.model import Glm4MoeLiteTpPartModel
from lightllm.models.glm4_moe_lite_mtp.layer_weights.pre_and_post_layer_weight import (
    Glm4MoeLiteMTPPreAndPostLayerWeight,
)
from lightllm.models.glm4_moe_lite_mtp.layer_weights.transformer_layer_weight import (
    Glm4MoeLiteMTPTransformerLayerWeight,
)
from lightllm.common.basemodel import TpPartBaseModel
from lightllm.common.basemodel.basemodel import load_hf_weights
from lightllm.common.quantization import Quantcfg


class Glm4MoeLiteMTPModel(Glm4MoeLiteTpPartModel):
    # MTP draft model marker (consumed by the decode CUDA-graph / padding paths).
    is_mtp_draft_model = True

    pre_and_post_weight_class = Glm4MoeLiteMTPPreAndPostLayerWeight
    transformer_weight_class = Glm4MoeLiteMTPTransformerLayerWeight
    pre_layer_infer_class = Deepseek3MTPPreLayerInfer

    def __init__(self, kvargs: dict):
        self._pre_init(kvargs)
        super().__init__(kvargs)

    def _pre_init(self, kvargs: dict):
        self.main_model: TpPartBaseModel = kvargs.pop("main_model")
        self.mtp_previous_draft_models: List[TpPartBaseModel] = kvargs.pop("mtp_previous_draft_models")

    @classmethod
    def normalize_model_config(cls, model_config: dict[str, object]) -> dict[str, object]:
        config = super().normalize_model_config(model_config)
        # checkpoint 中 MTP 权重接在 main 层之后；重复规范化不能覆盖这个起点。
        config.setdefault("mtp_checkpoint_layer_start", config["num_hidden_layers"])
        count = config.get("num_nextn_predict_layers", 1)
        config.update(num_hidden_layers=count, n_layer=count)
        return config

    def _init_custom(self):
        # Skip the target's model-wide setup (e.g. the DeepEP group).
        return

    def _init_quant(self):
        # 量化配置按 checkpoint 层号查询，运行时仍只分配草稿层。
        config = dict(self.config, n_layer=self.config["mtp_checkpoint_layer_start"] + self.config["n_layer"])
        self.quant_cfg = Quantcfg(config, self.quant_type, self.quant_cfg_path, self.expert_dtype)

    def _init_weights(self, start_layer_index=None):
        assert start_layer_index is None

        mtp_layer_start = self.config["mtp_checkpoint_layer_start"]
        num_mtp_layers = self.config.get("num_nextn_predict_layers", 1)

        self.pre_post_weight = self.pre_and_post_weight_class(
            self.data_type, network_config=self.config, quant_cfg=self.quant_cfg
        )

        self.trans_layers_weight = [
            self.transformer_weight_class(
                i,
                self.data_type,
                network_config=self.config,
                quant_cfg=self.quant_cfg,
            )
            for i in range(mtp_layer_start, mtp_layer_start + num_mtp_layers)
        ]

        load_hf_weights(
            self.data_type,
            weight_dir=self.weight_dir_,
            pre_post_layer=self.pre_post_weight,
            transformer_layer_list=self.trans_layers_weight,
            weight_dict=self.weight_dict,
        )

        self.pre_post_weight.verify_load()
        [weight.verify_load() for weight in self.trans_layers_weight]

        self.pre_post_weight.wte_weight_ = self.main_model.pre_post_weight.wte_weight_
        self.pre_post_weight.lm_head_weight_ = self.main_model.pre_post_weight.lm_head_weight_

    def _init_infer_layer(self, start_layer_index=None):
        assert start_layer_index is None

        self.pre_infer = self.pre_layer_infer_class(network_config=self.config)
        self.post_infer = self.post_layer_infer_class(network_config=self.config)

        total_pre_layers_num = len(self.main_model.layers_infer)
        total_pre_layers_num += sum(
            [len(previous_model.layers_infer) for previous_model in self.mtp_previous_draft_models]
        )

        num_mtp_layers = self.config.get("num_nextn_predict_layers", 1)
        self.layers_infer = [
            self.transformer_layer_infer_class(i, network_config=self.config)
            for i in range(total_pre_layers_num, total_pre_layers_num + num_mtp_layers)
        ]

    def _init_some_value(self):
        super()._init_some_value()
        self.layers_num = self.config.get("num_nextn_predict_layers", 1)

    def autotune_layers(self):
        return self.config.get("num_nextn_predict_layers", 1)
