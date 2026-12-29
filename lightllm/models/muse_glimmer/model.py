import torch
from torch import Tensor

from lightllm.common.attention.backend.backends.gqa import gqa_att_config, gqa_has_q_scale
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.basemodel import PreAndPostLayerWeight, TpPartBaseModel
from lightllm.common.basemodel.layer_weights.meta_weights import (
    EmbeddingWeight,
    LMHeadWeight,
    RMSNormWeight,
    ROWMMWeight,
)
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.models.llama.layer_weights.transformer_layer_weight import LlamaTransformerLayerWeight
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer


def rms(x: Tensor, eps: float, offset: Tensor | None = None) -> Tensor:
    value = x.float()
    value = value * (value.square().mean(dim=-1, keepdim=True) + eps).pow(-0.5)
    if offset is not None:
        value = value * (1 + offset.float())
    return value.to(dtype=x.dtype)


class MuseEmbeddingWeights(PreAndPostLayerWeight):
    def __init__(self, data_type: torch.dtype, network_config: dict):
        super().__init__(data_type=data_type, network_config=network_config)
        dim, vocab = network_config["hidden_size"], network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=dim, vocab_size=vocab, weight_name="model.language_model.embed_tokens.weight", data_type=data_type
        )
        self.lm_head_weight_ = LMHeadWeight(
            dim=dim, vocab_size=vocab, weight_name="lm_head.weight", data_type=data_type, embedding_weight=None
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=dim, weight_name="model.language_model.norm.weight", data_type=data_type
        )


class MuseLayerWeights(LlamaTransformerLayerWeight):
    def _init_qkv(self):
        self.prefix = f"model.language_model.layers.{self.layer_num_}"
        super()._init_qkv()
        self.att_gate = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.q_head_num_ * self.head_dim],
            weight_names=f"{self.prefix}.self_attn.gate_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("q_proj"),
        )

    def _init_norm(self):
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            weight = RMSNormWeight(
                dim=self.n_embed, weight_name=f"{self.prefix}.{name}.weight", data_type=self.data_type_
            )
            setattr(self, name, weight)


class MusePreLayer(LlamaMultimodalPreLayerInfer):
    def context_forward(self, input_ids: Tensor, infer_state: LlamaInferStateInfo, layer_weight: MuseEmbeddingWeights):
        x = super().context_forward(input_ids=input_ids, infer_state=infer_state, layer_weight=layer_weight)
        text = rms(x=x, eps=self.network_config_["rms_norm_eps"])
        # 图像投影已在视觉服务端完成，只有词表内的文本嵌入需要归一化。
        return torch.where((input_ids < self.network_config_["vocab_size"]).view(-1, 1), text, x)

    def token_forward(self, input_ids: Tensor, infer_state: LlamaInferStateInfo, layer_weight: MuseEmbeddingWeights):
        x = super().token_forward(input_ids=input_ids, infer_state=infer_state, layer_weight=layer_weight)
        return rms(x=x, eps=self.network_config_["rms_norm_eps"])


class MuseLayer(LlamaTransformerLayerInfer):
    def attention_config(self, model: TpPartBaseModel) -> LayerAttentionConfig:
        args = model.args
        local = self.network_config_["layer_types"][self.layer_num_] == "sliding_attention"
        cfg = gqa_att_config(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            llm_kv_type=args.llm_kv_type,
            kv_quant_group_size=args.llm_kv_quant_group_size,
            has_q_scale=gqa_has_q_scale(
                llm_kv_type=args.llm_kv_type, calibration_config_path=args.kv_quant_calibration_config_path
            ),
            sliding_window=(self.network_config_["sliding_window"] - 1, 0) if local else (-1, -1),
        )
        return LayerAttentionConfig(prefill=cfg, decode=cfg)

    def context_forward(self, input_embdings: Tensor, infer_state: LlamaInferStateInfo, layer_weight: MuseLayerWeights):
        x = input_embdings
        hidden = rms(x=x, eps=self.eps_, offset=layer_weight.input_layernorm.weight)
        hidden = self._tpsp_allgather(input=hidden, infer_state=infer_state)
        q = layer_weight.q_proj.mm(input_tensor=hidden)
        q = rms(x=q.view(-1, self.tp_q_head_num_, self.head_dim_), eps=self.eps_)
        q.mul_(self.network_config_["qk_scale_factor"])
        kv = layer_weight.kv_proj.mm(input_tensor=hidden)
        kv = kv.view(-1, 2 * self.tp_k_head_num_, self.head_dim_)
        k = kv[:, : self.tp_k_head_num_]
        k.copy_(rms(x=k, eps=self.eps_))
        if self.network_config_["layer_rope_theta"][self.layer_num_]:
            self.rope(infer_state.position_ids, q, k)
        self._post_cache_kv(cache_kv=kv, infer_state=infer_state, layer_weight=layer_weight)
        out = self._gqa_attention(
            phase="prefill" if infer_state.is_prefill else "decode",
            q=q,
            infer_state=infer_state,
            layer_weight=layer_weight,
        )
        gate = layer_weight.att_gate.mm(input_tensor=hidden)
        out = out.view_as(gate) * gate.sigmoid()
        out = self._get_o(input=out, infer_state=infer_state, layer_weight=layer_weight)
        post_eps = self.network_config_["post_norm_eps"]
        x.add_(rms(x=out, eps=post_eps, offset=layer_weight.post_attention_layernorm.weight))
        hidden = rms(x=x, eps=self.eps_, offset=layer_weight.pre_feedforward_layernorm.weight)
        out = self._ffn(input=hidden, infer_state=infer_state, layer_weight=layer_weight)
        x.add_(rms(x=out, eps=post_eps, offset=layer_weight.post_feedforward_layernorm.weight))
        return x

    token_forward = context_forward


class MusePostLayer(LlamaPostLayerInfer):
    def _project_local_logits(
        self, hidden: Tensor, token_num: int, layer_weight: MuseEmbeddingWeights, infer_state: LlamaInferStateInfo
    ) -> Tensor:
        logits = super()._project_local_logits(
            hidden=hidden, token_num=token_num, layer_weight=layer_weight, infer_state=infer_state
        )
        cap = self.network_config_["final_logit_softcapping"]
        return logits.mul_(self.network_config_["output_multiplier"]).div_(cap).tanh_().mul_(cap)


class MuseGlimmerModel(LlamaTpPartModel):
    pre_and_post_weight_class = MuseEmbeddingWeights
    transformer_weight_class = MuseLayerWeights
    pre_layer_infer_class = MusePreLayer
    transformer_layer_infer_class = MuseLayer
    post_layer_infer_class = MusePostLayer

    def _filter_hf_weight_keys(self, keys: list[str]) -> list[str]:
        return [key for key in keys if key.startswith(("model.language_model.", "lm_head."))]
