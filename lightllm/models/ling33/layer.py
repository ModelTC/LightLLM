from __future__ import annotations

import torch
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.attention.backend.backends.sparse_mla.ling import LingCSAConfig, LingCSAInputs, rotate_pairs
from lightllm.common.basemodel import TpPartBaseModel
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe import fused_experts
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import Glm5NextTransformerLayerInfer
from .weights import LingLayerWeight


class LingLayer(Glm5NextTransformerLayerInfer):
    def __init__(self, layer_num: int, network_config: dict):
        limit = network_config["expert_swiglu_limit_list"][layer_num] or float("inf")
        super().__init__(layer_num=layer_num, network_config=dict(network_config, swiglu_limit=limit))

    def attention_config(self, model: TpPartBaseModel) -> LayerAttentionConfig:
        if self.is_linear_attention_layer:
            return super().attention_config(model=model)
        c = self.network_config_
        cfg = LingCSAConfig(
            ratio=c["index_compress_ratio"],
            topk=c["index_topk"],
            latent=c["kv_lora_rank"],
            rope=c["qk_rope_head_dim"],
            scale=c["qk_head_dim"] ** -0.5,
            eps=c["index_k_norm_eps"],
        )
        return LayerAttentionConfig(prefill=cfg, decode=cfg)

    def context_attention_forward(
        self, input_embeddings: torch.Tensor, infer_state: InferStateInfo, layer_weight: LingLayerWeight
    ) -> torch.Tensor:
        if self.is_linear_attention_layer:
            return super().context_attention_forward(
                input_embeddings=input_embeddings, infer_state=infer_state, layer_weight=layer_weight
            )
        return self._csa(hidden=input_embeddings, infer_state=infer_state, w=layer_weight, phase="prefill")

    def token_attention_forward(
        self, input_embeddings: torch.Tensor, infer_state: InferStateInfo, layer_weight: LingLayerWeight
    ) -> torch.Tensor:
        if self.is_linear_attention_layer:
            return super().token_attention_forward(
                input_embeddings=input_embeddings, infer_state=infer_state, layer_weight=layer_weight
            )
        return self._csa(hidden=input_embeddings, infer_state=infer_state, w=layer_weight, phase="decode")

    def _moe_ffn_ep(self, input, infer_state, layer_weight, topk_weights, topk_ids):
        # A single TP group already holds identical inputs. Each rank owns whole
        # experts, so only their weighted contributions need to be all-reduced.
        experts = layer_weight.experts
        local_count = experts.local_n_routed_experts
        local_ids = topk_ids - self.tp_rank_ * local_count
        rows, slots = torch.where((local_ids >= 0) & (local_ids < local_count))
        partial = torch.zeros_like(input, dtype=torch.float32)
        if rows.numel():
            w13, w2 = experts.w13, experts.w2
            result = fused_experts(
                hidden_states=input.index_select(0, rows),
                inplace=True,
                w1=w13.weight,
                w2=w2.weight,
                topk_weights=topk_weights[rows, slots, None],
                topk_ids=local_ids[rows, slots, None],
                use_fp8_w8a8=w13.weight.dtype == torch.float8_e4m3fn,
                w1_scale=w13.weight_scale,
                w2_scale=w2.weight_scale,
                alpha=1.0,
                limit=self.swiglu_limit,
                clamp_up_add_one=False,
            )
            partial.index_add_(0, rows, result.float())
        routed = self._tpsp_reduce(input=partial.to(input.dtype), infer_state=infer_state)
        return routed + self._ffn_tp(input=input, infer_state=infer_state, layer_weight=layer_weight)

    def _kda_projections(
        self, hidden_states: torch.Tensor, infer_state: InferStateInfo, layer_weight: LingLayerWeight
    ) -> tuple[torch.Tensor, ...]:
        x = self._tpsp_allgather(input=hidden_states.view(-1, self.embed_dim_), infer_state=infer_state)
        projected = layer_weight.qkvfg.mm(input_tensor=x)
        dim = self.tp_linear_projection_size
        qkv, decay, output = projected.split((3 * dim, dim, dim), dim=-1)
        beta = layer_weight.beta.mm(input_tensor=x)
        return qkv, decay, beta, output

    def _csa(self, hidden: torch.Tensor, infer_state: InferStateInfo, w: LingLayerWeight, phase: str) -> torch.Tensor:
        x = self._tpsp_allgather(input=hidden.view(-1, self.embed_dim_), infer_state=infer_state)
        trig = infer_state.ling_trig
        rope = trig.shape[-1]
        qa = w.q_a.mm(input_tensor=x)
        qa = w.q_a_layernorm_(input=qa, eps=self.eps_, alloc_func=self.alloc_tensor)
        q = w.q_b_proj_.mm(input_tensor=qa)
        q = q.view(-1, self.tp_q_head_num_, self.qk_nope_head_dim + rope)
        qpass = w.k_b_proj_.bmm(input_tensor=q[..., :-rope].transpose(0, 1))
        qrot = rotate_pairs(x=q[..., -rope:], trig=trig[:, None])
        query = torch.cat((qpass.transpose(0, 1), qrot), dim=-1)
        kv = w.kv_a.mm(input_tensor=x)
        kv = kv[:, : self.kv_lora_rank + rope]
        latent = w.kv_a_layernorm_(input=kv[:, :-rope], eps=self.eps_, alloc_func=self.alloc_tensor)
        krot = rotate_pairs(x=kv[:, -rope:], trig=trig)
        raw = w.wk_proj_.mm(input_tensor=x)
        gate = w.index_kpool_compress_gate.mm(input_tensor=x)
        stored = torch.cat((latent, krot, raw, gate, trig), dim=-1)
        self._post_cache_kv(cache_kv=stored[:, None], infer_state=infer_state, layer_weight=w)
        index = w.wq_b_proj_.mm(input_tensor=qa)
        index = index.view(len(x), -1, raw.size(-1))
        irot = rotate_pairs(x=index[..., :rope], trig=trig[:, None])
        index_query = torch.cat((irot, index[..., rope:]), dim=-1)
        head_weights = w.weights_proj_.mm(input_tensor=x.float())
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role, state_type_filter="mla", logical_layer_id=self.layer_num_
        )
        cache = state.get_layer_view(logical_layer_id=self.layer_num_)
        inputs = LingCSAInputs(
            query=query,
            cache=cache,
            index_query=index_query,
            head_weights=head_weights,
            ape=w.index_kpool_compress_ape.weight,
            norm_weight=w.k_norm_.weight,
            norm_bias=w.k_norm_.bias,
        )
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase=phase,
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        context = self.alloc_tensor(
            shape=(len(x), self.tp_q_head_num_, self.kv_lora_rank), dtype=x.dtype, device=x.device
        )
        self._run_att_backend(backend=backend, infer_state=infer_state, att_inputs=inputs, out=context)
        values = w.v_b_proj_.bmm(input_tensor=context.transpose(0, 1))
        head_gate = w.head_gate.mm(input_tensor=x)
        result = values.transpose(0, 1) * head_gate.float().sigmoid().to(x.dtype)[:, :, None]
        output = w.o_weight_.mm(input_tensor=result.flatten(1))
        return self._tpsp_reduce(input=output, infer_state=infer_state)
