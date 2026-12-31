# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from lightllm.common.attention.state.full_att import FullAttentionState

import torch
import triton

from lightllm.common.basemodel import TransformerLayerInferTpl
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.attention.backend.backends.kda import KDAAttInputs, NativeKDAAttConfig, ReplayKDAAttConfig
from lightllm.common.attention.backend.backends.sparse_mla.nope import (
    NopeSparseMLADecodeAttInputs,
    NopeSparseMLAAttConfig,
    NopeSparseMLAPrefillAttInputs,
)
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
    try_silu_and_mul_quant_fp8_float_scale,
)
from lightllm.common.quantization.deepgemm import DeepGEMMFP8w8a8B128QuantizationMethod
from lightllm.common.basemodel.triton_kernel.fused_moe.topk_select import select_experts
from lightllm.common.basemodel.triton_kernel.mhc import (
    hc_contract,
    hc_post,
    hc_pre_norm,
)
from lightllm.common.triton_utils.autotuner import Autotuner
from lightllm.models.glm5_next.indexer import Glm5NextNsaInfer
from lightllm.platform import get_device
from lightllm.utils.config_utils import get_running_max_req_size_per_dp
from lightllm.utils.dist_utils import get_current_device_id
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.common.basemodel.prefill_cuda_graph import eager_on_prefill_graph


class Glm5NextTransformerLayerInfer(TransformerLayerInferTpl):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.eps_ = network_config["rms_norm_eps"]
        self.embed_dim_ = network_config["hidden_size"]
        self.num_hidden_layers = network_config["num_hidden_layers"]
        self.autotune_layer_num = network_config.get("autotune_layer_num", self.num_hidden_layers)
        self.is_linear_attention_layer = (
            layer_num < self.num_hidden_layers and network_config["layer_types"][layer_num] == "linear_attention"
        )
        self.use_mhc = network_config.get("mhc", True)
        self.mhc_streams = network_config.get("hc_mult", 4)
        self.hc_eps = network_config.get("hc_eps", 1e-6)
        self.hc_sinkhorn_iters = network_config.get("hc_sinkhorn_iters", 20)
        self.swiglu_limit = network_config["swiglu_limit"]
        self.enable_ep_moe = get_env_start_args().enable_ep_moe
        self.is_moe = (
            network_config["n_routed_experts"] is not None
            and layer_num >= network_config["first_k_dense_replace"]
            and layer_num % network_config.get("moe_layer_freq", 1) == 0
        )
        self.n_shared_experts = network_config["n_shared_experts"]
        self.num_experts_per_tok = network_config["num_experts_per_tok"]
        self.norm_topk_prob = network_config["norm_topk_prob"]
        self.n_group = network_config["n_group"]
        self.topk_group = network_config["topk_group"]
        linear = network_config["linear_attn_config"]
        self.linear_num_heads = linear["num_heads"]
        self.linear_head_dim = linear["head_dim"]
        self.tp_linear_num_heads = self.linear_num_heads // self.tp_world_size_
        self.tp_linear_projection_size = self.tp_linear_num_heads * self.linear_head_dim
        if not self.is_linear_attention_layer:
            self.tp_q_head_num_ = network_config["num_attention_heads"] // self.tp_world_size_
            self.qk_nope_head_dim = network_config["qk_nope_head_dim"]
            self.q_lora_rank = network_config["q_lora_rank"]
            self.kv_lora_rank = network_config["kv_lora_rank"]
            self.v_head_dim = network_config["v_head_dim"]
            self.softmax_scale = self.qk_nope_head_dim ** -0.5
            self.indexer = Glm5NextNsaInfer(
                layer_idx=self.layer_num_,
                network_config=self.network_config_,
                tp_world_size=self.tp_world_size_,
            )
            self._ensure_fp8_sparse_prefill_workspaces()

    def attention_config(self, model) -> LayerAttentionConfig:
        if self.is_linear_attention_layer:
            linear = self.network_config_["linear_attn_config"]
            assert linear["num_heads"] % self.tp_world_size_ == 0
            args = model.args
            config_cls = ReplayKDAAttConfig if args.ssm_state_mode == "replay" else NativeKDAAttConfig
            config = config_cls(
                num_heads=self.tp_linear_num_heads,
                head_dim=self.linear_head_dim,
                conv_kernel_size=linear["short_conv_kernel_size"],
                gate_lower_bound=linear.get("gate_lower_bound", -5.0),
                dtype=model.data_type,
                state_draft_capacity=args.mtp_step,
                ssm_dtype=getattr(torch, args.linear_att_ssm_data_type),
            )
            return LayerAttentionConfig(prefill=config, decode=config)
        # NoPE sparse MLA: absorbed queries attend to the indexer's selected latent slots, which it
        # restricts to visible keys.
        config = NopeSparseMLAAttConfig(
            num_heads=self.tp_q_head_num_,
            kv_lora_rank=self.kv_lora_rank,
            softmax_scale=self.softmax_scale,
            dtype=model.data_type,
            kv_cache_format="fp8_group64_e8m0" if model.args.llm_kv_type == "fp8kv_dsa" else "bf16",
            topk=self.network_config_["index_topk"],
            kpool=self.network_config_["index_kpool"],
        )
        return LayerAttentionConfig(config, config)

    def _att_norm(self, input, infer_state, layer_weight):
        return layer_weight.att_norm_weight_(input=input, eps=self.eps_, alloc_func=self.alloc_tensor)

    def _ffn_norm(self, input, infer_state, layer_weight):
        return layer_weight.ffn_norm_weight_(input=input, eps=self.eps_, alloc_func=self.alloc_tensor)

    def _ffn(self, input, infer_state, layer_weight):
        input = self._tpsp_allgather(input=input.view(-1, self.embed_dim_), infer_state=infer_state)
        if self.is_moe:
            topk_weights, topk_ids = self._select_experts(input, layer_weight)
            if self.enable_ep_moe:
                # DeepEP combine already includes all routed experts.
                return self._moe_ffn_ep(input, infer_state, layer_weight, topk_weights, topk_ids)
            output = self._moe_ffn_tp(input, infer_state, layer_weight, topk_weights, topk_ids)
        else:
            output = self._ffn_tp(input, infer_state, layer_weight)
        return self._tpsp_reduce(input=output, infer_state=infer_state)

    def _ffn_tp(self, input, infer_state, layer_weight):
        """Dense/shared GLM FFN with the checkpoint's clamp semantics."""

        input = input.view(-1, self.embed_dim_)
        up_gate_out = layer_weight.gate_up_proj.mm(input)
        quant_method = layer_weight.down_proj.quant_method
        if (
            getattr(quant_method, "use_ue8m0_scales", False)
            and not getattr(quant_method, "use_packed_ue8m0", False)
            and up_gate_out.dtype == torch.bfloat16
        ):
            activated, scale = silu_and_mul_quant_fp8(
                input=up_gate_out,
                group_size=quant_method.block_size,
                dtype=layer_weight.down_proj.mm_param.weight.dtype,
                limit=self.swiglu_limit,
                alpha=1.0,
                alloc_func=self.alloc_tensor,
            )
            activated.scale = scale
            del up_gate_out
            out = self.alloc_tensor(shape=(input.size(0), self.embed_dim_), dtype=input.dtype)
            return layer_weight.down_proj.mm(input_tensor=activated, out=out)
        if (
            isinstance(quant_method, DeepGEMMFP8w8a8B128QuantizationMethod)
            and not quant_method.use_ue8m0_scales
            and not quant_method.use_packed_ue8m0
            and (
                fused := try_silu_and_mul_quant_fp8_float_scale(
                    input=up_gate_out,
                    group_size=quant_method.block_size,
                    dtype=layer_weight.down_proj.mm_param.weight.dtype,
                    limit=self.swiglu_limit,
                    alpha=1.0,
                    alloc_func=self.alloc_tensor,
                )
            )
            is not None
        ):
            activated, scale = fused
            activated.scale = scale
            del up_gate_out, fused
            out = self.alloc_tensor(shape=(input.size(0), self.embed_dim_), dtype=input.dtype)
            return layer_weight.down_proj.mm(input_tensor=activated, out=out)
        ffn1_out = self.alloc_tensor((input.size(0), up_gate_out.size(1) // 2), input.dtype)
        silu_and_mul_fwd(
            up_gate_out,
            ffn1_out,
            limit=self.swiglu_limit,
            alpha=1.0,
            clamp_up_add_one=False,
        )
        return layer_weight.down_proj.mm(ffn1_out)

    def _select_experts(self, input, layer_weight):
        experts = layer_weight.experts
        gate = layer_weight.moe_gate
        logits = self.alloc_tensor((input.shape[0], gate.out_dims[0]), torch.float32, device=input.device)
        router_logits = gate.mm(input.to(gate.data_type_), out=logits)
        topk_weights, topk_ids = select_experts(
            hidden_states=input,
            router_logits=router_logits,
            correction_bias=experts.e_score_correction_bias,
            top_k=self.num_experts_per_tok,
            renormalize=self.norm_topk_prob,
            use_grouped_topk=self.n_group,
            topk_group=self.topk_group,
            num_expert_group=self.n_group,
            scoring_func=experts.scoring_func,
        )
        if experts.routed_scaling_factor != 1.0:
            topk_weights.mul_(experts.routed_scaling_factor)
        return topk_weights, topk_ids

    def _moe_ffn_tp(self, input, infer_state, layer_weight, topk_weights, topk_ids):
        shared_output = None
        if self.n_shared_experts is not None and layer_weight.num_fused_shared_experts == 0:
            # TP routed kernels overwrite input, so run the shared expert first.
            shared_output = self._ffn_tp(input, infer_state, layer_weight)
        output = layer_weight.experts.experts_with_topk(
            input_tensor=input,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        if shared_output is not None:
            output.add_(shared_output)
        return output

    def _moe_ffn_ep(self, input, infer_state, layer_weight, topk_weights, topk_ids):
        shared_expert_func = None
        if self.n_shared_experts is not None:
            # 显式接收激活张量且不捕获 infer_state，避免 prefill CUDA graph 断图时闭包钉死图内存池显存。
            shared_expert_func = lambda x: self._ffn_tp(x, None, layer_weight)
        return layer_weight.experts.experts_with_topk(
            input_tensor=input,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
            shared_expert_func=shared_expert_func,
        )

    def _project_sparse_qkv_a(self, input, infer_state, layer_weight):
        if self.is_linear_attention_layer:
            raise AssertionError("KDA projections use _kda_projections")

        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)

        q, cache_kv = layer_weight.qkv_a_proj_with_mqa_.mm(input).split([self.q_lora_rank, self.kv_lora_rank], dim=-1)
        return input, q, cache_kv

    def _normalize_sparse_kv(self, cache_kv, layer_weight):
        cache_kv = cache_kv.view(-1, 1, self.kv_lora_rank)
        rmsnorm_forward(
            cache_kv[:, :, : self.kv_lora_rank],
            weight=layer_weight.kv_a_layernorm_.weight,
            eps=self.eps_,
            out=cache_kv[:, :, : self.kv_lora_rank],
        )
        return cache_kv

    def _get_qkv(self, input, infer_state, layer_weight):
        input, q, cache_kv = self._project_sparse_qkv_a(input, infer_state, layer_weight)
        q = rmsnorm_forward(q, weight=layer_weight.q_a_layernorm_.weight, eps=self.eps_)
        infer_state.get_topk_indices_params = {"hidden_states": input, "q_lora": q}
        q = layer_weight.q_b_proj_.mm(q).view(-1, self.tp_q_head_num_, self.qk_nope_head_dim)
        return q, self._normalize_sparse_kv(cache_kv, layer_weight)

    def _context_attention_kernel(self, q, kv, infer_state, layer_weight, out=None):
        q_nope = self.alloc_tensor((q.shape[0], self.tp_q_head_num_, self.kv_lora_rank), dtype=q.dtype, device=q.device)
        # Write [tokens, heads, latent] directly for sparse prefill attention.
        layer_weight.k_b_proj_.bmm(q.transpose(0, 1), out=q_nope.transpose(0, 1))
        topk_params = infer_state.get_topk_indices_params
        del infer_state.get_topk_indices_params
        if out is None:
            out = self.alloc_tensor(
                (q.shape[0], self.tp_q_head_num_, self.kv_lora_rank),
                dtype=q.dtype,
                device=q.device,
            )
        self._sparse_mla_prefill(
            q=q_nope,
            kv=kv,
            hidden_states=topk_params["hidden_states"],
            q_lora=topk_params["q_lora"],
            infer_state=infer_state,
            layer_weight=layer_weight,
            out=out,
        )
        return out

    @eager_on_prefill_graph
    def _sparse_mla_prefill(
        self,
        q: torch.Tensor,
        kv: Any,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        infer_state: Any,
        layer_weight: Any,
        out: torch.Tensor,
    ) -> None:
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase="prefill",
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        topk_cache_indices, topk_token_positions = self.indexer._get_indices(
            hidden_states=hidden_states,
            q_lora=q_lora,
            infer_state=infer_state,
            layer_weight=layer_weight,
            nsa_metadata=infer_state.att_metadata[backend.att_config].query_rows,
        )
        kv_state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        inputs = NopeSparseMLAPrefillAttInputs(
            q=q,
            kv_cache=kv_state.get_layer_view(logical_layer_id=self.layer_num_).kv,
            topk_cache_indices=topk_cache_indices,
            topk_token_positions=topk_token_positions,
            current_kv=kv,
            fp8_workspace=self.get_fp8_sparse_prefill_workspace(microbatch_index=infer_state.microbatch_index),
        )
        backend.forward(
            infer_state=infer_state,
            att_metadata=infer_state.att_metadata[backend.att_config],
            att_inputs=inputs,
            out=out,
        )

    def _token_attention_kernel(self, q, infer_state, layer_weight, out=None):
        if self.is_linear_attention_layer:
            raise AssertionError("KDA uses its dedicated backend")
        q_nope = layer_weight.k_b_proj_.bmm(q.transpose(0, 1)).transpose(0, 1)
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase="decode",
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        topk_cache_indices, _ = self.indexer._get_indices(
            hidden_states=infer_state.get_topk_indices_params["hidden_states"],
            q_lora=infer_state.get_topk_indices_params["q_lora"],
            infer_state=infer_state,
            layer_weight=layer_weight,
        )
        del infer_state.get_topk_indices_params
        kv_state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        inputs = NopeSparseMLADecodeAttInputs(
            q_nope=q_nope,
            kv_cache=kv_state.get_layer_view(logical_layer_id=self.layer_num_).kv,
            topk_cache_indices=topk_cache_indices,
        )
        return backend.forward(
            infer_state,
            infer_state.att_metadata[backend.att_config],
            inputs,
            out=torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device),
        )

    def _get_o(self, input, infer_state, layer_weight):
        values = self.alloc_tensor(
            (input.shape[0], self.tp_q_head_num_, self.v_head_dim), dtype=input.dtype, device=input.device
        )
        # Token-major output lets prefill and decode flatten the heads without copying.
        layer_weight.v_b_proj_.bmm(input.transpose(0, 1), out=values.transpose(0, 1))
        output = layer_weight.o_weight_.mm(values.view(-1, self.tp_q_head_num_ * self.v_head_dim))
        return self._tpsp_reduce(input=output, infer_state=infer_state)

    def _kda_projections(self, hidden_states, infer_state, layer_weight):
        # Gather sequence-sharded tokens for each rank's KDA heads;
        # _kda_post reduces the output back to the sequence shard.
        hidden_states = hidden_states.view(-1, self.embed_dim_)
        hidden_states = self._tpsp_allgather(input=hidden_states, infer_state=infer_state)
        qkv_gate_proj = layer_weight.linear_qkvbfg_a_proj.mm(hidden_states)
        qkv_dim = 3 * self.tp_linear_projection_size
        qkv, beta_logits, decay_gate_hidden, output_gate_hidden = qkv_gate_proj.split(
            [
                qkv_dim,
                self.tp_linear_num_heads,
                self.linear_head_dim,
                self.linear_head_dim,
            ],
            dim=-1,
        )
        raw_decay_gate, raw_output_gate = layer_weight.project_kda_fg_b(decay_gate_hidden, output_gate_hidden)
        return qkv, raw_decay_gate, beta_logits, raw_output_gate

    def _kda_att_inputs(self, mixed_qkv, raw_gate, raw_beta, infer_state, layer_weight) -> KDAAttInputs:
        """Gather the layer's KDA operands, parameters and recurrent state views."""
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role, state_type_filter="kda", logical_layer_id=self.layer_num_
        )
        conv_states, ssm_states = state.get_layer_view(logical_layer_id=self.layer_num_)
        return KDAAttInputs(
            mixed_qkv=mixed_qkv,
            raw_gate=raw_gate,
            raw_beta=raw_beta,
            conv_weight=layer_weight.get_merged_kda_conv_weight(),
            A_log=layer_weight.linear_A_log.weight,
            dt_bias=layer_weight.linear_dt_bias.weight,
            conv_states=conv_states,
            ssm_states=ssm_states,
            replay_state=state,
            logical_layer_id=self.layer_num_,
        )

    def _kda_attention(self, inputs: KDAAttInputs, infer_state, prefill: bool, out=None) -> torch.Tensor:
        x = inputs.mixed_qkv
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role,
            "prefill" if prefill else "decode",
            self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        if out is None:
            out = self.alloc_tensor(
                (x.shape[0], self.tp_linear_num_heads, self.linear_head_dim), dtype=x.dtype, device=x.device
            )
        self._run_att_backend(
            backend=backend,
            infer_state=infer_state,
            att_inputs=inputs,
            out=out,
        )
        return out

    def _kda_post(self, core_output, raw_output_gate, infer_state, layer_weight):
        tokens = raw_output_gate.shape[0]
        core_output = core_output.view(-1, self.linear_head_dim)
        raw_output_gate = raw_output_gate.view(tokens, self.tp_linear_num_heads, self.linear_head_dim)
        output = layer_weight.linear_o_norm(
            input=core_output,
            gate_value=raw_output_gate,
            eps=self.eps_,
            alloc_func=self.alloc_tensor,
        )
        output = layer_weight.linear_o_proj.mm(output.view(tokens, -1))
        return self._tpsp_reduce(input=output, infer_state=infer_state)

    def context_attention_forward(self, input_embeddings, infer_state, layer_weight):
        if not self.is_linear_attention_layer:
            return super().context_attention_forward(input_embeddings, infer_state, layer_weight)
        qkv, raw_decay_gate, beta_logits, raw_output_gate = self._kda_projections(
            input_embeddings, infer_state, layer_weight
        )
        inputs = self._kda_att_inputs(qkv, raw_decay_gate, beta_logits, infer_state, layer_weight)
        core_output = self._kda_attention(inputs, infer_state, prefill=True)
        return self._kda_post(core_output, raw_output_gate, infer_state, layer_weight)

    def token_attention_forward(self, input_embeddings, infer_state, layer_weight):
        if not self.is_linear_attention_layer:
            return super().token_attention_forward(input_embeddings, infer_state, layer_weight)
        qkv, raw_decay_gate, beta_logits, raw_output_gate = self._kda_projections(
            input_embeddings, infer_state, layer_weight
        )
        inputs = self._kda_att_inputs(qkv, raw_decay_gate, beta_logits, infer_state, layer_weight)
        core_output = self._kda_attention(inputs, infer_state, prefill=False)
        return self._kda_post(core_output, raw_output_gate, infer_state, layer_weight)

    def _hc_pre(self, streams, layer_weight, prefix, norm_weight):
        return hc_pre_norm(
            x=streams,
            fn=getattr(layer_weight, f"hc_{prefix}_fn").weight,
            scale=getattr(layer_weight, f"hc_{prefix}_scale").weight,
            base=getattr(layer_weight, f"hc_{prefix}_base").weight,
            norm_weight=norm_weight.weight,
            streams=self.mhc_streams,
            rms_eps=self.eps_,
            norm_eps=self.eps_,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.hc_sinkhorn_iters,
        )

    def _forward_mhc(self, input_embeddings, infer_state, layer_weight, *, prefill):
        streams = input_embeddings

        layer_input, residual_mix, post_mix = self._hc_pre(streams, layer_weight, "attn", layer_weight.att_norm_weight_)
        if prefill:
            layer_output = self.context_attention_forward(layer_input, infer_state, layer_weight)
        else:
            layer_output = self.token_attention_forward(layer_input, infer_state, layer_weight)
        streams = hc_post(layer_output, streams, residual_mix, post_mix, self.mhc_streams)

        layer_input, residual_mix, post_mix = self._hc_pre(streams, layer_weight, "ffn", layer_weight.ffn_norm_weight_)
        layer_output = self._ffn(layer_input, infer_state, layer_weight)
        streams = hc_post(layer_output, streams, residual_mix, post_mix, self.mhc_streams)
        # Only prefill autotuning truncates the model. Decode autotuning still
        # executes every layer and must keep all residual streams until the end.
        is_autotune_last_layer = (
            prefill and Autotuner.is_autotune_warmup() and self.layer_num_ == self.autotune_layer_num - 1
        )
        if self.layer_num_ == self.num_hidden_layers - 1 or is_autotune_last_layer:
            return hc_contract(streams, self.mhc_streams)
        return streams

    def context_forward(self, input_embeddings, infer_state, layer_weight):
        if not self.use_mhc:
            return super().context_forward(input_embeddings, infer_state, layer_weight)
        return self._forward_mhc(input_embeddings, infer_state, layer_weight, prefill=True)

    def token_forward(self, input_embeddings, infer_state, layer_weight):
        if not self.use_mhc:
            return super().token_forward(input_embeddings, infer_state, layer_weight)
        return self._forward_mhc(input_embeddings, infer_state, layer_weight, prefill=False)

    def get_fp8_sparse_prefill_workspace(self, microbatch_index: int) -> dict[str, torch.Tensor] | None:
        """这一路 microbatch 的 FP8 prefill gather buffer。bf16 没有这块 buffer。"""
        if not hasattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces"):
            return None
        return Glm5NextTransformerLayerInfer.fp8_sparse_prefill_workspaces[microbatch_index]

    def _ensure_fp8_sparse_prefill_workspaces(self) -> None:
        """FP8 sparse prefill gathers keys into one buffer shared by every sparse layer."""
        if hasattr(Glm5NextTransformerLayerInfer, "fp8_sparse_prefill_workspaces"):
            return
        args = get_env_start_args()
        if args.llm_kv_type != "fp8kv_dsa" or not args.batch_max_tokens:
            return
        q_token_capacity = args.batch_max_tokens
        # 每个 microbatch 的 BF16 gather buffer 最多 2 GiB（2097152 × 512 × 2 字节）。
        # 页表宽度与 router 写入模型的 max_seq_length 相同。
        request_len = args.max_req_total_len + 3 * args.mtp_step + 16
        kv_token_capacity = min(2097152, get_running_max_req_size_per_dp(args) * request_len + q_token_capacity)
        if args.run_mode == "decode":
            kv_token_capacity = min(kv_token_capacity, q_token_capacity)
        topk_size = triton.cdiv(int(self.network_config_["index_topk"]) + 3, 128) * 128
        device: torch.device = get_device(device=get_current_device_id())
        cu_seqlens_q = torch.arange(q_token_capacity + 1, dtype=torch.int32, device=device)
        Glm5NextTransformerLayerInfer.fp8_sparse_prefill_workspaces = [
            {
                "gathered_kv": torch.empty((kv_token_capacity, 1, 512), dtype=torch.bfloat16, device=device),
                "chunk_topk_indices": torch.empty((q_token_capacity, topk_size), dtype=torch.int32, device=device),
                "chunk_cache_seqlens": torch.empty((q_token_capacity,), dtype=torch.int32, device=device),
                "cu_seqlens_q": cu_seqlens_q,
            }
            for _region in range(1 + int(args.enable_prefill_microbatch_overlap))
        ]
