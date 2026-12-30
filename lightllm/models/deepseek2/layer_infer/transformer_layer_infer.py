from lightllm.common.attention.state.full_att import FullAttentionState
import torch
from lightllm.models.deepseek2.layer_weights.transformer_layer_weight import Deepseek2TransformerLayerWeight
from lightllm.common.attention.backend.backends.mla import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
    MLAPrefillAttConfig,
    MLAPrefillAttInputs,
    NVFP4MLAAttConfig,
    NVFP4MLAPrefillAttInputs,
    mla_prefill_uses_absorbed_query,
)
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.models.deepseek2.triton_kernel.sample_kv import sample_kv
from lightllm.common.rope import RopeConfig, get_rope
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.models.deepseek2.infer_struct import Deepseek2InferStateInfo
from lightllm.common.basemodel.prefill_cuda_graph import eager_on_prefill_graph
from functools import partial
from lightllm.utils import envs_utils
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class Deepseek2TransformerLayerInfer(LlamaTransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        self.tp_k_head_num_ = 1
        self.tp_v_head_num_ = 1
        self.qk_nope_head_dim = network_config["qk_nope_head_dim"]
        self.qk_rope_head_dim = network_config["qk_rope_head_dim"]
        self.v_head_dim = network_config["v_head_dim"]
        self.q_lora_rank = network_config["q_lora_rank"]
        self.kv_lora_rank = network_config["kv_lora_rank"]

        self.n_routed_experts = network_config["n_routed_experts"]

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

        super().__init__(layer_num, network_config)
        self.num_heads = network_config["num_attention_heads"]
        self.num_kv_heads = network_config["num_key_value_heads"]

        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.softmax_scale = qk_head_dim ** -0.5 * self.rope.config.softmax_scale_factor

    def init_rope(self):
        rope_config = RopeConfig.from_hf_config(
            self.network_config_,
            head_dim=self.qk_rope_head_dim,
            max_position=self.network_config_["max_seq_length"],
            is_neox_style=False,
        )
        self.rope = get_rope(rope_config, dtype=envs_utils.get_llm_data_type())

    def attention_config(self, model) -> LayerAttentionConfig:
        if mla_prefill_uses_absorbed_query(llm_kv_type=model.args.llm_kv_type):
            config = NVFP4MLAAttConfig(
                kv_lora_rank=self.kv_lora_rank,
                num_heads=self.tp_q_head_num_,
                qk_rope_head_dim=self.qk_rope_head_dim,
                softmax_scale=self.softmax_scale,
                dtype=model.data_type,
            )
            return LayerAttentionConfig(prefill=config, decode=config)
        # Prefill attends over keys and values expanded from the latent cache; decode over the
        # latent cache with absorbed queries.
        common = dict(
            num_heads=self.tp_q_head_num_,
            qk_rope_head_dim=self.qk_rope_head_dim,
            softmax_scale=self.softmax_scale,
            dtype=model.data_type,
        )
        return LayerAttentionConfig(
            MLAPrefillAttConfig(qk_nope_head_dim=self.qk_nope_head_dim, v_head_dim=self.v_head_dim, **common),
            MLADecodeAttConfig(kv_lora_rank=self.kv_lora_rank, **common),
        )

    def _bind_func(self):
        super()._bind_func()
        self._bind_ffn()
        self._use_absorbed_prefill = mla_prefill_uses_absorbed_query(llm_kv_type=get_env_start_args().llm_kv_type)
        return

    def _bind_ffn(self):
        if self.is_moe:
            enable_ep_moe = get_env_start_args().enable_ep_moe
            if enable_ep_moe:
                self._ffn = self._ffn_ep_impl
            else:
                self._ffn = self._ffn_tp_impl
        else:
            self._ffn = partial(LlamaTransformerLayerInfer._ffn, self)

    def _context_attention_kernel(
        self,
        q: torch.Tensor,
        kv,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek2TransformerLayerWeight,
        out=None,
    ) -> torch.Tensor:
        if self._use_absorbed_prefill:
            return self._context_attention_kernel_nvfp4(
                q=q,
                kv=kv,
                infer_state=infer_state,
                layer_weight=layer_weight,
                out=out,
            )
        if out is None:
            out = self.alloc_tensor((q.shape[0], q.shape[1], self.v_head_dim), dtype=q.dtype, device=q.device)
        self._mla_prefill_kernel(
            q=q,
            infer_state=infer_state,
            layer_weight=layer_weight,
            out=out,
        )
        return out

    def _context_attention_kernel_nvfp4(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek2TransformerLayerWeight,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_nope, q_rope = torch.split(
            tensor=q,
            split_size_or_sections=[self.qk_nope_head_dim, self.qk_rope_head_dim],
            dim=-1,
        )
        q_nope = layer_weight.k_b_proj_.bmm(input_tensor=q_nope.transpose(0, 1)).transpose(0, 1)
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase="prefill",
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        output = self.alloc_tensor(shape=q_nope.shape, dtype=q_nope.dtype, device=q_nope.device) if out is None else out
        self._run_att_backend(
            backend=backend,
            infer_state=infer_state,
            att_inputs=NVFP4MLAPrefillAttInputs(
                q_nope=q_nope,
                q_rope=q_rope,
                kv_cache=state.get_layer_view(logical_layer_id=self.layer_num_),
                current_kv=kv,
            ),
            out=output,
        )
        return output

    @eager_on_prefill_graph
    def _mla_prefill_kernel(
        self,
        q: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek2TransformerLayerWeight,
        out: torch.Tensor,
    ) -> None:
        k_nope, k_rope, v = self._decompress_kv(
            infer_state=infer_state,
            layer_weight=layer_weight,
        )
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role, "prefill", self.layer_num_, microbatch_index=infer_state.microbatch_index
        )
        backend.forward(
            infer_state=infer_state,
            att_metadata=infer_state.att_metadata[backend.att_config],
            att_inputs=MLAPrefillAttInputs(q=q, k_nope=k_nope, k_rope=k_rope, v=v),
            out=out,
            alloc_func=self.alloc_tensor,
        )

    def _token_attention_kernel(
        self,
        q: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek2TransformerLayerWeight,
        out=None,
    ):
        q_nope, q_rope = q[:, :, : -self.qk_rope_head_dim], q[:, :, -self.qk_rope_head_dim :]
        q_nope = layer_weight.k_b_proj_.bmm(q_nope.transpose(0, 1)).transpose(0, 1)
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        kv = state.get_layer_view(logical_layer_id=self.layer_num_)
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role, "decode", self.layer_num_, microbatch_index=infer_state.microbatch_index
        )
        return backend.forward(
            infer_state,
            infer_state.att_metadata[backend.att_config],
            MLADecodeAttInputs(q_nope=q_nope, q_rope=q_rope, kv_cache=kv),
            out=self.alloc_tensor(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device),
            alloc_func=self.alloc_tensor,
        )

    def _decompress_kv(
        self,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek2TransformerLayerWeight,
    ):
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        compressed_kv = state.get_layer_view(logical_layer_id=self.layer_num_)

        total_token_num = infer_state.total_token_num
        sampled_compressed_kv_nope = self.alloc_tensor(
            [total_token_num, 1, layer_weight.kv_lora_rank], dtype=compressed_kv.dtype
        )
        sampled_k_rope = self.alloc_tensor([total_token_num, 1, self.qk_rope_head_dim], dtype=compressed_kv.dtype)
        sample_kv(
            all_compressed_kv=compressed_kv,
            sampled_compressed_kv_nope=sampled_compressed_kv_nope,
            sampled_k_rope=sampled_k_rope,
            b_req_idx=infer_state.b_req_idx,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_seq_len=infer_state.b_seq_len,
            b_kv_start_loc=infer_state.b1_cu_kv_seq_len[:-1],
            max_kv_seq_len=infer_state.max_kv_seq_len,
        )
        # CC
        sampled_compressed_kv_nope = sampled_compressed_kv_nope.view(
            total_token_num, layer_weight.kv_lora_rank
        ).contiguous()
        sampled_kv_nope = self.alloc_tensor(
            [total_token_num, self.tp_q_head_num_, (self.qk_nope_head_dim + self.v_head_dim)],
            dtype=sampled_compressed_kv_nope.dtype,
        )
        layer_weight.cc_kv_b_proj_.mm(sampled_compressed_kv_nope, out=sampled_kv_nope.view(total_token_num, -1))
        sampled_k_nope, sampled_v = torch.split(sampled_kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        return sampled_k_nope, sampled_k_rope, sampled_v

    def _get_qkv(
        self, input, infer_state: Deepseek2InferStateInfo, layer_weight: Deepseek2TransformerLayerWeight
    ) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        if self.q_lora_rank is None:
            # q_lora_rank is None 的时候，当前不支持低rank通信优化。
            input = self._tpsp_allgather(input=input, infer_state=infer_state)

            input = input.view(-1, self.embed_dim_)
            q = layer_weight.q_weight_.mm(input)
            cache_kv = layer_weight.kv_a_proj_with_mqa_.mm(input).view(-1, 1, self.kv_lora_rank + self.qk_rope_head_dim)
            q = q.view(-1, self.tp_q_head_num_, self.qk_nope_head_dim + self.qk_rope_head_dim)
            q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
            layer_weight.kv_a_layernorm_(
                cache_kv[:, :, : self.kv_lora_rank], eps=self.eps_, out=cache_kv[:, :, : self.kv_lora_rank]
            )
            self.rope(
                infer_state.position_ids,
                q_rope,
                cache_kv[:, :, self.kv_lora_rank :],
            )

            return q, cache_kv
        else:
            input = input.view(-1, self.embed_dim_)
            qkv = layer_weight.qkv_a_proj_with_mqa_.mm(input)
            # 在 lora rank 之后，进行通信，可以减少通信量。
            qkv = self._tpsp_allgather(input=qkv, infer_state=infer_state)

            q, cache_kv = qkv.split([self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1)
            q = layer_weight.q_a_layernorm_(input=q, eps=self.eps_, alloc_func=self.alloc_tensor)
            q = layer_weight.q_b_proj_.mm(q)
            cache_kv = cache_kv.view(-1, 1, self.kv_lora_rank + self.qk_rope_head_dim)
            q = q.view(-1, self.tp_q_head_num_, self.qk_nope_head_dim + self.qk_rope_head_dim)
            q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
            layer_weight.kv_a_layernorm_(
                cache_kv[:, :, : self.kv_lora_rank], eps=self.eps_, out=cache_kv[:, :, : self.kv_lora_rank]
            )
            self.rope(
                infer_state.position_ids,
                q_rope,
                cache_kv[:, :, self.kv_lora_rank :],
            )
            return q, cache_kv

    def _get_o(
        self, input: torch.Tensor, infer_state: Deepseek2InferStateInfo, layer_weight: Deepseek2TransformerLayerWeight
    ) -> torch.Tensor:
        if input.shape[2] == self.kv_lora_rank:
            input = layer_weight.v_b_proj_.bmm(input.transpose(0, 1)).transpose(0, 1)
        o_tensor = layer_weight.o_weight_.mm(input.reshape(-1, self.tp_q_head_num_ * self.v_head_dim))
        o_tensor = self._tpsp_reduce(input=o_tensor, infer_state=infer_state)
        return o_tensor

    def _moe_ffn_tp(
        self, input, infer_state: Deepseek2InferStateInfo, layer_weight: Deepseek2TransformerLayerWeight
    ) -> torch.Tensor:
        hidden_states = input.view(-1, self.embed_dim_)
        num_tokens, hidden_dim = hidden_states.shape

        # if fused_shared_experts is not enabled, compute shared_output
        if self.n_shared_experts is not None and layer_weight.num_fused_shared_experts == 0:
            shared_output = LlamaTransformerLayerInfer._ffn_tp(self, hidden_states, infer_state, layer_weight)

        moe_gate_dtype = layer_weight.moe_gate.data_type_
        router_logits = layer_weight.moe_gate.mm(hidden_states.to(moe_gate_dtype))
        layer_weight.experts.experts(
            hidden_states,
            router_logits=router_logits,
            top_k=self.num_experts_per_tok,
            renormalize=self.norm_topk_prob,
            use_grouped_topk=self.n_group,
            topk_group=self.topk_group,
            num_expert_group=self.n_group,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
        )

        if self.n_shared_experts is not None and layer_weight.num_fused_shared_experts == 0:
            hidden_states.add_(shared_output)

        return hidden_states.view(num_tokens, hidden_dim)

    def _moe_ffn_edp(
        self, input, infer_state: Deepseek2InferStateInfo, layer_weight: Deepseek2TransformerLayerWeight
    ) -> torch.Tensor:
        hidden_states = input
        token_num, hidden_dim = hidden_states.shape
        moe_gate_dtype = layer_weight.moe_gate.data_type_
        router_logits = layer_weight.moe_gate.mm(hidden_states.to(moe_gate_dtype))
        shared_expert_func = None
        if self.n_shared_experts is not None:
            # 显式接收激活张量且不捕获 infer_state，避免 prefill CUDA graph 断图时闭包钉死图内存池显存。
            shared_expert_func = lambda x: LlamaTransformerLayerInfer._ffn_tp(
                self,
                input=x,
                infer_state=None,
                layer_weight=layer_weight,
            )
        ep_output = layer_weight.experts.experts(
            hidden_states,
            router_logits=router_logits,
            top_k=self.num_experts_per_tok,
            renormalize=self.norm_topk_prob,
            use_grouped_topk=self.n_group,
            topk_group=self.topk_group,
            num_expert_group=self.n_group,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            shared_expert_func=shared_expert_func,
        )
        return ep_output.view(token_num, hidden_dim)

    def _ffn_tp_impl(
        self, input, infer_state: Deepseek2InferStateInfo, layer_weight: Deepseek2TransformerLayerWeight
    ) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        ffn2_out = self._moe_ffn_tp(input=input, infer_state=infer_state, layer_weight=layer_weight)

        ffn2_out = self._tpsp_reduce(input=ffn2_out, infer_state=infer_state)

        return ffn2_out

    def _ffn_ep_impl(
        self, input, infer_state: Deepseek2InferStateInfo, layer_weight: Deepseek2TransformerLayerWeight
    ) -> torch.Tensor:
        # ep 本身就是一种 sp 兼容，所以不需要再进行 allgather 和 reduce
        input = input.view(-1, self.embed_dim_)

        return self._moe_ffn_edp(input=input, infer_state=infer_state, layer_weight=layer_weight)
