from lightllm.common.attention.state.full_att import FullAttentionState
from lightllm.common.attention.backend.manager import LayerAttentionConfig
import torch
from typing import Any
from lightllm.models.deepseek2.infer_struct import Deepseek2InferStateInfo
from lightllm.models.deepseek2.layer_infer.transformer_layer_infer import Deepseek2TransformerLayerInfer
from lightllm.models.deepseek3_2.layer_weights.transformer_layer_weight import Deepseek3_2TransformerLayerWeight
from lightllm.common.basemodel.prefill_cuda_graph import eager_on_prefill_graph
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward
from lightllm.common.rope import RopeConfig, get_rope
from lightllm.common.attention.backend.backends.sparse_mla.rope import (
    RopeSparseMLADecodeAttInputs,
    RopeSparseMLAAttConfig,
    RopeSparseMLAPrefillAttInputs,
)
from lightllm.models.deepseek3_2.triton_kernel.act_quant import act_quant
from lightllm.models.deepseek3_2.triton_kernel.destindex_copy_indexer_ks import destindex_copy_indexer_ks
from lightllm.models.deepseek3_2.triton_kernel.extract_indexer_ks import extract_indexer_ks
from lightllm.utils import envs_utils
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.distributed import all_gather_into_tensor


class Deepseek3_2TransformerLayerInfer(Deepseek2TransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        self.index_topk = network_config["index_topk"]
        super().__init__(layer_num, network_config)

        self.indexer = NsaInfer(
            layer_idx=self.layer_num_, network_config=self.network_config_, tp_world_size=self.tp_world_size_
        )
        return

    def attention_config(self, model) -> LayerAttentionConfig:
        # Absorbed queries attend to the indexer's top-k slots of the latent cache in both phases.
        config = RopeSparseMLAAttConfig(
            num_heads=self.tp_q_head_num_,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            softmax_scale=self.softmax_scale,
            dtype=model.data_type,
            kv_cache_format="fp8_ds_mla" if model.args.llm_kv_type == "fp8kv_dsa" else "bf16",
            topk=self.index_topk,
        )
        return LayerAttentionConfig(config, config)

    def _get_qkv(
        self,
        input: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek3_2TransformerLayerWeight,
    ) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)

        q, cache_kv = layer_weight.qkv_a_proj_with_mqa_.mm(input).split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
        )
        q = rmsnorm_forward(q, weight=layer_weight.q_a_layernorm_.weight, eps=self.eps_)

        infer_state.get_topk_indices_params = {
            "hidden_states": input,
            "q_lora": q,
        }

        q = layer_weight.q_b_proj_.mm(q)
        cache_kv = cache_kv.view(-1, 1, self.kv_lora_rank + self.qk_rope_head_dim)
        q = q.view(-1, self.tp_q_head_num_, self.qk_nope_head_dim + self.qk_rope_head_dim)
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        rmsnorm_forward(
            cache_kv[:, :, : self.kv_lora_rank],
            weight=layer_weight.kv_a_layernorm_.weight,
            eps=self.eps_,
            out=cache_kv[:, :, : self.kv_lora_rank],
        )

        self.rope(
            infer_state.position_ids,
            q_rope,
            cache_kv[:, :, self.kv_lora_rank :],
        )
        return q, cache_kv

    def _context_attention_kernel(
        self,
        q: torch.Tensor,
        kv,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek3_2TransformerLayerWeight,
        out=None,
    ) -> torch.Tensor:
        # Model-specific q projection (uses layer weights)
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_nope = layer_weight.k_b_proj_.bmm(q_nope.transpose(0, 1)).transpose(0, 1)
        q_all = torch.cat([q_nope, q_rope], dim=-1)
        topk_params = infer_state.get_topk_indices_params
        del infer_state.get_topk_indices_params
        if out is None:
            out = self.alloc_tensor((q.shape[0], q.shape[1], self.kv_lora_rank), dtype=q.dtype, device=q.device)
        self._sparse_mla_prefill(
            q_all=q_all,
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
        q_all: torch.Tensor,
        kv: torch.Tensor,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek3_2TransformerLayerWeight,
        out: torch.Tensor,
    ) -> None:
        # 计算 topk indices
        topk_cache_indices, topk_ragged_indices = self.indexer._get_indices(
            hidden_states=hidden_states,
            q_lora=q_lora,
            infer_state=infer_state,
            layer_weight=layer_weight,
        )
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        inputs = RopeSparseMLAPrefillAttInputs(
            q=q_all,
            kv_cache=state.get_layer_view(logical_layer_id=self.layer_num_).kv,
            topk_cache_indices=topk_cache_indices,
            topk_ragged_indices=topk_ragged_indices,
            current_kv=kv,
        )
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role, "prefill", self.layer_num_, microbatch_index=infer_state.microbatch_index
        )
        backend.forward(
            infer_state=infer_state,
            att_metadata=infer_state.att_metadata[backend.att_config],
            att_inputs=inputs,
            out=out,
        )

    def _token_attention_kernel(
        self,
        q,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek3_2TransformerLayerWeight,
        out=None,
    ):
        # Model-specific q projection (uses layer weights)
        q_nope, q_rope = q[:, :, : -self.qk_rope_head_dim], q[:, :, -self.qk_rope_head_dim :]
        q_nope = layer_weight.k_b_proj_.bmm(q_nope.transpose(0, 1)).transpose(0, 1)

        # 计算 topk mem indices
        topk_cache_indices, _ = self.indexer._get_indices(
            hidden_states=infer_state.get_topk_indices_params["hidden_states"],
            q_lora=infer_state.get_topk_indices_params["q_lora"],
            infer_state=infer_state,
            layer_weight=layer_weight,
        )
        del infer_state.get_topk_indices_params

        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        inputs = RopeSparseMLADecodeAttInputs(
            q_nope=q_nope,
            q_rope=q_rope,
            kv_cache=state.get_layer_view(logical_layer_id=self.layer_num_).kv,
            topk_cache_indices=topk_cache_indices,
        )
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role, "decode", self.layer_num_, microbatch_index=infer_state.microbatch_index
        )
        return backend.forward(
            infer_state,
            infer_state.att_metadata[backend.att_config],
            inputs,
            out=torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device),
        )


class NsaInfer:
    def __init__(self, layer_idx: int, network_config: dict, tp_world_size: int):
        super().__init__()
        self.layer_idx_ = layer_idx
        self.network_config_ = network_config
        self.index_topk = network_config["index_topk"]
        self.qk_nope_head_dim = network_config["qk_nope_head_dim"]
        self.qk_rope_head_dim = network_config["qk_rope_head_dim"]
        self.index_head_dim = network_config["index_head_dim"]
        self.eps = network_config["rms_norm_eps"]
        self.block_size = network_config["quantization_config"]["weight_block_size"][0]
        self.scale_fmt = network_config["quantization_config"]["scale_fmt"]
        self.softmax_scale = (self.index_head_dim) ** (-0.5)
        self.index_n_heads = network_config["index_n_heads"]
        self.index_n_heads_scale = (self.index_n_heads ** -0.5) * self.softmax_scale
        self.tp_world_size_ = tp_world_size
        self.tp_index_n_heads = self.index_n_heads // self.tp_world_size_
        self.init_rope()

    def init_rope(self):
        # The indexer (NeoX) and MLA (GPT-J) share the same cos/sin tables.
        rope_config = RopeConfig.from_hf_config(
            self.network_config_,
            head_dim=self.qk_rope_head_dim,
            max_position=self.network_config_["max_seq_length"],
        )
        self.rope = get_rope(rope_config, dtype=envs_utils.get_llm_data_type())

    def _get_indices(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek3_2TransformerLayerWeight,
    ):
        q, k = self._get_q_k_bf16(hidden_states, q_lora, infer_state, layer_weight)

        if self.tp_world_size_ > 1:
            q_merge = torch.empty(
                size=(self.tp_world_size_ * q.numel(),),
                dtype=q.dtype,
                device=q.device,
            )
            all_gather_into_tensor(output_=q_merge, input_=q.view(-1), group=infer_state.dist_group, async_op=False)
            q = (
                q_merge.view(self.tp_world_size_, q.shape[0], self.tp_index_n_heads, q.shape[2])
                .transpose(0, 1)
                .contiguous()
                .view(q.shape[0], self.index_n_heads, q.shape[2])
            )

        q_fp8, q_scale = act_quant(q, self.block_size, self.scale_fmt)
        k_fp8, k_scale = act_quant(k, self.block_size, self.scale_fmt)

        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="mla",
            logical_layer_id=self.layer_idx_,
            state_class=FullAttentionState,
        )
        destindex_copy_indexer_ks(
            K_fp8=k_fp8,
            K_scale=k_scale,
            DestLoc=infer_state.mem_index,
            O_buffer=state.get_layer_view(logical_layer_id=self.layer_idx_).indexer_k,
        )

        weights = layer_weight.weights_proj_.mm(hidden_states) * self.index_n_heads_scale
        weights = weights.unsqueeze(-1) * q_scale

        phase = "prefill" if infer_state.is_prefill else "decode"
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase=phase,
            logical_layer_id=self.layer_idx_,
            microbatch_index=infer_state.microbatch_index,
        )
        step = infer_state.att_metadata[backend.att_config]
        ks = step.ks
        ke = step.ke
        lengths = step.lengths

        if infer_state.is_prefill:
            mtp_step = 0
        else:
            mtp_step = get_env_start_args().mtp_step
        # Use efficient Triton kernel to extract FP8 keys and scales from buffer
        k_fp8_, k_scale_ = extract_indexer_ks(
            I_buffer=state.get_layer_view(logical_layer_id=self.layer_idx_).indexer_k,
            b_seq_len=infer_state.b_seq_len,
            b_req_idx=infer_state.b_req_idx,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            out_token_num=infer_state.b_seq_len.shape[0] * infer_state.max_kv_seq_len,
            max_kv_seq_len=infer_state.max_kv_seq_len,
            mtp_step=mtp_step,
        )

        import deep_gemm

        logits = deep_gemm.fp8_mqa_logits(
            q_fp8,
            (k_fp8_, k_scale_),
            weights.squeeze(-1),
            ks,
            ke,
            clean_logits=False,
            max_seqlen_k=infer_state.max_kv_seq_len,
        )

        from sgl_kernel import fast_topk_v2

        b_topk_index = fast_topk_v2(
            score=logits,
            lengths=lengths,
            topk=self.index_topk,
        )
        b_topk_index = torch.where(b_topk_index != -1, b_topk_index + ks.view(-1, 1), -1)
        # 将 topk index 转化为 mem index
        from ..triton_kernel.topk_index_to_mem_index import trans_topk_index_to_mem_index

        b_topk_mem_index = trans_topk_index_to_mem_index(
            topk_index=b_topk_index,
            ragged_mem_index=step.ragged_mem_index,
        )

        return b_topk_mem_index, b_topk_index

    @staticmethod
    def _rotate_activation(x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.bfloat16
        from lightllm.models.deepseek3_2.triton_kernel.hadamard_transform import hadamard_transform

        hidden_size = x.size(-1)
        assert (hidden_size & (hidden_size - 1)) == 0, "Hidden size must be a power of 2 for Hadamard transform."
        return hadamard_transform(x, scale=hidden_size ** -0.5)

    def _get_q_k_bf16(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        infer_state: Deepseek2InferStateInfo,
        layer_weight: Deepseek3_2TransformerLayerWeight,
    ):
        q = layer_weight.wq_b_proj_.mm(q_lora).view(-1, self.tp_index_n_heads, self.index_head_dim)
        k = layer_weight.wk_proj_.mm(hidden_states)

        k = layer_weight.k_norm_(k, eps=self.eps)

        self.rope(
            infer_state.position_ids,
            q[:, :, : self.qk_rope_head_dim],
            k[:, None, : self.qk_rope_head_dim],
        )

        q = self._rotate_activation(q)
        k = self._rotate_activation(k)
        return q, k
