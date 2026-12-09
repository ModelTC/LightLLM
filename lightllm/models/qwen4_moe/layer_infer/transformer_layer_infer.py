import torch

from lightllm.common.attention_state.full_att import FullAttentionState
from lightllm.common.attention.backends.qsa import qsa_att_config, qsa_att_inputs
from lightllm.common.attention.manager import LayerAttentionConfig
from lightllm.common.basemodel.triton_kernel.mhc import hc_post
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
from ..triton_kernel.hyper_connection import inject_and_norm, project_and_mix
from ..triton_kernel.ple import add_ple_convolution_, ple_gate
from .indexer import Qwen4QSAIndexer, qsa_execution_state


class Qwen4MoeTransformerLayerInfer(Qwen35TransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.hc_count = network_config["hc_count"]
        self.ple_dilation = network_config.get("ngram_size")
        if not self.is_linear_attention_layer:
            self.indexer = Qwen4QSAIndexer(network_config)

    def attention_config(self, model) -> LayerAttentionConfig:
        if self.is_linear_attention_layer:
            return super().attention_config(model)
        config = qsa_att_config(
            num_heads=self.tp_q_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            llm_kv_type=model.args.llm_kv_type,
        )
        return LayerAttentionConfig(prefill=config, decode=config)

    def bind_qsa_execution(self, model) -> None:
        """cache 分配之后，取出这一层的 pooled indexer key 和 FP8 scale。"""
        if self.is_linear_attention_layer:
            return
        self.qsa_execution = qsa_execution_state(model=model, layer_num=self.layer_num_)

    def _reduce_linear_output(self, output, infer_state):
        return self._tpsp_reduce(output, infer_state)

    def _moe_ffn_edp(self, input, infer_state, layer_weight):
        mask = infer_state.qwen4_moe_metadata.token_mask
        mask = self._tpsp_sp_split(mask[:, None], infer_state).view(-1)
        return layer_weight.experts.experts(
            input,
            router_logits=layer_weight.moe_gate.mm(input),
            top_k=self.num_experts_per_tok,
            renormalize=self.norm_topk_prob,
            use_grouped_topk=False,
            topk_group=None,
            num_expert_group=None,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            token_mask=mask,
            shared_expert_func=lambda: self._compute_shared_expert(input, infer_state, layer_weight),
        )

    def _tpsp_reduce(self, input, infer_state):
        if self.tp_world_size_ <= 2:
            return super()._tpsp_reduce(input, infer_state)
        # Accumulate multiple TP contributions before rounding back to the activation dtype.
        return super()._tpsp_reduce(input.to(torch.float64), infer_state).to(input.dtype)

    def _apply_ple(self, residual, infer_state, layer_weight):
        residual = self._tpsp_allgather(residual, infer_state)
        ple_state = infer_state.qwen4_moe_ple_state
        metadata = infer_state.qwen4_moe_metadata
        conv_input_history = infer_state.qwen4_moe_ple_histories[self.layer_num_]
        engram_weight = layer_weight.ngram_embedding
        engram_prefetch = infer_state.engram_prefetch
        prefetched_shard = engram_prefetch.take_shard(self.layer_num_) if engram_prefetch is not None else None
        row_ids = infer_state.engram_embedding_row_ids[:, infer_state.engram_layer_indices[self.layer_num_]]
        embeddings = engram_weight.lookup(row_ids, infer_state.dist_group, prefetched_shard=prefetched_shard)

        ple_output, conv_inputs = self._ple_forward(
            residual, embeddings, conv_input_history, metadata.b1_cu_q_seq_len, metadata.token_mask, layer_weight
        )
        ple_state.update_history(
            self.layer_num_,
            metadata,
            conv_input_history,
            conv_inputs,
            speculative=infer_state.qwen4_moe_speculative,
        )
        return self._tpsp_sp_split(ple_output, infer_state)

    def _ple_forward(self, residual, embeddings, conv_input_history, b1_cu_q_seq_len, token_mask, layer_weight):
        key = layer_weight.ple_key_proj.mm(embeddings, use_custom_tensor_mananger=False)
        key = grouped_gemma_rmsnorm(key, layer_weight.ple_key_norm.weight, self.hc_count, self.eps_)
        query = grouped_gemma_rmsnorm(residual, layer_weight.ple_query_norm.weight, self.hc_count, self.eps_)
        value = layer_weight.ple_value_proj.mm(embeddings, use_custom_tensor_mananger=False)
        gated = ple_gate(key, query, value, self.hc_count, token_mask)
        del key, query, value
        conv_inputs = grouped_gemma_rmsnorm(gated, layer_weight.ple_conv_norm.weight, self.hc_count, self.eps_)
        add_ple_convolution_(
            conv_inputs,
            layer_weight.ple_conv.weight.squeeze(1),
            b1_cu_q_seq_len,
            conv_input_history,
            self.ple_dilation,
            gated,
        )
        return gated, conv_inputs

    def _hc_attn_in(self, residual, layer_weight):
        normalized = grouped_gemma_rmsnorm(residual, layer_weight.attn_hc_norm.weight, self.hc_count, self.eps_)
        return project_and_mix(
            normalized,
            layer_weight.attn_hc_down.weight,
            layer_weight.attn_hc_up.weight,
            self.hc_count,
            layer_weight.attn_hc_inject.weight,
        )

    def _hc_ffn_in(self, residual, update, gates, layer_weight):
        residual, normalized = inject_and_norm(
            residual, update, gates, layer_weight.mlp_hc_norm.weight, self.hc_count, self.eps_
        )
        mixed, gates = project_and_mix(
            normalized,
            layer_weight.mlp_hc_down.weight,
            layer_weight.mlp_hc_up.weight,
            self.hc_count,
            layer_weight.mlp_hc_inject.weight,
        )
        return residual, mixed, gates

    def _hc_ffn_out(self, residual, update, gates):
        return hc_post(
            update.reshape(-1, update.shape[-1]),
            residual.reshape(-1, residual.shape[-1]),
            None,
            gates.reshape(-1, self.hc_count),
            self.hc_count,
        ).view_as(residual)

    def _forward(self, residual, infer_state, layer_weight, is_prefill):
        if layer_weight.ngram_embedding is not None:
            residual = residual + self._apply_ple(residual, infer_state, layer_weight)
        mixed, gates = self._hc_attn_in(residual, layer_weight)
        if is_prefill:
            update = self.context_attention_forward(mixed, infer_state, layer_weight)
        else:
            update = self.token_attention_forward(mixed, infer_state, layer_weight)
        residual, mixed, gates = self._hc_ffn_in(residual, update, gates, layer_weight)
        update = self._ffn(mixed, infer_state, layer_weight)
        return self._hc_ffn_out(residual, update, gates)

    def context_forward(self, input_embdings, infer_state, layer_weight):
        return self._forward(input_embdings, infer_state, layer_weight, True)

    def token_forward(self, input_embdings, infer_state, layer_weight):
        return self._forward(input_embdings, infer_state, layer_weight, False)

    def _qsa_attention_forward(self, input_embdings, infer_state, layer_weight):
        hidden = self._tpsp_allgather(input_embdings, infer_state)
        query, kv = self._project_qkv(hidden, infer_state, layer_weight)
        self._post_cache_kv(kv, infer_state, layer_weight)
        cache = infer_state.att_state_manager.get_state(
            infer_state.att_state_role, "gqa", self.layer_num_, FullAttentionState
        )
        key, value = cache.get_layer_view(self.layer_num_)
        phase = "prefill" if infer_state.is_prefill else "decode"
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase=phase,
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        att_metadata = infer_state.att_metadata[backend.att_config]
        batch = att_metadata.batch
        index_query, raw_keys = self.indexer.project(hidden, batch.position_cos, batch.position_sin, layer_weight)
        page_table = self.indexer.select_cache_slots(
            index_query=index_query,
            raw_keys=raw_keys,
            key_norm_weight=layer_weight.indexer_k_norm.weight,
            pooled_keys=self.qsa_execution.pooled_keys,
            indexer_tail=self.qsa_execution.indexer_tail,
            batch=batch,
            pool_slot_stride=self.qsa_execution.pool_slot_stride,
            decode=not infer_state.is_prefill,
            max_kv_seq_len=getattr(att_metadata, "max_kv_seq_len", None),
            infer_state=infer_state,
        )
        query = query.view(-1, self.tp_q_head_num_, self.head_dim_)
        output = self.alloc_tensor(query.shape, dtype=query.dtype, device=query.device)
        backend.forward(
            infer_state=infer_state,
            att_metadata=att_metadata,
            att_inputs=qsa_att_inputs(
                q=query,
                k_cache=key,
                v_cache=value,
                page_table=page_table,
                b_att_seq_len=batch.b_att_seq_len,
                kv_descales=self.qsa_execution.kv_descales,
            ),
            out=output,
        )
        return self._get_o(output, infer_state, layer_weight)

    def _qsa_prefill_cuda_graph_wrapper(self, input_embdings, infer_state, layer_weight):
        # Capture QSA separately so longer KV sequences can run it eagerly with a larger score buffer.
        captured_input = tensor_to_no_ref_tensor(input_embdings)
        max_kv_seq_len = infer_state.max_kv_seq_len
        previous = infer_state.prefill_cuda_graph_get_current_capture_graph()
        previous.__exit__(None, None, None)
        infer_state.prefill_cuda_graph_create_graph_obj()
        infer_state.prefill_cuda_graph_get_current_capture_graph().__enter__()
        output = self._qsa_attention_forward(captured_input, infer_state, layer_weight).contiguous()
        infer_state.prefill_cuda_graph_get_current_capture_graph().__exit__(None, None, None)
        graph, _ = infer_state.prefill_cuda_graph_exe_list.pop()
        captured_output = tensor_to_no_ref_tensor(output)

        def attention(state):
            if max_kv_seq_len is None or (state.max_kv_seq_len is not None and state.max_kv_seq_len <= max_kv_seq_len):
                graph.replay()
            else:
                result = self._qsa_attention_forward(captured_input, state, layer_weight)
                captured_output.copy_(result)

        infer_state.prefill_cuda_graph_add_cpu_runnning_func(func=attention, after_graph=previous)
        infer_state.prefill_cuda_graph_create_graph_obj()
        infer_state.prefill_cuda_graph_get_current_capture_graph().__enter__()
        return output

    def context_attention_forward(self, input_embdings, infer_state, layer_weight):
        if self.is_linear_attention_layer:
            input_embdings = self._tpsp_allgather(input_embdings, infer_state)
            return super().context_attention_forward(input_embdings, infer_state, layer_weight)
        if torch.cuda.is_current_stream_capturing() and hasattr(infer_state, "prefill_cuda_graph_exe_list"):
            return self._qsa_prefill_cuda_graph_wrapper(input_embdings, infer_state, layer_weight)
        return self._qsa_attention_forward(input_embdings, infer_state, layer_weight)

    def token_attention_forward(self, input_embdings, infer_state, layer_weight):
        if self.is_linear_attention_layer:
            input_embdings = self._tpsp_allgather(input_embdings, infer_state)
            return super().token_attention_forward(input_embdings, infer_state, layer_weight)
        return self._qsa_attention_forward(input_embdings, infer_state, layer_weight)
