import json

import torch

from lightllm.common.attention.state.bounded_att.ple import PLEState
from lightllm.common.attention.state.bounded_att.window_compressor import WindowCompressorState
from lightllm.common.attention.state.full_att import FullAttentionState
from lightllm.common.attention.state.full_att.qsa import (
    FP8PerHeadQSAFullAttentionState,
    FP8PerTensorQSAFullAttentionState,
    QSAFullAttentionState,
)
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_head import (
    FP8PerHeadQSAAttConfig,
    FP8PerHeadQSAAttInputs,
)
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_tensor import (
    FP8PerTensorQSAAttConfig,
    FP8PerTensorQSAAttInputs,
)
from lightllm.common.attention.backend.backends.qsa.qsa_noquant import QSAAttConfig, QSAAttInputs
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.basemodel.triton_kernel.mhc import hc_post
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
from ..triton_kernel.hyper_connection import inject_and_norm, project_and_mix
from ..triton_kernel.ple import add_ple_convolution_, ple_gate, update_ple_history
from .indexer import Qwen4QSAIndexer


class Qwen4MoeTransformerLayerInfer(Qwen35TransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.hc_count = network_config["hc_count"]
        self.ple_dilation = network_config.get("ngram_size")
        if not self.is_linear_attention_layer:
            self.indexer = Qwen4QSAIndexer(network_config, rotary_dim=self.rope.config.rotary_dim)

    def attention_config(self, model) -> LayerAttentionConfig:
        if self.is_linear_attention_layer:
            return super().attention_config(model)
        llm_kv_type = model.args.llm_kv_type
        if llm_kv_type == "fp8kv_spt":
            config = FP8PerTensorQSAAttConfig(
                num_heads=self.tp_q_head_num_,
                head_dim=self.head_dim_,
                dtype=model.data_type,
                compress_ratio=self.indexer.compress_ratio,
                token_budget=self.indexer.token_budget,
            )
        elif llm_kv_type == "fp8kv_sph":

            def has_calibration_q_scale(calibration_config_path: str | None) -> bool:
                if not calibration_config_path:
                    return False
                with open(calibration_config_path) as calibration_file:
                    return json.load(calibration_file).get("q_calibration") is not None

            config = FP8PerHeadQSAAttConfig(
                num_heads=self.tp_q_head_num_,
                head_dim=self.head_dim_,
                dtype=model.data_type,
                compress_ratio=self.indexer.compress_ratio,
                token_budget=self.indexer.token_budget,
                has_q_scale=has_calibration_q_scale(
                    calibration_config_path=getattr(model.args, "kv_quant_calibration_config_path", None)
                ),
            )
        elif llm_kv_type == "None":
            config = QSAAttConfig(
                num_heads=self.tp_q_head_num_,
                head_dim=self.head_dim_,
                dtype=model.data_type,
                compress_ratio=self.indexer.compress_ratio,
                token_budget=self.indexer.token_budget,
            )
        else:
            raise ValueError(
                f"--llm_kv_type {llm_kv_type!r} has no QSA KV cache layout; "
                "choose from ('None', 'fp8kv_spt', 'fp8kv_sph')"
            )
        return LayerAttentionConfig(prefill=config, decode=config)

    def _reduce_linear_output(self, output, infer_state):
        return self._tpsp_reduce(output, infer_state)

    def _moe_ffn_edp(self, input, infer_state, layer_weight):
        mask = infer_state.qwen4_token_mask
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
        ple_state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="qwen4_ple",
            logical_layer_id=self.layer_num_,
            state_class=PLEState,
        )
        request_conv_history = ple_state.get_layer_view(logical_layer_id=self.layer_num_)
        mtp_state_index = None if infer_state.is_prefill else ple_state.mtp_state_index
        engram_weight = layer_weight.ngram_embedding
        engram_prefetch = infer_state.engram_prefetch
        prefetched_shard = engram_prefetch.take_shard(self.layer_num_) if engram_prefetch is not None else None
        row_ids = infer_state.engram_embedding_row_ids[infer_state.engram_layer_indices[self.layer_num_]]
        embeddings = engram_weight.lookup(row_ids, infer_state.dist_group, prefetched_shard=prefetched_shard)

        ple_output, conv_inputs = self._ple_forward(
            residual=residual,
            embeddings=embeddings,
            request_conv_history=request_conv_history,
            mtp_state_index=mtp_state_index,
            b1_cu_q_seq_len=infer_state.qwen4_b1_cu_q_seq_len,
            active_req_idx=infer_state.qwen4_active_req_idx,
            active_kv_seq_len=infer_state.qwen4_active_kv_seq_len,
            token_mask=infer_state.qwen4_token_mask,
            reset_empty_prefix=infer_state.is_prefill,
            layer_weight=layer_weight,
        )
        update_ple_history(
            inputs=conv_inputs,
            b1_cu_q_seq_len=infer_state.qwen4_b1_cu_q_seq_len,
            active_requests=infer_state.qwen4_active_req_idx,
            active_kv_seq_lengths=infer_state.qwen4_active_kv_seq_len,
            request_history=request_conv_history,
            history_len=ple_state.config.conv_history_len,
            mtp_state_index=mtp_state_index,
            reset_empty_prefix=infer_state.is_prefill,
            speculative=not infer_state.is_prefill and ple_state.mtp_step > 0,
        )
        return self._tpsp_sp_split(ple_output, infer_state)

    def _ple_forward(
        self,
        residual,
        embeddings,
        request_conv_history,
        mtp_state_index,
        b1_cu_q_seq_len,
        active_req_idx,
        active_kv_seq_len,
        token_mask,
        reset_empty_prefix,
        layer_weight,
    ):
        key = layer_weight.ple_key_proj.mm(embeddings, use_custom_tensor_mananger=False)
        key = grouped_gemma_rmsnorm(key, layer_weight.ple_key_norm.weight, self.hc_count, self.eps_)
        query = grouped_gemma_rmsnorm(residual, layer_weight.ple_query_norm.weight, self.hc_count, self.eps_)
        value = layer_weight.ple_value_proj.mm(embeddings, use_custom_tensor_mananger=False)
        gated = ple_gate(key, query, value, self.hc_count, token_mask)
        del key, query, value
        conv_inputs = grouped_gemma_rmsnorm(gated, layer_weight.ple_conv_norm.weight, self.hc_count, self.eps_)
        add_ple_convolution_(
            conv_inputs=conv_inputs,
            weight=layer_weight.ple_conv.weight.squeeze(1),
            b1_cu_q_seq_len=b1_cu_q_seq_len,
            active_req_idx=active_req_idx,
            active_kv_seq_len=active_kv_seq_len,
            request_conv_history=request_conv_history,
            mtp_state_index=mtp_state_index,
            reset_empty_prefix=reset_empty_prefix,
            dilation=self.ple_dilation,
            gated=gated,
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
        update = yield from self.ffn(mixed, infer_state, layer_weight)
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
            model_role=infer_state.att_state_role,
            state_type_filter="qsa_",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        compressor_state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="compressor_indexer_",
            logical_layer_id=self.layer_num_,
            state_class=WindowCompressorState,
        )
        key, value, pooled_keys = cache.get_layer_view(logical_layer_id=self.layer_num_)
        indexer_tail = compressor_state.get_layer_view(self.layer_num_)
        phase = "prefill" if infer_state.is_prefill else "decode"
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase=phase,
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        att_metadata = infer_state.att_metadata[backend.att_config]
        index_query, raw_keys = self.indexer.project(
            hidden,
            infer_state.qwen4_qsa_position_cos,
            infer_state.qwen4_qsa_position_sin,
            layer_weight,
        )
        page_table = self.indexer.select_cache_slots(
            index_query=index_query,
            raw_keys=raw_keys,
            key_norm_weight=layer_weight.indexer_k_norm.weight,
            pooled_keys=pooled_keys,
            indexer_tail=indexer_tail,
            position_cos=infer_state.qwen4_qsa_position_cos,
            position_sin=infer_state.qwen4_qsa_position_sin,
            mem_index=infer_state.mem_index,
            q_req_idx=infer_state.qwen4_q_req_idx,
            q_kv_seq_len=infer_state.qwen4_q_kv_seq_len,
            b1_cu_q_seq_len=infer_state.qwen4_b1_cu_q_seq_len,
            active_req_idx=infer_state.qwen4_active_req_idx,
            active_kv_seq_len=infer_state.qwen4_active_kv_seq_len,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            pool_slot_stride=cache.pool_slot_stride,
            decode=not infer_state.is_prefill,
            max_kv_seq_len=infer_state.max_kv_seq_len if infer_state.is_prefill else None,
            dist_group=infer_state.dist_group,
        )
        query = query.view(-1, self.tp_q_head_num_, self.head_dim_)
        output = self.alloc_tensor(query.shape, dtype=query.dtype, device=query.device)
        if isinstance(cache, FP8PerTensorQSAFullAttentionState):
            att_inputs = FP8PerTensorQSAAttInputs(
                q=query,
                k_cache=key,
                v_cache=value,
                page_table=page_table,
                kv_descales=cache.get_kv_descales(logical_layer_id=self.layer_num_),
            )
        elif isinstance(cache, FP8PerHeadQSAFullAttentionState):
            att_inputs = FP8PerHeadQSAAttInputs(
                q=query,
                k_cache=key,
                v_cache=value,
                page_table=page_table,
                kv_descales=cache.get_kv_descales(logical_layer_id=self.layer_num_),
                q_scale=cache.get_q_scale(logical_layer_id=self.layer_num_),
            )
        elif isinstance(cache, QSAFullAttentionState):
            att_inputs = QSAAttInputs(
                q=query,
                k_cache=key,
                v_cache=value,
                page_table=page_table,
            )
        else:
            raise TypeError(f"Unsupported QSA full attention state type: {type(cache).__name__}")
        backend.forward(
            infer_state=infer_state,
            att_metadata=att_metadata,
            att_inputs=att_inputs,
            out=output,
            alloc_func=self.alloc_tensor,
        )
        return self._get_o(output, infer_state, layer_weight)

    def _qsa_prefill_cuda_graph_wrapper(self, input_embdings: torch.Tensor, infer_state, layer_weight) -> torch.Tensor:
        # 与 TransformerLayerInferTpl._context_attention_wrapper_run 一致：prefill CUDA graph 下
        # QSA 作为图段间 CPU 步执行，replay 时直接读取 new_infer_state 与其 att_metadata。
        input_embdings = input_embdings.contiguous()
        captured_input = tensor_to_no_ref_tensor(input_embdings)
        previous = infer_state.prefill_cuda_graph_get_current_capture_graph()
        previous.__exit__(None, None, None)

        def get_o_shape_dtype_device():
            import gc

            # 在临时图中试跑一次只为获取输出张量的形状、dtype 和设备，该临时图不保存不重放。
            with torch.cuda.graph(cuda_graph=torch.cuda.CUDAGraph()):
                probe_output = self._qsa_attention_forward(captured_input, infer_state, layer_weight)
                shape = probe_output.shape
                dtype = probe_output.dtype
                device = probe_output.device
                del probe_output

            # 在退出流捕获后再回收临时对象，避免 GC 析构同步 CUDA 破坏捕获状态。
            gc.collect()
            torch.cuda.empty_cache()
            return shape, dtype, device

        output_shape, output_dtype, output_device = get_o_shape_dtype_device()
        infer_state.prefill_cuda_graph_create_graph_obj()
        infer_state.prefill_cuda_graph_get_current_capture_graph().__enter__()
        output = torch.empty(output_shape, dtype=output_dtype, device=output_device)
        captured_output = tensor_to_no_ref_tensor(output)

        def attention(new_infer_state) -> None:
            result = self._qsa_attention_forward(captured_input, new_infer_state, layer_weight)
            assert result.shape == captured_output.shape
            captured_output.copy_(result)

        infer_state.prefill_cuda_graph_add_cpu_runnning_func(func=attention, after_graph=previous)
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
