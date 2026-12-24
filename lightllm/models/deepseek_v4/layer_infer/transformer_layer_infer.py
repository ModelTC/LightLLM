from typing import Optional, Tuple

import torch
import triton
from lightllm.common.basemodel import TransformerLayerInferTpl
from lightllm.utils.envs_utils import enable_env_vars
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.attention.backend.backends.cx_swa import CxSWAAttConfig, CxSWAAttInputs
from lightllm.common.basemodel.triton_kernel.mhc import hc_post, hc_post_pre_norm, hc_pre_norm
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import use_sm100_mega_moe
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
)
from lightllm.common.quantization.deepgemm import DeepGEMMFP8w8a8B128QuantizationMethod
from lightllm.common.rope import RopeConfig, get_rope
from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import DeepseekV4TransformerLayerWeight
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.dist_utils import get_global_world_size
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor
from .compressor import CompressorInfer
from .indexer import DeepseekV4IndexInfer
from ..config import select_rope_params
from ..triton_kernel.rotary_emb import inverse_rotary_emb
from ..infer_struct import DeepseekV4InferStateInfo
from lightllm.models.deepseek_v4.triton_kernel.topk_softplus_sqrt import topk_softplus_sqrt


class DeepseekV4TransformerLayerInfer(TransformerLayerInferTpl):
    @classmethod
    def get_prefill_aux_stream(cls: type["DeepseekV4TransformerLayerInfer"]) -> torch.cuda.Stream:
        """Return the single C4 prefill auxiliary stream shared by every layer in this process."""
        stream: torch.cuda.Stream | None = getattr(cls, "_prefill_aux_stream", None)
        if stream is None:
            stream = torch.cuda.Stream()
            setattr(cls, "_prefill_aux_stream", stream)
        return stream

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.eps_ = network_config["rms_norm_eps"]
        self.embed_dim_ = network_config["hidden_size"]
        self.num_heads = network_config["num_attention_heads"]
        self.head_dim_ = network_config["head_dim"]
        self.qk_rope_head_dim = network_config["qk_rope_head_dim"]
        self.qk_nope_head_dim = self.head_dim_ - self.qk_rope_head_dim
        self.v_head_dim = self.head_dim_
        self.o_groups = network_config["o_groups"]
        self.hc_mult = network_config["hc_mult"]
        self.sinkhorn_iters = network_config["hc_sinkhorn_iters"]
        self.hc_eps = network_config["hc_eps"]
        ratios = network_config["compress_ratios"]
        # 额外的 MTP 执行层只使用 SWA，checkpoint 可只记录一个共享的 MTP 权重层。
        self.compress_ratio = ratios[layer_num] if layer_num < len(ratios) else 0
        self.is_hash = layer_num < network_config["num_hash_layers"]
        self.has_vision = network_config.get("vision_n_layers", 0) > 0
        self.vocab_size = network_config["vocab_size"]
        self.is_last_layer = layer_num == network_config["n_layer"] - 1
        self.num_experts_per_tok = network_config["num_experts_per_tok"]
        self.routed_scaling_factor = network_config["routed_scaling_factor"]
        self.swiglu_limit = float(network_config["swiglu_limit"])
        self.softmax_scale = (self.qk_nope_head_dim + self.qk_rope_head_dim) ** (-0.5)
        self.tp_q_head_num_ = self.num_heads // self.tp_world_size_
        # 与 prefill Q 缓冲同一条 64 头分块规则，见 DeepseekV4Workspace.init_flashmla_prefill_q。
        self.flashmla_q_head_num_ = ((self.tp_q_head_num_ + 63) // 64) * 64
        self.tp_groups = self.o_groups // self.tp_world_size_
        self.enable_ep_moe = get_env_start_args().enable_ep_moe
        self.init_rope()
        self._init_compress_and_index()

    def attention_config(self, model) -> LayerAttentionConfig:
        config = CxSWAAttConfig(
            num_heads=self.flashmla_q_head_num_,
            v_head_dim=self.v_head_dim,
            softmax_scale=self.softmax_scale,
            dtype=model.data_type,
            compress_ratio=self.compress_ratio,
            has_sinks=True,
        )
        return LayerAttentionConfig(config, config)

    def init_rope(self):
        config = self.network_config_
        rope_config = RopeConfig.from_hf_config(
            select_rope_params(config, compress=bool(self.compress_ratio)),
            head_dim=self.qk_rope_head_dim,
            max_position=max(config.get("max_seq_length", 0), config["max_position_embeddings"]),
            is_neox_style=False,
        )
        self.rope = get_rope(rope_config, dtype=torch.float32)

    def _init_compress_and_index(self):
        self.compressor = CompressorInfer(
            layer_idx=self.layer_num_, network_config=self.network_config_, tp_world_size=self.tp_world_size_
        )
        self.index_infer = DeepseekV4IndexInfer(
            layer_idx=self.layer_num_, network_config=self.network_config_, tp_world_size=self.tp_world_size_
        )

        if self.compress_ratio:
            self.compressor.rope = self.rope
        if self.compress_ratio == 4:
            self.index_infer.rope = self.rope
            self.index_infer.indexer_compressor.rope = self.rope

    def _hc_attn_in(self, input_embdings, layer_weight: DeepseekV4TransformerLayerWeight):
        """Run attention pre + norm. Later layers also finish the previous FFN post.

        Residuals stay [T, S * H]. State order matches hc_post_pre_norm:
        (x, residual, residual_mix, post_mix).
        """
        if torch.is_tensor(input_embdings):
            residual = input_embdings
            x, residual_mix, post_mix = hc_pre_norm(
                x=residual,
                fn=layer_weight.hc_attn_fn_.weight,
                scale=layer_weight.hc_attn_scale_.weight,
                base=layer_weight.hc_attn_base_.weight,
                norm_weight=layer_weight.attn_norm_.weight,
                streams=self.hc_mult,
                rms_eps=self.eps_,
                norm_eps=self.eps_,
                hc_eps=self.hc_eps,
                sinkhorn_iters=self.sinkhorn_iters,
            )
            return x, residual, residual_mix, post_mix
        return hc_post_pre_norm(
            *input_embdings,
            fn=layer_weight.hc_attn_fn_.weight,
            scale=layer_weight.hc_attn_scale_.weight,
            base=layer_weight.hc_attn_base_.weight,
            norm_weight=layer_weight.attn_norm_.weight,
            streams=self.hc_mult,
            rms_eps=self.eps_,
            norm_eps=self.eps_,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.sinkhorn_iters,
        )

    def _hc_ffn_in(self, x, residual, residual_mix, post_mix, layer_weight: DeepseekV4TransformerLayerWeight):
        """Finish attention post and run FFN pre + norm."""
        return hc_post_pre_norm(
            layer_output=x,
            residual=residual,
            residual_mix=residual_mix,
            post_mix=post_mix,
            fn=layer_weight.hc_ffn_fn_.weight,
            scale=layer_weight.hc_ffn_scale_.weight,
            base=layer_weight.hc_ffn_base_.weight,
            norm_weight=layer_weight.ffn_norm_.weight,
            streams=self.hc_mult,
            rms_eps=self.eps_,
            norm_eps=self.eps_,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.sinkhorn_iters,
        )

    def _hc_ffn_out(self, x, residual, residual_mix, post_mix):
        """Defer FFN post until the next pre, or finish it at the last layer."""
        if not self.is_last_layer:
            return x, residual, residual_mix, post_mix
        return hc_post(x, residual, residual_mix, post_mix, self.hc_mult)

    def context_forward(
        self, input_embdings, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight
    ):
        x, residual, residual_mix, post_mix = self._hc_attn_in(input_embdings, layer_weight)
        x = self.context_attention_forward(x, infer_state, layer_weight)
        x, residual, residual_mix, post_mix = self._hc_ffn_in(x, residual, residual_mix, post_mix, layer_weight)
        x = self._ffn(x, infer_state, layer_weight)
        return self._hc_ffn_out(x, residual, residual_mix, post_mix)

    def token_forward(
        self, input_embdings, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight
    ):
        x, residual, residual_mix, post_mix = self._hc_attn_in(input_embdings, layer_weight)
        x = self.token_attention_forward(x, infer_state, layer_weight)
        x, residual, residual_mix, post_mix = self._hc_ffn_in(x, residual, residual_mix, post_mix, layer_weight)
        x = self._ffn(x, infer_state, layer_weight)
        return self._hc_ffn_out(x, residual, residual_mix, post_mix)

    def overlap_tpsp_context_forward(
        self,
        input_embdings,
        input_embdings1,
        infer_state: DeepseekV4InferStateInfo,
        infer_state1: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
    ):
        experts = layer_weight.experts
        if not self.enable_ep_moe or use_sm100_mega_moe(experts.quant_method):
            input_embdings = self.context_forward(input_embdings, infer_state, layer_weight)
            input_embdings1 = self.context_forward(input_embdings1, infer_state1, layer_weight)
            return input_embdings, input_embdings1

        x0, residual0, residual_mix0, post_mix0 = self._hc_attn_in(input_embdings, layer_weight)
        x0 = self.context_attention_forward(x0, infer_state, layer_weight)
        x0, residual0, residual_mix0, post_mix0 = self._hc_ffn_in(x0, residual0, residual_mix0, post_mix0, layer_weight)
        x0 = self._tpsp_allgather(x0.view(-1, self.embed_dim_), infer_state)
        weights0, indices0 = self._select_experts(x0, infer_state, layer_weight)

        indices0 = indices0.to(torch.long)
        qinput0 = experts.quantize_dispatch_input(x0)
        from deep_ep import ElasticBuffer

        dispatch_event0 = ElasticBuffer.capture()
        infer_state1.call_overlap_hook()

        x1, residual1, residual_mix1, post_mix1 = self._hc_attn_in(input_embdings1, layer_weight)
        x1 = self.context_attention_forward(x1, infer_state1, layer_weight)
        x1, residual1, residual_mix1, post_mix1 = self._hc_ffn_in(x1, residual1, residual_mix1, post_mix1, layer_weight)
        x1 = self._tpsp_allgather(x1.view(-1, self.embed_dim_), infer_state1)
        weights1, indices1 = self._select_experts(x1, infer_state1, layer_weight)

        recv_x0, recv_indices0, recv_weights0, recv_count0, handle0, dispatch_hook0 = experts.prefill_dispatch(
            qinput0,
            indices0,
            weights0,
            overlap_event=dispatch_event0,
        )
        del qinput0, indices0, weights0
        dispatch_hook0()

        indices1 = indices1.to(torch.long)
        qinput1 = experts.quantize_dispatch_input(x1)

        dispatch_event1 = ElasticBuffer.capture()
        recv_x1, recv_indices1, recv_weights1, recv_count1, handle1, dispatch_hook1 = experts.prefill_dispatch(
            qinput1,
            indices1,
            weights1,
            overlap_event=dispatch_event1,
        )
        del qinput1, indices1, weights1

        moe_out0 = experts.prefilled_group_gemm(
            recv_count0,
            handle0.num_unaligned_recv_tokens_per_expert,
            handle0.recv_src_metadata,
            recv_x0,
            recv_indices0,
            recv_weights0,
            hidden_dtype=x0.dtype,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        del recv_x0

        combine_event0 = ElasticBuffer.capture()
        routed0, combine_hook0 = experts.prefill_combine(moe_out0, handle0, overlap_event=combine_event0)
        del moe_out0

        dispatch_hook1()
        moe_out1 = experts.prefilled_group_gemm(
            recv_count1,
            handle1.num_unaligned_recv_tokens_per_expert,
            handle1.recv_src_metadata,
            recv_x1,
            recv_indices1,
            recv_weights1,
            hidden_dtype=x1.dtype,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        del recv_x1

        combine_event1 = ElasticBuffer.capture()
        routed1, combine_hook1 = experts.prefill_combine(moe_out1, handle1, overlap_event=combine_event1)
        del moe_out1

        shared0 = self._ffn_shared_expert(x0, infer_state, layer_weight)
        combine_hook0()
        routed0.add_(shared0)
        output0 = self._hc_ffn_out(routed0, residual0, residual_mix0, post_mix0)

        shared1 = self._ffn_shared_expert(x1, infer_state1, layer_weight)
        if self.is_last_layer:
            combine_hook1()
            routed1.add_(shared1)
            output1 = self._hc_ffn_out(routed1, residual1, residual_mix1, post_mix1)
        else:

            def finish():
                combine_hook1()
                routed1.add_(shared1)

            infer_state1.hook = finish
            output1 = routed1, residual1, residual_mix1, post_mix1
        return output0, output1

    def overlap_tpsp_token_forward(
        self,
        input_embdings,
        input_embdings1,
        infer_state: DeepseekV4InferStateInfo,
        infer_state1: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
    ):
        experts = layer_weight.experts
        if not self.enable_ep_moe or use_sm100_mega_moe(experts.quant_method):
            input_embdings = self.token_forward(input_embdings, infer_state, layer_weight)
            input_embdings1 = self.token_forward(input_embdings1, infer_state1, layer_weight)
            return input_embdings, input_embdings1

        x0, residual0, residual_mix0, post_mix0 = self._hc_attn_in(input_embdings, layer_weight)
        x0 = self.token_attention_forward(x0, infer_state, layer_weight)
        x0, residual0, residual_mix0, post_mix0 = self._hc_ffn_in(x0, residual0, residual_mix0, post_mix0, layer_weight)
        x0 = self._tpsp_allgather(x0.view(-1, self.embed_dim_), infer_state)
        weights0, indices0 = self._select_experts(x0, infer_state, layer_weight)
        infer_state1.call_overlap_hook()

        shared0 = self._ffn_shared_expert(x0, infer_state, layer_weight)
        recv_x0, handle0, recv_weights0, dispatch_hook0 = experts.decode_dispatch_with_topk(x0, indices0, weights0)

        x1, residual1, residual_mix1, post_mix1 = self._hc_attn_in(input_embdings1, layer_weight)
        x1 = self.token_attention_forward(x1, infer_state1, layer_weight)
        x1, residual1, residual_mix1, post_mix1 = self._hc_ffn_in(x1, residual1, residual_mix1, post_mix1, layer_weight)
        x1 = self._tpsp_allgather(x1.view(-1, self.embed_dim_), infer_state1)
        weights1, indices1 = self._select_experts(x1, infer_state1, layer_weight)
        dispatch_hook0()

        shared1 = self._ffn_shared_expert(x1, infer_state1, layer_weight)
        recv_x1, handle1, recv_weights1, dispatch_hook1 = experts.decode_dispatch_with_topk(x1, indices1, weights1)

        expected_m = triton.cdiv(
            x0.shape[0] * get_global_world_size() * self.num_experts_per_tok,
            layer_weight.n_routed_experts,
        )
        moe_out0 = experts.decode_masked_group_gemm(
            recv_x0,
            handle0,
            x0.dtype,
            expected_m,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        del recv_x0

        dispatch_hook1()
        routed0, combine_hook0 = experts.decode_combine(moe_out0, handle0, recv_weights0)
        del moe_out0

        moe_out1 = experts.decode_masked_group_gemm(
            recv_x1,
            handle1,
            x1.dtype,
            expected_m,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        del recv_x1

        combine_hook0()
        routed0.add_(shared0)
        output0 = self._hc_ffn_out(routed0, residual0, residual_mix0, post_mix0)

        routed1, combine_hook1 = experts.decode_combine(moe_out1, handle1, recv_weights1)
        del moe_out1
        if self.is_last_layer:
            combine_hook1()
            routed1.add_(shared1)
            output1 = self._hc_ffn_out(routed1, residual1, residual_mix1, post_mix1)
        else:

            def finish():
                combine_hook1()
                routed1.add_(shared1)

            infer_state1.hook = finish
            output1 = routed1, residual1, residual_mix1, post_mix1
        return output0, output1

    # ------------------------------------------------------------------ shared projections / cache
    def _norm_rope_and_cache_kv(self, kv, infer_state, layer_weight):
        from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa

        state = infer_state.swa_state
        swa, _ = infer_state.get_att_kv(self.layer_num_)
        # 一次完成 RMSNorm、RoPE、FP8 打包和 SWA 写入。
        fused_kv_norm_rope_to_swa(
            kv,
            layer_weight.kv_norm_.weight,
            eps=self.eps_,
            cos_table=self.rope.cos_cached,
            sin_table=self.rope.sin_cached,
            position_ids=infer_state.position_ids,
            swa_write_slots=infer_state.dsv4_swa_write_slots,
            swa_runtime_write_slots=infer_state.dsv4_swa_runtime_write_slots,
            swa_kv_buffer=swa,
            swa_page_token_num=state.config.page_token_size,
            req_to_swa=state.get_layer_view(logical_layer_id=self.layer_num_),
        )

    def _get_qkv(
        self,
        input: torch.Tensor,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
    ):
        input = self._tpsp_allgather(input=input, infer_state=infer_state)

        qkv = layer_weight.wq_a_wkv_.mm(input)
        qa = layer_weight.q_norm_(qkv[:, : -self.head_dim_], eps=self.eps_)
        q = self._project_q(qa, infer_state, layer_weight)
        self._norm_rope_and_cache_kv(qkv[:, -self.head_dim_ :], infer_state, layer_weight)
        return q, qa, input

    def _alloc_q(self, tokens, infer_state, like):
        if infer_state.is_prefill:
            return infer_state.dsv4_workspace.get_flashmla_prefill_q(tokens)
        q = self.alloc_tensor((tokens, self.flashmla_q_head_num_, self.head_dim_), dtype=like.dtype, device=like.device)
        q[:, self.tp_q_head_num_ :, :].zero_()
        return q

    def _project_q(self, qa, infer_state, layer_weight):
        from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_q_norm_rope

        tokens = qa.shape[0]
        q_in = layer_weight.wq_b_.mm(qa).view(tokens, self.tp_q_head_num_, self.head_dim_)
        q = self._alloc_q(tokens, infer_state, q_in)
        fused_q_norm_rope(
            q_in,
            q[:, : self.tp_q_head_num_, :],
            eps=self.eps_,
            cos_table=self.rope.cos_cached,
            sin_table=self.rope.sin_cached,
            position_ids=infer_state.position_ids,
        )
        return q

    def _get_o(self, o, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight):
        # o: [T, tp_q_head_num_, head_dim_] after inverse rope -> grouped low-rank O -> [T, embed_dim_]
        inverse_rotary_emb(
            o[..., -self.qk_rope_head_dim :],
            cos_table=self.rope.cos_cached,
            sin_table=self.rope.sin_cached,
            position_ids=infer_state.position_ids,
        )
        T = o.shape[0]
        if layer_weight.o_proj_use_mm:
            o = layer_weight.wo_a_.mm(o.reshape(T, -1))  # [T, o_lora]
        else:
            o = o.reshape(T, self.tp_groups, -1).transpose(0, 1)  # [groups, T, per_group_in]
            o_lora_rank = layer_weight.wo_a_.weight.shape[2]
            output = self.alloc_tensor((T, self.tp_groups, o_lora_rank), dtype=o.dtype)
            layer_weight.wo_a_.bmm(o, out=output.transpose(0, 1))
            o = output.view(T, self.tp_groups * o_lora_rank)
        o = layer_weight.wo_b_.mm(o)
        return self._tpsp_reduce(input=o, infer_state=infer_state)

    # ------------------------------------------------------------------ attention (prefill)
    def context_attention_forward(
        self, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight
    ):
        # _get_qkv writes the chunk's packed latent into the swa pool (fused kernel) before
        # attention reads it back via request-owned SWA indices (this custom forward bypasses the
        # tpl _post_cache_kv path).
        q, q_lora, full_x = self._get_qkv(x, infer_state, layer_weight)
        o = self._context_attention_wrapper_run(q, q_lora, full_x, infer_state, layer_weight)
        return self._get_o(o, infer_state, layer_weight)

    def _context_attention_wrapper_run(
        self, q, q_lora, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight
    ):
        if torch.cuda.is_current_stream_capturing():
            _q = tensor_to_no_ref_tensor(q)
            _q_lora = tensor_to_no_ref_tensor(q_lora)
            _x = tensor_to_no_ref_tensor(x)

            pre_capture_graph = infer_state.prefill_cuda_graph_get_current_capture_graph()
            pre_capture_graph.__exit__(None, None, None)

            infer_state.prefill_cuda_graph_create_graph_obj()
            infer_state.prefill_cuda_graph_get_current_capture_graph().__enter__()
            # Same graph-split output handoff as the template, but avoid its dry-run because
            # DSV4 attention mutates compressor/cache state before returning.
            o = self.alloc_tensor((q.shape[0], q.shape[1], self.head_dim_), dtype=q.dtype, device=q.device)
            _o = tensor_to_no_ref_tensor(o)

            def att_func(new_infer_state: DeepseekV4InferStateInfo):
                self._context_attention_kernel(_q, _q_lora, _x, new_infer_state, layer_weight, out=_o)
                return

            infer_state.prefill_cuda_graph_add_cpu_runnning_func(func=att_func, after_graph=pre_capture_graph)
            return o[:, : self.tp_q_head_num_]

        return self._context_attention_kernel(q, q_lora, x, infer_state, layer_weight)

    def _compress_and_index(self, q_lora, x, infer_state: DeepseekV4InferStateInfo, layer_weight):
        c4_aux = infer_state.dsv4_workspace.c4_prefill_aux if infer_state.dsv4_workspace is not None else None
        if (
            infer_state.is_prefill
            and self.compress_ratio == 4
            and c4_aux is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            aux_stream = self.get_prefill_aux_stream()
            main_stream = torch.cuda.current_stream()
            aux_stream.wait_stream(main_stream)  # aux waits for x / q_lora produced on main
            with torch.cuda.stream(aux_stream):
                # x / q_lora are main-allocated and read here -> record so the allocator won't reuse them.
                x.record_stream(aux_stream)
                q_lora.record_stream(aux_stream)
                self.index_infer.write_indexer_k(
                    x,
                    infer_state,
                    layer_weight,
                    use_custom_tensor_manager=False,
                    c4_aux_workspace=c4_aux,
                )
                meta = self.index_infer.build_metadata(
                    x,
                    q_lora,
                    infer_state,
                    layer_weight,
                    use_custom_tensor_manager=False,
                    c4_aux_workspace=c4_aux,
                )
            self.compressor.compress(x, infer_state, layer_weight)
            main_stream.wait_stream(aux_stream)  # join before prefill_att reads the indices / latent KV
            # C4 indices and lengths are allocated on aux and consumed on main.
            meta["extra_indices"].record_stream(main_stream)
            meta["extra_lengths"].record_stream(main_stream)
            return meta

        self.compressor.compress(x, infer_state, layer_weight)
        # write c4 Lightning-Indexer keys BEFORE build_metadata so the scorer reads fresh+accumulated entries.
        self.index_infer.write_indexer_k(x, infer_state, layer_weight)
        return self.index_infer.build_metadata(x, q_lora, infer_state, layer_weight)

    def _context_attention_kernel(
        self,
        q,
        q_lora,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        out=None,
    ):
        meta = self._compress_and_index(q_lora, x, infer_state, layer_weight)
        if out is None:
            out = self.alloc_tensor((q.shape[0], q.shape[1], self.v_head_dim), dtype=q.dtype, device=q.device)
        inputs = self._sparse_att_inputs(q, meta, infer_state, layer_weight)
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role, "prefill", self.layer_num_, microbatch_index=infer_state.microbatch_index
        )
        out = backend.forward(infer_state, infer_state.att_metadata[backend.att_config], inputs, out=out)
        return out[:, : self.tp_q_head_num_]

    # ------------------------------------------------------------------ attention (decode)
    def token_attention_forward(
        self, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight
    ):
        q, q_lora, full_x = self._get_qkv(x, infer_state, layer_weight)
        o = self._token_attention_kernel(q, q_lora, full_x, infer_state, layer_weight)
        return self._get_o(o, infer_state, layer_weight)

    def _token_attention_kernel(
        self, q, q_lora, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight
    ):
        meta = self._compress_and_index(q_lora, x, infer_state, layer_weight)
        out = torch.empty((q.shape[0], q.shape[1], self.v_head_dim), dtype=q.dtype, device=q.device)
        inputs = self._sparse_att_inputs(q, meta, infer_state, layer_weight)
        backend = infer_state.attention_backend_manager.get_backend(
            infer_state.att_state_role, "decode", self.layer_num_, microbatch_index=infer_state.microbatch_index
        )
        out = backend.forward(infer_state, infer_state.att_metadata[backend.att_config], inputs, out=out)
        return out[:, : self.tp_q_head_num_]

    def _sparse_att_inputs(self, q, meta, infer_state: DeepseekV4InferStateInfo, layer_weight):
        """FlashMLA views of the layer's packed caches, with the indexer's selection and the layer's sink."""
        swa_packed, compressed_packed = infer_state.get_att_kv(self.layer_num_)
        compressed_cache = None
        if compressed_packed is not None:
            compressed_cache = infer_state.get_compressed_kv_state(self.layer_num_).config.get_attention_view(
                packed_kv=compressed_packed
            )
        return CxSWAAttInputs(
            q=q,
            swa_cache=infer_state.swa_state.config.get_attention_view(packed_kv=swa_packed),
            swa_indices=meta["swa_indices"],
            swa_lengths=meta["swa_lengths"],
            compressed_cache=compressed_cache,
            compressed_indices=meta.get("extra_indices"),
            compressed_lengths=meta.get("extra_lengths"),
            sink_logits=layer_weight.attn_sink_.weight,
        )

    # ------------------------------------------------------------------ moe
    def _ffn_shared_expert(
        self,
        input,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        use_custom_tm: bool = True,
    ):
        input = input.view(-1, self.embed_dim_)
        alloc_fn = (
            self.alloc_tensor
            if use_custom_tm
            else lambda shape, dtype: torch.empty(size=shape, dtype=dtype, device=input.device)
        )
        gate_up = layer_weight.gate_up_proj.mm(input, use_custom_tensor_mananger=use_custom_tm)
        if (
            isinstance(layer_weight.down_proj.quant_method, DeepGEMMFP8w8a8B128QuantizationMethod)
            and layer_weight.down_proj.quant_method.use_ue8m0_scales
            and not layer_weight.down_proj.quant_method.use_packed_ue8m0
        ):
            shared, scale = silu_and_mul_quant_fp8(
                gate_up,
                layer_weight.down_proj.quant_method.block_size,
                layer_weight.down_proj.mm_param.weight.dtype,
                limit=self.swiglu_limit,
                alloc_func=alloc_fn,
            )
            shared.scale = scale
            del gate_up
            # FP8 输入不再携带原始激活 dtype，由调用方保留浮点输出类型。
            out = alloc_fn((input.size(0), layer_weight.down_proj.mm_param.weight.shape[0]), input.dtype)
            return layer_weight.down_proj.mm(shared, out=out, use_custom_tensor_mananger=use_custom_tm)
        shared = alloc_fn((input.size(0), gate_up.size(1) // 2), input.dtype)
        silu_and_mul_fwd(
            gate_up,
            shared,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        del gate_up
        return layer_weight.down_proj.mm(shared, use_custom_tensor_mananger=use_custom_tm)

    def _ffn_mega_moe(
        self,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        topk_weights,
        topk_indices,
    ):
        # Mega MoE fuses combine, so the shared expert runs before the routed experts.
        shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight)
        routed = layer_weight.experts.experts_with_topk(
            input_tensor=x,
            topk_weights=topk_weights,
            topk_ids=topk_indices,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        return routed + shared

    def _ffn_tp(
        self,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        topk_weights,
        topk_indices,
    ):
        # A fused shared expert is applied inside the routed kernel. Triton may overwrite x,
        # so a standalone shared expert still runs first.
        experts = layer_weight.experts
        fused_shared = getattr(layer_weight, "num_fused_shared_experts", 0) > 0
        shared = None
        if not fused_shared:
            shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight)
        out = experts.experts_with_topk(
            input_tensor=x,
            topk_weights=topk_weights,
            topk_ids=topk_indices,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        if shared is not None:
            out = out + shared
        return self._tpsp_reduce(input=out, infer_state=infer_state)

    def _get_se_overlap_state(
        self, device: torch.device
    ) -> Tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
        state = getattr(self, "_se_overlap_state", None)
        if state is None:
            state = (
                torch.cuda.Stream(device=device),
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            )
            self._se_overlap_state = state
        return state

    def _launch_shared_expert_async(
        self,
        x: torch.Tensor,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
    ) -> Tuple[torch.Tensor, torch.cuda.Event]:
        main_stream = torch.cuda.current_stream(x.device)
        se_stream, ev_fork, ev_done = self._get_se_overlap_state(device=x.device)
        ev_fork.record(main_stream)
        se_stream.wait_event(ev_fork)
        x.record_stream(se_stream)
        with torch.cuda.stream(se_stream):
            shared = self._ffn_shared_expert(
                input=x,
                infer_state=infer_state,
                layer_weight=layer_weight,
                use_custom_tm=False,
            )
            ev_done.record(se_stream)
        shared.record_stream(main_stream)
        return shared, ev_done

    def _ffn_ep(
        self,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        topk_weights,
        topk_indices,
        early_shared: Optional[Tuple[torch.Tensor, torch.cuda.Event]] = None,
    ):
        experts = layer_weight.experts
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_nvls_trtllm import (
            nvls_trtllm_moe_impl,
            use_sm103_nvls_trtllm_moe,
        )

        if use_sm103_nvls_trtllm_moe(
            quant_method=getattr(experts, "quant_method", None),
            is_prefill=bool(infer_state.is_prefill),
            num_experts=layer_weight.n_routed_experts,
            topk=self.num_experts_per_tok,
            w13=getattr(experts, "w13", None),
        ):
            # 环境变量 LIGHTLLM_NVLS_SE_OVERLAP（默认 False，重启生效，遵循 enable_env_vars: ON/TRUE/1）：
            # 作用：在 NVLS TRTLLM-Gen FP4 MoE 路径下，将 shared expert 放到独立 CUDA side stream 与路由 MoE 并行执行。
            # 约束：仅在 LIGHTLLM_TRTLLM_NVLS_MOE=1 时生效；side stream 禁用 custom tensor manager 以避免跨流显存复用竞态。
            if early_shared is not None:
                shared, ev_done = early_shared
            elif enable_env_vars("LIGHTLLM_NVLS_SE_OVERLAP"):
                shared, ev_done = self._launch_shared_expert_async(
                    x=x,
                    infer_state=infer_state,
                    layer_weight=layer_weight,
                )
            else:
                shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight)
                ev_done = None
            return nvls_trtllm_moe_impl(
                hidden_states=x,
                w13=experts.w13,
                w2=experts.w2,
                topk_weights=topk_weights,
                topk_ids=topk_indices,
                layer_idx=self.layer_idx_,
                is_prefill=bool(infer_state.is_prefill),
                infer_state=infer_state,
                activation_clamp=self.swiglu_limit,
                shared_out=shared,
                shared_ready_event=ev_done,
            )
        if use_sm100_mega_moe(experts.quant_method):
            return self._ffn_mega_moe(x, infer_state, layer_weight, topk_weights, topk_indices)
        return experts.experts_with_topk(
            input_tensor=x,
            topk_weights=topk_weights,
            topk_ids=topk_indices,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
            shared_expert_func=lambda: self._ffn_shared_expert(x, infer_state, layer_weight),
        )

    def _ffn(self, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight):
        x = x.view(-1, self.embed_dim_)
        x = self._tpsp_allgather(input=x, infer_state=infer_state)
        early_shared = None
        # 环境变量 LIGHTLLM_NVLS_SE_EARLY（默认 False，重启生效，遵循 enable_env_vars: ON/TRUE/1）：
        # 作用：在 decode 阶段将 shared expert 提前至 router 选专家之前在 side stream 发射，与 router + NVLS AllGather 并行。
        # 约束：仅在 enable_ep_moe 且 LIGHTLLM_TRTLLM_NVLS_MOE=1 的 decode 路径下生效。
        if (
            self.enable_ep_moe
            and not infer_state.is_prefill
            and enable_env_vars("LIGHTLLM_NVLS_SE_EARLY")
            and enable_env_vars("LIGHTLLM_TRTLLM_NVLS_MOE")
        ):
            early_shared = self._launch_shared_expert_async(
                x=x,
                infer_state=infer_state,
                layer_weight=layer_weight,
            )
        topk_weights, topk_indices = self._select_experts(x, infer_state, layer_weight)
        if self.enable_ep_moe:
            return self._ffn_ep(
                x=x,
                infer_state=infer_state,
                layer_weight=layer_weight,
                topk_weights=topk_weights,
                topk_indices=topk_indices,
                early_shared=early_shared,
            )
        return self._ffn_tp(x, infer_state, layer_weight, topk_weights, topk_indices)

    def _select_experts(self, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight):
        num_tokens = x.shape[0]
        logits = self.alloc_tensor((num_tokens, layer_weight.n_routed_experts), dtype=torch.float32, device=x.device)
        layer_weight.gate_weight_.mm(x, out=logits)
        correction_bias = None
        bias_vl = None
        input_ids = None
        tid2eid = None
        image_token_start = 0
        indices_dtype = torch.int64
        if self.is_hash:
            tid2eid = layer_weight.gate_tid2eid_.weight
            indices_dtype = tid2eid.dtype
            input_ids = infer_state.input_ids.to(dtype=indices_dtype)
        else:
            correction_bias = layer_weight.gate_bias_.weight
        if self.has_vision and infer_state.is_prefill:
            bias_vl = layer_weight.gate_bias_vl_.weight
            image_token_start = self.vocab_size
            if input_ids is None:
                input_ids = infer_state.input_ids

        topk_weights = self.alloc_tensor(
            (num_tokens, self.num_experts_per_tok), dtype=torch.float32, device=logits.device
        )
        topk_indices = self.alloc_tensor(
            (num_tokens, self.num_experts_per_tok), dtype=indices_dtype, device=logits.device
        )
        topk_softplus_sqrt(
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            logits=logits,
            routed_scaling_factor=self.routed_scaling_factor,
            correction_bias=correction_bias,
            input_ids=input_ids,
            tid2eid=tid2eid,
            bias_vl=bias_vl,
            image_token_start=image_token_start,
        )
        return topk_weights, topk_indices
