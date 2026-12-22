import os
import torch
import triton
from lightllm.common.basemodel import TransformerLayerInferTpl
from lightllm.common.basemodel.attention.base_att import AttControl
from lightllm.common.basemodel.moe_route_info_manager import get_moe_capture_callback
from lightllm.common.basemodel.triton_kernel.mhc import hc_post, hc_post_pre_norm, hc_pre_norm
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import use_sm100_mega_moe
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
)
from lightllm.common.quantization.deepgemm import DeepGEMMFP8w8a8B128QuantizationMethod
from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import DeepseekV4TransformerLayerWeight
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.dist_utils import get_global_world_size
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor
from .compressor import CompressorInfer
from .indexer import DeepseekV4IndexInfer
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
        # complex64 rope table for this layer's variant (sliding / compressed); set by
        # DeepseekV4TpPartModel._init_to_get_rotary once the tables are built. The full compress
        # cos/sin tables (compressor entry rope uses entry positions, not token positions) are
        # wired there too.
        self.freqs_cis = None
        self.cos_compress_table = None
        self.sin_compress_table = None
        self.num_experts_per_tok = network_config["num_experts_per_tok"]
        self.routed_scaling_factor = network_config["routed_scaling_factor"]
        self.swiglu_limit = float(network_config["swiglu_limit"])
        self.softmax_scale = (self.qk_nope_head_dim + self.qk_rope_head_dim) ** (-0.5)
        self.attn_tp_world_size_ = self._get_attn_tp_world_size()
        self.tp_q_head_num_ = self.num_heads // self.attn_tp_world_size_
        self.flashmla_q_head_num_ = self.tp_q_head_num_
        self.tp_groups = self.o_groups // self.attn_tp_world_size_
        self.enable_ep_moe = get_env_start_args().enable_ep_moe
        self._init_compress_and_index()

    def _get_attn_tp_world_size(self) -> int:
        return self.tp_world_size_

    def _init_compress_and_index(self):
        self.compressor = CompressorInfer(
            layer_idx=self.layer_num_, network_config=self.network_config_, tp_world_size=self.tp_world_size_
        )
        self.index_infer = DeepseekV4IndexInfer(
            layer_idx=self.layer_num_, network_config=self.network_config_, tp_world_size=self.tp_world_size_
        )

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
        weights0, indices0, _ = self._select_experts(x0, infer_state, layer_weight)

        indices0 = indices0.to(torch.long)
        qinput0 = experts.quantize_dispatch_input(x0)
        from deep_ep import ElasticBuffer

        dispatch_event0 = ElasticBuffer.capture()
        infer_state1.call_overlap_hook()

        x1, residual1, residual_mix1, post_mix1 = self._hc_attn_in(input_embdings1, layer_weight)
        x1 = self.context_attention_forward(x1, infer_state1, layer_weight)
        x1, residual1, residual_mix1, post_mix1 = self._hc_ffn_in(x1, residual1, residual_mix1, post_mix1, layer_weight)
        x1 = self._tpsp_allgather(x1.view(-1, self.embed_dim_), infer_state1)
        weights1, indices1, _ = self._select_experts(x1, infer_state1, layer_weight)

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
        weights0, indices0, _ = self._select_experts(x0, infer_state, layer_weight)
        infer_state1.call_overlap_hook()

        shared0 = self._ffn_shared_expert(x0, infer_state, layer_weight)
        recv_x0, handle0, recv_weights0, dispatch_hook0 = experts.decode_dispatch_with_topk(x0, indices0, weights0)

        x1, residual1, residual_mix1, post_mix1 = self._hc_attn_in(input_embdings1, layer_weight)
        x1 = self.token_attention_forward(x1, infer_state1, layer_weight)
        x1, residual1, residual_mix1, post_mix1 = self._hc_ffn_in(x1, residual1, residual_mix1, post_mix1, layer_weight)
        x1 = self._tpsp_allgather(x1.view(-1, self.embed_dim_), infer_state1)
        weights1, indices1, _ = self._select_experts(x1, infer_state1, layer_weight)
        dispatch_hook0()

        shared1 = self._ffn_shared_expert(x1, infer_state1, layer_weight)
        recv_x1, handle1, recv_weights1, dispatch_hook1 = experts.decode_dispatch_with_topk(x1, indices1, weights1)

        ep_state = getattr(experts, "expert_parallel_state", None)
        eplb = getattr(ep_state, "eplb", None)
        num_decode_experts = (
            ep_state.num_total_physical_experts
            if (eplb is not None and getattr(eplb, "enable_decode", False))
            else layer_weight.n_routed_experts
        )
        expected_m = triton.cdiv(
            x0.shape[0] * get_global_world_size() * self.num_experts_per_tok,
            num_decode_experts,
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
    def _select_rope(self, infer_state: DeepseekV4InferStateInfo):
        if self.compress_ratio:
            return infer_state.position_cos_compress, infer_state.position_sin_compress
        return infer_state.position_cos_sliding, infer_state.position_sin_sliding

    def _norm_rope_and_cache_kv(self, kv, infer_state, layer_weight):
        from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa

        state = infer_state.swa_state
        att_state = infer_state.prefill_att_state if infer_state.is_prefill else infer_state.decode_att_state
        swa, _ = att_state.backend.get_att_input_params(infer_state, self.layer_num_)
        # 一次完成 RMSNorm、RoPE、FP8 打包和 SWA 写入。
        fused_kv_norm_rope_to_swa(
            kv=kv,
            kv_norm_weight=layer_weight.kv_norm_.weight,
            eps=self.eps_,
            freqs_cis=self.freqs_cis,
            position_ids=infer_state.position_ids,
            swa_write_slots=infer_state.dsv4_swa_write_slots,
            swa_runtime_write_slots=infer_state.dsv4_swa_runtime_write_slots,
            swa_kv_buffer=swa,
            swa_page_token_num=state.config.page_token_size,
            req_to_swa=state.get_layer_view(logical_layer_id=self.layer_num_),
            kv_layout=state.config.kv_layout,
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
            self.eps_,
            self.freqs_cis,
            infer_state.position_ids,
        )
        return q

    def _get_o(self, o, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight):
        # o: [T, tp_q_head_num_, head_dim_] after inverse rope -> grouped low-rank O -> [T, embed_dim_]
        T = o.shape[0]
        use_sm103_wo_a = (
            not infer_state.is_prefill
            and not layer_weight.o_proj_use_mm
            and 1 <= T <= 32
            and self.tp_groups in (2, 4, 8)
            and self.head_dim_ == 512
            and self.qk_rope_head_dim == 64
            and self.freqs_cis is not None
            and o.dtype == torch.bfloat16
            and layer_weight.wo_a_.weight.shape[1] == 4096
            and layer_weight.wo_a_.weight.shape[2] == 1024
        )
        if use_sm103_wo_a:
            from lightllm.common.basemodel.cuda_kernel.dsv4_sm103 import (
                is_dsv4_sm103_available,
                wo_a_fused_bf16,
            )

            if is_dsv4_sm103_available():
                w_nk = getattr(layer_weight.wo_a_, "_sm103_wo_a_nk", None)
                freqs_f32 = getattr(self, "_sm103_freqs_cis_f32", None)
                if w_nk is None and not torch.cuda.is_current_stream_capturing():
                    w_nk = layer_weight.wo_a_.weight.transpose(1, 2).contiguous()
                    layer_weight.wo_a_._sm103_wo_a_nk = w_nk
                if freqs_f32 is None and not torch.cuda.is_current_stream_capturing():
                    freqs_f32 = torch.view_as_real(self.freqs_cis).reshape(-1, 64).contiguous()
                    self._sm103_freqs_cis_f32 = freqs_f32
                if w_nk is not None and freqs_f32 is not None and o.is_contiguous():
                    o_out = self.alloc_tensor((T, self.tp_groups * 1024), dtype=o.dtype)
                    o = wo_a_fused_bf16(
                        o.view(T, self.tp_groups, 4096),
                        w_nk,
                        freqs_f32,
                        infer_state.position_ids,
                        out=o_out,
                    )
                    o = layer_weight.wo_b_.mm(o)
                    if getattr(self, "attn_tp_world_size_", None) == 1 and getattr(self, "tp_world_size_", 1) > 1:
                        return o
                    return self._tpsp_reduce(input=o, infer_state=infer_state)
        position_cos, position_sin = self._select_rope(infer_state)
        inverse_rotary_emb(o[..., -self.qk_rope_head_dim :], position_cos, position_sin)
        if layer_weight.o_proj_use_mm:
            o = layer_weight.wo_a_.mm(o.reshape(T, -1))  # [T, o_lora]
        else:
            o = o.reshape(T, self.tp_groups, -1).transpose(0, 1)  # [groups, T, per_group_in]
            o_out = self.alloc_tensor((T, self.tp_groups, layer_weight.wo_a_.weight.shape[2]), dtype=o.dtype)
            layer_weight.wo_a_.bmm(o, out=o_out.transpose(0, 1))
            o = o_out.view(T, -1)  # [T, groups*o_lora]
        o = layer_weight.wo_b_.mm(o)
        if getattr(self, "attn_tp_world_size_", None) == 1 and getattr(self, "tp_world_size_", 1) > 1:
            return o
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
        cos_table, sin_table = self.cos_compress_table, self.sin_compress_table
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
                    cos_table,
                    sin_table,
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
            self.compressor.compress(x, infer_state, layer_weight, cos_table, sin_table)
            main_stream.wait_stream(aux_stream)  # join before prefill_att reads the indices / latent KV
            # C4 indices and lengths are allocated on aux and consumed on main.
            meta["extra_indices"].record_stream(main_stream)
            meta["extra_lengths"].record_stream(main_stream)
            return meta

        self.compressor.compress(x, infer_state, layer_weight, cos_table, sin_table)
        # write c4 Lightning-Indexer keys BEFORE build_metadata so the scorer reads fresh+accumulated entries.
        self.index_infer.write_indexer_k(x, infer_state, layer_weight, cos_table, sin_table)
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
        att_control = AttControl(
            nsa_prefill=True,
            nsa_prefill_dict={
                "compress_ratio": self.compress_ratio,
                "head_dim_v": self.v_head_dim,
                "softmax_scale": self.softmax_scale,
                "attn_sink": layer_weight.attn_sink_.weight,
                **meta,
            },
        )
        return infer_state.prefill_att_state.prefill_att(
            q=q,
            k=infer_state.prefill_att_state.backend.get_att_input_params(infer_state, self.layer_num_),
            v=None,
            att_control=att_control,
            alloc_func=self.alloc_tensor,
            out=out,
        )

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
        att_control = AttControl(
            nsa_decode=True,
            nsa_decode_dict={
                "compress_ratio": self.compress_ratio,
                "head_dim_v": self.v_head_dim,
                "softmax_scale": self.softmax_scale,
                "attn_sink": layer_weight.attn_sink_.weight,
                **meta,
            },
        )
        return infer_state.decode_att_state.decode_att(
            q=q,
            k=infer_state.decode_att_state.backend.get_att_input_params(infer_state, self.layer_num_),
            v=None,
            att_control=att_control,
        )

    # ------------------------------------------------------------------ moe
    def _ffn_shared_expert_prepare(
        self, input, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight,
        *, use_custom_tm: bool = True,
    ):
        alloc_fn = self.alloc_tensor if use_custom_tm else torch.empty
        q_in = getattr(input, "_sm103_fp8_q", None)
        if input.ndim != 2 or input.shape[1] != self.embed_dim_:
            input = input.view(-1, self.embed_dim_)
        qm_up = getattr(layer_weight.gate_up_proj, "quant_method", None)
        if (
            q_in is not None
            and isinstance(qm_up, DeepGEMMFP8w8a8B128QuantizationMethod)
            and qm_up.use_packed_ue8m0
            and qm_up.block_size == 32
        ):
            gate_up = alloc_fn((input.shape[0], layer_weight.gate_up_proj.mm_param.weight.shape[0]), dtype=input.dtype, device=input.device)
            layer_weight.gate_up_proj.mm(q_in, out=gate_up, use_custom_tensor_mananger=use_custom_tm)
        else:
            gate_up = layer_weight.gate_up_proj.mm(input, use_custom_tensor_mananger=use_custom_tm)
        qm_down = layer_weight.down_proj.quant_method
        if (
            isinstance(qm_down, DeepGEMMFP8w8a8B128QuantizationMethod)
            and qm_down.use_ue8m0_scales
        ):
            act_dtype = torch.float8_e4m3fn if layer_weight.down_proj.mm_param.weight.dtype == torch.uint8 else layer_weight.down_proj.mm_param.weight.dtype
            shared, scale = silu_and_mul_quant_fp8(
                gate_up,
                qm_down.block_size,
                act_dtype,
                limit=self.swiglu_limit,
                alloc_func=alloc_fn,
                use_ue8m0_scales=True,
                use_packed_ue8m0=qm_down.use_packed_ue8m0,
            )
            shared.scale = scale
            del gate_up
            return shared, input.dtype, True
        shared = alloc_fn((input.size(0), gate_up.size(1) // 2), dtype=input.dtype, device=input.device)
        silu_and_mul_fwd(
            gate_up,
            shared,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        del gate_up
        return shared, input.dtype, False

    def _ffn_shared_expert_down(
        self,
        shared_state,
        layer_weight: DeepseekV4TransformerLayerWeight,
        *, use_custom_tm: bool = True,
    ):
        alloc_fn = self.alloc_tensor if use_custom_tm else torch.empty
        shared, out_dtype, is_fp8 = shared_state
        if is_fp8:
            # FP8 输入不再携带原始激活 dtype，由调用方保留浮点输出类型。
            out = alloc_fn((shared.size(0), layer_weight.down_proj.mm_param.weight.shape[0]), dtype=out_dtype, device=shared.device)
            return layer_weight.down_proj.mm(shared, out=out, use_custom_tensor_mananger=use_custom_tm)
        return layer_weight.down_proj.mm(shared, use_custom_tensor_mananger=use_custom_tm)

    def _ffn_shared_expert(
        self, input, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight,
        *, use_custom_tm: bool = True,
    ):
        shared_state = self._ffn_shared_expert_prepare(input, infer_state, layer_weight, use_custom_tm=use_custom_tm)
        return self._ffn_shared_expert_down(shared_state, layer_weight, use_custom_tm=use_custom_tm)

    _SE_OVERLAP_STREAMS = {}

    @classmethod
    def _get_se_overlap_state(cls, device: torch.device):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        st = cls._SE_OVERLAP_STREAMS.get(dev_idx)
        if st is None:
            with torch.cuda.device(dev_idx):
                st = (torch.cuda.Stream(device=dev_idx), torch.cuda.Event(), torch.cuda.Event())
            cls._SE_OVERLAP_STREAMS[dev_idx] = st
        return st

    def _ffn_mega_moe(
        self,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        topk_weights,
        topk_indices,
    ):
        import os
        use_se_overlap = (
            not infer_state.is_prefill
            and os.getenv("LIGHTLLM_MEGA_MOE_SE_OVERLAP", "0").strip() != "0"
        )
        if use_se_overlap:
            main_stream = torch.cuda.current_stream(x.device)
            se_stream, ev_fork, ev_done = self._get_se_overlap_state(x.device)
            ev_fork.record(main_stream)
            se_stream.wait_event(ev_fork)
            x.record_stream(se_stream)
            q_in = getattr(x, "_sm103_fp8_q", None)
            if q_in is not None:
                q_in.record_stream(se_stream)
                if getattr(q_in, "scale", None) is not None:
                    q_in.scale.record_stream(se_stream)
            with torch.cuda.stream(se_stream):
                shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight, use_custom_tm=False)
                ev_done.record(se_stream)
            shared.record_stream(main_stream)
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
            main_stream.wait_event(ev_done)
            return routed.add_(shared)
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_nvls_trtllm import (
            nvls_trtllm_moe_impl,
            use_sm103_nvls_trtllm_moe,
        )

        experts = layer_weight.experts
        if use_sm103_nvls_trtllm_moe(
            getattr(experts, "quant_method", None),
            is_prefill=bool(infer_state.is_prefill),
            num_experts=layer_weight.n_routed_experts,
            topk=self.num_experts_per_tok,
            w13=getattr(experts, "w13", None),
        ):
            if os.getenv("LIGHTLLM_NVLS_SE_OVERLAP", "0").strip() != "0":
                main_stream = torch.cuda.current_stream(x.device)
                se_stream, ev_fork, ev_done = self._get_se_overlap_state(x.device)
                ev_fork.record(main_stream)
                se_stream.wait_event(ev_fork)
                x.record_stream(se_stream)
                q_in = getattr(x, "_sm103_fp8_q", None)
                if q_in is not None:
                    q_in.record_stream(se_stream)
                    if getattr(q_in, "scale", None) is not None:
                        q_in.scale.record_stream(se_stream)
                with torch.cuda.stream(se_stream):
                    shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight, use_custom_tm=False)
                    ev_done.record(se_stream)
                shared.record_stream(main_stream)
                return nvls_trtllm_moe_impl(
                    x,
                    experts.w13,
                    experts.w2,
                    topk_weights,
                    topk_indices,
                    layer_idx=self.layer_num_,
                    num_experts=layer_weight.n_routed_experts,
                    activation_clamp=self.swiglu_limit,
                    shared_out=shared,
                    shared_ready_event=ev_done,
                )
            shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight)
            return nvls_trtllm_moe_impl(
                x,
                experts.w13,
                experts.w2,
                topk_weights,
                topk_indices,
                layer_idx=self.layer_num_,
                num_experts=layer_weight.n_routed_experts,
                activation_clamp=self.swiglu_limit,
                shared_out=shared,
            )
        # Mega MoE fuses combine, so the shared expert runs before the routed experts.
        shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight)
        routed = experts.experts_with_topk(
            input_tensor=x,
            topk_weights=topk_weights,
            topk_ids=topk_indices,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
            alpha=1.0,
            limit=self.swiglu_limit,
            clamp_up_add_one=False,
        )
        return routed.add_(shared)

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

    def _ffn_ep(
        self,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        topk_weights,
        topk_indices,
        logical_topk_ids=None,
        early_shared=None,
    ):
        experts = layer_weight.experts
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_nvls_trtllm import (
            nvls_trtllm_moe_impl,
            use_sm103_nvls_trtllm_moe,
        )

        if use_sm103_nvls_trtllm_moe(
            getattr(experts, "quant_method", None),
            is_prefill=bool(infer_state.is_prefill),
            num_experts=layer_weight.n_routed_experts,
            topk=self.num_experts_per_tok,
            w13=getattr(experts, "w13", None),
        ):
            import os as _os
            if _os.getenv("LIGHTLLM_NVLS_SE_OVERLAP", "0").strip() != "0":
                if early_shared is not None:
                    shared, ev_done = early_shared
                else:
                    main_stream = torch.cuda.current_stream(x.device)
                    se_stream, ev_fork, ev_done = self._get_se_overlap_state(x.device)
                    ev_fork.record(main_stream)
                    se_stream.wait_event(ev_fork)
                    x.record_stream(se_stream)
                    q_in = getattr(x, "_sm103_fp8_q", None)
                    if q_in is not None:
                        q_in.record_stream(se_stream)
                        if getattr(q_in, "scale", None) is not None:
                            q_in.scale.record_stream(se_stream)
                    with torch.cuda.stream(se_stream):
                        shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight, use_custom_tm=False)
                        ev_done.record(se_stream)
                    shared.record_stream(main_stream)
                return nvls_trtllm_moe_impl(
                    x,
                    experts.w13,
                    experts.w2,
                    topk_weights,
                    topk_indices,
                    layer_idx=self.layer_num_,
                    num_experts=layer_weight.n_routed_experts,
                    activation_clamp=self.swiglu_limit,
                    shared_out=shared,
                    is_prefill=bool(infer_state.is_prefill),
                    infer_state=infer_state,
                    shared_ready_event=ev_done,
                )
            shared = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight)
            return nvls_trtllm_moe_impl(
                x,
                experts.w13,
                experts.w2,
                topk_weights,
                topk_indices,
                layer_idx=self.layer_num_,
                num_experts=layer_weight.n_routed_experts,
                activation_clamp=self.swiglu_limit,
                shared_out=shared,
                is_prefill=bool(infer_state.is_prefill),
                infer_state=infer_state,
            )
        if use_sm100_mega_moe(getattr(experts, "quant_method", None)):
            return self._ffn_mega_moe(x, infer_state, layer_weight, topk_weights, topk_indices)
        split_kwargs = {}
        if (
            "_ffn_shared_expert" not in self.__dict__
            and getattr(layer_weight, "gate_up_proj", None) is not None
            and getattr(layer_weight, "down_proj", None) is not None
        ):
            split_kwargs["shared_expert_dispatch_func"] = lambda: self._ffn_shared_expert_prepare(
                x, infer_state, layer_weight
            )
            split_kwargs["shared_expert_combine_func"] = lambda shared_state: self._ffn_shared_expert_down(
                shared_state, layer_weight
            )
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
            logical_topk_ids=logical_topk_ids,
            **split_kwargs,
        )

    def _ffn(self, x, infer_state: DeepseekV4InferStateInfo, layer_weight: DeepseekV4TransformerLayerWeight):
        q_in = getattr(x, "_sm103_fp8_q", None)
        moe_sf = getattr(x, "_sm103_moe_sf", None)
        if x.ndim != 2 or x.shape[1] != self.embed_dim_:
            x = x.view(-1, self.embed_dim_)
        x = self._tpsp_allgather(input=x, infer_state=infer_state)
        if q_in is not None and x.shape[0] == q_in.shape[0] and getattr(x, "_sm103_fp8_q", None) is None:
            x._sm103_fp8_q = q_in
        if moe_sf is not None and x.shape[0] == moe_sf.shape[0] and getattr(x, "_sm103_moe_sf", None) is None:
            x._sm103_moe_sf = moe_sf
        experts = getattr(layer_weight, "experts", None)
        ep_state = getattr(experts, "expert_parallel_state", None)
        eplb = getattr(ep_state, "eplb", None)
        has_eplb = eplb is not None and (infer_state.is_prefill is True or getattr(eplb, "enable_decode", False))
        need_logical_ids = has_eplb and get_moe_capture_callback(infer_state, self.layer_num_) is not None
        early_shared = None
        if (
            self.enable_ep_moe
            and not infer_state.is_prefill
            and os.getenv("LIGHTLLM_NVLS_SE_EARLY", "0").strip() == "1"
            and os.getenv("LIGHTLLM_NVLS_SE_OVERLAP", "0").strip() != "0"
            and getattr(layer_weight, "shared_gate_up_weight_", None) is not None
        ):
            from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_nvls_trtllm import (
                use_sm103_nvls_trtllm_moe,
            )
            if use_sm103_nvls_trtllm_moe(
                getattr(experts, "quant_method", None),
                is_prefill=False,
                num_experts=layer_weight.n_routed_experts,
                topk=self.num_experts_per_tok,
                w13=getattr(experts, "w13", None),
            ):
                main_stream = torch.cuda.current_stream(x.device)
                se_stream, ev_fork, ev_done = self._get_se_overlap_state(x.device)
                ev_fork.record(main_stream)
                se_stream.wait_event(ev_fork)
                x.record_stream(se_stream)
                _q_in = getattr(x, "_sm103_fp8_q", None)
                if _q_in is not None:
                    _q_in.record_stream(se_stream)
                    if getattr(_q_in, "scale", None) is not None:
                        _q_in.scale.record_stream(se_stream)
                with torch.cuda.stream(se_stream):
                    _sh = self._ffn_shared_expert(input=x, infer_state=infer_state, layer_weight=layer_weight, use_custom_tm=False)
                    ev_done.record(se_stream)
                _sh.record_stream(main_stream)
                early_shared = (_sh, ev_done)
        topk_weights, topk_indices, logical_topk_ids = self._select_experts(
            x, infer_state, layer_weight, return_logical_ids=need_logical_ids
        )
        if self.enable_ep_moe:
            return self._ffn_ep(
                x,
                infer_state,
                layer_weight,
                topk_weights,
                topk_indices,
                logical_topk_ids=logical_topk_ids,
                early_shared=early_shared,
            )
        return self._ffn_tp(x, infer_state, layer_weight, topk_weights, topk_indices)

    def _select_experts(
        self,
        x,
        infer_state: DeepseekV4InferStateInfo,
        layer_weight: DeepseekV4TransformerLayerWeight,
        return_logical_ids: bool = False,
    ):
        num_tokens = x.shape[0]
        logits = self.alloc_tensor((num_tokens, layer_weight.n_routed_experts), dtype=torch.float32, device=x.device)
        _used_dg_router = False
        _gw_param = getattr(layer_weight.gate_weight_, "mm_param", None)
        _gw_tensor = getattr(_gw_param, "weight", None) if _gw_param is not None else getattr(layer_weight.gate_weight_, "weight", None)
        if (
            not infer_state.is_prefill
            and 1 <= num_tokens <= 512
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and _gw_tensor is not None
            and _gw_tensor.dtype == torch.bfloat16
        ):
            w_nk = getattr(layer_weight.gate_weight_, "_dg_w_nk", None)
            if w_nk is None and not torch.cuda.is_current_stream_capturing():
                w_nk = (_gw_tensor.t() if _gw_tensor.shape[0] == x.shape[1] else _gw_tensor).contiguous()
                layer_weight.gate_weight_._dg_w_nk = w_nk
            if w_nk is not None and w_nk.shape == (layer_weight.n_routed_experts, x.shape[1]):
                if os.getenv("LIGHTLLM_CUDNN_ROUTER", "0").strip() == "1":
                    import flashinfer

                    flashinfer.mm_bf16(x, w_nk.t(), out=logits, out_dtype=torch.float32, backend="cudnn")
                    _used_dg_router = True
                else:
                    import deep_gemm

                    deep_gemm.bf16_gemm_nt(x, w_nk, logits)
                    _used_dg_router = True
        if not _used_dg_router:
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

        valid_rows = getattr(infer_state, "dsv4_moe_valid_rows", None)
        experts = getattr(layer_weight, "experts", None)
        ep_state = getattr(experts, "expert_parallel_state", None)
        eplb = getattr(ep_state, "eplb", None)
        decode_counter = (
            getattr(experts, "_decode_route_counter", None) if infer_state.is_prefill is False else None
        )
        if eplb is not None and (infer_state.is_prefill is True or getattr(eplb, "enable_decode", False)):
            from lightllm.models.deepseek_v4.triton_kernel.moe_topk import deepseek_v4_eplb_topk

            record_load = bool(eplb.recording and infer_state.is_prefill is True)
            need_logical_ids = bool(return_logical_ids or decode_counter is not None)
            weights, physical_ids, logical_ids = deepseek_v4_eplb_topk(
                logits=logits,
                bias=correction_bias,
                input_tokens=input_ids,
                hash_indices_table=tid2eid,
                topk=self.num_experts_per_tok,
                routed_scaling_factor=self.routed_scaling_factor,
                logical_to_physical_map=eplb.logical_to_physical_map,
                logical_replica_count=eplb.logical_replica_count,
                expert_counter=eplb.route_counter,
                sample_index=eplb.next_sample_index() if record_load else 0,
                record_load=record_load,
                alloc_tensor_func=self.alloc_tensor,
                return_logical_ids=need_logical_ids,
                bias_vl=bias_vl,
                image_token_start=image_token_start,
                valid_rows=valid_rows,
            )
            if decode_counter is not None and logical_ids is not None:
                _accumulate_decode_route_counts(decode_counter, logical_ids)
            return weights, physical_ids, (logical_ids if return_logical_ids else None)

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
            valid_rows=valid_rows,
        )
        if (
            not infer_state.is_prefill
            and layer_weight.n_routed_experts == 384
            and self.num_experts_per_tok == 6
            and getattr(infer_state, "b_mtp_index", None) is not None
        ):
            _sg_eps = float(os.getenv("LIGHTLLM_SMOOTHGATE_EPS", "0.0") or "0.0")
            if _sg_eps > 0.0 and topk_indices.dtype == torch.int64 and topk_weights.dtype == torch.float32:
                _sg_mod = getattr(self, "_smoothgate_mod", None)
                if _sg_mod is None:
                    import importlib.util as _iu
                    from pathlib import Path as _Path

                    _so = _Path(__file__).resolve().parents[3] / "common/basemodel/cuda_kernel/dsv4_sm103/smoothgate_sm103.so"
                    _sp = _iu.spec_from_file_location("smoothgate_sm103", str(_so))
                    _sg_mod = _iu.module_from_spec(_sp)
                    _sp.loader.exec_module(_sg_mod)
                    self._smoothgate_mod = _sg_mod
                    _mode_str = os.getenv("LIGHTLLM_SMOOTHGATE_MODE", "smoothgate").strip().lower()
                    self._sg_mode = {"smoothgate": 0, "kflat": 1, "dflat": 2, "euclid": 3}.get(_mode_str, 0)
                    self._sg_batch_pool = int(os.getenv("LIGHTLLM_SMOOTHGATE_BATCH_POOL", "0") or "0")
                _sg_mod.smoothgate_causal_select(
                    topk_indices,
                    topk_weights,
                    infer_state.b_mtp_index,
                    384,
                    _sg_eps,
                    self._sg_mode,
                    self._sg_batch_pool,
                )
        if decode_counter is not None:
            _accumulate_decode_route_counts(decode_counter, topk_indices)
        return topk_weights, topk_indices, topk_indices if return_logical_ids else None


def _accumulate_decode_route_counts(decode_counter: torch.Tensor, expert_ids: torch.Tensor) -> None:
    """CUDA-Graph-safe logical expert count accumulation that ignores -1 HOLD/padding IDs."""
    flat_ids = expert_ids.reshape(-1).to(dtype=torch.long)
    num_experts = decode_counter.shape[0]
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    decode_counter.scatter_add_(
        0,
        flat_ids.clamp(min=0, max=num_experts - 1),
        valid_mask.to(dtype=torch.int64),
    )
