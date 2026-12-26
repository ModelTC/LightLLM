import os
import torch

from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer
from lightllm.common.basemodel.triton_kernel.mhc import (
    hc_post,
    hc_post_pre_norm,
    shifted_hc_pre_norm,
)
from lightllm.common.quantization.deepgemm import DeepGEMMFP8w8a8B128QuantizationMethod
from lightllm.common.quantization.w8a8 import FP8w8a8B128TritonQuantizationMethod
from .indexer import DeepseekV41IndexInfer
from ..engram import apply_engram_to_streams, get_engram_prefill_prefetch_max_rows
from ..infer_struct import DeepseekV41InferStateInfo
from ..layer_weights.transformer_layer_weight import DeepseekV41TransformerLayerWeight
from ..prefill_cp import is_deepseek_v41_prefill_cp_enabled
from ..triton_kernel.attention import (
    compress_and_normalize_kv_pairs,
    gather_decoder_activations,
    rotate_and_cache_compressed_kv,
)
from ..triton_kernel.q_rope import apply_attention_query_rope


class DeepseekV41TransformerLayerInfer(DeepseekV4TransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.is_kv_source = layer_num in network_config["kv_source_layer_ids"]
        self.decoder_start_layer = max(network_config["kv_source_layer_ids"])
        self.next_engram = None
        self.engram_layer_index = (
            network_config["engram_layer_ids"].index(layer_num)
            if layer_num in network_config["engram_layer_ids"]
            else None
        )
        next_layer = layer_num + 1
        engram_layers = set(network_config.get("engram_layer_ids") or ())
        dspark_target_layers = set(network_config.get("dspark_target_layer_ids") or ())
        # Defer FFN hc_post into the next layer's _hc_attn_in when the next layer does not
        # inspect materialized streams (Engram, YoCo decoder boundary, DSpark hidden collector,
        # or final post-layer head; is_last_layer is checked dynamically in _hc_ffn_out so
        # DSpark draft subclasses that recompute is_last_layer after super().__init__ stay safe).
        self._can_defer_ffn_post = (
            next_layer not in engram_layers
            and next_layer != self.decoder_start_layer
            and next_layer not in dspark_target_layers
        )

    def _get_attn_tp_world_size(self) -> int:
        if "draft_layer_start_id" in self.network_config_:
            return self.tp_world_size_
        if is_deepseek_v41_prefill_cp_enabled(dp_world_size=self.tp_world_size_):
            return 1
        return self.tp_world_size_

    def _init_compress_and_index(self):
        self.index_infer = DeepseekV41IndexInfer(self.layer_num_, self.network_config_)

    @staticmethod
    def _use_sm103_fused_attn_woa(layer_weight) -> bool:
        return (
            getattr(layer_weight, "_sm103_wo_a_fp8", None) is not None
            and getattr(layer_weight, "_sm103_wqb_permuted", False)
        )

    def _sm103_fused_attn_woa_forward(
        self,
        q: torch.Tensor,
        q_lora: torch.Tensor,
        full_x: torch.Tensor,
        infer_state: DeepseekV41InferStateInfo,
        layer_weight: DeepseekV41TransformerLayerWeight,
        *,
        is_prefill: bool,
    ) -> torch.Tensor:
        import deep_gemm
        from flash_mla import fused_norm_rope_attn_rope_cast as fnr

        meta = self._compress_and_index(q_lora, full_x, infer_state, layer_weight)
        T = q.shape[0]
        if T == 0:
            return self.alloc_tensor((0, self.embed_dim_), dtype=q.dtype)

        att_state = infer_state.prefill_att_state if is_prefill else infer_state.decode_att_state
        backend = att_state.backend
        swa_packed, compressed_packed = backend.get_att_input_params(infer_state, self.layer_num_)
        swa_cache = backend.swa_config.get_attention_view(packed_kv=swa_packed)
        compressed_cache = (
            backend.compressed_configs[self.compress_ratio].get_attention_view(packed_kv=compressed_packed)
            if compressed_packed is not None
            else None
        )
        swa_indices = meta["swa_indices"]
        if swa_indices.ndim == 3:
            swa_indices = swa_indices[:, 0]
        extra_indices = meta.get("extra_indices")
        if extra_indices is not None and extra_indices.ndim == 3:
            extra_indices = extra_indices[:, 0]
        pos_i32 = (
            infer_state.position_ids
            if infer_state.position_ids.dtype == torch.int32
            else infer_state.position_ids.to(torch.int32)
        )
        cos_sin_cache = getattr(self, "_sm103_cos_sin_cache", None)
        if cos_sin_cache is None:
            cos_sin_cache = torch.cat([self.freqs_cis.real, self.freqs_cis.imag], dim=-1).contiguous()
            self._sm103_cos_sin_cache = cos_sin_cache

        out_fp8 = self.alloc_tensor((T, 8, 4096), dtype=torch.float8_e4m3fn)
        t_pad = ((T + 3) // 4) * 4
        out_sf = self.alloc_tensor((8, 32, t_pad), dtype=torch.int32).permute(2, 0, 1)[:T]
        fnr.decode(
            False,
            self.eps_,
            pos_i32,
            False,
            self.qk_rope_head_dim,
            cos_sin_cache,
            8,
            32,
            True,
            True,
            True,
            q,
            swa_cache,
            swa_indices,
            self.softmax_scale,
            self.v_head_dim,
            layer_weight.attn_sink_.weight,
            meta["swa_lengths"],
            compressed_cache,
            extra_indices,
            meta.get("extra_lengths"),
            out=(out_fp8, out_sf),
        )
        o_out = self.alloc_tensor((T, 8, 1024), dtype=q.dtype)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd",
            (out_fp8, out_sf),
            (layer_weight._sm103_wo_a_fp8, layer_weight._sm103_wo_a_sf),
            o_out,
            recipe=(1, 1, 32),
        )
        o = layer_weight.wo_b_.mm(o_out.view(T, 8192))
        if getattr(self, "attn_tp_world_size_", None) == 1 and getattr(self, "tp_world_size_", 1) > 1:
            return o
        return self._tpsp_reduce(input=o, infer_state=infer_state)

    def context_attention_forward(
        self, x, infer_state: DeepseekV41InferStateInfo, layer_weight: DeepseekV41TransformerLayerWeight
    ):
        if self._use_sm103_fused_attn_woa(layer_weight) and not torch.cuda.is_current_stream_capturing():
            q, q_lora, full_x = self._get_qkv(x, infer_state, layer_weight)
            return self._sm103_fused_attn_woa_forward(q, q_lora, full_x, infer_state, layer_weight, is_prefill=True)
        return super().context_attention_forward(x, infer_state, layer_weight)

    def token_attention_forward(
        self, x, infer_state: DeepseekV41InferStateInfo, layer_weight: DeepseekV41TransformerLayerWeight
    ):
        if self._use_sm103_fused_attn_woa(layer_weight):
            q, q_lora, full_x = self._get_qkv(x, infer_state, layer_weight)
            return self._sm103_fused_attn_woa_forward(q, q_lora, full_x, infer_state, layer_weight, is_prefill=False)
        return super().token_attention_forward(x, infer_state, layer_weight)

    def _get_qkv(
        self,
        input: torch.Tensor,
        infer_state: DeepseekV41InferStateInfo,
        layer_weight: DeepseekV41TransformerLayerWeight,
    ):
        q_in = getattr(input, "_sm103_fp8_q", None)
        qm = getattr(layer_weight.wq_a_wkv_, "quant_method", None)
        if (
            q_in is not None
            and isinstance(qm, DeepGEMMFP8w8a8B128QuantizationMethod)
            and qm.use_packed_ue8m0
            and qm.block_size == 32
        ):
            qkv = self.alloc_tensor((input.shape[0], layer_weight.wq_a_wkv_.mm_param.weight.shape[0]), dtype=input.dtype)
            layer_weight.wq_a_wkv_.mm(q_in, out=qkv)
        else:
            qkv = layer_weight.wq_a_wkv_.mm(input)
        wq_b = layer_weight.wq_b_
        wq_b_qm = getattr(wq_b, "quant_method", None)
        if (
            not infer_state.is_prefill
            and 1 <= input.shape[0] <= 512
            and self.tp_q_head_num_ == self.flashmla_q_head_num_
            and wq_b_qm is not None
            and getattr(wq_b_qm, "method_name", None) == "fp8w8a8-b32-deepgemm"
            and hasattr(wq_b_qm, "apply_rmsnorm")
        ):
            q_lora, q_flat = wq_b_qm.apply_rmsnorm(
                qkv[:, : -self.head_dim_].contiguous(),
                wq_b.mm_param,
                layer_weight.q_norm_,
                self.eps_,
            )
            q = q_flat.view(input.shape[0], self.tp_q_head_num_, self.head_dim_)
            if not self._use_sm103_fused_attn_woa(layer_weight):
                apply_attention_query_rope(q, q, self.freqs_cis, infer_state.position_ids)
        else:
            q_lora = layer_weight.q_norm_(qkv[:, : -self.head_dim_], eps=self.eps_)
            q = self._project_q(q_lora, infer_state, layer_weight)
        self._norm_rope_and_cache_kv(qkv[:, -self.head_dim_ :], infer_state, layer_weight)
        return q, q_lora, input

    def _norm_rope_and_cache_kv(self, kv, infer_state, layer_weight):
        from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa

        state = infer_state.swa_state
        att_state = infer_state.prefill_att_state if infer_state.is_prefill else infer_state.decode_att_state
        swa, _ = att_state.backend.get_att_input_params(infer_state, self.layer_num_)
        cp_plan = getattr(infer_state, "cp_plan", None) if infer_state.is_prefill else None
        if cp_plan is not None:
            kv = cp_plan.gather_to_global(kv, infer_state.dist_group, alloc_func=self.alloc_tensor)
            position_ids = infer_state.cp_global_position_ids
            swa_write_slots = infer_state.cp_global_swa_write_slots
            swa_runtime_write_slots = infer_state.cp_global_swa_runtime_write_slots
        else:
            position_ids = infer_state.position_ids
            swa_write_slots = infer_state.dsv4_swa_write_slots
            swa_runtime_write_slots = infer_state.dsv4_swa_runtime_write_slots
        fused_kv_norm_rope_to_swa(
            kv=kv,
            kv_norm_weight=layer_weight.kv_norm_.weight,
            eps=self.eps_,
            freqs_cis=self.freqs_cis,
            position_ids=position_ids,
            swa_write_slots=swa_write_slots,
            swa_runtime_write_slots=swa_runtime_write_slots,
            swa_kv_buffer=swa,
            swa_page_token_num=state.config.page_token_size,
            req_to_swa=state.get_layer_view(logical_layer_id=self.layer_num_),
            bf16_rounding=True,
            kv_layout=state.config.kv_layout,
        )

    def _project_q(self, q_lora, infer_state, layer_weight):
        wq_b = layer_weight.wq_b_
        tokens = q_lora.shape[0]
        shape = (tokens, self.tp_q_head_num_, self.head_dim_)
        if self.tp_q_head_num_ == self.flashmla_q_head_num_:
            q = wq_b.mm(q_lora).view(shape)
            q_in = q_heads = q
        elif isinstance(
            wq_b.quant_method, (FP8w8a8B128TritonQuantizationMethod, DeepGEMMFP8w8a8B128QuantizationMethod)
        ):
            # These FP8 GEMMs can write into the valid heads with the padded token stride.
            q = self._alloc_q(tokens, infer_state, q_lora)
            q_in = q_heads = q[:, : self.tp_q_head_num_, :]
            wq_b.mm(q_lora, out=q_heads.flatten(1))
        else:
            q_in = wq_b.mm(q_lora).view(shape)
            q = self._alloc_q(tokens, infer_state, q_in)
            q_heads = q[:, : self.tp_q_head_num_, :]
        if not self._use_sm103_fused_attn_woa(layer_weight):
            apply_attention_query_rope(q_in, q_heads, self.freqs_cis, infer_state.position_ids)
        return q

    def _hc_attn_in(self, input_embdings, infer_state, layer_weight):
        if isinstance(input_embdings, tuple) and len(input_embdings) == 5:
            layer_out, prev_residual, prev_res_mix, prev_post_mix, pre_mix = input_embdings
            if self.engram_layer_index is None:
                is_decode = not infer_state.is_prefill
                return hc_post_pre_norm(
                    layer_out,
                    prev_residual,
                    prev_res_mix,
                    prev_post_mix,
                    layer_weight.hc_attn_fn_.weight,
                    layer_weight.hc_attn_scale_.weight,
                    layer_weight.hc_attn_base_.weight,
                    layer_weight.attn_norm_.weight,
                    self.hc_mult,
                    self.eps_,
                    self.eps_,
                    self.hc_eps,
                    self.sinkhorn_iters,
                    previous_pre=pre_mix,
                    return_fp8_quant=is_decode,
                    overlap_stats=is_decode,
                )
            streams = hc_post(layer_out, prev_residual, prev_res_mix, prev_post_mix, streams=self.hc_mult)
        elif isinstance(input_embdings, tuple):
            streams, pre_mix = input_embdings
        else:
            streams = input_embdings
            pre_mix = streams.new_zeros((streams.shape[0], self.hc_mult), dtype=torch.float32)
            pre_mix[:, 0] = 1
        if self.engram_layer_index is not None:
            streams = streams.view(-1, self.hc_mult, self.embed_dim_)
            streams = apply_engram_to_streams(
                streams,
                infer_state.engram_embedding_row_ids[:, self.engram_layer_index],
                layer_weight,
                self.eps_,
                infer_state.dist_group,
                local_embedding=infer_state.take_engram_embedding() if infer_state.engram_prefetch is not None else None,
                text_token_mask=infer_state.input_ids < self.vocab_size if self.has_vision else None,
                sort_rows=bool(infer_state.is_prefill),
            ).flatten(1)
        x, res_mix, post_mix, attn_pre = shifted_hc_pre_norm(
            streams,
            layer_weight.hc_attn_fn_.weight,
            layer_weight.hc_attn_scale_.weight,
            layer_weight.hc_attn_base_.weight,
            layer_weight.attn_norm_.weight,
            self.hc_mult,
            self.eps_,
            self.eps_,
            self.hc_eps,
            self.sinkhorn_iters,
            previous_pre=pre_mix,
        )
        return x, streams, res_mix, post_mix, attn_pre

    def _hc_ffn_in(self, x, residual, res_mix, post_mix, attn_pre, layer_weight, is_decode: bool = False):
        x, streams, res_mix, post_mix, ffn_pre = hc_post_pre_norm(
            x,
            residual,
            res_mix,
            post_mix,
            layer_weight.hc_ffn_fn_.weight,
            layer_weight.hc_ffn_scale_.weight,
            layer_weight.hc_ffn_base_.weight,
            layer_weight.ffn_norm_.weight,
            self.hc_mult,
            self.eps_,
            self.eps_,
            self.hc_eps,
            self.sinkhorn_iters,
            previous_pre=attn_pre,
            return_fp8_quant=is_decode,
            overlap_stats=is_decode,
        )
        return x, streams, res_mix, post_mix, ffn_pre

    def _hc_ffn_out(self, x, residual, res_mix, post_mix, ffn_pre):
        if not self.is_last_layer and getattr(self, "_can_defer_ffn_post", False):
            return (x, residual, res_mix, post_mix, ffn_pre)
        streams = hc_post(x, residual, res_mix, post_mix, streams=self.hc_mult)
        return streams, ffn_pre

    def context_forward(
        self, input_embdings, infer_state: DeepseekV41InferStateInfo, layer_weight: DeepseekV41TransformerLayerWeight
    ):
        if infer_state.skip_decoder and self.layer_num_ > self.decoder_start_layer:
            return input_embdings
        if infer_state.decoder_state is not None:
            infer_state = infer_state.decoder_state
        x, residual, res_mix, post_mix, attn_pre = self._hc_attn_in(input_embdings, infer_state, layer_weight)
        if self.is_kv_source:
            self._write_global_kv(x, infer_state, layer_weight)
        if self.layer_num_ == self.decoder_start_layer and not infer_state.return_all_prompt_logics:
            if infer_state.skip_decoder:
                # Under prefill CP, layer 20's _write_global_kv runs on each rank's
                # stream after the projected all-gather. Issue a stream-ordered CP
                # collective before returning so rank 0 cannot enqueue a PD transfer
                # from a peer replica before that replica's KV/Indexer-K writes land.
                if getattr(infer_state, "cp_plan", None) is not None:
                    from lightllm.distributed.communication_op import all_reduce

                    sync_buf = x.new_zeros((1,), dtype=torch.int32)
                    all_reduce(sync_buf, group=infer_state.dist_group, async_op=False)
                return (
                    x.new_empty((0, self.hc_mult * self.embed_dim_)),
                    x.new_empty((0, self.hc_mult), dtype=torch.float32),
                )
            if infer_state.decoder_is_dummy or getattr(infer_state, "yoco_decoder_tail_slice", False):
                if getattr(infer_state, "init_decoder_state", None) is not None:
                    rows = infer_state.init_decoder_state()
                    decoder_state = infer_state.decoder_state
                    decoder_cp_plan = getattr(decoder_state, "cp_plan", None)
                    if infer_state.decoder_is_dummy:
                        x = x[:1]
                        residual = residual[:1]
                        res_mix = res_mix[:1]
                        post_mix = post_mix[:1]
                        attn_pre = attn_pre[:1]
                    elif decoder_cp_plan is not None:
                        if decoder_cp_plan.parent_local_indices is not None:
                            x = decoder_cp_plan.slice_parent_local_activations(x, pad_value=0)
                            residual = decoder_cp_plan.slice_parent_local_activations(residual, pad_value=0)
                            res_mix = decoder_cp_plan.slice_parent_local_activations(res_mix, pad_value=0)
                            post_mix = decoder_cp_plan.slice_parent_local_activations(post_mix, pad_value=0)
                            attn_pre = decoder_cp_plan.slice_parent_local_activations(attn_pre, pad_value=0)
                    else:
                        x, residual, res_mix, post_mix, attn_pre = gather_decoder_activations(
                            rows, x, residual, res_mix, post_mix, attn_pre
                        )
                    infer_state = decoder_state
                else:
                    infer_state = infer_state.init_dummy_decoder_state()
                    x = x[:1]
                    residual = residual[:1]
                    res_mix = res_mix[:1]
                    post_mix = post_mix[:1]
                    attn_pre = attn_pre[:1]
            elif getattr(infer_state, "yoco_encoder_only_swa_bound", False):
                if getattr(infer_state, "init_decoder_bound_only_state", None) is not None:
                    infer_state = infer_state.init_decoder_bound_only_state()
        if (
            self.next_engram is not None
            and infer_state.engram_stream is not None
            and infer_state.input_ids.shape[0] <= get_engram_prefill_prefetch_max_rows()
        ):
            infer_state.prefetch_engram(*self.next_engram)
        if os.getenv("LIGHTLLM_PROFILE_LAYER_BREAKDOWN", "0") == "1" and x.shape[0] >= 4096 and x.device.index == 0:
            _evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            _evs[0].record()
            x = self.context_attention_forward(x, infer_state, layer_weight)
            _evs[1].record()
            x, residual, res_mix, post_mix, ffn_pre = self._hc_ffn_in(
                x, residual, res_mix, post_mix, attn_pre, layer_weight
            )
            _evs[2].record()
            x = self._ffn(x, infer_state, layer_weight)
            _evs[3].record()
            _out = self._hc_ffn_out(x, residual, res_mix, post_mix, ffn_pre)
            _evs[4].record()
            _acc = getattr(infer_state, "_prof_layer_evs", None)
            if _acc is None:
                _acc = []
                infer_state._prof_layer_evs = _acc
            _acc.append((self.layer_num_, x.shape[0], _evs))
            if (self.layer_num_ == 19 and infer_state.skip_decoder) or self.layer_num_ == 39:
                torch.cuda.synchronize()
                att_ms = sum(e[0].elapsed_time(e[1]) for _, _, e in _acc)
                hcf_ms = sum(e[1].elapsed_time(e[2]) for _, _, e in _acc)
                ffn_ms = sum(e[2].elapsed_time(e[3]) for _, _, e in _acc)
                hco_ms = sum(e[3].elapsed_time(e[4]) for _, _, e in _acc)
                tot_ms = sum(e[0].elapsed_time(e[4]) for _, _, e in _acc)
                print(
                    f"[PROF_PREFILL] layers={len(_acc)} T={_acc[0][1]} skip={infer_state.skip_decoder} "
                    f"tot={tot_ms:.2f}ms attn={att_ms:.2f}ms hc_ffn_in={hcf_ms:.2f}ms ffn={ffn_ms:.2f}ms hc_out={hco_ms:.2f}ms",
                    flush=True,
                )
            return _out
        x = self.context_attention_forward(x, infer_state, layer_weight)
        x, residual, res_mix, post_mix, ffn_pre = self._hc_ffn_in(
            x, residual, res_mix, post_mix, attn_pre, layer_weight
        )
        x = self._ffn(x, infer_state, layer_weight)
        return self._hc_ffn_out(x, residual, res_mix, post_mix, ffn_pre)

    def token_forward(
        self, input_embdings, infer_state: DeepseekV41InferStateInfo, layer_weight: DeepseekV41TransformerLayerWeight
    ):
        x, residual, res_mix, post_mix, attn_pre = self._hc_attn_in(input_embdings, infer_state, layer_weight)
        if self.next_engram is not None:
            infer_state.prefetch_engram(*self.next_engram)
        x = self.token_attention_forward(x, infer_state, layer_weight)
        x, residual, res_mix, post_mix, ffn_pre = self._hc_ffn_in(
            x, residual, res_mix, post_mix, attn_pre, layer_weight, is_decode=True
        )
        x = self._ffn(x, infer_state, layer_weight)
        return self._hc_ffn_out(x, residual, res_mix, post_mix, ffn_pre)

    def _compress_and_index(self, q_lora, x, infer_state: DeepseekV41InferStateInfo, layer_weight):
        if self.is_kv_source and not infer_state.is_prefill:
            self._write_global_kv(x, infer_state, layer_weight)
        return self.index_infer.build_metadata(x, q_lora, infer_state, layer_weight)

    def _write_global_kv(self, x, infer_state: DeepseekV41InferStateInfo, layer_weight):
        ratio = self.compress_ratio
        projected = self.alloc_tensor(
            (x.shape[0], self.head_dim_ * ratio), dtype=torch.float32 if ratio == 2 else x.dtype, device=x.device
        )
        layer_weight.compressor_wkv_gate_.mm(x, out=projected)
        cp_plan = getattr(infer_state, "cp_plan", None) if infer_state.is_prefill else None
        if cp_plan is not None:
            projected = cp_plan.gather_to_global(projected, infer_state.dist_group, alloc_func=self.alloc_tensor)
            sparse_req_idx = infer_state.cp_global_dsv4_sparse_req_idx
            position_ids = infer_state.cp_global_position_ids
            mem_index = infer_state.cp_global_mem_index
        else:
            sparse_req_idx = infer_state.dsv4_sparse_req_idx
            position_ids = infer_state.position_ids
            mem_index = infer_state.mem_index
        if ratio == 2:
            kv_candidates, pooling_logits = projected.split(self.head_dim_, -1)
            latent = compress_and_normalize_kv_pairs(
                kv_candidates,
                pooling_logits,
                sparse_req_idx,
                position_ids,
                infer_state.get_compressor_state(self.layer_num_).get_layer_view(self.layer_num_),
                infer_state.req_manager.HOLD_REQUEST_ID,
                layer_weight.compressor_norm_.weight,
                self.eps_,
            )
        else:
            latent = layer_weight.compressor_norm_(projected, eps=self.eps_)
        # Main KV and indexer K share the normalized latent, with separate projections and RoPE.
        self.index_infer.write_indexer_k(
            latent, infer_state, layer_weight, mem_index=mem_index, position_ids=position_ids
        )
        compressed_cfg = infer_state.get_compressed_kv_state(self.layer_num_).config
        rotate_and_cache_compressed_kv(
            latent,
            self.freqs_cis,
            mem_index,
            position_ids,
            infer_state.get_compressed_kv_view(self.layer_num_).kv,
            ratio,
            compressed_cfg.block_token_size // ratio,
            kv_layout=compressed_cfg.kv_layout,
        )
