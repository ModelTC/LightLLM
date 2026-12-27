import torch

from lightllm.common.basemodel.triton_kernel.mhc.pre_norm import hc_pre_norm_shifted
from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer
from lightllm.common.basemodel.triton_kernel.mhc import hc_post, hc_post_pre_norm
from lightllm.models.deepseek_v4.triton_kernel.cache_io import (
    get_compressed_kv_buffer,
)
from ..engram import ENGRAM_PREFILL_CHUNK_ROWS, engram_forward, use_engram_prefill_prefetch
from ..infer_struct import DeepseekV41InferStateInfo
from ..layer_weights.transformer_layer_weight import DeepseekV41TransformerLayerWeight
from ..triton_kernel.attention import (
    pool_and_norm_pairs,
    destindex_copy_kv_dsv41,
    gather_decoder_activations,
)


class DeepseekV41TransformerLayerInfer(DeepseekV4TransformerLayerInfer):
    q_head_norm = False
    kv_bf16_rounding = True

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.is_kv_source = layer_num in network_config["kv_source_layer_ids"]
        self.next_engram = None
        self.prefill_next_engram = None
        self.decoder_start_layer = max(network_config["kv_source_layer_ids"])
        self.engram_index = (
            network_config["engram_layer_ids"].index(layer_num)
            if layer_num in network_config["engram_layer_ids"]
            else None
        )
        # Engram consumes completed streams before the next attention pre.
        self.defer_hc_post = layer_num + 1 not in network_config["engram_layer_ids"]

    def _hc_attn_in(self, input_embdings, infer_state, layer_weight):
        if isinstance(input_embdings, tuple) and len(input_embdings) == 5:
            # Finish the previous FFN post together with this layer's shifted pre.
            return hc_post_pre_norm(
                *input_embdings[:4],
                fn=layer_weight.hc_attn_fn_.weight,
                scale=layer_weight.hc_attn_scale_.weight,
                base=layer_weight.hc_attn_base_.weight,
                norm_weight=layer_weight.attn_norm_.weight,
                streams=self.hc_mult,
                rms_eps=self.eps_,
                norm_eps=self.eps_,
                hc_eps=self.hc_eps,
                sinkhorn_iters=self.sinkhorn_iters,
                previous_pre=input_embdings[4],
            )
        if isinstance(input_embdings, tuple):
            streams, pre_mix = input_embdings
        else:
            streams = input_embdings
            pre_mix = streams.new_zeros((streams.shape[0], self.hc_mult), dtype=torch.float32)
            pre_mix[:, 0] = 1
        if self.engram_index is not None:
            embedded = None
            prefetched_chunks = None
            if infer_state.engram_prefetch is not None:
                pf = infer_state.engram_prefetch
                infer_state.engram_prefetch = None
                if len(pf) == 4 and pf[0] == "prefill_chunks":
                    _, pf_idx, pf_rows, chunks = pf
                    if pf_idx == self.engram_index and pf_rows == streams.shape[0]:
                        prefetched_chunks = chunks
                    else:
                        current = torch.cuda.current_stream()
                        for buf, ev in chunks:
                            current.wait_event(ev)
                            buf.record_stream(current)
                else:
                    embedded, ready = pf
                    current = torch.cuda.current_stream()
                    current.wait_event(ready)
                    embedded.record_stream(current)
            streams = streams.view(-1, self.hc_mult, self.embed_dim_)
            streams = engram_forward(
                streams,
                infer_state.engram_hashes[:, self.engram_index],
                layer_weight,
                self.eps_,
                token_mask=infer_state.input_ids < self.vocab_size if self.has_vision else None,
                out=streams,
                local_embedding=embedded,
                prefetch_stream=infer_state.engram_stream if infer_state.is_prefill else None,
                prefetched_chunks=prefetched_chunks,
            ).flatten(1)
        x, res_mix, post_mix, attn_pre = hc_pre_norm_shifted(
            streams,
            pre_mix,
            layer_weight.hc_attn_fn_.weight,
            layer_weight.hc_attn_scale_.weight,
            layer_weight.hc_attn_base_.weight,
            layer_weight.attn_norm_.weight,
            self.eps_,
            self.eps_,
            self.hc_eps,
            self.sinkhorn_iters,
        )
        return x, streams, res_mix, post_mix, attn_pre

    def _hc_ffn_in(self, x, residual, res_mix, post_mix, attn_pre, layer_weight):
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
        )
        return x, streams, res_mix, post_mix, ffn_pre

    def _hc_ffn_out(self, x, residual, res_mix, post_mix, ffn_pre):
        if self.defer_hc_post and not self.is_last_layer:
            return x, residual, res_mix, post_mix, ffn_pre
        streams = hc_post(x, residual, res_mix, post_mix, streams=self.hc_mult)
        return streams, ffn_pre

    def context_forward(
        self, input_embdings, infer_state: DeepseekV41InferStateInfo, layer_weight: DeepseekV41TransformerLayerWeight
    ):
        if infer_state.decoder_state is not None:
            infer_state = infer_state.decoder_state
        x, residual, res_mix, post_mix, attn_pre = self._hc_attn_in(input_embdings, infer_state, layer_weight)
        if self.is_kv_source:
            self._write_global_kv(x, infer_state, layer_weight)
        if self.layer_num_ == self.decoder_start_layer and not infer_state.return_all_prompt_logics:
            # The first decoder layer projects global KV for every encoder row.
            # Its Q/SWA, indexer Q, attention and FFN only need the replay tail.
            rows = infer_state.init_decoder_state()
            x, residual, res_mix, post_mix, attn_pre = gather_decoder_activations(
                rows, x, residual, res_mix, post_mix, attn_pre
            )
            infer_state = infer_state.decoder_state
        # Use the same row layout that the next layer will see after CED selection.
        if self.prefill_next_engram is not None:
            index, weight = self.prefill_next_engram
            if infer_state.input_ids.shape[0] <= ENGRAM_PREFILL_CHUNK_ROWS:
                infer_state.prefetch_engram(weight, index)
            elif use_engram_prefill_prefetch():
                infer_state.prefetch_engram_prefill(weight, index)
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
        if self.is_kv_source:
            self._write_global_kv(x, infer_state, layer_weight)
        if self.next_engram is not None:
            index, weight = self.next_engram
            infer_state.prefetch_engram(weight, index)
        x = self.token_attention_forward(x, infer_state, layer_weight)
        x, residual, res_mix, post_mix, ffn_pre = self._hc_ffn_in(
            x, residual, res_mix, post_mix, attn_pre, layer_weight
        )
        x = self._ffn(x, infer_state, layer_weight)
        return self._hc_ffn_out(x, residual, res_mix, post_mix, ffn_pre)

    def _compress_and_index(self, q_lora, x, infer_state: DeepseekV41InferStateInfo, layer_weight):
        return self.index_infer.build_metadata(x, q_lora, infer_state, layer_weight)

    def _write_global_kv(self, x, infer_state: DeepseekV41InferStateInfo, layer_weight):
        ratio = self.compress_ratio
        projected = self.alloc_tensor(
            (x.shape[0], self.head_dim_ * ratio), dtype=torch.float32 if ratio == 2 else x.dtype, device=x.device
        )
        layer_weight.compressor_wkv_gate_.mm(x, out=projected)
        if ratio == 2:
            kv, score = projected.split(self.head_dim_, -1)
            latent = pool_and_norm_pairs(
                kv,
                score,
                infer_state.dsv4_sparse_req_idx,
                infer_state.position_ids,
                infer_state.req_manager.req_to_c4_state[
                    infer_state.req_manager.cache_config.layer_to_c4_idx[self.layer_num_], :, :, : 2 * self.head_dim_
                ].unflatten(-1, (2, self.head_dim_)),
                infer_state.req_manager.HOLD_REQUEST_ID,
                layer_weight.compressor_norm_.weight,
                self.eps_,
            )
        else:
            latent = layer_weight.compressor_norm_(projected, eps=self.eps_)
        # Main KV and indexer K share the normalized latent, with separate projections and RoPE.
        self.index_infer.write_indexer_k(
            latent, infer_state, layer_weight, self.cos_compress_table, self.sin_compress_table
        )
        destindex_copy_kv_dsv41(
            latent,
            self.freqs_cis,
            infer_state.global_kv_write_slots,
            infer_state.position_ids,
            get_compressed_kv_buffer(infer_state.mem_manager, self.layer_num_),
            ratio,
            infer_state.req_manager.cache_config.compressed_kv_token_alignment // ratio,
        )
