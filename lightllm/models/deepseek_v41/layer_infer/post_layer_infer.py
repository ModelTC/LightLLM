import torch
import torch.distributed as dist

from lightllm.common.basemodel.batch_objs import PostLayerOutput
from lightllm.common.basemodel.triton_kernel.mhc import hc_combine
from lightllm.distributed.communication_op import all_reduce
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer


class DeepseekV41PostLayerInfer(LlamaPostLayerInfer):
    def token_forward(self, input_embdings, infer_state, layer_weight):
        if infer_state.is_prefill and (
            getattr(infer_state, "skip_decoder", False) or getattr(infer_state, "decoder_is_dummy", False)
        ):
            streams = input_embdings[0] if isinstance(input_embdings, tuple) else input_embdings
            vocab_size = layer_weight.lm_head_weight_.vocab_size
            return PostLayerOutput(
                logits=streams.new_zeros((infer_state.batch_size, vocab_size), dtype=torch.float32)
            )
        if infer_state.is_prefill and getattr(infer_state, "decoder_state", None) is not None:
            decoder_state = infer_state.decoder_state
            active_indices = getattr(decoder_state, "decoder_active_req_indices", None)
            if active_indices is not None:
                active_output = super().token_forward(input_embdings, decoder_state, layer_weight)
                logits = active_output.logits.new_zeros((infer_state.batch_size, active_output.logits.shape[1]))
                logits.index_copy_(0, active_indices, active_output.logits)
                logits_token_ids = active_output.logits_token_ids
                if logits_token_ids is not None:
                    full_token_ids = logits_token_ids.new_zeros((infer_state.batch_size, logits_token_ids.shape[1]))
                    full_token_ids.index_copy_(0, active_indices, logits_token_ids)
                    logits_token_ids = full_token_ids
                return PostLayerOutput(logits=logits, logits_token_ids=logits_token_ids)
            infer_state = decoder_state
        return super().token_forward(input_embdings, infer_state, layer_weight)

    def _slice_get_last_input(self, input_embdings, infer_state):
        streams, pre_mix = input_embdings
        if infer_state.is_prefill and not infer_state.return_all_prompt_logics:
            cu_q_lens = getattr(infer_state, "decoder_active_cu_q_lens", None)
            cp_plan = getattr(infer_state, "cp_plan", None)
            if cp_plan is not None:
                active_cu = cu_q_lens if cu_q_lens is not None else infer_state.b1_cu_q_seq_len
                num_reqs = int(active_cu.shape[0] - 1)
                last_global_indices = active_cu[1:].to(torch.long) - 1
                owners = cp_plan.owner_of(last_global_indices)
                slots = cp_plan.local_slot_of(last_global_indices)
                owned_mask = owners == cp_plan.cp_rank
                hidden_dim = streams.shape[1] // pre_mix.shape[1]
                last_input = streams.new_zeros((num_reqs, hidden_dim))
                if bool(owned_mask.any()):
                    owned_slots = slots[owned_mask]
                    last_input[owned_mask] = hc_combine(
                        streams.index_select(0, owned_slots),
                        pre_mix.index_select(0, owned_slots),
                    )
                all_reduce(last_input, op=dist.ReduceOp.SUM, group=infer_state.dist_group, async_op=False)
                return last_input, num_reqs
            if cu_q_lens is not None:
                last_input = hc_combine(streams, pre_mix, cu_q_lens=cu_q_lens)
                return last_input, cu_q_lens.shape[0] - 1
            last_input = hc_combine(streams, pre_mix, cu_q_lens=infer_state.b1_cu_q_seq_len)
            return last_input, infer_state.batch_size
        return super()._slice_get_last_input(hc_combine(streams, pre_mix), infer_state)
