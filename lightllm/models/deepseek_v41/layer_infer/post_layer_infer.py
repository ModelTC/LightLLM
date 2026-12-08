import torch

from lightllm.common.basemodel.batch_objs import PostLayerOutput
from lightllm.common.basemodel.triton_kernel.mhc import hc_combine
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
        return super().token_forward(input_embdings, infer_state, layer_weight)

    def _slice_get_last_input(self, input_embdings, infer_state):
        streams, pre_mix = input_embdings
        if infer_state.is_prefill and not infer_state.return_all_prompt_logics:
            last_input = hc_combine(streams, pre_mix, cu_q_lens=infer_state.b1_cu_q_seq_len)
            return last_input, infer_state.batch_size
        return super()._slice_get_last_input(hc_combine(streams, pre_mix), infer_state)
