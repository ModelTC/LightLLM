from lightllm.common.basemodel.triton_kernel.mhc import hc_head, hc_post
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from ..infer_struct import DeepseekV4InferStateInfo


class DeepseekV4PostLayerInfer(LlamaPostLayerInfer):
    """Collapse the hc_mult residual streams (hc_head) to [T, hidden], then final norm + lm_head."""

    def _collapse_hc_head(self, x, layer_weight):
        cfg = layer_weight.network_config_
        out = self.alloc_tensor((x.shape[0], cfg["hidden_size"]), dtype=x.dtype, device=x.device)
        return hc_head(
            x=x,
            fn=layer_weight.hc_head_fn_.weight,
            scale=layer_weight.hc_head_scale_.weight,
            base=layer_weight.hc_head_base_.weight,
            streams=cfg["hc_mult"],
            rms_eps=cfg["rms_norm_eps"],
            hc_eps=cfg.get("hc_eps", 1e-6),
            out=out,
        )

    def token_forward(self, input_embdings, infer_state: DeepseekV4InferStateInfo, layer_weight):
        cfg = layer_weight.network_config_
        if isinstance(input_embdings, tuple):
            # Autotune can stop before the last layer. Finish its pending post.
            input_embdings = hc_post(*input_embdings, streams=cfg["hc_mult"])
        if infer_state.return_all_prompt_logics:
            collapsed = self._collapse_hc_head(input_embdings, layer_weight)
            return super().token_forward(collapsed, infer_state, layer_weight)

        last_streams, token_num = super()._slice_get_last_input(input_embdings, infer_state)
        last_input = self._collapse_hc_head(last_streams, layer_weight)
        if infer_state.is_draft_model:
            return self._draft_lm_head_and_gather(last_input, token_num, layer_weight, infer_state)
        return self._target_lm_head_and_gather(last_input, token_num, layer_weight, infer_state)
