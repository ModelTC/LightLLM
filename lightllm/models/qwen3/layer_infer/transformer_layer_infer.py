import torch
from typing import Tuple
from lightllm.models.qwen3.layer_weights.transformer_layer_weight import Qwen3TransformerLayerWeight
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.llama.triton_kernel.rotary_emb import rotary_emb_fwd
from lightllm.common.basemodel.triton_kernel.norm.qk_norm_rope import qk_rmsnorm_rope_forward
from lightllm.utils.device_utils import Platform
from lightllm.utils.envs_utils import enable_env_vars
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class Qwen3TransformerLayerInfer(LlamaTransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.head_dim_ = network_config["head_dim"]
        # Opt in for A/B profiling until CUDA correctness and performance are validated.
        self.use_fused_qk_norm_rope = enable_env_vars("LIGHTLLM_QWEN3_FUSED_QK_NORM_ROPE")
        return

    def _get_qkv(
        self,
        input: torch.Tensor,
        infer_state: LlamaInferStateInfo,
        layer_weight: Qwen3TransformerLayerWeight,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input, infer_state)
        q = layer_weight.q_proj.mm(input)
        cache_kv = layer_weight.kv_proj.mm(input)
        k = cache_kv[:, : self.tp_k_head_num_ * self.head_dim_]
        norm = layer_weight.qk_norm_weight_
        if (
            self.use_fused_qk_norm_rope
            and norm.platform == Platform.CUDA
            and q.dtype in (torch.float16, torch.bfloat16)
            and self.head_dim_ in (64, 128, 256)
            and infer_state.position_cos.dtype == q.dtype
            and infer_state.position_sin.dtype == q.dtype
            and infer_state.position_cos.shape == infer_state.position_sin.shape == (q.shape[0], self.head_dim_ // 2)
            and norm.q_weight.dtype == norm.k_weight.dtype == q.dtype
            and norm.q_weight.shape == norm.k_weight.shape == (self.head_dim_,)
        ):
            qk_rmsnorm_rope_forward(
                q, k, norm.q_weight, norm.k_weight, infer_state.position_cos, infer_state.position_sin, eps=self.eps_
            )
        else:
            norm(q, k, eps=self.eps_)
            rotary_emb_fwd(
                q.view(-1, self.tp_q_head_num_, self.head_dim_),
                k.view(-1, self.tp_k_head_num_, self.head_dim_),
                infer_state.position_cos,
                infer_state.position_sin,
            )
        cache_kv = cache_kv.view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)
        if infer_state.need_dp_prefill_balance:
            q = infer_state._all_to_all_unbalance_get(data=q)
            cache_kv = infer_state._all_to_all_unbalance_get(data=cache_kv)
        return q, cache_kv
