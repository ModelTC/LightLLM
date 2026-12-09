import torch
from .triton_impl import FuseMoeTriton
from lightllm.common.quantization.quantize_method import (
    WeightPack,
)
from lightllm.common.quantization.awq import (
    AWQMARLINW4A16QuantizationMethod,
)
from typing import Optional
from lightllm.utils.config_utils import ffn_use_tanh_approximate_gelu


class FuseMoeMarlin(FuseMoeTriton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.workspace = self.create_workspace()

    def create_workspace(self):
        from lightllm.utils.vllm_utils import HAS_VLLM

        assert HAS_VLLM, "moe awq marlin quantization requires kernels of vllm"
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new,
        )

        return marlin_make_workspace_new(torch.device("cuda"), 4)

    def _fused_experts(
        self,
        input_tensor: torch.Tensor,
        w13: WeightPack,
        w2: WeightPack,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_prefill: bool,
        router_logits: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
        shared_expert_func=None,
        *,
        shared_expert_dispatch_func=None,
        shared_expert_combine_func=None,
    ):
        assert (
            shared_expert_func is None
            and shared_expert_dispatch_func is None
            and shared_expert_combine_func is None
        ), "FuseMoeMarlin does not support shared expert overlap"
        if alpha is not None or limit is not None:
            raise NotImplementedError("FuseMoeMarlin does not support clamped SwiGLU")

        w1_weight, w1_scale, w1_zero_point = w13.weight, w13.weight_scale, w13.weight_zero_point
        w2_weight, w2_scale, w2_zero_point = w2.weight, w2.weight_scale, w2.weight_zero_point

        from vllm.model_executor.layers.fused_moe.fused_marlin_moe import fused_marlin_moe

        self.quant_method: AWQMARLINW4A16QuantizationMethod = self.quant_method

        activation = "silu" if not ffn_use_tanh_approximate_gelu() else "gelu"

        fused_marlin_moe(
            input_tensor,
            w1_weight,
            w2_weight,
            None,
            None,
            w1_scale,
            w2_scale,
            router_logits,
            topk_weights,
            topk_ids,
            quant_type_id=self.quant_method.vllm_quant_type.id,
            apply_router_weight_on_input=False,
            global_num_experts=-1,
            activation=activation,
            expert_map=None,
            w1_zeros=w1_zero_point,
            w2_zeros=w2_zero_point,
            workspace=self.workspace,
            inplace=True,
        )
        return input_tensor
