"""在两轮核心层结束后进行 StateLoop 更新。"""

import torch
import torch.nn.functional as F

from lightllm.common.attention.state.bounded_att.state_loop import StateLoopState
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward
from lightllm.models.qwen4_moe.infer_struct import Qwen4MoeInferStateInfo
from lightllm.models.qwen4_moe.layer_infer.transformer_layer_infer import Qwen4MoeTransformerLayerInfer
from lightllm.models.qwen4_moe.layer_weights.transformer_layer_weight import Qwen4MoeTransformerLayerWeight

from .scan import state_loop_scan
from .weights import StateLoopWeights


class StateLoopDFlash2Collector(LayerHiddenCollector):
    """Qwen4 草稿按展开前的层号取特征，核心层使用最后一轮的结果。"""

    def _load_layer_ids(self) -> frozenset[int]:
        spec = self.model.config["loop_spec"]
        source_ids = super()._load_layer_ids()
        if max(source_ids) >= spec["source_layers"] - 1:
            raise ValueError("Qwen4 DFlash2 requires a following attention layer for every source layer")
        return frozenset(i if i < spec["prelude_layers"] else i + spec["core_layers"] for i in source_ids)

    def add(self, layer_index: int, hidden: torch.Tensor) -> None:
        # 层输出是四路 HC 残差，草稿需要的是下一层混合后的单路输入。
        return

    def add_attention_input(self, layer_index: int, hidden: torch.Tensor) -> None:
        super().add(layer_index=layer_index - 1, hidden=hidden)


class StateLoopInferStateInfo(Qwen4MoeInferStateInfo):
    # 仅本轮前向中两次更新之间保留每个 token 的 S1，持久状态由 StateLoopState 管理。
    loop_s1: torch.Tensor | None


class StateLoopLayerInfer(Qwen4MoeTransformerLayerInfer):
    def __init__(self, layer_num: int, network_config: dict) -> None:
        super().__init__(layer_num=layer_num, network_config=network_config)
        self.loop_layer_ids = network_config["loop_layer_ids"]

    def context_attention_forward(
        self,
        input_embdings: torch.Tensor,
        infer_state: StateLoopInferStateInfo,
        layer_weight: Qwen4MoeTransformerLayerWeight,
    ) -> torch.Tensor:
        if isinstance(infer_state.hidden_collector, StateLoopDFlash2Collector):
            infer_state.hidden_collector.add_attention_input(layer_index=self.layer_num_, hidden=input_embdings)
        return super().context_attention_forward(
            input_embdings=input_embdings, infer_state=infer_state, layer_weight=layer_weight
        )

    def token_attention_forward(
        self,
        input_embdings: torch.Tensor,
        infer_state: StateLoopInferStateInfo,
        layer_weight: Qwen4MoeTransformerLayerWeight,
    ) -> torch.Tensor:
        if isinstance(infer_state.hidden_collector, StateLoopDFlash2Collector):
            infer_state.hidden_collector.add_attention_input(layer_index=self.layer_num_, hidden=input_embdings)
        return super().token_attention_forward(
            input_embdings=input_embdings, infer_state=infer_state, layer_weight=layer_weight
        )

    def _forward(
        self,
        residual: torch.Tensor,
        infer_state: StateLoopInferStateInfo,
        layer_weight: Qwen4MoeTransformerLayerWeight,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = super()._forward(
            residual=residual, infer_state=infer_state, layer_weight=layer_weight, is_prefill=is_prefill
        )
        if self.layer_num_ not in self.loop_layer_ids:
            return residual
        first = self.layer_num_ == self.loop_layer_ids[0]
        model = infer_state._qwen4_moe_model()
        weight: StateLoopWeights = model.pre_post_weight
        state: StateLoopState = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="sensenova_loop_moe",
            logical_layer_id=self.layer_num_,
            state_class=StateLoopState,
        )
        hidden = self._tpsp_allgather(input=residual, infer_state=infer_state)
        # 与导出模型的 FP32 归约和舍入顺序一致。两条投影都读取先舍入到激活精度的 u。
        normalized = hidden.float()
        inv = torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + self.eps_)
        normalized.mul_(inv).mul_(weight.input_norm.weight)
        u = normalized.to(hidden.dtype)
        candidate = F.linear(input=u, weight=weight.w_u.weight)
        normalized.copy_(u)
        delta = F.linear(input=normalized, weight=weight.w_delta.weight, bias=weight.delta_bias.weight)
        del normalized, u
        # 普通 prefill 跳过预留的空段。图回放时请求数可变，保留定长元数据，由内核过滤。
        requests = infer_state.qwen4_active_req_idx
        if is_prefill and model.prefill_graph is None:
            requests = requests[: infer_state.b_req_idx.numel()]
        readout = state_loop_scan(
            candidate=candidate,
            delta=delta,
            a_log=weight.a_log.weight,
            p_diag=weight.p_diag.weight,
            gamma=weight.gamma.weight,
            previous=None if first else infer_state.loop_s1,
            carry=state.get_layer_view(logical_layer_id=self.layer_num_),
            pending=None if is_prefill else state.get_pending_view(logical_layer_id=self.layer_num_),
            cu_seqlens=infer_state.qwen4_b1_cu_q_seq_len,
            requests=requests,
            lengths=infer_state.qwen4_active_kv_seq_len,
            is_prefill=is_prefill,
        )
        infer_state.loop_s1 = readout if first else None
        normalized = rmsnorm_forward(x=readout, weight=weight.state_norm.weight, eps=self.eps_, out=candidate)
        projection = weight.w_feedback if first else weight.w_out
        update = F.linear(input=normalized, weight=projection.weight)
        update = self._tpsp_sp_split(input=update, infer_state=infer_state)
        return residual + update
