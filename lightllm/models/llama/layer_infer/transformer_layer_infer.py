import torch
import triton
import torch.distributed as dist
from functools import partial

from lightllm.common.basemodel import TransformerLayerInferTpl
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.backend.backends.gqa import gqa_att_config, gqa_att_inputs, gqa_has_q_scale
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.attention.state.full_att import FullAttentionState
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_fwd
from lightllm.distributed.communication_op import all_gather_into_tensor, reduce_scatter_tensor
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.llama.layer_weights.transformer_layer_weight import LlamaTransformerLayerWeight
from lightllm.common.rope import RopeConfig, get_rope
from lightllm.utils import envs_utils
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class LlamaTransformerLayerInfer(TransformerLayerInferTpl):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.eps_ = network_config["rms_norm_eps"]
        self.tp_q_head_num_ = network_config["num_attention_heads"] // self.tp_world_size_
        self.tp_k_head_num_ = max(network_config["num_key_value_heads"] // self.tp_world_size_, 1)
        self.tp_v_head_num_ = max(network_config["num_key_value_heads"] // self.tp_world_size_, 1)
        self.tp_o_head_num_ = self.tp_q_head_num_
        self.head_dim_ = network_config.get(
            "head_dim", network_config["hidden_size"] // network_config["num_attention_heads"]
        )
        self.embed_dim_ = network_config["hidden_size"]
        self._bind_func()
        self.init_rope()

    def init_rope(self):
        layer_types = self.network_config_.get("layer_types") or ()
        layer_type = layer_types[self.layer_num_] if self.layer_num_ < len(layer_types) else None
        rope_config = RopeConfig.from_hf_config(
            self.network_config_,
            head_dim=self.head_dim_,
            max_position=self.network_config_["max_seq_length"],
            layer_type=layer_type,
        )
        self.rope = get_rope(rope_config, dtype=envs_utils.get_llm_data_type())

    def attention_config(self, model: TpPartBaseModel) -> LayerAttentionConfig:
        args = model.args
        config = gqa_att_config(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            llm_kv_type=args.llm_kv_type,
            kv_quant_group_size=args.llm_kv_quant_group_size,
            has_q_scale=gqa_has_q_scale(
                llm_kv_type=args.llm_kv_type,
                calibration_config_path=args.kv_quant_calibration_config_path,
            ),
        )
        return LayerAttentionConfig(prefill=config, decode=config)

    def _bind_func(self):
        self._bind_norm()
        return

    def _bind_norm(self):
        self._att_norm = partial(LlamaTransformerLayerInfer._att_norm, self)
        self._ffn_norm = partial(LlamaTransformerLayerInfer._ffn_norm, self)
        return

    def _gqa_attention(self, phase: str, q: torch.Tensor, infer_state: InferStateInfo, layer_weight) -> torch.Tensor:
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase=phase,
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="gqa",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        keys, values = state.get_layer_view(logical_layer_id=self.layer_num_)
        config = backend.att_config
        query = q.view(-1, config.num_heads, config.head_dim)
        inputs = gqa_att_inputs(
            q=query,
            k_cache=keys,
            v_cache=values,
            kv_scales=state.get_layer_kv_scales(logical_layer_id=self.layer_num_),
            sink_logits=None,
            alibi_slopes=None,
        )
        output = backend.forward(
            infer_state=infer_state,
            att_metadata=infer_state.att_metadata[backend.att_config],
            att_inputs=inputs,
            out=self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device),
            alloc_func=self.alloc_tensor,
        )
        return output.view(q.shape)

    def _context_attention_kernel(self, q, kv, infer_state: InferStateInfo, layer_weight, out=None) -> torch.Tensor:
        return self._gqa_attention(phase="prefill", q=q, infer_state=infer_state, layer_weight=layer_weight)

    def _token_attention_kernel(self, q, infer_state: InferStateInfo, layer_weight, out=None) -> torch.Tensor:
        return self._gqa_attention(phase="decode", q=q, infer_state=infer_state, layer_weight=layer_weight)

    def _att_norm(
        self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight
    ) -> torch.Tensor:
        return layer_weight.att_norm_weight_(input=input, eps=self.eps_, alloc_func=self.alloc_tensor)

    def _ffn_norm(
        self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight
    ) -> torch.Tensor:
        return layer_weight.ffn_norm_weight_(input=input, eps=self.eps_, alloc_func=self.alloc_tensor)

    def _get_qkv(
        self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input = self._tpsp_allgather(input, infer_state)
        q = layer_weight.q_proj.mm(input)
        cache_kv = layer_weight.kv_proj.mm(input).view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)

        self.rope(
            infer_state.position_ids,
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, 0 : self.tp_k_head_num_, :],
        )

        return q, cache_kv

    def _get_o(
        self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight
    ) -> torch.Tensor:
        input = input.view(-1, self.tp_o_head_num_ * self.head_dim_)
        o_tensor = layer_weight.o_proj.mm(input)

        o_tensor = self._tpsp_reduce(input=o_tensor, infer_state=infer_state)
        return o_tensor

    def _ffn(self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        ffn2_out = self._ffn_tp(input=input, infer_state=infer_state, layer_weight=layer_weight)
        ffn2_out = self._tpsp_reduce(input=ffn2_out, infer_state=infer_state)
        return ffn2_out

    def _ffn_tp(
        self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight
    ) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        up_gate_out = layer_weight.gate_up_proj.mm(input)
        ffn1_out = self.alloc_tensor((input.size(0), up_gate_out.size(1) // 2), input.dtype)
        silu_and_mul_fwd(up_gate_out, ffn1_out)
        input = None
        up_gate_out = None
        ffn2_out = layer_weight.down_proj.mm(ffn1_out)
        ffn1_out = None
        return ffn2_out

    # # keep code
    # def _ffn(self, input, infer_state: LlamaInferStateInfo, layer_weight: LlamaTransformerLayerWeight)->torch.Tensor:
    #     gate_up_out = torch.mm(input.view(-1, self.embed_dim_), layer_weight.gate_up_proj)
    #     size = gate_up_out.shape[1]
    #     gate_out, up_out = gate_up_out[:, 0: size // 2], gate_up_out[:, size // 2:]
    #     torch.nn.functional.silu(gate_out, inplace=True)
    #     gate_out.mul_(up_out)
    #     input = None
    #     ffn2_out = torch.mm(gate_out, layer_weight.down_proj)
    #     gate_out, up_out = None, None
    #     return ffn2_out

    def overlap_tpsp_token_forward(
        self,
        input_embdings: torch.Tensor,
        input_embdings1: torch.Tensor,
        infer_state: LlamaInferStateInfo,
        infer_state1: LlamaInferStateInfo,
        layer_weight: LlamaTransformerLayerWeight,
    ):
        input_embdings = self.token_forward(input_embdings, infer_state, layer_weight=layer_weight)
        input_embdings1 = self.token_forward(input_embdings1, infer_state1, layer_weight=layer_weight)
        return input_embdings, input_embdings1

    def overlap_tpsp_context_forward(
        self,
        input_embdings: torch.Tensor,
        input_embdings1: torch.Tensor,
        infer_state: LlamaInferStateInfo,
        infer_state1: LlamaInferStateInfo,
        layer_weight: LlamaTransformerLayerWeight,
    ):
        input_embdings = self.context_forward(input_embdings, infer_state, layer_weight=layer_weight)
        input_embdings1 = self.context_forward(input_embdings1, infer_state1, layer_weight=layer_weight)
        return input_embdings, input_embdings1
