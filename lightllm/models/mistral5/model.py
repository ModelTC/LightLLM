import torch
from torch import Tensor
import torch.nn.functional as F

from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.attention.state.full_att import FullAttentionState
from lightllm.common.basemodel import PreAndPostLayerWeight, TransformerLayerWeight, TpPartBaseModel
from lightllm.common.basemodel.layer_infer.transformer_layer_infer import TransformerLayerInfer
from lightllm.common.basemodel.layer_weights.meta_weights import EmbeddingWeight, LMHeadWeight, RMSNormWeight
from lightllm.common.basemodel.prefill_cuda_graph import eager_on_prefill_graph
from lightllm.common.quantization import Quantcfg
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from .ops import read, write, delta_product, feedforward, routed, mxfp8, project


class NanoEndpoints(PreAndPostLayerWeight):
    def __init__(self, data_type: torch.dtype, network_config: dict):
        super().__init__(data_type=data_type, network_config=network_config)
        dim = network_config["hidden_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=dim, vocab_size=network_config["vocab_size"], weight_name="tok_embeddings.weight", data_type=data_type
        )
        self.lm_head_weight_ = LMHeadWeight(
            dim=dim,
            vocab_size=network_config["vocab_size"],
            weight_name="output.weight",
            data_type=data_type,
            embedding_weight=None,
        )
        self.final_norm_weight_ = RMSNormWeight(dim=dim, weight_name="norm.weight", data_type=data_type)
        self.reader = RMSNormWeight(
            dim=network_config["params"]["residual"]["wide_residual"]["num_residuals"],
            weight_name="wide_residual_readout.read_logit",
            data_type=torch.float32,
        )


class NanoWeights(TransformerLayerWeight):
    def __init__(self, layer_num: int, data_type: torch.dtype, network_config: dict, quant_cfg: Quantcfg):
        super().__init__(layer_num=layer_num, data_type=data_type, network_config=network_config, quant_cfg=quant_cfg)
        index = network_config["block_offsets"][layer_num]
        self.prefix = f"layers.{index}."
        self.ffn_prefix = (
            f"layers.{index + 1}."
            if network_config["params"]["hybrid_layer_pattern"][index + 1 : index + 2] == "-"
            else None
        )
        self.tensors = {}

    def load_hf_weights(self, weights: dict[str, Tensor]):
        # Dense FFNs use the next pattern slot. Routed experts share their mixer's slot.
        for key, value in weights.items():
            if key.startswith(self.prefix):
                name = key[len(self.prefix) :]
            elif self.ffn_prefix and key.startswith(self.ffn_prefix + "ffn"):
                name = key[len(self.ffn_prefix) :].removeprefix("ffn.")
            else:
                continue
            self.tensors[name] = value.cuda()

    def verify_load(self):
        w = self.tensors
        cfg = self.network_config_["params"]
        index = int(self.prefix.split(".")[1])
        pattern = cfg["hybrid_layer_pattern"]
        following = pattern[index + 1 : index + 2]
        required = {"attention." + k + ".weight" for k in ("wq", "wk", "wv", "wo")}
        if pattern[index] == "M":
            required.update(
                "attention." + k
                for k in (
                    "q_conv1d.weight",
                    "k_conv1d.weight",
                    "v_conv1d.weight",
                    "decay.A_log",
                    "decay.dt_bias",
                    "w_beta.weight",
                    "w_decay.weight",
                    "o_norm.weight",
                    "wo_gate.weight",
                )
            )
        else:
            required.update(
                "attention.indexer." + k
                for k in (
                    "wk.weight",
                    "wq_b.weight",
                    "weights_proj.weight",
                    "k_norm.weight",
                    "k_norm.bias",
                    "q_input_norm.weight",
                    "q_input_norm.bias",
                )
            )
        connections = ["attention"]
        if following in ("E", "-"):
            connections.append("ffn")
            prefix = "shared_experts" if following == "E" else "ffn"
            required.update(prefix + "." + k + ".weight" for k in ("w1", "w2"))
        for conn in connections:
            required.add(conn + "_norm.weight")
            required.update(
                conn + "_connection." + k
                for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
            )
        if following == "E":
            required.update(
                (
                    "gate.weight",
                    "router_biases",
                    "shortcut_moe_reader.read_logit",
                    "shortcut_moe_pre_norm.weight",
                    "routed_expert_down_proj.weight",
                    "routed_expert_norm.weight",
                    "routed_expert_up_proj.weight",
                )
            )
            for expert in range(cfg["moe"]["num_experts"]):
                for name in ("w1", "w2"):
                    key = f"experts.{expert}.{name}"
                    required.update((key + ".weight", key + ".weight_scale"))
        missing = required - w.keys()
        if missing:
            raise ValueError(f"Missing {self.prefix}{min(missing)}")
        # Weight and scale may be in separate safetensors shards.
        for key, scale in w.items():
            if key.endswith(".qscale_weight"):
                matrix = key.removesuffix("qscale_weight") + "weight"
                w[matrix] = mxfp8(x=w[matrix], scale=scale)
        return True


class NanoPost(LlamaPostLayerInfer):
    def _norm(self, input: Tensor, infer_state: LlamaInferStateInfo, layer_weight: NanoEndpoints) -> Tensor:
        return read(
            streams=input.view(len(input), -1, self.network_config_["hidden_size"]),
            logits=layer_weight.reader.weight,
            weight=layer_weight.final_norm_weight_.weight,
            eps=self.eps_,
        )


class NanoLayer(TransformerLayerInfer):
    def __init__(self, layer_num: int, network_config: dict):
        super().__init__(layer_num=layer_num, network_config=network_config)
        self.params = network_config["params"]
        self.index = network_config["block_offsets"][layer_num]
        self.linear = self.params["hybrid_layer_pattern"][self.index] == "M"
        self.history = {}

    def attention_config(self, model: TpPartBaseModel) -> LayerAttentionConfig:
        return LayerAttentionConfig(prefill=None, decode=None)

    def context_forward(self, input_embdings: Tensor, infer_state: LlamaInferStateInfo, layer_weight: NanoWeights):
        count = self.params["residual"]["wide_residual"]["num_residuals"]
        out = torch.empty(
            (len(input_embdings), count * self.params["dim"]), device=input_embdings.device, dtype=input_embdings.dtype
        )
        self._apply(input_embdings=input_embdings, infer_state=infer_state, layer_weight=layer_weight, out=out)
        return out

    token_forward = context_forward

    @eager_on_prefill_graph
    def _apply(self, input_embdings: Tensor, infer_state: LlamaInferStateInfo, layer_weight: NanoWeights, out: Tensor):
        w = layer_weight.tensors
        cfg = self.params["residual"]["wide_residual"]
        eps = self.params["norm_eps"]
        streams = input_embdings.view(len(input_embdings), -1, self.params["dim"])
        if self.layer_num_ == 0:
            streams = streams.expand(-1, cfg["num_residuals"], -1)
        x = read(
            streams=streams,
            logits=w["attention_connection.reader.read_logit"],
            weight=w["attention_norm.weight"],
            eps=eps,
        )
        outputs = []
        start = 0
        rows = torch.stack([infer_state.b_req_idx, infer_state.b_q_seq_len, infer_state.b_kv_seq_len], dim=1).tolist()
        for slot, length, total in rows:
            end = start + length
            if length:
                if total == length:
                    self.history[slot] = {"length": 0}
                history = self.history[slot]
                if history["length"] != total - length:
                    raise RuntimeError("Mistral 5 recurrent state requires contiguous request positions")
                if self.linear:
                    hidden = delta_product(x=x[start:end], w=w, params=self.params, history=history)
                else:
                    indices = infer_state.req_manager.req_to_token_indexs[slot, :total].long()
                    hidden = self._sparse(x=x[start:end], w=w, indices=indices, infer_state=infer_state)
                history["length"] = total
                outputs.append(hidden)
            start = end
        shortcut = streams
        streams = write(
            streams=streams,
            delta=torch.cat(outputs),
            w=w,
            prefix="attention_connection",
            forget=cfg["retention"]["max_forget"],
        )
        if "ffn_norm.weight" in w:
            x = read(
                streams=streams, logits=w["ffn_connection.reader.read_logit"], weight=w["ffn_norm.weight"], eps=eps
            )
            moe = "gate.weight" in w
            delta = feedforward(
                x=x, w=w, prefix="shared_experts" if moe else "ffn", clamp=self.params["squared_relu_tanh_clamp_scale"]
            )
            if moe:
                route_input = read(
                    streams=shortcut,
                    logits=w["shortcut_moe_reader.read_logit"],
                    weight=w["shortcut_moe_pre_norm.weight"],
                    eps=eps,
                )
                route = routed(x=route_input, w=w, params=self.params)
                delta = delta + route
            streams = write(
                streams=streams, delta=delta, w=w, prefix="ffn_connection", forget=cfg["retention"]["max_forget"]
            )
        out.copy_(streams.flatten(1))

    def _sparse(self, x: Tensor, w: dict, indices: Tensor, infer_state: LlamaInferStateInfo) -> Tensor:
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="gqa",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        keys, values = state.get_layer_view(logical_layer_id=self.layer_num_)
        # Store the indexer in the same paged allocation, so reclaiming a request also frees its index.
        width = self.params["head_dim"]
        index_keys = keys[:, 0, width:]
        keys, values = keys[:, :, :width], values[:, :, :width]
        q = project(x=x, w=w, name="attention.wq").view(len(x), self.params["n_heads"], -1)
        keys[indices[-len(x) :], 0] = project(x=x, w=w, name="attention.wk")
        values[indices[-len(x) :], 0] = project(x=x, w=w, name="attention.wv")
        cfg = self.params["dsa"]
        prefix = "attention.indexer."
        normalized = F.layer_norm(
            x,
            (x.size(-1),),
            weight=w[prefix + "q_input_norm.weight"],
            bias=w[prefix + "q_input_norm.bias"],
            eps=cfg["norm_eps"],
        )
        query = project(x=normalized, w=w, name=prefix + "wq_b").view(len(x), cfg["n_heads"], -1)
        key = F.linear(x, w[prefix + "wk.weight"])
        key = F.layer_norm(
            key,
            (key.size(-1),),
            weight=w[prefix + "k_norm.weight"],
            bias=w[prefix + "k_norm.bias"],
            eps=cfg["norm_eps"],
        )
        index_keys[indices[-len(x) :]] = key
        gate = F.linear(x, w[prefix + "weights_proj.weight"])
        results = []
        for row in range(len(x)):
            stop = len(indices) - len(x) + row + 1
            ids = indices[:stop]
            if stop > cfg["topk"]:
                scores = (query[row].float() @ index_keys[ids].float().T).relu()
                scores = gate[row].float() @ scores
                ids = ids[scores.topk(cfg["topk"]).indices]
            logits = q[row].float() @ keys[ids, 0].float().T
            probs = (logits * self.params["head_dim"] ** -0.5).softmax(dim=-1)
            results.append(probs @ values[ids, 0].float())
        mixed = torch.stack(results).flatten(1).to(x.dtype)
        return project(x=mixed, w=w, name="attention.wo")


class NanoModel(LlamaTpPartModel):
    pre_and_post_weight_class = NanoEndpoints
    transformer_weight_class = NanoWeights
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer
    transformer_layer_infer_class = NanoLayer
    post_layer_infer_class = NanoPost

    @classmethod
    def create_full_att_states(cls, model_config, args, *, model_logical_layer_ids, tp_rank=0, tp_world_size=1):
        pattern = model_config["params"]["hybrid_layer_pattern"]
        offsets = model_config["block_offsets"]
        layers = tuple(i for i in model_logical_layer_ids if pattern[offsets[i]] == "*")
        cache_config = dict(model_config, head_dim=model_config["head_dim"] + model_config["params"]["dsa"]["head_dim"])
        return super().create_full_att_states(
            model_config=cache_config,
            args=args,
            model_logical_layer_ids=layers,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
        )

    def _verify_params(self):
        if self.tp_world_size_ != 1:
            raise ValueError("Mistral 5 Nano requires TP=1")
        super()._verify_params()
        if (
            not self.args.disable_cudagraph
            or self.args.enable_prefill_cudagraph
            or not self.args.disable_dynamic_prompt_cache
        ):
            raise ValueError("NemoChonk requires --disable_cudagraph --disable_dynamic_prompt_cache and eager prefill")
        if self.args.llm_kv_type != "None" or self.data_type != torch.bfloat16 or self.args.mtp_mode:
            raise ValueError("NemoChonk requires BF16 KV, BF16 model dtype, and no draft model")

    def _filter_hf_weight_keys(self, keys: list[str]):
        return [
            k
            for k in keys
            if k.startswith(("layers.", "norm.", "tok_embeddings.", "output.", "wide_residual_readout."))
        ]
