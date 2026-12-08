from typing import TYPE_CHECKING
import os
import json
import torch
from lightllm.common.basemodel.attention.triton.fp import TritonAttBackend
from lightllm.common.build_utils import repair_config
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.gemma4.infer_struct import Gemma4InferStateInfo
from lightllm.models.gemma4.layer_infer.pre_layer_infer import Gemma4PreLayerInfer
from lightllm.models.gemma4.layer_infer.post_layer_infer import Gemma4PostLayerInfer
from lightllm.models.gemma4.layer_infer.transformer_layer_infer import Gemma4TransformerLayerInfer
from lightllm.models.gemma4.layer_weights.pre_and_post_layer_weight import Gemma4PreAndPostLayerWeight
from lightllm.models.gemma4.layer_weights.transformer_layer_weight import Gemma4TransformerLayerWeight
from lightllm.common.rope import build_ropes
from lightllm.utils.envs_utils import get_env_start_args, get_rope_ntk_alpha
from lightllm.utils.log_utils import init_logger
from lightllm.distributed.communication_op import dist_group_manager

logger = init_logger(__name__)


if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention_state.full_att import FullAttentionState


class Gemma4TpPartModel(LlamaTpPartModel):
    pre_and_post_weight_class = Gemma4PreAndPostLayerWeight
    transformer_weight_class = Gemma4TransformerLayerWeight

    pre_layer_infer_class = Gemma4PreLayerInfer
    transformer_layer_infer_class = Gemma4TransformerLayerInfer
    post_layer_infer_class = Gemma4PostLayerInfer

    infer_state_class = Gemma4InferStateInfo

    def __init__(self, kvargs):
        # The sliding-layer head_dim; full-attention layers use global_head_dim (see _init_rope).
        self.head_dim_ = 256
        super().__init__(kvargs)
        return

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)
        # The shipped checkpoint is a multimodal config wrapping a Gemma4TextConfig
        # under text_config; flatten it so downstream code sees text-model fields
        # at the top level (mirrors the gemma3 approach).
        if "text_config" in self.config:
            self.config = self.config["text_config"].copy()

        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        self._reset_num_key_value_heads()

        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size

        if self.config.get("enable_moe_block", False):
            # LightLLM's MoE helpers use Qwen/DeepSeek-style field names.
            # Gemma-4 checkpoints expose equivalent values as top_k_experts
            # and moe_intermediate_size.
            self.config.setdefault("num_experts_per_tok", self.config["top_k_experts"])
            self.config.setdefault("norm_topk_prob", True)
            self.config.setdefault("scoring_func", "softmax")
        return

    def _verify_params(self):
        assert self.load_way == "HF", "Gemma-4 only supports HF format."
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        assert self.config["num_key_value_heads"] % self.tp_world_size_ == 0
        # Use `or` rather than the dict.get default: E4B-style configs ship
        # `num_global_key_value_heads: null`, which the default form would
        # leave as None.
        num_global_kv = self.config.get("num_global_key_value_heads") or self.config["num_key_value_heads"]
        assert (
            num_global_kv % self.tp_world_size_ == 0
        ), f"num_global_key_value_heads={num_global_kv} must be divisible by tp={self.tp_world_size_}"
        kv_shared = self.config.get("num_kv_shared_layers") or 0
        assert 0 <= kv_shared < self.config["num_hidden_layers"], (
            f"num_kv_shared_layers={kv_shared} out of range for "
            f"num_hidden_layers={self.config['num_hidden_layers']}"
        )
        return

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list["FullAttentionState"]:
        """按 Gemma4 的 attention 宽度和共享关系创建物理 KV 层。"""
        from lightllm.common.attention_state.full_att import GQAAttentionConfig, create_gqa_state
        from lightllm.utils.torch_dtype_utils import get_torch_dtype

        config = cls.normalize_model_config(model_config)
        # 每层的 KV 槽位须容纳 sliding/full 两类 attention 的最大宽度。
        head_dim = config["head_dim"]
        num_global_kv = config.get("num_global_key_value_heads") or config["num_key_value_heads"]
        sliding_total = config["num_key_value_heads"] * head_dim
        full_total = num_global_kv * config["global_head_dim"]
        per_token_k_width = max(sliding_total, full_total)
        assert per_token_k_width % head_dim == 0, "Gemma4 KV width must contain complete storage heads"

        shared_layer_count = config.get("num_kv_shared_layers") or 0
        storage_layer_count = len(model_logical_layer_ids) - shared_layer_count
        assert 0 <= shared_layer_count < len(model_logical_layer_ids), "invalid KV-shared layer count"
        layer_groups = [[layer_id] for layer_id in model_logical_layer_ids[:storage_layer_count]]
        # 后部共享层读取同类型的最后一个生产层，只增加逻辑映射，不增加物理存储行。
        for local_layer in range(storage_layer_count, len(model_logical_layer_ids)):
            for source_layer in range(storage_layer_count - 1, -1, -1):
                if config["layer_types"][source_layer] == config["layer_types"][local_layer]:
                    layer_groups[source_layer].append(model_logical_layer_ids[local_layer])
                    break
            else:
                raise AssertionError("KV-shared layer requires an earlier producer of the same attention type")
        logical_layer_groups = tuple(tuple(group) for group in layer_groups)
        if not logical_layer_groups:
            return []
        state = create_gqa_state(
            config=GQAAttentionConfig(
                logical_layer_groups=logical_layer_groups,
                global_head_num=per_token_k_width // head_dim,
                head_dim=head_dim,
                dtype=get_torch_dtype(args.data_type),
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            kv_type=args.llm_kv_type,
            page_size=args.page_size,
            device="meta",
        )
        return [state]

    def _init_att_backend(self):
        # Gemma-4 has per-layer heterogeneous attention: sliding layers use
        # (head_dim=256, kv_heads=16); full-attn layers use (head_dim=512,
        # kv_heads=4, k_eq_v). FA3 caps head_dim at 256 and flashinfer plans
        # once per infer_state on a single shape — both unworkable for the
        # heterogeneous layout. Both layer kinds go through triton.
        #
        # Primary backend = sliding layers. Sliding prefill bypasses the
        # backend and calls gemma4_mm directly (SWA + image bidi in one
        # pass); the prefill_att_state created here is unused but the
        # framework requires prefill_att_backend to be non-None.
        self.prefill_att_backend = TritonAttBackend(model=self)
        self.decode_att_backend = TritonAttBackend(model=self)

    def _init_att_backend1(self):
        # Secondary backend = full-attn layers (head_dim=512, plain causal).
        self.prefill_att_backend1 = TritonAttBackend(model=self)
        self.decode_att_backend1 = TritonAttBackend(model=self)

    def _init_rope(self, device: str = "cuda"):
        cfg_types = self.config.get("layer_types")
        layer_types = (
            [cfg_types[layer.layer_num_] for layer in self.layers_infer]
            if cfg_types
            else ["full_attention"] * len(self.layers_infer)
        )
        self.ropes = build_ropes(
            layer_types,
            self.config,
            head_dim={"full_attention": self.config["global_head_dim"], "sliding_attention": self.config["head_dim"]},
            max_position=max(self.max_seq_length + 1024, 16384),
            dtype=self.data_type,
            ntk_alpha=get_rope_ntk_alpha(),
            device=device,
        )
        for layer, layer_type in zip(self.layers_infer, layer_types):
            layer.rope = self.ropes[layer_type]

    def _init_custom(self):
        # gemma4 当前不支持 dp prefill balance
        assert self.args.enable_dp_prefill_balance is False, "Gemma-4 does not support dp prefill balance"
        if self.config.get("enable_moe_block", False):
            dist_group_manager.new_deepep_group(
                n_routed_experts=self.config["num_experts"],
                hidden_size=self.config["hidden_size"],
                expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
                num_experts_per_tok=self.config.get("num_experts_per_tok", self.config.get("top_k_experts", 1)),
                moe_intermediate_size=self.config.get("moe_intermediate_size", self.config.get("intermediate_size")),
            )
        self._init_ple_static_buffer()

    def _init_ple_static_buffer(self):
        ple_dim = self.config.get("hidden_size_per_layer_input") or 0
        if ple_dim <= 0:
            return
        args = get_env_start_args()
        max_tokens = max(
            int(self.batch_max_tokens or 0),
            int(self.graph_max_batch_size or 0),
            int(getattr(args, "prefill_cudagraph_max_handle_token", 0) or 0),
        )
        assert max_tokens > 0, "PLE static buffer needs a positive max-token bound"
        num_layers = self.config["num_hidden_layers"]
        buf = torch.zeros((max_tokens, num_layers, ple_dim), dtype=self.data_type, device="cuda")
        self.pre_infer.ple_static_buffer = buf
        for layer_infer in self.layers_infer:
            layer_infer.ple_static_buffer = buf
        logger.info(
            f"Allocated PLE static buffer: tokens={max_tokens}, layers={num_layers}, "
            f"ple_dim={ple_dim}, dtype={self.data_type}"
        )
