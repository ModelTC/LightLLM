import os
import json
from lightllm.common.build_utils import repair_config
from lightllm.models.qwen3_vl.infer_struct import Qwen3VLInferStateInfo
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer
from lightllm.models.qwen3_vl.layer_infer.transformer_layer_infer import Qwen3VLTransformerLayerInfer
from lightllm.models.qwen3_vl.layer_weights.pre_and_post_layer_weight import Qwen3VLPreAndPostLayerWeight
from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
from lightllm.models.qwen3.model import Qwen3TpPartModel
from lightllm.server.core.objs import SamplingParams
from lightllm.models.qwen3_moe.model import Qwen3MOEModel
from lightllm.server.multimodal_params import AudioItem, MultimodalParams, ImageItem
from lightllm.models.neo_chat_moe.vision_process import smart_resize
from lightllm.models.internvl.model import InternvlTokenizer
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from lightllm.models.neo_chat.layer_infer.transformer_layer_infer import NeoChatTransformerLayerInfer
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.neo_chat.layer_weights.transformer_layer_weight import NeoChatTransformerLayerWeight
from lightllm.models.neo_chat.layer_weights.pre_and_post_layer_weight import NeoChatPreAndPostLayerWeight
from lightllm.common.basemodel.multimodal_tokenizer import BaseMultiModalTokenizer
from lightllm.models.neo_chat_moe.infer_struct import NeoChatInferStateInfo
from lightllm.common.basemodel.attention import (
    get_neo_prefill_att_backend_class,
    get_decode_att_backend_class,
    BaseAttBackend,
)
from lightllm.utils.envs_utils import get_rope_ntk_alpha
from lightllm.utils.log_utils import init_logger
from lightllm.common.rope import MultiAxisRope, Rope, RopeSpec


logger = init_logger(__name__)


class NeoModelBase:
    # Neo rotates the first half of each head with the temporal position and the two quarters of the
    # second half with the height and width positions; height and width share one table.
    def _init_rope(self, device=None, backend=None):
        max_pos = max(self.max_seq_length, self.config.get("max_position_embeddings", 0))
        ntk_alpha = get_rope_ntk_alpha()
        temporal = Rope.build(
            RopeSpec.from_hf_config(
                self.config, head_dim=self.head_dim_ // 2, max_position=max_pos, ntk_alpha=ntk_alpha
            ),
            dtype=self.data_type,
            device=device,
            backend=backend,
        )
        hw_config = dict(self.config, rope_theta=self.config.get("rope_theta_hw", 10000.0))
        spatial = Rope.build(
            RopeSpec.from_hf_config(
                hw_config, head_dim=self.head_dim_ // 4, max_position=max_pos, ntk_alpha=ntk_alpha
            ),
            dtype=self.data_type,
            device=device,
            backend=backend,
        )
        rope = MultiAxisRope([temporal, spatial, spatial])
        self.ropes = {"full_attention": rope}
        for layer in self.layers_infer:
            layer.rope = rope


class NeoTpPartModel(NeoModelBase, Qwen3TpPartModel):

    pre_layer_infer_class = LlamaMultimodalPreLayerInfer
    transformer_layer_infer_class = NeoChatTransformerLayerInfer

    pre_and_post_weight_class = NeoChatPreAndPostLayerWeight
    transformer_weight_class = NeoChatTransformerLayerWeight

    infer_state_class = NeoChatInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_inferstate_cls(self):
        pass

    def _init_att_backend(self):
        self.prefill_att_backend: BaseAttBackend = get_neo_prefill_att_backend_class(
            index=0, priority_list=["fa3", "triton"]
        )(model=self)
        self.decode_att_backend: BaseAttBackend = get_decode_att_backend_class(index=0)(model=self)

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            all_config = json.load(json_file)
            self.config = all_config["llm_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return
