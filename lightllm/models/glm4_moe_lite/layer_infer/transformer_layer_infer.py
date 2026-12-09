from lightllm.common.rope import Rope, get_rope
from lightllm.models.deepseek2.layer_infer.transformer_layer_infer import Deepseek2TransformerLayerInfer
from lightllm.utils.envs_utils import get_rope_ntk_alpha


class Glm4MoeLiteTransformerLayerInfer(Deepseek2TransformerLayerInfer):
    def init_rope(self, dtype, max_seq_length: int, device: str = "cuda", shared_rope=None):
        if shared_rope is not None:
            self.rope = Rope.from_rope(shared_rope)
            return
        config = self.network_config_
        if not config.get("rope_scaling") and "rope_theta" not in config:
            config = dict(config, rope_theta=1000000.0)
        max_position = max(max_seq_length, config.get("max_position_embeddings", 0))
        self.rope = get_rope(
            config,
            head_dim=self.qk_rope_head_dim,
            max_position=max_position,
            dtype=dtype,
            device=device,
            ntk_alpha=get_rope_ntk_alpha(),
            is_neox_style=False,
        )
