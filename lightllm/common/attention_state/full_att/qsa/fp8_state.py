from lightllm.common.attention_state.full_att.gqa.static_fp8_state import (
    StaticFP8AttentionConfig,
    StaticFP8FullAttentionState,
)

from .qsa_state import _QSAIndexerCacheMixin


class FP8QSAFullAttentionState(_QSAIndexerCacheMixin, StaticFP8FullAttentionState):
    """Store K/V with per-tensor calibration and keep indexer keys in the model dtype."""

    def __init__(self, layout_config, indexer_dim, page_size=1, device="meta", pool_slot_stride=1):
        kv_layout = StaticFP8AttentionConfig(
            logical_layer_groups=layout_config.logical_layer_groups,
            global_head_num=layout_config.global_head_num,
            head_dim=layout_config.head_dim,
            tp_rank=layout_config.tp_rank,
            tp_world_size=layout_config.tp_world_size,
            replicated=layout_config.replicated,
        )
        super().__init__(kv_layout, page_size, device)
        self._init_indexer_cache(indexer_dim, layout_config.dtype, pool_slot_stride)

    def bind_calibration(self, calibration, storage_layer_start):
        if calibration is None:
            raise ValueError("FP8 QSA requires --kv_quant_calibration_config_path")
        super().bind_calibration(calibration, storage_layer_start)

    def get_kv_descales(self, logical_layer_id):
        """Expand the two layer scales across local KV heads for FA3."""
        layer = self.get_storage_layer_index(logical_layer_id)
        return self.scales[layer, :, None].expand(2, self.config.head_num).contiguous()
