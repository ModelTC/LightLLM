from dataclasses import replace

import torch

from lightllm.common.attention_state.full_att.gqa.gqa_state import GQAFullAttentionState, GQAAttentionConfig


class QSAPooledState(GQAFullAttentionState):
    def allocate_storage(self, token_capacity):
        self.capacity = token_capacity
        self.k_storage = torch.empty(self._storage_shape(), dtype=self.storage_dtype, device=self.device)

    def get_token_bytes(self):
        return super().get_token_bytes() // 2

    def _get_transfer_regions(self, page_tokens):
        return super()._get_transfer_regions(page_tokens)[:1]

    def copy_full_att_tokens(self, src_indices, dst_indices):
        from lightllm.common.attention_state.full_att.dp_transfer import copy_packed_tokens

        copy_packed_tokens(self.k_storage, self.k_storage, src_indices, dst_indices)

    def copy_tokens_from_dp(self, src_token_indices, dst_token_indices, remote_dp_full_att_state):
        from lightllm.common.attention_state.full_att.dp_transfer import copy_packed_tokens

        copy_packed_tokens(remote_dp_full_att_state.k_storage, self.k_storage, src_token_indices, dst_token_indices)


class _QSAIndexerCacheMixin:
    """Add the pooled indexer keys and their transfers to the main K/V state."""

    def _init_indexer_cache(self, indexer_dim, dtype, pool_slot_stride):
        self.pool_slot_stride = pool_slot_stride
        self.indexer_dim = indexer_dim
        # Token-addressed transfers pack each pooled key across pool_slot_stride slots.
        self.indexer = QSAPooledState(
            GQAAttentionConfig(
                logical_layer_groups=self.config.logical_layer_groups,
                global_head_num=1,
                head_dim=indexer_dim // pool_slot_stride,
                dtype=dtype,
                tp_rank=self.config.tp_rank,
                tp_world_size=self.config.tp_world_size,
                replicated=True,
            ),
            self.page_size,
            self.device,
        )

    def get_state_type(self):
        stride_suffix = f"_c{self.pool_slot_stride}" if self.pool_slot_stride > 1 else ""
        return f"qsa_{super().get_state_type()}{stride_suffix}"

    def allocate_storage(self, token_capacity):
        super().allocate_storage(token_capacity)
        self.indexer.device = self.device
        self.indexer.allocate_storage(token_capacity)

    def get_token_bytes(self):
        return super().get_token_bytes() + self.indexer.get_token_bytes()

    def indexer_view(self, layer):
        return self.indexer.k_storage[self.indexer.get_storage_layer_index(layer)].view(-1, self.indexer_dim)

    def _get_transfer_regions(self, page_tokens):
        regions = super()._get_transfer_regions(page_tokens)
        offset = regions[-1].byte_end
        (indexer,) = self.indexer._get_transfer_regions(page_tokens)
        return (
            *regions,
            replace(
                indexer, field="indexer.k", byte_start=offset + indexer.byte_start, byte_end=offset + indexer.byte_end
            ),
        )

    def _transfer_layouts(self, layout):
        key, value, pooled_key = layout.regions
        kv_layout = replace(layout, regions=(key, value))
        indexer_layout = replace(layout, regions=(replace(pooled_key, field="k"),))
        return kv_layout, indexer_layout

    def write_to_cpu(self, token_indices, cpu_page_buffers, cpu_page_indices, layout, cpu_page_ready_flags=None):
        kv_layout, indexer_layout = self._transfer_layouts(layout)
        super().write_to_cpu(token_indices, cpu_page_buffers, cpu_page_indices, kv_layout, cpu_page_ready_flags)
        self.indexer.write_to_cpu(
            token_indices, cpu_page_buffers, cpu_page_indices, indexer_layout, cpu_page_ready_flags
        )

    def read_from_cpu(self, cpu_page_buffers, cpu_page_indices, token_indices, layout):
        kv_layout, indexer_layout = self._transfer_layouts(layout)
        super().read_from_cpu(cpu_page_buffers, cpu_page_indices, token_indices, kv_layout)
        self.indexer.read_from_cpu(cpu_page_buffers, cpu_page_indices, token_indices, indexer_layout)

    def write_to_pd_page(self, token_indices, pd_page_buffers, pd_page_index, layout):
        kv_layout, indexer_layout = self._transfer_layouts(layout)
        super().write_to_pd_page(token_indices, pd_page_buffers, pd_page_index, kv_layout)
        self.indexer.write_to_pd_page(token_indices, pd_page_buffers, pd_page_index, indexer_layout)

    def read_from_pd_page(self, pd_page_buffers, token_indices, pd_page_index, layout):
        kv_layout, indexer_layout = self._transfer_layouts(layout)
        super().read_from_pd_page(pd_page_buffers, token_indices, pd_page_index, kv_layout)
        self.indexer.read_from_pd_page(pd_page_buffers, token_indices, pd_page_index, indexer_layout)

    def copy_full_att_tokens(self, src_indices, dst_indices):
        super().copy_full_att_tokens(src_indices, dst_indices)
        self.indexer.copy_full_att_tokens(src_indices, dst_indices)

    def copy_tokens_from_dp(self, src_token_indices, dst_token_indices, remote_dp_full_att_state):
        super().copy_tokens_from_dp(src_token_indices, dst_token_indices, remote_dp_full_att_state)
        self.indexer.copy_tokens_from_dp(src_token_indices, dst_token_indices, remote_dp_full_att_state.indexer)


class QSAFullAttentionState(_QSAIndexerCacheMixin, GQAFullAttentionState):
    def __init__(self, layout_config, indexer_dim, page_size=1, device="meta", pool_slot_stride=1):
        super().__init__(layout_config, page_size, device)
        self._init_indexer_cache(indexer_dim, layout_config.dtype, pool_slot_stride)
