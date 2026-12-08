from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch

from lightllm.common.attention.kernels.qsa.ple_history import (
    commit_ple_history,
    gather_ple_history,
    update_ple_history,
)

from ...types import AxisMapping, TensorField, TransferRegion
from ...utils import deepcopy_result
from ..base_state import BoundedAttentionState
from ..copy_kernel import copy_bounded_att_tensors
from ..transfer_utils import bounded_att_buffer_copies
from ..window_pages_pool import WindowPagesPool


def _copy_slots(source, target, src_indices, dst_indices):
    copy_bounded_att_tensors(
        copies=[(source[src], target[dst]) for src, dst in zip(src_indices, dst_indices, strict=True)]
    )


@dataclass(frozen=True)
class PLEStateConfig:
    logical_layer_ids: tuple[int, ...]
    conv_history_len: int
    conv_channels: int
    conv_dtype: torch.dtype
    tp_rank: int = 0


class PLEState(BoundedAttentionState):
    """Store per-request PLE convolution inputs and their cache snapshots."""

    def __init__(self, config, request_capacity, mtp_step=0, device="meta"):
        self.config = config
        self.state_name = None
        self._logical_to_storage_layer = {
            logical_layer: storage_layer for storage_layer, logical_layer in enumerate(config.logical_layer_ids)
        }
        conv_shape = (
            len(self._logical_to_storage_layer),
            request_capacity,
            config.conv_history_len + mtp_step,
            config.conv_channels,
        )
        self.conv_input_history = torch.zeros(conv_shape, dtype=config.conv_dtype, device=device)
        self.mtp_state_index = torch.zeros(request_capacity, dtype=torch.int32, device=device) if mtp_step else None
        self.big_pages_pool = self.small_pages_pool = None

    def get_state_type(self):
        # The registered name determines the order of fields in CPU and PD pages.
        return "qwen4_ple"

    def contains_logical_layer(self, logical_layer_id):
        return logical_layer_id in self._logical_to_storage_layer

    def get_layer_view(self, logical_layer_id):
        return self.conv_input_history[self._logical_to_storage_layer[logical_layer_id]]

    def gather_histories(self, metadata, reset_empty_prefix=False):
        histories = {}
        mtp_state_index = None if reset_empty_prefix else self.mtp_state_index
        for logical_layer, storage_layer in self._logical_to_storage_layer.items():
            histories[logical_layer] = gather_ple_history(
                metadata.active_rows,
                metadata.b1_cu_q_seq_len,
                metadata.key_lengths,
                self.conv_input_history[storage_layer],
                self.config.conv_history_len,
                mtp_state_index,
                reset_empty_prefix,
            )
        return histories

    def update_history(self, logical_layer_id, metadata, conv_input_history, conv_inputs, *, speculative):
        update_ple_history(
            conv_input_history,
            conv_inputs,
            metadata.b1_cu_q_seq_len,
            metadata.active_rows,
            self.get_layer_view(logical_layer_id),
            speculative,
        )

    def initialize_page_pools(self, big_page_capacity, small_page_capacity=0, device="cpu", pin_memory=True):
        snapshot_shape = (len(self._logical_to_storage_layer), self.config.conv_history_len, self.config.conv_channels)
        self.big_pages_pool = (
            WindowPagesPool(big_page_capacity, snapshot_shape, self.config.conv_dtype, device, pin_memory)
            if big_page_capacity
            else None
        )
        self.small_pages_pool = (
            WindowPagesPool(small_page_capacity, snapshot_shape, self.config.conv_dtype, device, pin_memory)
            if small_page_capacity
            else None
        )

    def reset_bounded_att_state(self, req_indices):
        for request in req_indices:
            self.conv_input_history[:, request].zero_()
        self._reset_mtp_state_index(req_indices)

    def _reset_mtp_state_index(self, req_indices):
        if self.mtp_state_index is not None:
            self.mtp_state_index[req_indices] = 0

    @property
    def _prefill_conv_history(self):
        # Prefill writes the window at offset zero. Pages and DP/PD transfers use that layout.
        return self.conv_input_history[:, :, : self.config.conv_history_len]

    def _pool(self, page_kind):
        return {"big": self.big_pages_pool, "small": self.small_pages_pool}[page_kind]

    def _copy_pages(self, req_indices, page_kind, page_slot_ids, write):
        runtime = self._prefill_conv_history.transpose(0, 1)
        snapshots = self._pool(page_kind).buffer
        if write:
            _copy_slots(runtime, snapshots, req_indices, page_slot_ids)
        else:
            _copy_slots(snapshots, runtime, page_slot_ids, req_indices)

    def save_bounded_att_runtime_to_pages(self, req_indices, state_token_lens, page_kind, page_slot_ids):
        self._copy_pages(req_indices, page_kind, page_slot_ids, True)

    def restore_bounded_att_runtime_from_pages(self, req_indices, state_token_lens, page_kind, page_slot_ids):
        self._copy_pages(req_indices, page_kind, page_slot_ids, False)
        self._reset_mtp_state_index(req_indices)

    def commit_bounded_att_state(self, req_indices, accepted_steps, req_verify_width):
        if self.mtp_state_index is not None:
            commit_ple_history(self.mtp_state_index, req_indices, accepted_steps)

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_cpu_transfer_regions(self):
        history = self.conv_input_history
        shape = (history.shape[0], self.config.conv_history_len, self.config.conv_channels)
        return (
            TransferRegion(
                field="convolution",
                byte_start=0,
                byte_end=prod(shape) * history.element_size(),
                dtype=history.dtype,
                axes=("layer", "context", "dim"),
                shape=shape,
                axis_mappings=(
                    AxisMapping(axis="context", local_start=0, external_start=0, length=self.config.conv_history_len),
                    AxisMapping(axis="dim", local_start=0, external_start=0, length=self.config.conv_channels),
                ),
                write_enabled=self.config.tp_rank == 0,
            ),
        )

    get_pd_transfer_regions = get_cpu_transfer_regions

    def _transfer(self, histories, page_buffers, page_indices, layout, write):
        fields = [{"convolution": TensorField(history, ("layer", "context", "dim"))} for history in histories]
        for copies in bounded_att_buffer_copies(fields, page_buffers, layout, page_indices, write):
            copy_bounded_att_tensors(copies=copies)

    def write_state_pages_to_cpu(
        self, page_kind, page_slot_ids, cpu_page_buffers, cpu_page_indices, layout, cpu_page_ready_flags=None
    ):
        snapshots = self._pool(page_kind).buffer
        ready_flags = [False] * len(cpu_page_indices) if cpu_page_ready_flags is None else cpu_page_ready_flags
        selected = [
            (slot, page)
            for slot, page, ready in zip(page_slot_ids, cpu_page_indices, ready_flags, strict=True)
            if not ready
        ]
        histories = [snapshots[slot] for slot, _ in selected]
        self._transfer(histories, cpu_page_buffers, [page for _, page in selected], layout, write=True)

    def read_state_pages_from_cpu(self, cpu_page_buffers, cpu_page_indices, big_page_slot_ids, layout):
        snapshots = self.big_pages_pool.buffer
        histories = [snapshots[slot] for slot in big_page_slot_ids]
        self._transfer(histories, cpu_page_buffers, cpu_page_indices, layout, write=False)

    def copy_big_pages_from_dp(self, src_page_ids, dst_page_ids, remote_dp_bounded_state):
        source = remote_dp_bounded_state.big_pages_pool.buffer
        _copy_slots(source, self.big_pages_pool.buffer, src_page_ids, dst_page_ids)

    def copy_runtime_state_from_dp(self, src_req_indices, dst_req_indices, remote_dp_bounded_state):
        source = remote_dp_bounded_state._prefill_conv_history.transpose(0, 1)
        target = self._prefill_conv_history.transpose(0, 1)
        _copy_slots(source, target, src_req_indices, dst_req_indices)
        self._reset_mtp_state_index(dst_req_indices)

    def write_to_pd_page(self, req_idx, pd_page_buffers, pd_page_index, state_token_len, layout):
        self._transfer([self._prefill_conv_history[:, req_idx]], pd_page_buffers, [pd_page_index], layout, write=True)

    def read_from_pd_page(self, pd_page_buffers, req_idx, pd_page_index, state_token_len, layout):
        self._transfer([self._prefill_conv_history[:, req_idx]], pd_page_buffers, [pd_page_index], layout, write=False)
        self._reset_mtp_state_index([req_idx])
