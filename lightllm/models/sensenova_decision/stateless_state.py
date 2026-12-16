"""Zero-VRAM stateless FullAttentionState for prefill-only bidirectional decision models.

LightLLM's AttentionStateManager and Router rely on a FullAttentionState to establish the
shared virtual token-index allocator (``full_att_allocator``) and per-step token capacity.
SenseNova-Decision-4B runs strictly prefill-only with bidirectional full attention and
``use_cache=False``, so it never persists KV cache across steps. This state satisfies the
FullAttentionState contract while allocating 0 bytes of GPU KV storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List

import torch

from lightllm.common.attention.state.full_att.base_state import FullAttentionState
from lightllm.common.attention.state.types import StateTransferLayout, TransferRegion
from lightllm.common.attention.state.utils import deepcopy_result


@dataclass(frozen=True)
class StatelessFullAttConfig:
    logical_layer_groups: tuple[tuple[int, ...], ...]


class StatelessFullAttentionState(FullAttentionState):
    """Zero-storage FullAttentionState used by stateless prefill-only models."""

    def __init__(self, logical_layer_ids: tuple[int, ...]) -> None:
        self.config = StatelessFullAttConfig(
            logical_layer_groups=tuple((layer_id,) for layer_id in logical_layer_ids)
        )
        self._layer_to_storage = {layer_id: idx for idx, layer_id in enumerate(logical_layer_ids)}
        self.page_size: int = 1
        self.device: torch.device = torch.device("meta")
        self.token_capacity: int = 0
        self.state_name: str = ""

    def get_state_type(self) -> str:
        return "stateless_gqa"

    def allocate_storage(self, token_capacity: int) -> None:
        self.token_capacity = int(token_capacity)

    def get_token_bytes(self) -> int:
        return 0

    def contains_logical_layer(self, logical_layer_id: int) -> bool:
        return logical_layer_id in self._layer_to_storage

    def get_storage_layer_index(self, logical_layer_id: int) -> int:
        return self._layer_to_storage[logical_layer_id]

    def get_layer_view(self, logical_layer_id: int) -> Any:
        return None, None

    def get_layer_kv_scales(self, logical_layer_id: int) -> Any:
        return None

    def write_full_att_kv(self, logical_layer_id: int, token_indices: torch.Tensor, kv: Any) -> None:
        return

    def copy_full_att_tokens(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        return

    # --- CPU / DP / PD transfer interfaces (unsupported for stateless prefill-only models) ---
    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_cpu_transfer_regions(self) -> tuple[TransferRegion, ...]:
        return ()

    def write_to_cpu(
        self,
        token_indices: torch.Tensor,
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: List[int],
        layout: StateTransferLayout,
        cpu_page_ready_flags: list[bool] | None = None,
    ) -> None:
        raise NotImplementedError("StatelessFullAttentionState does not support CPU KV cache")

    def read_from_cpu(
        self,
        token_indices: torch.Tensor,
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: List[int],
        layout: StateTransferLayout,
    ) -> None:
        raise NotImplementedError("StatelessFullAttentionState does not support CPU KV cache")

    def copy_tokens_from_dp(
        self,
        src_token_indices: torch.Tensor,
        dst_token_indices: torch.Tensor,
        remote_dp_full_att_state: Any,
    ) -> None:
        raise NotImplementedError("StatelessFullAttentionState does not support DP KV copy")

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_pd_transfer_regions(self) -> tuple[TransferRegion, ...]:
        return ()

    def write_to_pd_page(
        self,
        token_indices: torch.Tensor,
        pd_page_buffers: torch.Tensor,
        pd_page_index: int,
        layout: StateTransferLayout,
    ) -> None:
        raise NotImplementedError("StatelessFullAttentionState does not support PD KV transfer")

    def read_from_pd_page(
        self,
        pd_page_buffers: torch.Tensor,
        token_indices: torch.Tensor,
        pd_page_index: int,
        layout: StateTransferLayout,
    ) -> None:
        raise NotImplementedError("StatelessFullAttentionState does not support PD KV transfer")
