"""两轮 StateLoop 的请求级 FP32 状态及前缀、DP、PD 快照。"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from ..types import PageKind, StateTransferLayout, TensorField, TransferRegion
from ..utils import deepcopy_result
from .base_state import BoundedAttentionState
from .copy_kernel import copy_bounded_att_tensors
from .transfer_utils import bounded_att_buffer_copies
from .window_pages_pool import WindowPagesPool


@triton.jit
def _commit_state_loop(
    carries,
    pending,
    req_indices,
    accepted_steps,
    req_verify_width,
    HOLD: tl.constexpr,
    WIDTH: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    req = tl.load(req_indices + i).to(tl.int64)
    accepted = tl.load(accepted_steps + i)
    width = tl.load(req_verify_width + i)
    if (req < 0) | (req >= HOLD) | (accepted <= 0) | (accepted > width) | (width > WIDTH):
        return
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = (req * WIDTH + accepted - 1) * SIZE + offsets
    value = tl.load(pending + src, mask=offsets < SIZE, other=0.0)
    tl.store(carries + req * SIZE + offsets, value, mask=offsets < SIZE)


class StateLoopState(BoundedAttentionState):
    """两个边界分别保存 S1 和 M，快照与 PD 都按请求一次性搬运两份状态。"""

    def __init__(
        self,
        logical_layer_ids: tuple[int, int],
        state_dim: int,
        request_capacity: int,
        tp_rank: int,
        device: str | torch.device = "meta",
        mtp_step: int = 0,
    ) -> None:
        self.state_name: str | None = None
        self.logical_layer_ids = logical_layer_ids
        self.tp_rank = tp_rank
        # 每个 TP rank 都执行完整的递推。请求内的两份向量连续，便于整体复制。
        self.carries = torch.zeros((request_capacity, 2, state_dim), dtype=torch.float32, device=device)
        # 每轮验证的暂存区包含锚点，前缀缓存和跨节点传输只读取已提交的 carries。
        self.pending = self.carries.new_empty((request_capacity, mtp_step + 1, 2, state_dim)) if mtp_step else None
        self.big_pages_pool: WindowPagesPool | None = None
        self.small_pages_pool: WindowPagesPool | None = None

    def get_state_type(self) -> str:
        return "sensenova_loop_moe_fp32"

    def contains_logical_layer(self, logical_layer_id: int) -> bool:
        return logical_layer_id in self.logical_layer_ids

    def get_layer_view(self, logical_layer_id: int) -> torch.Tensor:
        """返回指定边界的 [请求, 状态维度] 视图。"""
        return self.carries[:, self.logical_layer_ids.index(logical_layer_id)]

    def get_pending_view(self, logical_layer_id: int) -> torch.Tensor | None:
        if self.pending is None:
            return None
        return self.pending[:, :, self.logical_layer_ids.index(logical_layer_id)]

    def initialize_page_pools(
        self,
        big_page_capacity: int,
        small_page_capacity: int = 0,
        device: str | torch.device | int = "cpu",
        pin_memory: bool = True,
    ) -> None:
        def make_pool(capacity: int) -> WindowPagesPool | None:
            if not capacity:
                return None
            return WindowPagesPool(
                size=capacity,
                snapshot_shape=(2, 1, self.carries.shape[-1]),
                dtype=torch.float32,
                device=device,
                pin_memory=pin_memory,
            )

        self.big_pages_pool = make_pool(capacity=big_page_capacity)
        self.small_pages_pool = make_pool(capacity=small_page_capacity)

    def reset_bounded_att_state(self, req_indices: list[int]) -> None:
        for req in req_indices:
            self.carries[req].zero_()

    def commit_bounded_att_state(
        self, req_indices: torch.Tensor, accepted_steps: torch.Tensor, req_verify_width: torch.Tensor
    ) -> None:
        """按实际接受长度共同提交 S1 和原始 M，拒绝的后缀留在暂存区。"""
        if self.pending is None or not req_indices.numel():
            return
        size = self.carries[0].numel()
        _commit_state_loop[(req_indices.numel(), triton.cdiv(size, 256))](
            carries=self.carries,
            pending=self.pending,
            req_indices=req_indices,
            accepted_steps=accepted_steps,
            req_verify_width=req_verify_width,
            HOLD=self.carries.shape[0] - 1,
            WIDTH=self.pending.shape[1],
            SIZE=size,
            BLOCK=256,
        )

    def save_bounded_att_runtime_to_pages(
        self, req_indices: list[int], state_token_lens: list[int], page_kind: PageKind, page_slot_ids: list[int]
    ) -> None:
        pages = self._pages(page_kind=page_kind)
        copy_bounded_att_tensors(
            copies=[(self.carries[r], pages[p]) for r, p in zip(req_indices, page_slot_ids, strict=True)]
        )

    def restore_bounded_att_runtime_from_pages(
        self, req_indices: list[int], state_token_lens: list[int], page_kind: PageKind, page_slot_ids: list[int]
    ) -> None:
        pages = self._pages(page_kind=page_kind)
        copy_bounded_att_tensors(
            copies=[(pages[p], self.carries[r]) for r, p in zip(req_indices, page_slot_ids, strict=True)]
        )

    def copy_big_pages_from_dp(
        self, src_page_ids: list[int], dst_page_ids: list[int], remote_dp_bounded_state: StateLoopState
    ) -> None:
        src = remote_dp_bounded_state._pages(page_kind="big")
        dst = self._pages(page_kind="big")
        copy_bounded_att_tensors(copies=[(src[i], dst[j]) for i, j in zip(src_page_ids, dst_page_ids, strict=True)])

    def copy_runtime_state_from_dp(
        self, src_req_indices: list[int], dst_req_indices: list[int], remote_dp_bounded_state: StateLoopState
    ) -> None:
        src = remote_dp_bounded_state.carries
        copy_bounded_att_tensors(
            copies=[(src[i], self.carries[j]) for i, j in zip(src_req_indices, dst_req_indices, strict=True)]
        )

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_cpu_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """所有 TP rank 读完整快照，只有 rank 0 写共享页。"""
        return (
            TransferRegion(
                field="carries",
                byte_start=0,
                byte_end=self.carries[0].nbytes,
                dtype=torch.float32,
                axes=("layer", "dim"),
                shape=(2, self.carries.shape[-1]),
                axis_mappings=(),
                write_enabled=self.tp_rank == 0,
            ),
        )

    def write_state_pages_to_cpu(
        self,
        page_kind: PageKind,
        page_slot_ids: list[int],
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: list[int],
        layout: StateTransferLayout,
        cpu_page_ready_flags: list[bool] | None = None,
    ) -> None:
        pages = self._pages(page_kind=page_kind)
        selected = [
            (pages[slot], index)
            for i, (slot, index) in enumerate(zip(page_slot_ids, cpu_page_indices, strict=True))
            if cpu_page_ready_flags is None or not cpu_page_ready_flags[i]
        ]
        self._transfer(selected=selected, buffers=cpu_page_buffers, layout=layout, write=True)

    def read_state_pages_from_cpu(
        self,
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: list[int],
        big_page_slot_ids: list[int],
        layout: StateTransferLayout,
    ) -> None:
        pages = self._pages(page_kind="big")
        selected = [(pages[s], i) for s, i in zip(big_page_slot_ids, cpu_page_indices, strict=True)]
        self._transfer(selected=selected, buffers=cpu_page_buffers, layout=layout, write=False)

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_pd_transfer_regions(self) -> tuple[TransferRegion, ...]:
        return self.get_cpu_transfer_regions()

    def write_to_pd_page(
        self,
        req_idx: int,
        pd_page_buffers: torch.Tensor,
        pd_page_index: int,
        state_token_len: int,
        layout: StateTransferLayout,
    ) -> None:
        self._transfer(
            selected=[(self.carries[req_idx], pd_page_index)], buffers=pd_page_buffers, layout=layout, write=True
        )

    def read_from_pd_page(
        self,
        pd_page_buffers: torch.Tensor,
        req_idx: int,
        pd_page_index: int,
        state_token_len: int,
        layout: StateTransferLayout,
    ) -> None:
        self._transfer(
            selected=[(self.carries[req_idx], pd_page_index)], buffers=pd_page_buffers, layout=layout, write=False
        )

    def _pages(self, page_kind: PageKind) -> torch.Tensor:
        pool = self.big_pages_pool if page_kind == "big" else self.small_pages_pool
        assert pool is not None, f"{page_kind} pages are disabled"
        return pool.buffer.squeeze(2)

    def _transfer(
        self, selected: list[tuple[torch.Tensor, int]], buffers: torch.Tensor, layout: StateTransferLayout, write: bool
    ) -> None:
        """从快照池或实时请求选择完整状态，按统一页布局读写。"""
        fields = [{"carries": TensorField(tensor=t, axes=("layer", "dim"))} for t, _ in selected]
        for copies in bounded_att_buffer_copies(
            page_fields=fields,
            page_buffers=buffers,
            layout=layout,
            page_indices=[i for _, i in selected],
            write=write,
        ):
            copy_bounded_att_tensors(copies=copies)
