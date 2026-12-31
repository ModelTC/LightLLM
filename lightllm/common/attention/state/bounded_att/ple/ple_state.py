"""PLE（Position-Local Embedding）因果空洞卷积历史的有界 attention 状态管理。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch
import triton
import triton.language as tl

from lightllm.platform import DeviceLike, get_device

from ...types import AxisMapping, PageKind, StateTransferLayout, TensorField, TransferRegion
from ...utils import deepcopy_result
from ..base_state import BoundedAttentionState
from ..copy_kernel import copy_bounded_att_tensors
from ..transfer_utils import bounded_att_buffer_copies
from ..window_pages_pool import WindowPagesPool


@dataclass(frozen=True)
class PLEStateConfig:
    """PLE 卷积历史状态的静态布局配置。"""

    # 挂载 PLE 层的逻辑层号元组，顺序对应内部物理存储行下标；不可为空或重复。
    logical_layer_ids: tuple[int, ...]
    # 单次因果空洞卷积所需保留的历史输入长度，即 (ple_conv_kernel_size - 1) * ngram_size。
    conv_history_len: int
    # 卷积输入的特征通道宽度，等于 hc_count * hidden_size。
    conv_channels: int
    # 卷积历史张量的存储精度。
    conv_dtype: torch.dtype
    # 所属模型 TP 组内的 rank；仅 rank 0 负责向外部 CPU/PD 传输区写出共享副本。
    tp_rank: int = 0

    def __post_init__(self) -> None:
        assert self.logical_layer_ids and all(
            isinstance(layer, int) and layer >= 0 for layer in self.logical_layer_ids
        ), "logical layer IDs must be nonempty nonnegative integers"
        assert len(self.logical_layer_ids) == len(set(self.logical_layer_ids)), "logical layer IDs must be unique"
        assert self.conv_history_len > 0 and self.conv_channels > 0
        assert self.tp_rank >= 0


class PLEState(BoundedAttentionState):
    """按请求维护每层 PLE 卷积输入历史及其大小页/CPU/DP/PD 快照。"""

    # ========================================================================
    # 一、资源定义与初始化
    # ========================================================================

    def __init__(
        self,
        config: PLEStateConfig,
        request_capacity: int,
        mtp_step: int = 0,
        device: DeviceLike = "meta",
    ) -> None:
        """初始化各请求卷积历史运行态缓冲区与可选的 MTP 状态游标。"""
        self.config = config
        self.state_name: str | None = None
        self.mtp_step = mtp_step
        self._logical_to_storage_layer = {
            logical_layer: storage_layer for storage_layer, logical_layer in enumerate(config.logical_layer_ids)
        }
        conv_shape = (
            len(self._logical_to_storage_layer),
            request_capacity,
            config.conv_history_len + mtp_step,
            config.conv_channels,
        )
        device = get_device(device=device)
        self.conv_input_history = torch.zeros(conv_shape, dtype=config.conv_dtype, device=device)
        self.mtp_state_index = torch.zeros(request_capacity, dtype=torch.int32, device=device) if mtp_step else None
        self.big_pages_pool: WindowPagesPool | None = None
        self.small_pages_pool: WindowPagesPool | None = None

    def get_state_type(self) -> str:
        """返回与管理器成员名一致的算法存储方案标记（用于 CPU/PD 域匹配）。"""
        return "qwen4_ple"

    def initialize_page_pools(
        self,
        big_page_capacity: int,
        small_page_capacity: int = 0,
        device: DeviceLike = "cpu",
        pin_memory: bool = True,
    ) -> None:
        """创建保存 PLE 卷积前缀历史的大页与小页快照池；容量为 0 表示不启用对应页池。"""
        snapshot_shape = (
            len(self._logical_to_storage_layer),
            self.config.conv_history_len,
            self.config.conv_channels,
        )
        self.big_pages_pool = (
            WindowPagesPool(
                size=big_page_capacity,
                snapshot_shape=snapshot_shape,
                dtype=self.config.conv_dtype,
                device=device,
                pin_memory=pin_memory,
            )
            if big_page_capacity
            else None
        )
        self.small_pages_pool = (
            WindowPagesPool(
                size=small_page_capacity,
                snapshot_shape=snapshot_shape,
                dtype=self.config.conv_dtype,
                device=device,
                pin_memory=pin_memory,
            )
            if small_page_capacity
            else None
        )

    # ========================================================================
    # 二、Bounded attention：层视图、运行态重置、大小页与 MTP 提交
    # ========================================================================

    def contains_logical_layer(self, logical_layer_id: int) -> bool:
        """判断指定逻辑层是否受当前 PLE State 管理。"""
        return logical_layer_id in self._logical_to_storage_layer

    def get_layer_view(self, logical_layer_id: int) -> torch.Tensor:
        """按逻辑层号返回该层 [request, conv_history_len + mtp_step, conv_channels] 的运行态视图。"""
        return self.conv_input_history[self._logical_to_storage_layer[logical_layer_id]]

    def reset_bounded_att_state(self, req_indices: list[int]) -> None:
        """将指定请求槽位的 PLE 卷积历史与 MTP 游标清零，保留已保存的大小页快照。"""
        for request in req_indices:
            self.conv_input_history[:, request].zero_()
        self._reset_mtp_state_index(req_indices=req_indices)

    def save_bounded_att_runtime_to_pages(
        self,
        req_indices: list[int],
        state_token_lens: list[int],
        page_kind: PageKind,
        page_slot_ids: list[int],
    ) -> None:
        """将指定请求基准运行态（前 conv_history_len 窗口）保存到大小页快照池。"""
        del state_token_lens
        self._copy_pages(req_indices=req_indices, page_kind=page_kind, page_slot_ids=page_slot_ids, write=True)

    def restore_bounded_att_runtime_from_pages(
        self,
        req_indices: list[int],
        state_token_lens: list[int],
        page_kind: PageKind,
        page_slot_ids: list[int],
    ) -> None:
        """从大小页快照池恢复请求卷积历史窗口并重置 MTP 游标。"""
        del state_token_lens
        self._copy_pages(req_indices=req_indices, page_kind=page_kind, page_slot_ids=page_slot_ids, write=False)
        self._reset_mtp_state_index(req_indices=req_indices)

    def commit_bounded_att_state(
        self,
        req_indices: torch.Tensor,
        accepted_steps: torch.Tensor,
        req_verify_width: torch.Tensor,
    ) -> None:
        """在 MTP 验证完成后根据各请求接受步数推进卷积历史起始游标。"""
        del req_verify_width
        if self.mtp_state_index is not None:
            num_requests = req_indices.numel()
            if num_requests:
                _commit_ple_history_kernel[(triton.cdiv(num_requests, 128),)](
                    mtp_state_index_ptr=self.mtp_state_index,
                    req_indices_ptr=req_indices,
                    accepted_steps_ptr=accepted_steps,
                    num_requests=num_requests,
                    HOLD_REQUEST_ID=self.mtp_state_index.numel() - 1,
                    BLOCK_REQUESTS=128,
                )

    # ========================================================================
    # 三、CPU Cache 数据交换：读写大小页快照
    # ========================================================================

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_cpu_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """返回单份 PLE 卷积历史快照在 CPU 共享页中的字段区间与 TP 写出权限。"""
        return self._get_transfer_regions()

    def write_state_pages_to_cpu(
        self,
        page_kind: PageKind,
        page_slot_ids: list[int],
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: list[int],
        layout: StateTransferLayout,
        cpu_page_ready_flags: list[bool] | None = None,
    ) -> None:
        """将指定页池槽位的 PLE 快照写入 CPU 页，已就绪页面跳过写出。"""
        snapshots = self._pool(page_kind=page_kind).buffer
        ready_flags = [False] * len(cpu_page_indices) if cpu_page_ready_flags is None else cpu_page_ready_flags
        selected = [
            (slot, page)
            for slot, page, ready in zip(page_slot_ids, cpu_page_indices, ready_flags, strict=True)
            if not ready
        ]
        histories = [snapshots[slot] for slot, _ in selected]
        self._transfer(
            histories=histories,
            page_buffers=cpu_page_buffers,
            page_indices=[page for _, page in selected],
            layout=layout,
            write=True,
        )

    def read_state_pages_from_cpu(
        self,
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: list[int],
        big_page_slot_ids: list[int],
        layout: StateTransferLayout,
    ) -> None:
        """从 CPU 页恢复 PLE 卷积快照到大页快照池。"""
        assert self.big_pages_pool is not None, "big pages pool must be initialized before reading CPU pages"
        snapshots = self.big_pages_pool.buffer
        histories = [snapshots[slot] for slot in big_page_slot_ids]
        self._transfer(
            histories=histories,
            page_buffers=cpu_page_buffers,
            page_indices=cpu_page_indices,
            layout=layout,
            write=False,
        )

    # ========================================================================
    # 四、DP 迁移：大页快照与基准运行态复制
    # ========================================================================

    def copy_big_pages_from_dp(
        self,
        src_page_ids: list[int],
        dst_page_ids: list[int],
        remote_dp_bounded_state: PLEState,
    ) -> None:
        """复制其他 DP 实例同 TP 分片的大页快照到本地大页池。"""
        assert self.config == remote_dp_bounded_state.config
        if self.big_pages_pool is not None:
            assert remote_dp_bounded_state.big_pages_pool is not None
            self._copy_slots(
                source=remote_dp_bounded_state.big_pages_pool.buffer,
                target=self.big_pages_pool.buffer,
                src_indices=src_page_ids,
                dst_indices=dst_page_ids,
            )

    def copy_runtime_state_from_dp(
        self,
        src_req_indices: list[int],
        dst_req_indices: list[int],
        remote_dp_bounded_state: PLEState,
    ) -> None:
        """复制其他 DP 实例请求的基准运行态并重置目标槽位 MTP 游标。"""
        assert self.config == remote_dp_bounded_state.config
        source = remote_dp_bounded_state._prefill_conv_history.transpose(0, 1)
        target = self._prefill_conv_history.transpose(0, 1)
        self._copy_slots(
            source=source,
            target=target,
            src_indices=src_req_indices,
            dst_indices=dst_req_indices,
        )
        self._reset_mtp_state_index(req_indices=dst_req_indices)

    # ========================================================================
    # 五、PD 分离传输：读写基准运行态
    # ========================================================================

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_pd_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """返回单份 PLE 卷积历史在 PD 传输页中的字段区间与 TP 写出权限。"""
        return self._get_transfer_regions()

    def write_to_pd_page(
        self,
        req_idx: int,
        pd_page_buffers: torch.Tensor,
        pd_page_index: int,
        state_token_len: int,
        layout: StateTransferLayout,
    ) -> None:
        """将指定请求的基准卷积历史窗口写入 PD 传输页。"""
        del state_token_len
        self._transfer(
            histories=[self._prefill_conv_history[:, req_idx]],
            page_buffers=pd_page_buffers,
            page_indices=[pd_page_index],
            layout=layout,
            write=True,
        )

    def read_from_pd_page(
        self,
        pd_page_buffers: torch.Tensor,
        req_idx: int,
        pd_page_index: int,
        state_token_len: int,
        layout: StateTransferLayout,
    ) -> None:
        """从 PD 传输页恢复请求基准卷积历史并重置 MTP 游标。"""
        del state_token_len
        self._transfer(
            histories=[self._prefill_conv_history[:, req_idx]],
            page_buffers=pd_page_buffers,
            page_indices=[pd_page_index],
            layout=layout,
            write=False,
        )
        self._reset_mtp_state_index(req_indices=[req_idx])

    # ========================================================================
    # 六、私有辅助实现
    # ========================================================================

    @property
    def _prefill_conv_history(self) -> torch.Tensor:
        # Prefill、大小页与 DP/PD 传输统一读取起始的 conv_history_len 窗口，不包含末尾 MTP 候选扩展区。
        return self.conv_input_history[:, :, : self.config.conv_history_len]

    def _reset_mtp_state_index(self, req_indices: list[int]) -> None:
        if self.mtp_state_index is not None:
            self.mtp_state_index[req_indices] = 0

    def _pool(self, page_kind: PageKind) -> WindowPagesPool:
        assert page_kind in ("big", "small")
        pool = self.big_pages_pool if page_kind == "big" else self.small_pages_pool
        assert pool is not None, f"{page_kind} pages are disabled"
        return pool

    def _get_transfer_regions(self) -> tuple[TransferRegion, ...]:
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

    def _copy_pages(
        self,
        req_indices: list[int],
        page_kind: PageKind,
        page_slot_ids: list[int],
        write: bool,
    ) -> None:
        runtime = self._prefill_conv_history.transpose(0, 1)
        snapshots = self._pool(page_kind=page_kind).buffer
        if write:
            self._copy_slots(source=runtime, target=snapshots, src_indices=req_indices, dst_indices=page_slot_ids)
        else:
            self._copy_slots(source=snapshots, target=runtime, src_indices=page_slot_ids, dst_indices=req_indices)

    def _transfer(
        self,
        histories: list[torch.Tensor],
        page_buffers: torch.Tensor,
        page_indices: list[int],
        layout: StateTransferLayout,
        write: bool,
    ) -> None:
        fields = [
            {"convolution": TensorField(tensor=history, axes=("layer", "context", "dim"))} for history in histories
        ]
        for copies in bounded_att_buffer_copies(
            page_fields=fields,
            page_buffers=page_buffers,
            layout=layout,
            page_indices=page_indices,
            write=write,
        ):
            copy_bounded_att_tensors(copies=copies)

    @staticmethod
    def _copy_slots(
        source: torch.Tensor,
        target: torch.Tensor,
        src_indices: list[int],
        dst_indices: list[int],
    ) -> None:
        copy_bounded_att_tensors(
            copies=[(source[src], target[dst]) for src, dst in zip(src_indices, dst_indices, strict=True)]
        )


@triton.jit
def _commit_ple_history_kernel(
    mtp_state_index_ptr,
    req_indices_ptr,
    accepted_steps_ptr,
    num_requests,
    HOLD_REQUEST_ID: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_REQUESTS + tl.arange(0, BLOCK_REQUESTS)
    valid = row < num_requests
    request = tl.load(req_indices_ptr + row, valid, HOLD_REQUEST_ID)
    accepted = tl.load(accepted_steps_ptr + row, valid, 1)
    tl.store(mtp_state_index_ptr + request, accepted - 1, valid & (request != HOLD_REQUEST_ID))
