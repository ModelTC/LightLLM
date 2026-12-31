"""稠密 MLA 的 block16 NVFP4 缓存 State，末尾保留原精度 RoPE。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod
from typing import TYPE_CHECKING, List

import torch

from lightllm.platform import DeviceLike, assert_on_device, get_device
from lightllm.utils.envs_utils import get_env_start_args

from ...types import AxisMapping, TransferRegion
from ...utils import deepcopy_result, dtype_name
from ..base_state import FullAttentionState
from ..dp_transfer import copy_packed_tokens
from ..packed_mla.packed_transfer import transfer_packed_pages

if TYPE_CHECKING:
    from lightllm.common.attention.state.types import StateTransferLayout


@dataclass(frozen=True)
class NVFP4MLAConfig:
    """NVFP4 稠密 MLA 的静态布局配置：非旋转 latent 按 block16 E2M1/E4M3 编码，末尾保留原精度 RoPE。"""

    # 外层顺序对应物理存储层，组内逻辑层共享同一份 KV 存储；各组非空，逻辑层不可重复。
    logical_layer_groups: tuple[tuple[int, ...], ...]
    # 编码前的完整 latent 宽度（含末尾 RoPE 维度，不含 indexer 或 padding）。
    latent_dim: int
    # 逻辑 latent 末尾保留原始计算精度的 RoPE 元素数，须满足 0 < rope_dim < latent_dim 且 16 对齐。
    rope_dim: int
    # 输入 latent 与保留 RoPE 的浮点计算精度（仅支持 float16 / bfloat16）。
    latent_dtype: torch.dtype
    # 所属模型 TP 组内的 rank；各 rank 复制相同数据，仅 rank 0 写出共享外部页。
    tp_rank: int = 0
    # 保存完整副本的 TP rank 数，不改变单 rank 存储行宽。
    tp_world_size: int = 1

    @property
    def packed_row_bytes(self) -> int:
        """单条编码后物理行的字节数：打包 E2M1 latent + E4M3 scale + 原精度 RoPE。"""
        nope_dim = self.latent_dim - self.rope_dim
        return nope_dim // 16 * 9 + self.rope_dim * self.latent_dtype.itemsize

    def __post_init__(self) -> None:
        assert isinstance(self.logical_layer_groups, tuple) and all(
            isinstance(group, tuple) and group for group in self.logical_layer_groups
        ), "layer groups must be a tuple of nonempty tuples"
        layers = [layer for group in self.logical_layer_groups for layer in group]
        assert all(
            isinstance(layer, int) and layer >= 0 for layer in layers
        ), "logical layer IDs must be nonnegative integers"
        assert len(layers) == len(set(layers)), "a logical layer must belong to exactly one storage group"
        assert 0 <= self.tp_rank < self.tp_world_size
        assert 0 < self.rope_dim < self.latent_dim and self.rope_dim % 16 == 0
        assert (self.latent_dim - self.rope_dim) % 32 == 0
        assert self.latent_dtype in (torch.bfloat16, torch.float16)


class NVFP4MLAState(FullAttentionState):
    """独立的 NVFP4 稠密 MLA 存储实现，直接继承 FullAttentionState，不继承其他具体 State。"""

    # ========================================================================
    # 一、资源定义与初始化
    # ========================================================================

    def __init__(
        self,
        layout_config: NVFP4MLAConfig,
        page_size: int = 1,
        device: DeviceLike | None = None,
    ) -> None:
        """按 NVFP4 MLA 布局配置准备存储元信息，实际显存由 allocate_storage 分配。"""
        self.config = layout_config
        self.state_name: str | None = None  # 由 manager 绑定模型角色时设置。
        # 外层下标是物理层位置；组内多个逻辑层映射到同一份压缩字节存储。
        self._logical_to_storage_layer = {
            logical_layer_id: storage_layer_index
            for storage_layer_index, logical_layer_group in enumerate(layout_config.logical_layer_groups)
            for logical_layer_id in logical_layer_group
        }
        self.page_size = page_size
        self.device = get_device(device=device)
        self.capacity = 0
        self.storage: torch.Tensor | None = None

    def get_state_type(self) -> str:
        """返回编码格式与 RoPE 精度对应的存储方案标记。"""
        return "mla_nvfp4_block16_rope_" + dtype_name(dtype=self.config.latent_dtype)

    def allocate_storage(self, token_capacity: int) -> None:
        """按统一 token 容量分配编码后的 uint8 物理存储与 HOLD 页。"""
        self.capacity = token_capacity
        self.storage = torch.empty(
            size=(
                len(self.config.logical_layer_groups),
                token_capacity + self.page_size,
                1,
                self.config.packed_row_bytes,
            ),
            dtype=torch.uint8,
            device=self.device,
        )

    def get_token_bytes(self) -> int:
        """由配置计算当前 TP rank 的单 token 物理字节数，无需分配存储。"""
        return len(self.config.logical_layer_groups) * self.config.packed_row_bytes

    # ========================================================================
    # 二、Full attention：计算视图、KV 写入与完整 token 复制
    # ========================================================================

    def contains_logical_layer(self, logical_layer_id: int) -> bool:
        """判断指定逻辑层是否属于当前 State 的层映射，共享层同样返回 True。"""
        return logical_layer_id in self._logical_to_storage_layer

    def get_storage_layer_index(self, logical_layer_id: int) -> int:
        """按逻辑层号查询存储物理行；共享逻辑层返回同一下标。"""
        return self._logical_to_storage_layer[logical_layer_id]

    def get_layer_view(self, logical_layer_id: int) -> torch.Tensor:
        """按逻辑层号返回打包字节视图，形状 [slots, 1, packed_row_bytes]，dtype=uint8。"""
        return self.storage[self.get_storage_layer_index(logical_layer_id=logical_layer_id)]

    def write_full_att_kv(self, logical_layer_id: int, token_indices: torch.Tensor, kv: torch.Tensor) -> None:
        """将原精度 MLA latent 与 RoPE 按 block16 NVFP4 编码写入指定物理槽位。"""
        assert_on_device(tensor=token_indices, name="token_indices")
        assert kv.dtype == self.config.latent_dtype, "MLA KV writes must match the configured computation dtype"
        if not token_indices.numel():
            return
        assert_on_device(tensor=kv, name="kv")
        assert_on_device(tensor=self.storage, name="storage")
        from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla

        quantize_nvfp4_mla(
            kv=kv,
            token_indices=token_indices,
            out=self.get_layer_view(logical_layer_id=logical_layer_id),
            rope_dim=self.config.rope_dim,
        )

    def copy_full_att_tokens(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        """按字节整行复制完整 token 数据（含打包数据、scale 与 RoPE），源与目标由调用方保证不重叠。"""
        assert_on_device(tensor=src_indices, name="src_indices")
        assert_on_device(tensor=dst_indices, name="dst_indices")
        assert (
            src_indices.ndim == dst_indices.ndim == 1 and src_indices.numel() == dst_indices.numel()
        ), "token copies require equal one-dimensional index tensors"
        assert src_indices.dtype in (torch.int32, torch.int64) and dst_indices.dtype in (
            torch.int32,
            torch.int64,
        ), "token indices must be integer tensors"
        assert_on_device(tensor=self.storage, name="storage")
        if not src_indices.numel():
            return
        from lightllm.common.basemodel.triton_kernel.kv_move import copy_kv_buffer_to_kv_buffer

        copy_kv_buffer_to_kv_buffer(
            src_mem_index=src_indices,
            dst_mem_index=dst_indices,
            kv_buffer=self.storage,
        )

    # ========================================================================
    # 三、CPU Cache 数据交换
    # ========================================================================

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_cpu_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """按全局 CPU 页大小返回字段区间与 TP 切片，作为 CPU 页容量计算依据。"""
        page_tokens = get_env_start_args().cpu_cache_token_page_size
        return self._get_transfer_regions(page_tokens=page_tokens)

    def write_to_cpu(
        self,
        token_indices: torch.Tensor,
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: List[int],
        layout: StateTransferLayout,
        cpu_page_ready_flags: list[bool] | None = None,
    ) -> None:
        """按布局直接写出打包后的 token 字节行，不创建中间存储。"""
        assert cpu_page_buffers.device.type == "cpu", "CPU cache buffer must reside on CPU"
        transfer_packed_pages(
            kv_storage=self.storage,
            token_indices=token_indices,
            page_buffers=cpu_page_buffers,
            page_indices=cpu_page_indices,
            layout=layout,
            write=True,
            page_readies=cpu_page_ready_flags,
        )

    def read_from_cpu(
        self,
        cpu_page_buffers: torch.Tensor,
        cpu_page_indices: List[int],
        token_indices: torch.Tensor,
        layout: StateTransferLayout,
    ) -> None:
        """按布局直接恢复打包后的 token 字节行，保留未参与的存储区域。"""
        assert cpu_page_buffers.device.type == "cpu", "CPU cache buffer must reside on CPU"
        transfer_packed_pages(
            kv_storage=self.storage,
            token_indices=token_indices,
            page_buffers=cpu_page_buffers,
            page_indices=cpu_page_indices,
            layout=layout,
            write=False,
        )

    # ========================================================================
    # 四、DP 迁移
    # ========================================================================

    def copy_tokens_from_dp(
        self,
        src_token_indices: torch.Tensor,
        dst_token_indices: torch.Tensor,
        remote_dp_full_att_state: NVFP4MLAState,
    ) -> None:
        """复制其他 DP 同一 TP 分片的完整编码 token 数据，层顺序保持一致。"""
        assert (
            type(remote_dp_full_att_state) is type(self) and remote_dp_full_att_state.config == self.config
        ), "DP copy requires the same encoding and equivalent TP state configurations"
        assert_on_device(tensor=src_token_indices, name="src_token_indices")
        assert_on_device(tensor=dst_token_indices, name="dst_token_indices")
        assert src_token_indices.numel() == dst_token_indices.numel(), "source and destination token counts differ"
        copy_packed_tokens(
            src_storage=remote_dp_full_att_state.storage,
            dst_storage=self.storage,
            src_token_indices=src_token_indices,
            dst_token_indices=dst_token_indices,
        )

    # ========================================================================
    # 五、PD 分离传输
    # ========================================================================

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_pd_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """按全局 PD 页大小返回字段与切片，交由管理器安排其在联合页中的位置。"""
        page_tokens = get_env_start_args().pd_kv_page_size
        return self._get_transfer_regions(page_tokens=page_tokens)

    def write_to_pd_page(
        self,
        token_indices: torch.Tensor,
        pd_page_buffers: torch.Tensor,
        pd_page_index: int,
        layout: StateTransferLayout,
    ) -> None:
        """按布局直接写出打包后的 token 字节行，不创建中间存储。"""
        assert_on_device(tensor=pd_page_buffers, name="pd_page_buffers")
        transfer_packed_pages(
            kv_storage=self.storage,
            token_indices=token_indices,
            page_buffers=pd_page_buffers,
            page_indices=[pd_page_index],
            layout=layout,
            write=True,
        )

    def read_from_pd_page(
        self,
        pd_page_buffers: torch.Tensor,
        token_indices: torch.Tensor,
        pd_page_index: int,
        layout: StateTransferLayout,
    ) -> None:
        """按布局直接恢复打包后的 token 字节行，保留未参与的存储区域。"""
        assert_on_device(tensor=pd_page_buffers, name="pd_page_buffers")
        transfer_packed_pages(
            kv_storage=self.storage,
            token_indices=token_indices,
            page_buffers=pd_page_buffers,
            page_indices=[pd_page_index],
            layout=layout,
            write=False,
        )

    # ========================================================================
    # 六、私有辅助实现
    # ========================================================================

    def _get_transfer_regions(self, page_tokens: int) -> tuple[TransferRegion, ...]:
        """各 rank 复制同一编码字节行，仅 rank 0 写出共享外部页，所有 rank 均可读回。"""
        config = self.config
        row_bytes = config.packed_row_bytes
        shape = (len(config.logical_layer_groups), page_tokens, 1, row_bytes)
        return (
            TransferRegion(
                field="kv",
                byte_start=0,
                byte_end=prod(shape),
                dtype=torch.uint8,
                axes=("layer", "token", "head", "dim"),
                shape=shape,
                axis_mappings=(
                    AxisMapping(axis="head", local_start=0, external_start=0, length=1),
                    AxisMapping(axis="dim", local_start=0, external_start=0, length=row_bytes),
                ),
                write_enabled=config.tp_rank == 0,
            ),
        )
