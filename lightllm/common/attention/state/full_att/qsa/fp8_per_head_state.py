from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from typing import TYPE_CHECKING, List

import torch

from lightllm.platform import DeviceLike, assert_on_device, get_device
from lightllm.utils.envs_utils import get_env_start_args

from ...types import AxisMapping, TransferRegion
from ...utils import deepcopy_result
from ..base_state import FullAttentionState
from ..dp_transfer import copy_qsa_tokens
from .qsa_transfer import transfer_qsa_pages

if TYPE_CHECKING:
    from lightllm.common.attention.backend.backends.gqa.gqa_fp8kv import FP8KVScales
    from lightllm.common.attention.state.types import StateTransferLayout


@dataclass(frozen=True)
class FP8PerHeadQSAAttentionConfig:
    """静态 per-head FP8 QSA 的逻辑与池化缓存布局；KV 为 uint8 FP8 编码，pooled indexer key 保持模型浮点精度。"""

    # 外层顺序对应物理存储层，组内逻辑层共享该方案的全部字段；各组非空，逻辑层不能重复。
    logical_layer_groups: tuple[tuple[int, ...], ...]
    # TP 切分前单份 K 或 V 的 head 数。
    global_head_num: int
    # 每个 K/V head 量化前的逻辑特征维度。
    head_dim: int
    # pooled indexer key 的浮点存储精度。
    indexer_dtype: torch.dtype
    # 单条 pooled indexer key 的逻辑特征宽度。
    indexer_dim: int
    # 每个 pooled indexer key 跨越的连续 token 槽位数，等于压缩比或 1。
    pool_slot_stride: int = 1
    # 所属模型 TP 组内的 rank。
    tp_rank: int = 0
    # 所属模型 TP 组大小。
    tp_world_size: int = 1
    # True 时各 rank 保存全部 K/V heads；False 时按 TP 切分或复制。
    replicated: bool = False

    @property
    def local_head_num(self) -> int:
        """当前 TP rank 保存的单份 K 或 V 的 head 数。"""
        return self.global_head_num if self.replicated else max(1, self.global_head_num // self.tp_world_size)

    @property
    def indexer_slot_dim(self) -> int:
        """每个 token 槽位承载的 pooled indexer key 切片宽度。"""
        return self.indexer_dim // self.pool_slot_stride

    def __post_init__(self) -> None:
        assert isinstance(self.logical_layer_groups, tuple) and all(
            isinstance(group, tuple) and group for group in self.logical_layer_groups
        ), "layer groups must be a tuple of nonempty tuples"
        layers = [layer for group in self.logical_layer_groups for layer in group]
        assert all(
            isinstance(layer, int) and layer >= 0 for layer in layers
        ), "logical layer IDs must be nonnegative integers"
        assert len(layers) == len(set(layers)), "a logical layer must belong to exactly one storage group"
        assert self.global_head_num > 0 and self.head_dim > 0 and 0 <= self.tp_rank < self.tp_world_size
        assert (
            self.replicated
            or self.global_head_num % self.tp_world_size == 0
            or self.tp_world_size % self.global_head_num == 0
        ), "KV heads require complete TP shards or replicas"
        assert self.indexer_dim > 0 and self.pool_slot_stride > 0 and self.indexer_dim % self.pool_slot_stride == 0


class FP8PerHeadQSAFullAttentionState(FullAttentionState):
    """静态 per-head FP8 QSA 的独立 full-attention 状态，直接管理 FP8 K/V、per-head scale 与 pooled indexer key。"""

    # ========================================================================
    # 一、资源定义与初始化
    # ========================================================================

    def __init__(
        self,
        layout_config: FP8PerHeadQSAAttentionConfig,
        page_size: int = 1,
        device: DeviceLike = "meta",
    ) -> None:
        """只记录布局配置，FP8 K/V、per-head 标定参数与 pooled indexer 存储由后续阶段绑定分配。"""
        self.config = layout_config
        self.storage_dtype = torch.uint8
        self.state_name: str | None = None
        self._logical_to_storage_layer = {
            logical_layer_id: storage_layer_index
            for storage_layer_index, logical_layer_group in enumerate(layout_config.logical_layer_groups)
            for logical_layer_id in logical_layer_group
        }
        self.page_size = page_size
        self.device = get_device(device=device)
        self.capacity = 0
        self.k_storage: torch.Tensor | None = None
        self.v_storage: torch.Tensor | None = None
        self.indexer_k_storage: torch.Tensor | None = None
        self.scales: torch.Tensor | None = None
        self.q_scales: torch.Tensor | None = None
        self._kv_descales: torch.Tensor | None = None

    @property
    def pool_slot_stride(self) -> int:
        """每个 pooled indexer key 跨越的连续 token 槽位数。"""
        return self.config.pool_slot_stride

    def bind_calibration(
        self,
        calibration: Mapping[str, object] | None,
        storage_layer_start: int,
    ) -> None:
        """在分配 KV 前绑定静态 per-head FP8 标定参数，并按 TP 切出当前 rank 的 head scale。"""
        if calibration is None:
            raise ValueError("FP8 per-head QSA requires --kv_quant_calibration_config_path")
        assert (
            self.k_storage is None and self.scales is None
        ), "calibration must be bound once before storage allocation"
        config = self.config
        storage_layer_count = len(config.logical_layer_groups)
        calibrated_layer_count = calibration["num_layers"]
        storage_layer_end = storage_layer_start + storage_layer_count
        assert (
            0 <= storage_layer_start < storage_layer_end <= calibrated_layer_count
        ), "calibration does not cover this State's physical layers"
        assert (
            calibration.get("quant_type", "per_head") == "per_head"
        ), "FP8PerHeadQSAFullAttentionState only supports per_head calibration"
        limits = torch.finfo(torch.float8_e4m3fn)
        assert (
            calibration.get("qmin", limits.min) == limits.min and calibration.get("qmax", limits.max) == limits.max
        ), "calibration range does not match float8_e4m3fn"

        def load_layer_slice(values: Mapping[str, object], shape: tuple[int, ...]) -> torch.Tensor:
            tensor = torch.tensor(data=values["scales"], dtype=torch.float32)
            assert tuple(values["scales_shape"]) == tensor.shape == shape, "invalid calibration scale shape"
            assert bool((torch.isfinite(tensor) & (tensor > 0)).all()), "calibration scales must be finite and positive"
            return tensor[storage_layer_start:storage_layer_end]

        def shard_heads(tensor: torch.Tensor, calibrated_heads: int) -> torch.Tensor:
            local_heads = config.local_head_num
            assert (
                calibrated_heads > 0 and (local_heads * config.tp_world_size) % calibrated_heads == 0
            ), "calibration heads do not cover the model's KV heads"
            if config.replicated:
                repeats = config.global_head_num // calibrated_heads
                assert repeats * calibrated_heads == config.global_head_num
                return tensor.repeat_interleave(repeats=repeats, dim=-1).contiguous()
            repeats = local_heads * config.tp_world_size // calibrated_heads
            expanded = tensor.repeat_interleave(repeats=repeats, dim=-1)
            return expanded[:, config.tp_rank * local_heads : (config.tp_rank + 1) * local_heads].contiguous()

        calibrated_heads = calibration["num_head"]
        # K/V 的标定分组必须覆盖逻辑 KV heads，同一 head 的 TP 副本共用 scale。
        assert (
            type(calibrated_heads) is int and calibrated_heads > 0 and config.global_head_num % calibrated_heads == 0
        ), (
            f"invalid FP8 QSA K/V calibration num_head={calibrated_heads!r}: "
            f"expected a positive divisor of the model's {config.global_head_num} KV heads"
        )
        all_scales = load_layer_slice(values=calibration, shape=(calibrated_layer_count, 2 * calibrated_heads))
        k_scales, v_scales = all_scales.split(split_size=calibrated_heads, dim=-1)
        self.scales = torch.cat(
            tensors=(
                shard_heads(tensor=k_scales, calibrated_heads=calibrated_heads),
                shard_heads(tensor=v_scales, calibrated_heads=calibrated_heads),
            ),
            dim=-1,
        )
        q_config = calibration.get("q_calibration")
        self.q_scales = None
        if q_config is not None:
            self.q_scales = shard_heads(
                tensor=load_layer_slice(values=q_config, shape=(calibrated_layer_count, q_config["num_head"])),
                calibrated_heads=q_config["num_head"],
            )

    def get_state_type(self) -> str:
        """返回静态 per-head FP8 QSA 对应的存储方案标记。"""
        stride_suffix = f"_c{self.config.pool_slot_stride}" if self.config.pool_slot_stride > 1 else ""
        return f"qsa_gqa_fp8_static_per_head_h{self.config.global_head_num}" f"_d{self.config.head_dim}{stride_suffix}"

    def allocate_storage(self, token_capacity: int) -> None:
        """分配 FP8 K/V 与 pooled indexer key 存储，把 per-head scale 迁至目标设备并整理 descale 视图。"""
        assert self.scales is not None, "static per-head FP8 calibration must be bound before allocation"
        self.capacity = token_capacity
        kv_shape = self._kv_storage_shape()
        indexer_shape = self._indexer_storage_shape()
        self.k_storage = torch.empty(size=kv_shape, dtype=self.storage_dtype, device=self.device)
        self.v_storage = torch.empty(size=kv_shape, dtype=self.storage_dtype, device=self.device)
        self.indexer_k_storage = torch.empty(size=indexer_shape, dtype=self.config.indexer_dtype, device=self.device)
        if self.k_storage.device.type != "meta":
            self.scales = self.scales.to(device=self.k_storage.device)
            if self.q_scales is not None:
                self.q_scales = self.q_scales.to(device=self.k_storage.device)
        # 提前把 per-head K/V descale 整理为 [layers, 2, local_head_num]，与 per-tensor 共用相同读取形状。
        self._kv_descales = self.scales.view(-1, 2, self.config.local_head_num).contiguous()

    def get_token_bytes(self) -> int:
        """累计当前 TP rank 的 FP8 K/V 与 pooled indexer key 单 token 字节数。"""
        config = self.config
        storage_layer_count = len(config.logical_layer_groups)
        kv_bytes = storage_layer_count * 2 * config.local_head_num * config.head_dim * self.storage_dtype.itemsize
        indexer_bytes = storage_layer_count * config.indexer_slot_dim * config.indexer_dtype.itemsize
        return kv_bytes + indexer_bytes

    # ========================================================================
    # 二、Full attention：计算视图、KV 写入与完整 token 复制
    # ========================================================================

    def contains_logical_layer(self, logical_layer_id: int) -> bool:
        """判断指定逻辑层是否属于当前 State 的层映射，共享层同样返回 True。"""
        return logical_layer_id in self._logical_to_storage_layer

    def get_storage_layer_index(self, logical_layer_id: int) -> int:
        """按逻辑层号查询存储及配套字段的物理行；共享逻辑层返回同一下标。"""
        return self._logical_to_storage_layer[logical_layer_id]

    def get_layer_view(self, logical_layer_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按逻辑层号同时返回该层的 FP8 K/V 与展平后的 pooled indexer key 视图。"""
        storage_layer_index = self.get_storage_layer_index(logical_layer_id=logical_layer_id)
        return (
            self.k_storage[storage_layer_index],
            self.v_storage[storage_layer_index],
            self.indexer_k_storage[storage_layer_index].view(-1, self.config.indexer_dim),
        )

    def get_kv_descales(self, logical_layer_id: int) -> torch.Tensor:
        """返回该逻辑层整理后的 per-head K/V descale，shape [2, local_head_num]。"""
        assert self._kv_descales is not None, "storage must be allocated before reading kv_descales"
        storage_layer_index = self.get_storage_layer_index(logical_layer_id=logical_layer_id)
        return self._kv_descales[storage_layer_index]

    def get_q_scale(self, logical_layer_id: int) -> torch.Tensor | None:
        """返回该逻辑层的静态 per-head query 量化 scale，未配置 q_calibration 时返回 None。"""
        if self.q_scales is None:
            return None
        storage_layer_index = self.get_storage_layer_index(logical_layer_id=logical_layer_id)
        return self.q_scales[storage_layer_index]

    def get_layer_kv_scales(self, logical_layer_id: int) -> "FP8KVScales":
        """返回该层 attention 使用的静态 per-head FP8 scale。"""
        from lightllm.common.attention.backend.backends.gqa.gqa_fp8kv import FP8KVScales

        storage_layer_index = self.get_storage_layer_index(logical_layer_id=logical_layer_id)
        head_num = self.config.local_head_num
        return FP8KVScales(
            k_scale=self.scales[storage_layer_index, :head_num],
            v_scale=self.scales[storage_layer_index, head_num:],
            q_scale=None if self.q_scales is None else self.q_scales[storage_layer_index],
        )

    def write_full_att_kv(self, logical_layer_id: int, token_indices: torch.Tensor, kv: torch.Tensor) -> None:
        """按静态 per-head FP8 标定参数量化输入 K/V 并写入指定物理 token 位置。"""
        assert_on_device(tensor=token_indices, name="token_indices")
        storage_layer_index = self.get_storage_layer_index(logical_layer_id=logical_layer_id)
        if not len(token_indices):
            return
        assert_on_device(tensor=self.k_storage, name="k_storage")
        from lightllm.common.basemodel.triton_kernel.destindex_copy_kv_fp8 import destindex_copy_kv_fp8

        destindex_copy_kv_fp8(
            KV=kv,
            DestLoc=token_indices,
            scales=self.scales[storage_layer_index],
            Out=self.k_storage[storage_layer_index].view(torch.float8_e4m3fn),
            is_per_tensor_quant=False,
            Out_v=self.v_storage[storage_layer_index].view(torch.float8_e4m3fn),
        )

    def copy_full_att_tokens(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        """复制全部所辖层的 FP8 K/V 与 pooled indexer key 完整 token 槽位。"""
        assert_on_device(tensor=src_indices, name="src_indices")
        assert_on_device(tensor=dst_indices, name="dst_indices")
        assert (
            src_indices.ndim == dst_indices.ndim == 1 and src_indices.numel() == dst_indices.numel()
        ), "token copies require equal one-dimensional index tensors"
        assert src_indices.dtype in (torch.int32, torch.int64) and dst_indices.dtype in (
            torch.int32,
            torch.int64,
        ), "token indices must be integer tensors"
        assert_on_device(tensor=self.k_storage, name="k_storage")
        if not src_indices.numel():
            return
        from lightllm.common.basemodel.triton_kernel.kv_move import copy_kv_buffer_to_kv_buffer

        copy_kv_buffer_to_kv_buffer(
            src_mem_index=src_indices,
            dst_mem_index=dst_indices,
            kv_buffer=self.k_storage,
        )
        copy_kv_buffer_to_kv_buffer(
            src_mem_index=src_indices,
            dst_mem_index=dst_indices,
            kv_buffer=self.v_storage,
        )
        copy_kv_buffer_to_kv_buffer(
            src_mem_index=src_indices,
            dst_mem_index=dst_indices,
            kv_buffer=self.indexer_k_storage,
        )

    # ========================================================================
    # 三、CPU Cache 数据交换
    # ========================================================================

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_cpu_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """按全局 CPU 页大小返回 FP8 K/V 与 indexer_k 的字段区间与 TP 切片。"""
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
        """按布局将有效 token 的 FP8 K/V 与 indexer_k 写出到指定 CPU 页。"""
        assert cpu_page_buffers.device.type == "cpu", "CPU cache buffer must reside on CPU"
        transfer_qsa_pages(
            k_storage=self.k_storage,
            v_storage=self.v_storage,
            indexer_k_storage=self.indexer_k_storage,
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
        """从指定 CPU 页读回 FP8 K/V 与 indexer_k 到 GPU 物理槽位。"""
        assert cpu_page_buffers.device.type == "cpu", "CPU cache buffer must reside on CPU"
        transfer_qsa_pages(
            k_storage=self.k_storage,
            v_storage=self.v_storage,
            indexer_k_storage=self.indexer_k_storage,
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
        remote_dp_full_att_state: FP8PerHeadQSAFullAttentionState,
    ) -> None:
        """复制其他 DP 同一 TP 分片的 FP8 K/V 与 pooled indexer key 完整 token 数据。"""
        assert (
            type(remote_dp_full_att_state) is type(self) and remote_dp_full_att_state.config == self.config
        ), "DP copy requires the same encoding and equivalent TP state configurations"
        assert_on_device(tensor=src_token_indices, name="src_token_indices")
        assert_on_device(tensor=dst_token_indices, name="dst_token_indices")
        assert src_token_indices.numel() == dst_token_indices.numel(), "source and destination token counts differ"
        copy_qsa_tokens(
            src_k_storage=remote_dp_full_att_state.k_storage,
            src_v_storage=remote_dp_full_att_state.v_storage,
            src_indexer_k_storage=remote_dp_full_att_state.indexer_k_storage,
            dst_k_storage=self.k_storage,
            dst_v_storage=self.v_storage,
            dst_indexer_k_storage=self.indexer_k_storage,
            src_token_indices=src_token_indices,
            dst_token_indices=dst_token_indices,
        )

    # ========================================================================
    # 五、PD 分离传输
    # ========================================================================

    @deepcopy_result
    @lru_cache(maxsize=None)
    def get_pd_transfer_regions(self) -> tuple[TransferRegion, ...]:
        """按全局 PD 页大小返回 FP8 K/V 与 indexer_k 的字段区间与 TP 切片。"""
        page_tokens = get_env_start_args().pd_kv_page_size
        return self._get_transfer_regions(page_tokens=page_tokens)

    def write_to_pd_page(
        self,
        token_indices: torch.Tensor,
        pd_page_buffers: torch.Tensor,
        pd_page_index: int,
        layout: StateTransferLayout,
    ) -> None:
        """按 token 索引将 FP8 K/V 与 indexer_k 直接写入指定 PD 页。"""
        assert_on_device(tensor=pd_page_buffers, name="pd_page_buffers")
        transfer_qsa_pages(
            k_storage=self.k_storage,
            v_storage=self.v_storage,
            indexer_k_storage=self.indexer_k_storage,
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
        """从指定 PD 页将 FP8 K/V 与 indexer_k 直接恢复到 GPU 物理槽位。"""
        assert_on_device(tensor=pd_page_buffers, name="pd_page_buffers")
        transfer_qsa_pages(
            k_storage=self.k_storage,
            v_storage=self.v_storage,
            indexer_k_storage=self.indexer_k_storage,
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
        """依次排列 FP8 K/V 与全副本 indexer_k 字段，描述全局页形状和本地 TP 切片。"""
        config = self.config
        byte_offset = 0
        regions = []
        storage_layer_count = len(config.logical_layer_groups)
        axes = ("layer", "token", "head", "dim")
        field_specs = (
            (
                "k",
                self.storage_dtype,
                config.local_head_num,
                config.global_head_num,
                config.head_dim,
                config.replicated,
            ),
            (
                "v",
                self.storage_dtype,
                config.local_head_num,
                config.global_head_num,
                config.head_dim,
                config.replicated,
            ),
            ("indexer_k", config.indexer_dtype, 1, 1, config.indexer_slot_dim, True),
        )
        for field_name, field_dtype, local_heads, global_heads, feature_width, replicate_across_tp in field_specs:
            local_shape = (storage_layer_count, page_tokens, local_heads, feature_width)
            global_shape = (storage_layer_count, page_tokens, global_heads, feature_width)
            if replicate_across_tp:
                external_head_start = 0
                write_enabled = config.tp_rank == 0
            else:
                replica_count = config.tp_world_size * local_heads // global_heads
                external_head_start = config.tp_rank // replica_count * local_heads
                write_enabled = config.tp_rank % replica_count == 0
            axis_mappings = tuple(
                AxisMapping(
                    axis=axis,
                    local_start=0,
                    external_start=external_head_start if axis == "head" else 0,
                    length=dimension,
                )
                for axis, dimension in zip(axes, local_shape)
                if axis not in ("layer", "token")
            )
            element_bytes = field_dtype.itemsize
            byte_offset = (byte_offset + element_bytes - 1) // element_bytes * element_bytes
            field_region = TransferRegion(
                field=field_name,
                byte_start=byte_offset,
                byte_end=byte_offset + prod(global_shape) * element_bytes,
                dtype=field_dtype,
                axes=axes,
                shape=global_shape,
                axis_mappings=axis_mappings,
                write_enabled=write_enabled,
            )
            regions.append(field_region)
            byte_offset = field_region.byte_end
        return tuple(regions)

    def _kv_storage_shape(self) -> tuple[int, ...]:
        return (
            len(self.config.logical_layer_groups),
            self.capacity + self.page_size,
            self.config.local_head_num,
            self.config.head_dim,
        )

    def _indexer_storage_shape(self) -> tuple[int, ...]:
        return (
            len(self.config.logical_layer_groups),
            self.capacity + self.page_size,
            1,
            self.config.indexer_slot_dim,
        )
