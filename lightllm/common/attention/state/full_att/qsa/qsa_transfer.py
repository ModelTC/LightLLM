"""QSA 的统一 CPU/PD 页传输：按 token 和页索引直接交换 K、V 与 pooled indexer key。"""

import torch
import triton
import triton.language as tl

from lightllm.platform import get_device, is_on_device

from ...types import StateTransferLayout
from ...utils import merge_contiguous_tail_dims, view_max_copy_dtype


def transfer_qsa_pages(
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    indexer_k_storage: torch.Tensor,
    token_indices: torch.Tensor,
    page_buffers: torch.Tensor,
    page_indices: list[int],
    layout: StateTransferLayout,
    write: bool,
    grid_num: int = 24,
    page_readies: list[bool] | None = None,
    num_warps: int = 8,
    num_stages: int = 1,
) -> None:
    """直接搬运 QSA 的 K、V 与 indexer.k 字段，同步由调用方负责。"""
    assert grid_num > 0, "grid_num must be positive"
    assert is_on_device(k_storage), "page transfers require CUDA State storage"
    assert page_buffers.ndim >= 2, "page buffers must include a leading page dimension"
    assert isinstance(page_indices, list), "page indices must be a list"
    if page_buffers.device.type == "cpu":
        assert page_buffers.is_pinned(), "CPU pages must be pinned or registered"
    page_tokens = layout.tokens_per_page
    assert page_tokens is not None and page_tokens > 0, "QSA transfers require a positive token capacity"
    assert is_on_device(token_indices), "token indices must reside on CUDA"
    token_count = token_indices.numel()
    assert len(page_indices) == triton.cdiv(x=token_count, y=page_tokens), "QSA token and page counts differ"
    if write and page_readies is not None:
        assert len(page_readies) == len(page_indices), "page and ready counts differ"
        if all(page_readies):
            return
    if token_count == 0:
        return

    device: torch.device = get_device()
    page_ids = torch.tensor(data=page_indices, dtype=torch.int64, pin_memory=True).to(
        device=device,
        non_blocking=True,
    )
    device_page_readies = None
    if write and page_readies is not None:
        device_page_readies = torch.tensor(data=page_readies, dtype=torch.bool, pin_memory=True).to(
            device=device,
            non_blocking=True,
        )

    page_bytes = page_buffers.view(torch.uint8).view(page_buffers.shape[0], -1)
    axes = ("layer", "token", "head", "dim")
    copy_views = []
    for region in layout.regions:
        if write and not region.write_enabled:
            continue
        if region.field == "k":
            local = k_storage
        elif region.field == "v":
            local = v_storage
        elif region.field == "indexer_k":
            local = indexer_k_storage
        else:
            raise AssertionError(f"unknown QSA transfer field {region.field}")
        external = page_bytes[:, region.byte_start : region.byte_end].view(region.dtype)
        external = external.view(page_buffers.shape[0], *region.shape)
        external = external.permute(0, *(region.axes.index(axis) + 1 for axis in axes))
        local_slices = [slice(None)] * 4
        external_slices = [slice(None)] * 5
        for axis_mapping in region.axis_mappings:
            axis = axes.index(axis_mapping.axis)
            local_slices[axis] = slice(axis_mapping.local_start, axis_mapping.local_start + axis_mapping.length)
            external_slices[axis + 1] = slice(
                axis_mapping.external_start, axis_mapping.external_start + axis_mapping.length
            )
        local = local[tuple(local_slices)]
        external = external[tuple(external_slices)]
        assert local.dtype == external.dtype
        assert (local.shape[0], local.shape[2], local.shape[3]) == (
            external.shape[1],
            external.shape[3],
            external.shape[4],
        ), "local and external copy views must have the same shape"
        copy_views.append((local, external))

    for local, external in copy_views:
        local, external = merge_contiguous_tail_dims(
            copies=[(local, external)],
            start_dim=-2,
            keepdim=True,
        )[0]
        local, external = view_max_copy_dtype(copies=[(local, external)])[0]
        total_elements = local.shape[0] * token_count * local.shape[2] * local.shape[3]
        _copy_qsa_pages[(grid_num,)](
            LOCAL=local,
            EXTERNAL=external,
            TOKEN_IDS=token_indices,
            TOKEN_STRIDE=token_indices.stride(0),
            PAGE_IDS=page_ids,
            PAGE_READIES=device_page_readies,
            HAS_PAGE_READIES=device_page_readies is not None,
            token_count=token_count,
            element_count=total_elements,
            LOCAL_STRIDES=local.stride(),
            EXTERNAL_STRIDES=external.stride(),
            PAGE_TOKENS=page_tokens,
            HEADS=local.shape[2],
            WIDTH=local.shape[3],
            ELEMENT_BYTES=local.element_size(),
            WRITE=write,
            BLOCK=1024,
            NUM_STAGES=num_stages,
            num_warps=num_warps,
        )


@triton.jit
def _copy_qsa_pages(
    LOCAL,
    EXTERNAL,
    TOKEN_IDS,
    PAGE_IDS,
    PAGE_READIES,
    token_count,
    element_count,
    TOKEN_STRIDE: tl.constexpr,
    LOCAL_STRIDES: tl.constexpr,
    EXTERNAL_STRIDES: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ELEMENT_BYTES: tl.constexpr,
    HAS_PAGE_READIES: tl.constexpr,
    WRITE: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    if ELEMENT_BYTES == 1:
        LOCAL = LOCAL.to(dtype=tl.pointer_type(element_ty=tl.uint8))
        EXTERNAL = EXTERNAL.to(dtype=tl.pointer_type(element_ty=tl.uint8))
    elif ELEMENT_BYTES == 2:
        LOCAL = LOCAL.to(dtype=tl.pointer_type(element_ty=tl.uint16))
        EXTERNAL = EXTERNAL.to(dtype=tl.pointer_type(element_ty=tl.uint16))
    elif ELEMENT_BYTES == 4:
        LOCAL = LOCAL.to(dtype=tl.pointer_type(element_ty=tl.uint32))
        EXTERNAL = EXTERNAL.to(dtype=tl.pointer_type(element_ty=tl.uint32))
    else:
        LOCAL = LOCAL.to(dtype=tl.pointer_type(element_ty=tl.uint64))
        EXTERNAL = EXTERNAL.to(dtype=tl.pointer_type(element_ty=tl.uint64))

    token_count = tl.cast(input=token_count, dtype=tl.int64)
    program_start = tl.program_id(axis=0).to(dtype=tl.int64) * BLOCK
    grid_stride = tl.num_programs(axis=0).to(dtype=tl.int64) * BLOCK
    block_offsets = tl.arange(start=0, end=BLOCK)
    for block_start in tl.range(program_start, element_count, grid_stride, num_stages=NUM_STAGES):
        offsets = block_start + block_offsets
        valid = offsets < element_count
        token = offsets // (WIDTH * HEADS) % token_count

        copy_block = True
        if WRITE and HAS_PAGE_READIES:
            ready = tl.load(pointer=PAGE_READIES + token // PAGE_TOKENS, mask=valid, other=1)
            valid = valid & ~ready
            copy_block = tl.sum(input=valid.to(dtype=tl.int32), axis=0) > 0
        if copy_block:
            dim = offsets % WIDTH
            head = offsets // WIDTH % HEADS
            storage_layer_index = offsets // (WIDTH * HEADS * token_count)
            slot = tl.load(pointer=TOKEN_IDS + token * TOKEN_STRIDE, mask=valid, other=0).to(dtype=tl.int64)
            page = tl.load(pointer=PAGE_IDS + token // PAGE_TOKENS, mask=valid, other=0).to(dtype=tl.int64)
            local_offset = (
                storage_layer_index * LOCAL_STRIDES[0]
                + slot * LOCAL_STRIDES[1]
                + head * LOCAL_STRIDES[2]
                + dim * LOCAL_STRIDES[3]
            )
            external_offset = (
                page * EXTERNAL_STRIDES[0]
                + storage_layer_index * EXTERNAL_STRIDES[1]
                + (token % PAGE_TOKENS) * EXTERNAL_STRIDES[2]
                + head * EXTERNAL_STRIDES[3]
                + dim * EXTERNAL_STRIDES[4]
            )
            if WRITE:
                value = tl.load(pointer=LOCAL + local_offset, mask=valid, other=0)
                tl.store(pointer=EXTERNAL + external_offset, value=value, mask=valid)
            else:
                value = tl.load(pointer=EXTERNAL + external_offset, mask=valid, other=0)
                tl.store(pointer=LOCAL + local_offset, value=value, mask=valid)
