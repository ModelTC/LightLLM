"""Sliding-window cache staging for DeepSeek V4 prefill.

A prefill writes each request's window into a workspace instead of the runtime SWA cache, so long
prompts can attend to keys the ring would already have overwritten. The model reserves the
workspace before sizing the KV cache.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch
import triton

from lightllm.utils.dist_utils import get_current_device_id

if TYPE_CHECKING:
    from lightllm.common.attention_state.bounded_att import FP8E8M0SlidingWindowConfig
    from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel


@dataclass
class SwaPrefillWorkspace:
    """One prefill step's SWA workspace.

    swa_buffer is [layers, slots, packed_bytes]; HOLD_SWA_SLOT is its trailing page for the HOLD
    request. Per request slot, prefill_token_ranges holds [ready, end) positions written to the
    workspace and swa_prefill_workspace_offsets the request's first workspace slot (-1 unused).
    """

    swa_buffer: torch.Tensor
    HOLD_SWA_SLOT: int
    prefill_token_ranges: torch.Tensor
    swa_prefill_workspace_offsets: torch.Tensor


# One slice per manager and token layout. A draft with fewer layers reads a prefix.
_SWA_SPANS: WeakKeyDictionary = WeakKeyDictionary()


def claim_swa_prefill_workspace(model: "DeepseekV4TpPartModel", swa_config: "FP8E8M0SlidingWindowConfig") -> None:
    """Reserve this layout's bytes. A draft with fewer layers later reads a prefix of the same slice."""
    key, nbytes, _capacity, _layers, _tokens, _slot_bytes = _swa_prefill_spec(model=model, swa_config=swa_config)
    manager = model.attention_backend_manager
    table = _SWA_SPANS.get(manager)
    if table is None:
        table = {}
        _SWA_SPANS[manager] = table
    span = table.get(key)
    if span is None or (nbytes > span[1] and not manager._workspace_initialized):
        span = [None, nbytes]
        table[key] = span
    elif nbytes > span[1]:
        raise RuntimeError(f"reused swa workspace is {span[1]} bytes and cannot grow to {nbytes}")
    model._swa_span = span


def view_swa_prefill_workspace(
    model: "DeepseekV4TpPartModel", swa_config: "FP8E8M0SlidingWindowConfig"
) -> tuple[torch.Tensor, int]:
    """Return this model's slice of the shared region and the token capacity of each microbatch."""
    _key, nbytes, capacity, layer_count, token_num, slot_bytes = _swa_prefill_spec(model=model, swa_config=swa_config)
    region = _ensure_owned(model._swa_span)[:nbytes]
    return region.view(torch.uint8).view(layer_count, token_num, slot_bytes), capacity


def reserve_swa_prefill_workspace(
    model: "DeepseekV4TpPartModel", swa_config: "FP8E8M0SlidingWindowConfig"
) -> tuple[torch.Tensor, int]:
    """Claim, allocate when this manager has not initialized yet, and return the slice."""
    claim_swa_prefill_workspace(model=model, swa_config=swa_config)
    manager = model.attention_backend_manager
    if not manager._backend_registration_finished:
        manager.finish_backend_registration()
    if not manager._workspace_initialized:
        manager.init_shared_workspace()
    return view_swa_prefill_workspace(model=model, swa_config=swa_config)


def _swa_prefill_spec(
    model: "DeepseekV4TpPartModel", swa_config: "FP8E8M0SlidingWindowConfig"
) -> tuple[str, int, int, int, int, int]:
    page_token_num = swa_config.page_token_size
    max_forward_tokens = max(model.batch_max_tokens, model.max_req_num) + 2 * model.tp_world_size_
    capacity = (
        triton.cdiv(
            max_forward_tokens + model.max_req_num * (swa_config.window_size + 2 * page_token_num), page_token_num
        )
        * page_token_num
    )
    if model.args.run_mode == "decode":
        # D 节点初始化仍会对 HOLD 请求执行一次 prefill；只保留末尾的 HOLD 页，
        # 不为普通请求预留长 prefill 临时区，实际请求的前缀由 P 节点传入。
        capacity = 0
    regions = 1 + int(model.args.enable_prefill_microbatch_overlap)
    # 每个 microbatch 使用独立临时区；最后一页留给 HOLD 请求。
    token_num = regions * capacity + page_token_num
    # 物理行宽由 SWA 原子配置给出，这里仅决定 workspace 的 token 容量。
    slot_bytes = swa_config.get_packed_kv_bytes(page_token_num) // page_token_num
    layer_count = len(swa_config.logical_layer_ids)
    # The key is the token layout, not the model role. A draft with fewer layers reads a prefix.
    key = f"deepseek_v4_swa_prefill_{token_num}x{slot_bytes}"
    return key, layer_count * token_num * slot_bytes, capacity, layer_count, token_num, slot_bytes


def prepare_swa_prefill_workspace(infer_state, model) -> SwaPrefillWorkspace:
    """Stage the step's requests into the workspace region of the step's microbatch."""
    from lightllm.models.deepseek_v4.triton_kernel.swa_cache import prepare_swa_prefill_workspace as stage

    swa_state = infer_state.swa_state
    if getattr(model, "swa_prefill_scratch", None) is None:
        model.swa_prefill_scratch, model.swa_prefill_capacity = reserve_swa_prefill_workspace(
            model=model, swa_config=swa_state.config
        )
    swa_buffer, capacity = model.swa_prefill_scratch, model.swa_prefill_capacity
    workspace = SwaPrefillWorkspace(
        swa_buffer=swa_buffer,
        HOLD_SWA_SLOT=swa_buffer.shape[1] - swa_state.config.page_token_size,
        prefill_token_ranges=torch.zeros((swa_state.request_capacity, 2), dtype=torch.int32, device=swa_buffer.device),
        swa_prefill_workspace_offsets=torch.full(
            (swa_state.request_capacity,), -1, dtype=torch.int32, device=swa_buffer.device
        ),
    )
    stage(
        swa_state=swa_state,
        prefill_state=workspace,
        b_req_idx=infer_state.b_req_idx,
        b_ready_cache_len=infer_state.b_ready_cache_len,
        b_seq_len=infer_state.b_seq_len,
        workspace_base=infer_state.microbatch_index * capacity,
    )
    return workspace


def _ensure_owned(record: list) -> torch.Tensor:
    tensor = record[0]
    if tensor is None:
        tensor = torch.empty(record[1], dtype=torch.int8, device=get_current_device_id())
        record[0] = tensor
    return tensor
