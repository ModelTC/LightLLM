"""Prefill scratch for GLM-5 sparse attention over the packed FP8 cache.

FA3 sparse MLA prefill dequantizes the selected keys chunk by chunk into a fixed BF16 workspace.
The model claims the bytes before KV capacity planning. Main and draft share one buffer; a draft
reads a prefix. These buffers are the model's, separate from the attention reused workspace.
"""

from weakref import WeakKeyDictionary

import torch
import triton

from lightllm.utils.dist_utils import get_current_device_id


# Cap each microbatch's BF16 KV workspace at 2 GiB (2097152 × 512 × 2 bytes).
KV_GATHER_CHUNK_SIZE = 2097152
# One cu_seqlens buffer per manager. A later role reads a prefix of it.
_CU_SPANS: WeakKeyDictionary = WeakKeyDictionary()
_SCRATCH: WeakKeyDictionary = WeakKeyDictionary()


def prepare_sparse_prefill_workspaces(model) -> None:
    if _fp8_sparse_prefill(model):
        claim_fp8_sparse_prefill_workspaces(model)


def bind_sparse_prefill_workspaces(model) -> None:
    if not _fp8_sparse_prefill(model):
        return
    regions = fp8_sparse_prefill_workspaces(model)
    for layer in model.layers_infer:
        if not layer.is_linear_attention_layer:
            layer.fp8_sparse_prefill_workspaces = regions


def claim_fp8_sparse_prefill_workspaces(model) -> None:
    regions, q_token_capacity, topk_size, kv_token_capacity = _fp8_prefill_spec(model)
    manager = model.attention_backend_manager
    # Written once, then every sparse layer reads it. A draft reads a prefix of the same buffer.
    nbytes = (q_token_capacity + 1) * 4
    record = _CU_SPANS.get(manager)
    if record is None or (nbytes > record[1] and not manager._workspace_initialized):
        record = [None, nbytes]
        _CU_SPANS[manager] = record
    elif nbytes > record[1]:
        raise RuntimeError(f"reused cu_seqlens is {record[1]} bytes and cannot grow to {nbytes}")
    model._fp8_cu_span = record
    for region in range(regions):
        name = f"glm5_fp8_prefill_{region}"
        # Each layer gathers into these again. Two microbatches stay side by side.
        _remember_scratch(manager, key=f"{name}_kv", nbytes=kv_token_capacity * 512 * 2)
        _remember_scratch(manager, key=f"{name}_topk", nbytes=q_token_capacity * topk_size * 4)
        _remember_scratch(manager, key=f"{name}_seqlens", nbytes=q_token_capacity * 4)


def fp8_sparse_prefill_workspaces(model) -> list[dict[str, torch.Tensor]]:
    """Slice this model's regions. Main and draft share the buffers claimed earlier."""
    regions, q_token_capacity, topk_size, kv_token_capacity = _fp8_prefill_spec(model)
    manager = model.attention_backend_manager
    cu_nbytes = (q_token_capacity + 1) * 4
    cu_region = _ensure_owned(model._fp8_cu_span)
    cu_seqlens_q = cu_region[:cu_nbytes].view(torch.int32)
    cu_seqlens_q.copy_(torch.arange(q_token_capacity + 1, dtype=torch.int32, device=cu_seqlens_q.device))
    workspaces = []
    for region in range(regions):
        name = f"glm5_fp8_prefill_{region}"
        gathered_kv = _scratch_region(
            manager, key=f"{name}_kv", nbytes=kv_token_capacity * 512 * 2, dtype=torch.bfloat16
        )
        chunk_topk_indices = _scratch_region(
            manager, key=f"{name}_topk", nbytes=q_token_capacity * topk_size * 4, dtype=torch.int32
        )
        workspaces.append(
            {
                "gathered_kv": gathered_kv.view(kv_token_capacity, 1, 512),
                "chunk_topk_indices": chunk_topk_indices.view(q_token_capacity, topk_size),
                "chunk_cache_seqlens": _scratch_region(
                    manager, key=f"{name}_seqlens", nbytes=q_token_capacity * 4, dtype=torch.int32
                ),
                "cu_seqlens_q": cu_seqlens_q,
            }
        )
    return workspaces


def reserve_fp8_sparse_prefill_workspaces(model) -> list[dict[str, torch.Tensor]]:
    """Claim, allocate when this manager has not initialized yet, and return the slices."""
    claim_fp8_sparse_prefill_workspaces(model)
    manager = model.attention_backend_manager
    if not manager._backend_registration_finished:
        manager.finish_backend_registration()
    if not manager._workspace_initialized:
        manager.init_shared_workspace()
    return fp8_sparse_prefill_workspaces(model)


def _fp8_sparse_prefill(model) -> bool:
    return model.args.llm_kv_type == "fp8kv_dsa" and bool(
        model.att_state_manager.get_full_attention_states(model.att_state_role)
    )


def _fp8_prefill_spec(model) -> tuple[int, int, int, int]:
    regions = 1 + int(model.args.enable_prefill_microbatch_overlap)
    q_token_capacity = model.batch_max_tokens
    topk_size = triton.cdiv(model.config["index_topk"] + 3, 128) * 128
    kv_token_capacity = min(KV_GATHER_CHUNK_SIZE, model.max_req_num * model.max_seq_length + q_token_capacity)
    if model.args.run_mode == "decode":
        kv_token_capacity = min(kv_token_capacity, q_token_capacity)
    return regions, q_token_capacity, topk_size, kv_token_capacity


def _ensure_owned(record: list) -> torch.Tensor:
    tensor = record[0]
    if tensor is None:
        tensor = torch.empty(record[1], dtype=torch.int8, device=get_current_device_id())
        record[0] = tensor
    return tensor


def _remember_scratch(manager, key: str, nbytes: int) -> torch.Tensor:
    table = _SCRATCH.setdefault(manager, {})
    buffer = table.get(key)
    if buffer is None or nbytes > buffer.numel():
        buffer = torch.empty(nbytes, dtype=torch.int8, device=get_current_device_id())
        table[key] = buffer
    return buffer


def _scratch_region(manager, key: str, nbytes: int, dtype: torch.dtype) -> torch.Tensor:
    return _remember_scratch(manager, key=key, nbytes=nbytes)[:nbytes].view(dtype)
