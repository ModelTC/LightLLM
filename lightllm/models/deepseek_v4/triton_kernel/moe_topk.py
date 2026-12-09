import functools
import hashlib
import os

import torch
import triton
import triton.language as tl

from lightllm.models.deepseek_v4.triton_kernel.topk_softplus_sqrt import (
    _hash_route,
    _max_expert_and_score,
    _sqrt_softplus,
)
from lightllm.utils.custom_kernel_utis import get_pdl_launch_kwargs


def _eplb_topk_backend() -> str:
    raw = os.getenv("LIGHTLLM_DSV4_EPLB_TOPK_BACKEND", "triton").strip().lower()
    if raw in ("", "triton"):
        return "triton"
    if raw == "cuda":
        return "cuda"
    raise ValueError(f"LIGHTLLM_DSV4_EPLB_TOPK_BACKEND must be 'triton' or 'cuda', got {raw!r}")


def _validate_eplb_topk_inputs(
    *,
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    bias_vl: torch.Tensor | None,
    input_tokens: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
    valid_rows: torch.Tensor | None,
    topk: int,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    expert_counter: torch.Tensor,
    sample_index: int,
) -> None:
    """Enforce the exact tensor/shape/dtype/device contracts of moe_topk_eplb.cu."""

    def _check(tensor: torch.Tensor, name: str, dtype: torch.dtype, require_contiguous: bool = True) -> None:
        if not tensor.is_cuda:
            raise RuntimeError(f"{name} must be CUDA")
        if tensor.device != logits.device:
            raise RuntimeError(f"{name} must share logits device")
        if require_contiguous and not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
        if tensor.dtype != dtype:
            raise RuntimeError(f"{name} has unexpected dtype {tensor.dtype}, expected {dtype}")

    _check(logits, "logits", torch.float32, require_contiguous=False)
    if logits.dim() != 2 or logits.size(1) < 1 or logits.size(1) > 512:
        raise RuntimeError(f"DeepSeek-V4 EPLB fused top-k requires logits [M, E] with 1 <= E <= 512, got {tuple(logits.shape)}")

    token_num = int(logits.size(0))
    num_experts = int(logits.size(1))
    if topk < 1 or topk > 8 or topk > num_experts:
        raise RuntimeError(f"DeepSeek-V4 EPLB fused top-k requires 1 <= topk <= min(8, {num_experts}), got {topk}")

    _check(logical_to_physical_map, "logical_to_physical", torch.int32)
    if (
        logical_to_physical_map.dim() != 2
        or logical_to_physical_map.size(0) != num_experts
        or logical_to_physical_map.size(1) <= 0
    ):
        raise RuntimeError(
            f"logical_to_physical must be [{num_experts}, map_slots] with map_slots > 0, got {tuple(logical_to_physical_map.shape)}"
        )

    _check(logical_replica_count, "replica_count", torch.int32)
    if logical_replica_count.dim() != 1 or logical_replica_count.size(0) != num_experts:
        raise RuntimeError(f"replica_count must be [{num_experts}], got {tuple(logical_replica_count.shape)}")

    _check(expert_counter, "counter", torch.int64)
    if expert_counter.dim() != 2 or expert_counter.size(0) <= 0 or expert_counter.size(1) != num_experts:
        raise RuntimeError(f"counter must be [rows, {num_experts}] with rows > 0, got {tuple(expert_counter.shape)}")
    if sample_index < 0 or sample_index >= int(expert_counter.size(0)):
        raise RuntimeError(f"sample_index {sample_index} outside counter rows {expert_counter.size(0)}")

    is_hash = hash_indices_table is not None
    has_vision_bias = bias_vl is not None
    if is_hash:
        if not hash_indices_table.is_cuda or hash_indices_table.device != logits.device:
            raise RuntimeError("tid2eid must be a CUDA tensor on the same device as logits")
        if hash_indices_table.dtype not in (torch.int32, torch.int64):
            raise RuntimeError(f"tid2eid must be int32 or int64, got {hash_indices_table.dtype}")
        if hash_indices_table.dim() != 2 or hash_indices_table.size(1) != topk:
            raise RuntimeError(f"tid2eid must be [vocab, {topk}], got {tuple(hash_indices_table.shape)}")
    else:
        if bias is None:
            raise RuntimeError("bias is required when tid2eid is not provided")
        _check(bias, "bias", torch.float32, require_contiguous=False)
        if bias.dim() != 1 or bias.size(0) != num_experts:
            raise RuntimeError(f"bias must be [{num_experts}], got {tuple(bias.shape)}")

    if has_vision_bias:
        _check(bias_vl, "bias_vl", torch.float32, require_contiguous=False)
        if bias_vl.dim() != 1 or bias_vl.size(0) != num_experts:
            raise RuntimeError(f"bias_vl must be [{num_experts}], got {tuple(bias_vl.shape)}")

    if is_hash or has_vision_bias:
        if input_tokens is None:
            raise RuntimeError("input_ids is required for hash or vision routing")
        if not input_tokens.is_cuda or input_tokens.device != logits.device:
            raise RuntimeError("input_ids must be a CUDA tensor on the same device as logits")
        if input_tokens.dtype not in (torch.int32, torch.int64):
            raise RuntimeError(f"input_ids must be int32 or int64, got {input_tokens.dtype}")
        if input_tokens.dim() != 1 or input_tokens.size(0) != token_num:
            raise RuntimeError(f"input_ids must be [{token_num}], got {tuple(input_tokens.shape)}")

    if valid_rows is not None:
        _check(valid_rows, "valid_rows", torch.bool, require_contiguous=False)
        if valid_rows.dim() != 1 or valid_rows.size(0) != token_num:
            raise RuntimeError(f"valid_rows must be [{token_num}], got {tuple(valid_rows.shape)}")


@triton.jit
def _deepseek_v4_eplb_topk_triton_kernel(
    logits,
    weights,
    physical_ids,
    logical_ids,
    correction_bias,
    input_ids,
    tid2eid,
    bias_vl,
    valid_rows,
    logical_to_physical,
    replica_count,
    counter_row,
    routed_scaling_factor,
    image_token_start,
    num_tokens,
    NUM_EXPERTS: tl.constexpr,
    MAP_SLOTS: tl.constexpr,
    HAS_HASH_ROUTING: tl.constexpr,
    HAS_VISION_BIAS: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
    RETURN_LOGICAL_IDS: tl.constexpr,
    RECORD_LOAD: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = rows < num_tokens
    slots = tl.arange(0, BLOCK_K)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    active = valid
    if HAS_VALID_ROWS:
        active = valid & tl.load(valid_rows + rows, mask=valid, other=False)
    if HAS_HASH_ROUTING and not HAS_VISION_BIAS:
        ids, selected = _hash_route(logits, input_ids, tid2eid, rows, active, slots, NUM_EXPERTS, TOP_K)
    else:
        image = tl.full((BLOCK_R,), False, tl.int1)
        if HAS_VISION_BIAS:
            tokens = tl.load(input_ids + rows, mask=active, other=0)
            image = tokens >= image_token_start
        dense = active
        if HAS_HASH_ROUTING:
            dense = active & image
        experts = tl.arange(0, BLOCK_E)
        rows_i64 = rows.to(tl.int64)
        logit_values = tl.load(
            logits + rows_i64[:, None] * NUM_EXPERTS + experts[None, :],
            mask=dense[:, None] & (experts[None, :] < NUM_EXPERTS),
            other=0,
        )
        scores = _sqrt_softplus(logit_values)
        bias = tl.load(correction_bias + experts, mask=experts < NUM_EXPERTS, other=0)
        selection = scores + bias[None, :]
        if HAS_VISION_BIAS:
            image_bias = tl.load(bias_vl + experts, mask=experts < NUM_EXPERTS, other=0)
            selection = tl.where(image[:, None], scores + image_bias[None, :], selection)
        # Sanitize NaN ranking values to -inf and mask consumed experts via `available`
        # so tie-breaking always selects distinct in-range expert IDs even under NaN/-inf bias.
        selection = tl.where(selection == selection, selection, -float("inf"))
        available = dense[:, None] & (experts[None, :] < NUM_EXPERTS)
        selected = tl.full((BLOCK_R, BLOCK_K), 0, tl.float32)
        ids = tl.full((BLOCK_R, BLOCK_K), 0, tl.int64)
        expert_ids = tl.broadcast_to(experts[None, :], (BLOCK_R, BLOCK_E))
        for slot in tl.static_range(TOP_K):
            remaining = tl.where(available, selection, -float("inf"))
            eff_id = tl.where(available, expert_ids, NUM_EXPERTS)
            _, expert, value = tl.reduce((remaining, eff_id, scores), axis=1, combine_fn=_max_expert_and_score)
            selected = tl.where(slots[None, :] == slot, value[:, None], selected)
            ids = tl.where(slots[None, :] == slot, expert[:, None].to(tl.int64), ids)
            available = available & (experts[None, :] != expert[:, None])
        if HAS_HASH_ROUTING:
            hash_ids, hash_weights = _hash_route(
                logits, input_ids, tid2eid, rows, active & ~image, slots, NUM_EXPERTS, TOP_K
            )
            ids = tl.where(image[:, None], ids, hash_ids)
            selected = tl.where(image[:, None], selected, hash_weights)

    total = tl.sum(selected, axis=1)
    selected = selected * routed_scaling_factor / tl.where(total[:, None] > 0, total[:, None], 1)

    slot_valid = slots[None, :] < TOP_K
    active_slot = active[:, None] & slot_valid
    if MAP_SLOTS > 1:
        rc = tl.load(replica_count + ids, mask=active_slot, other=1).to(tl.uint32)
        t_hash = rows[:, None].to(tl.uint32) * tl.full((), 2654435769, dtype=tl.uint32)
        e_hash = ids.to(tl.uint32) * tl.full((), 2246822519, dtype=tl.uint32)
        replica = tl.where((num_tokens > 1) & (rc > 1), (t_hash + e_hash) % rc, 0).to(tl.int64)
        phys = tl.load(logical_to_physical + ids * MAP_SLOTS + replica, mask=active_slot, other=-1).to(tl.int64)
    else:
        phys = tl.load(logical_to_physical + ids, mask=active_slot, other=-1).to(tl.int64)

    if RECORD_LOAD:
        tl.atomic_add(
            counter_row + ids,
            tl.full((BLOCK_R, BLOCK_K), 1, dtype=tl.int64),
            mask=active_slot,
        )

    if HAS_VALID_ROWS:
        ids = tl.where(active[:, None], ids, -1)
        phys = tl.where(active[:, None], phys, -1)
        selected = tl.where(active[:, None], selected, 0)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    out_mask = valid[:, None] & slot_valid
    out_off = rows.to(tl.int64)[:, None] * TOP_K + slots[None, :]
    tl.store(weights + out_off, selected, mask=out_mask)
    tl.store(physical_ids + out_off, phys, mask=out_mask)
    if RETURN_LOGICAL_IDS:
        tl.store(logical_ids + out_off, ids, mask=out_mask)


@torch.no_grad()
def deepseek_v4_eplb_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    input_tokens: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
    topk: int,
    routed_scaling_factor: float,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    expert_counter: torch.Tensor,
    sample_index: int,
    record_load: bool,
    alloc_tensor_func=torch.empty,
    return_logical_ids: bool = False,
    bias_vl: torch.Tensor | None = None,
    image_token_start: int = 0,
    valid_rows: torch.Tensor | None = None,
):
    """Select DeepSeek-V4 / V4.1 routes and emit EPLB physical expert IDs."""
    if hash_indices_table is not None:
        if hash_indices_table.dim() != 2:
            raise RuntimeError(f"tid2eid must be [vocab, K], got {tuple(hash_indices_table.shape)}")
        topk = int(hash_indices_table.shape[1])
    _validate_eplb_topk_inputs(
        logits=logits,
        bias=bias,
        bias_vl=bias_vl,
        input_tokens=input_tokens,
        hash_indices_table=hash_indices_table,
        valid_rows=valid_rows,
        topk=topk,
        logical_to_physical_map=logical_to_physical_map,
        logical_replica_count=logical_replica_count,
        expert_counter=expert_counter,
        sample_index=int(sample_index),
    )
    token_num, num_experts = int(logits.shape[0]), int(logits.shape[1])
    weights = alloc_tensor_func((token_num, topk), dtype=torch.float32, device=logits.device)
    physical_ids = alloc_tensor_func((token_num, topk), dtype=torch.long, device=logits.device)
    logical_ids = (
        alloc_tensor_func((token_num, topk), dtype=torch.long, device=logits.device) if return_logical_ids else None
    )
    if token_num == 0:
        return weights, physical_ids, logical_ids
    input_ids_arg = (
        input_tokens.to(dtype=torch.long).contiguous()
        if input_tokens is not None
        else None
    )
    tid2eid_arg = (
        hash_indices_table.to(dtype=torch.long).contiguous()
        if hash_indices_table is not None
        else None
    )
    valid_rows_arg = (
        valid_rows.to(dtype=torch.bool).contiguous()
        if valid_rows is not None
        else None
    )
    logits_c = logits.contiguous()
    bias_c = bias.contiguous() if bias is not None else None
    bias_vl_c = bias_vl.contiguous() if bias_vl is not None else None

    if _eplb_topk_backend() == "triton":
        map_slots = int(logical_to_physical_map.shape[1])
        counter_row = expert_counter[int(sample_index)]
        hash_only = tid2eid_arg is not None and bias_vl_c is None
        block_r, warps = (16, 8) if hash_only and token_num >= 256 else (1, 1)
        _deepseek_v4_eplb_topk_triton_kernel[(triton.cdiv(token_num, block_r),)](
            logits_c,
            weights,
            physical_ids,
            logical_ids if logical_ids is not None else physical_ids,
            bias_c if bias_c is not None else bias_vl_c,
            input_ids_arg,
            tid2eid_arg,
            bias_vl_c,
            valid_rows_arg,
            logical_to_physical_map,
            logical_replica_count,
            counter_row,
            float(routed_scaling_factor),
            int(image_token_start),
            token_num,
            NUM_EXPERTS=num_experts,
            MAP_SLOTS=map_slots,
            HAS_HASH_ROUTING=tid2eid_arg is not None,
            HAS_VISION_BIAS=bias_vl_c is not None,
            HAS_VALID_ROWS=valid_rows_arg is not None,
            RETURN_LOGICAL_IDS=logical_ids is not None,
            RECORD_LOAD=bool(record_load),
            TOP_K=topk,
            BLOCK_K=triton.next_power_of_2(topk),
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_R=block_r,
            num_warps=warps,
            num_stages=1,
            **get_pdl_launch_kwargs(logits_c.device),
        )
        return weights, physical_ids, logical_ids

    _load_cuda().moe_topk_eplb(
        logits_c,
        bias_c,
        bias_vl_c,
        input_ids_arg,
        tid2eid_arg,
        valid_rows_arg,
        weights,
        physical_ids,
        logical_ids,
        logical_to_physical_map,
        logical_replica_count,
        expert_counter,
        int(sample_index),
        int(image_token_start),
        record_load,
        float(routed_scaling_factor),
    )
    return weights, physical_ids, logical_ids


@functools.lru_cache(maxsize=1)
def _load_cuda():
    from torch.utils.cpp_extension import load

    source_path = os.path.join(os.path.dirname(__file__), "csrc", "moe_topk_eplb.cu")
    flags = ["-O3"]
    with open(source_path, "rb") as source_file:
        source = source_file.read()
    capability = torch.cuda.get_device_capability()
    cache_key = b"\0".join(
        [
            source,
            " ".join(flags).encode(),
            torch.__version__.encode(),
            str(torch.version.cuda).encode(),
            f"sm{capability[0]}{capability[1]}".encode(),
            os.environ.get("TORCH_CUDA_ARCH_LIST", "").encode(),
        ]
    )
    return load(
        name=f"lightllm_dsv4_eplb_topk_v3_{hashlib.sha256(cache_key).hexdigest()[:16]}",
        sources=[source_path],
        extra_cuda_cflags=flags,
        verbose=False,
    )
