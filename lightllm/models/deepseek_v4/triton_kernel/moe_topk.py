import functools
import hashlib
import os

import torch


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
    token_num, num_experts = logits.shape
    if num_experts <= 0 or num_experts > 512:
        raise RuntimeError(f"DeepSeek-V4 EPLB fused top-k requires 1..512 experts, got {num_experts}")
    if hash_indices_table is not None:
        topk = hash_indices_table.shape[1]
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
    _load_cuda().moe_topk_eplb(
        logits.contiguous(),
        bias.contiguous() if bias is not None else None,
        bias_vl.contiguous() if bias_vl is not None else None,
        input_ids_arg,
        tid2eid_arg,
        valid_rows_arg,
        weights,
        physical_ids,
        logical_ids,
        logical_to_physical_map,
        logical_replica_count,
        expert_counter,
        sample_index,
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
