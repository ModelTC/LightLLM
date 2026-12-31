import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch_size"])
def _gen_sampling_params_kernel(
    req_to_presence_penalty,
    b_presence_penalty,
    req_to_frequency_penalty,
    b_frequency_penalty,
    req_to_repetition_penalty,
    b_repetition_penalty,
    req_to_temperature,
    b_temperature,
    req_to_exponential_decay_length_penalty,
    b_exponential_decay_length_penalty,
    req_to_req_idx,
    batch_size,
    BLOCK: tl.constexpr,  # num_warps
):
    block_start_index = tl.program_id(0) * BLOCK
    offs = block_start_index + tl.arange(0, BLOCK)
    mask = offs < batch_size

    req_idx = tl.load(req_to_req_idx + offs, mask=mask, other=0)

    tl.store(b_presence_penalty + offs, tl.load(req_to_presence_penalty + req_idx, mask=mask, other=0.0), mask=mask)
    tl.store(b_frequency_penalty + offs, tl.load(req_to_frequency_penalty + req_idx, mask=mask, other=0.0), mask=mask)
    tl.store(b_repetition_penalty + offs, tl.load(req_to_repetition_penalty + req_idx, mask=mask, other=0.0), mask=mask)
    tl.store(b_temperature + offs, tl.load(req_to_temperature + req_idx, mask=mask, other=0.0), mask=mask)
    tl.store(
        b_exponential_decay_length_penalty + offs,
        tl.load(req_to_exponential_decay_length_penalty + req_idx, mask=mask, other=0.0),
        mask=mask,
    )
    return


@torch.no_grad()
def gen_sampling_params(b_req_idx: torch.Tensor, req_sampling_params_manager):
    # fix circle import
    from lightllm.common.req_manager import ReqSamplingParamsManager

    req_sampling_params_manager: ReqSamplingParamsManager = req_sampling_params_manager

    batch_size = b_req_idx.shape[0]
    b_presence_penalty = torch.empty((batch_size,), dtype=torch.float32, device="cuda")
    b_frequency_penalty = torch.empty((batch_size,), dtype=torch.float32, device="cuda")
    b_repetition_penalty = torch.empty((batch_size,), dtype=torch.float32, device="cuda")
    b_temperature = torch.empty((batch_size,), dtype=torch.float32, device="cuda")
    b_exponential_decay_length_penalty = torch.empty((batch_size,), dtype=torch.float32, device="cuda")

    BLOCK = 256

    _gen_sampling_params_kernel[(triton.cdiv(batch_size, BLOCK),)](
        req_to_presence_penalty=req_sampling_params_manager.req_to_presence_penalty,
        b_presence_penalty=b_presence_penalty,
        req_to_frequency_penalty=req_sampling_params_manager.req_to_frequency_penalty,
        b_frequency_penalty=b_frequency_penalty,
        req_to_repetition_penalty=req_sampling_params_manager.req_to_repetition_penalty,
        b_repetition_penalty=b_repetition_penalty,
        req_to_temperature=req_sampling_params_manager.req_to_temperature,
        b_temperature=b_temperature,
        req_to_exponential_decay_length_penalty=req_sampling_params_manager.req_to_exponential_decay_length_penalty,
        b_exponential_decay_length_penalty=b_exponential_decay_length_penalty,
        req_to_req_idx=b_req_idx,
        batch_size=batch_size,
        BLOCK=BLOCK,
        num_warps=1,
    )
    return (
        b_presence_penalty,
        b_frequency_penalty,
        b_repetition_penalty,
        b_temperature,
        b_exponential_decay_length_penalty,
    )


@triton.jit(do_not_specialize=["input_size"])
def _token_id_counter_kernel(
    prompt_ids_ptr,
    prompt_stride,
    token_id_to_counter_ptr,
    counter_stride,
    input_size,
    vocab_size,
    BLOCK: tl.constexpr,
):
    block_start_index = tl.program_id(0) * BLOCK
    offs = block_start_index + tl.arange(0, BLOCK)
    mask = offs < input_size

    token_ids = tl.load(prompt_ids_ptr + offs * prompt_stride, mask=mask, other=0)
    valid = mask & (token_ids >= 0) & (token_ids < vocab_size)
    tl.atomic_add(token_id_to_counter_ptr + token_ids * counter_stride, 1, mask=valid)
    return


@torch.no_grad()
def token_id_counter(prompt_ids: torch.Tensor, out_token_id_counter: torch.Tensor):
    assert prompt_ids.ndim == 1 and out_token_id_counter.ndim == 1
    vocab_size = out_token_id_counter.shape[0]
    input_size = prompt_ids.shape[0]
    if input_size == 0 or vocab_size == 0:
        return
    BLOCK = 256

    _token_id_counter_kernel[(triton.cdiv(input_size, BLOCK),)](
        prompt_ids_ptr=prompt_ids,
        prompt_stride=prompt_ids.stride(0),
        token_id_to_counter_ptr=out_token_id_counter,
        counter_stride=out_token_id_counter.stride(0),
        input_size=input_size,
        vocab_size=vocab_size,
        BLOCK=BLOCK,
        num_warps=1,
    )
    return


@triton.jit(do_not_specialize=["batch_size"])
def _token_id_counter_update_kernel(
    b_req_idx_ptr,
    req_idx_stride,
    req_to_out_token_id_counter_ptr,
    counter_stride_m,
    counter_stride_n,
    max_reqs,
    vocab_size,
    next_token_ids_ptr,
    next_token_stride,
    mask_ptr,
    mask_stride,
    batch_size,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
    OLD_VERSION_TRITON: tl.constexpr,
):
    block_start_index = tl.program_id(0) * BLOCK
    offs = block_start_index + tl.arange(0, BLOCK)
    loc_mask = offs < batch_size

    req_idx = tl.load(b_req_idx_ptr + offs * req_idx_stride, mask=loc_mask, other=0)
    token_ids = tl.load(next_token_ids_ptr + offs * next_token_stride, mask=loc_mask, other=0)
    in_bounds = loc_mask & (req_idx >= 0) & (req_idx < max_reqs) & (token_ids >= 0) & (token_ids < vocab_size)

    if HAS_MASK:
        mask = tl.load(mask_ptr + offs * mask_stride, mask=loc_mask, other=False)
        if OLD_VERSION_TRITON:
            mask = mask != 0
        tl.atomic_add(
            req_to_out_token_id_counter_ptr + req_idx * counter_stride_m + token_ids * counter_stride_n,
            1,
            mask=in_bounds & mask,
        )
    else:
        tl.atomic_add(
            req_to_out_token_id_counter_ptr + req_idx * counter_stride_m + token_ids * counter_stride_n,
            1,
            mask=in_bounds,
        )
    return


@torch.no_grad()
def update_req_to_token_id_counter(
    b_req_idx: torch.Tensor,
    next_token_ids: torch.Tensor,
    req_to_out_token_id_counter: torch.Tensor,
    mask: torch.Tensor = None,
):
    assert b_req_idx.ndim == 1 and next_token_ids.ndim == 1 and req_to_out_token_id_counter.ndim == 2
    batch_size = b_req_idx.shape[0]
    assert next_token_ids.shape[0] == batch_size
    has_mask = mask is not None
    if has_mask:
        assert mask.ndim == 1 and mask.shape[0] == batch_size
    max_reqs, vocab_size = req_to_out_token_id_counter.shape
    if batch_size == 0 or max_reqs == 0 or vocab_size == 0:
        return
    BLOCK = 256
    _token_id_counter_update_kernel[(triton.cdiv(batch_size, BLOCK),)](
        b_req_idx_ptr=b_req_idx,
        req_idx_stride=b_req_idx.stride(0),
        req_to_out_token_id_counter_ptr=req_to_out_token_id_counter,
        counter_stride_m=req_to_out_token_id_counter.stride(0),
        counter_stride_n=req_to_out_token_id_counter.stride(1),
        max_reqs=max_reqs,
        vocab_size=vocab_size,
        next_token_ids_ptr=next_token_ids,
        next_token_stride=next_token_ids.stride(0),
        mask_ptr=mask,
        mask_stride=mask.stride(0) if has_mask else 0,
        batch_size=batch_size,
        HAS_MASK=has_mask,
        BLOCK=BLOCK,
        OLD_VERSION_TRITON=triton.__version__ < "3.2.0",
        num_warps=1,
    )
    return
