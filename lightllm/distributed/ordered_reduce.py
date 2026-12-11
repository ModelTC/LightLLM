import torch
import torch.distributed as dist
import triton
import triton.language as tl

from lightllm.distributed import all_gather_into_tensor


@triton.jit
def _sum_shards(
    X,
    Y,
    SIZE: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float64)
    for rank in range(WORLD):
        value = tl.load(X + rank * SIZE + index, index < SIZE, other=0)
        accumulator += value.to(tl.float64)
    tl.store(Y + index, accumulator, index < SIZE)


def ordered_tp_sum(input: torch.Tensor, group, world_size: int, *, scatter_rank=None) -> torch.Tensor:
    if world_size == 1:
        return input
    if scatter_rank is not None:
        if not 0 <= scatter_rank < world_size or input.shape[0] % world_size:
            raise ValueError("Sequence-parallel input must divide evenly across valid ranks")
        shape = (input.shape[0] // world_size, *input.shape[1:])
        output = torch.empty(shape, device=input.device, dtype=input.dtype)
    else:
        output = input if input.is_contiguous() else torch.empty(input.shape, device=input.device, dtype=input.dtype)
    if input.numel():
        source = input.contiguous()
        if scatter_rank is not None and input.is_cuda:
            symmetric = getattr(group, "symm_mem_reduce", None)
            if symmetric is not None and symmetric.ordered_reduce_scatter(source, output, scatter_rank):
                return output
            device_group = getattr(group, "device_group", group)
            if scatter_rank != dist.get_rank(group=device_group):
                raise ValueError("Sequence-parallel scatter rank must match the process group rank")
            gathered = torch.empty_like(source)
            dist.all_to_all_single(gathered, source, group=device_group)
        else:
            gathered = torch.empty((world_size, *input.shape), device=input.device, dtype=input.dtype)
            all_gather_into_tensor(gathered.view(-1, *input.shape[1:]), source, group=group)
        if input.is_cuda:
            _sum_shards[(triton.cdiv(output.numel(), 256),)](gathered, output, output.numel(), world_size, 256)
        else:
            start = 0 if scatter_rank is None else scatter_rank * output.numel()
            accumulator = torch.zeros(output.numel(), dtype=torch.float64, device=input.device)
            shards = gathered.reshape(world_size, -1)
            for rank in range(world_size):
                accumulator.add_(shards[rank, start : start + output.numel()])
            output.copy_(accumulator.reshape(output.shape))
    if scatter_rank is None and output is not input:
        input.copy_(output)
        return input
    return output
