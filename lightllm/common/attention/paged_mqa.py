import torch


def guarded_paged_mqa_lengths(lengths: torch.Tensor, *, minimum: int) -> torch.Tensor:
    """Keep one readable row past the final DeepGEMM scheduler chunk for idle SMs."""
    backing = torch.empty((lengths.numel() + 1, 1), dtype=torch.int32, device=lengths.device)
    torch.clamp_min(lengths.reshape(-1), minimum, out=backing[:-1, 0])
    backing[-1:].fill_(1)
    return backing[:-1]
