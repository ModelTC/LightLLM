from typing import Optional, Sequence

import torch

from .rope import Rope


class MultiAxisRope:
    """RoPE over consecutive channel sections of each head, one position axis per section (Neo).

    Section ``i`` spans ``axes[i].spec.head_dim`` channels and is rotated by ``axes[i]`` with the
    positions ``positions[i]``. Axes may share a ``Rope`` (and thus its tables).
    """

    def __init__(self, axes: Sequence[Rope]):
        self.axes = tuple(axes)
        self.head_dim = sum(rope.spec.head_dim for rope in self.axes)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        """Rotates q (and k), ``[T, H, head_dim]``, in place; ``positions`` is ``[len(axes), T]``."""
        assert positions.shape[0] == len(self.axes) and q.shape[-1] == self.head_dim, (positions.shape, q.shape)
        start = 0
        for axis, rope in enumerate(self.axes):
            end = start + rope.spec.head_dim
            rope(positions[axis], q[..., start:end], None if k is None else k[..., start:end])
            start = end
