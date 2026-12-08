"""Pure PyTorch RoPE backend for CPU, CUDA, and new-accelerator bring-up."""

from typing import Optional, Tuple, Union

import torch

from ..spec import RopeSpec
from . import RopeBackend


def _rotate_in_place(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool,
) -> None:
    """Rotates the first ``rotary_dim`` channels of ``x`` [T, H, D] in float32 and rounds once on store."""
    half = rotary_dim // 2
    x_rot = x[..., :rotary_dim].float()
    cos_f = cos.float()[:, None, :]
    sin_f = sin.float()[:, None, :]
    if is_neox_style:
        x0, x1 = x_rot[..., :half], x_rot[..., half:]
        out = torch.cat((x0 * cos_f - x1 * sin_f, x0 * sin_f + x1 * cos_f), dim=-1)
    else:
        x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
        out = torch.stack((x0 * cos_f - x1 * sin_f, x0 * sin_f + x1 * cos_f), dim=-1).flatten(-2)
    x[..., :rotary_dim].copy_(out.to(x.dtype))


class TorchRopeBackend(RopeBackend):
    """Reference PyTorch RoPE backend supporting CPU and GPU tensors without Triton."""

    name = "torch"

    def prepare_tables(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
        spec: RopeSpec,
        dtype: torch.dtype,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        target = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
        return cos.to(device=target, dtype=dtype), sin.to(device=target, dtype=dtype)

    @torch.no_grad()
    def apply_rope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        is_neox_style: bool = True,
    ) -> None:
        num_tokens = q.shape[0]
        half = rotary_dim // 2
        assert rotary_dim <= q.shape[2] and cos.shape[1] == half and sin.shape == cos.shape, (q.shape, cos.shape)
        assert positions.dim() == 1 and positions.shape[0] == num_tokens, (positions.shape, q.shape)
        if k is not None:
            assert k.shape[0] == num_tokens and rotary_dim <= k.shape[2], (k.shape, q.shape)
        if num_tokens == 0:
            return

        idx = positions.long()
        cos_t, sin_t = cos[idx], sin[idx]
        _rotate_in_place(q, cos_t, sin_t, rotary_dim, is_neox_style)
        if k is not None:
            _rotate_in_place(k, cos_t, sin_t, rotary_dim, is_neox_style)

    @torch.no_grad()
    def apply_mrope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        mrope_section: Tuple[int, ...],
        is_interleaved: bool,
    ) -> None:
        num_tokens = q.shape[0]
        half = rotary_dim // 2
        assert rotary_dim <= q.shape[2] and cos.shape[1] == half and sin.shape == cos.shape, (q.shape, cos.shape)
        assert positions.shape == (3, num_tokens), (positions.shape, q.shape)
        assert len(mrope_section) == 3 and sum(mrope_section) == half, (mrope_section, rotary_dim)
        if k is not None:
            assert k.shape[0] == num_tokens and rotary_dim <= k.shape[2], (k.shape, q.shape)
        if num_tokens == 0:
            return

        channels = torch.arange(half, device=cos.device)
        if is_interleaved:
            axis = torch.zeros(half, dtype=torch.long, device=cos.device)
            axis[(channels % 3 == 1) & (channels < 3 * mrope_section[1])] = 1
            axis[(channels % 3 == 2) & (channels < 3 * mrope_section[2])] = 2
        else:
            t_sec, h_sec, _ = mrope_section
            axis = torch.where(channels < t_sec, 0, torch.where(channels < t_sec + h_sec, 1, 2))

        rows = positions.long()[axis].T  # [T, half]
        cos_t = cos[rows, channels]
        sin_t = sin[rows, channels]
        _rotate_in_place(q, cos_t, sin_t, rotary_dim, True)
        if k is not None:
            _rotate_in_place(k, cos_t, sin_t, rotary_dim, True)
