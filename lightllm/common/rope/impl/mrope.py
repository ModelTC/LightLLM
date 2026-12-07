import torch

from ..kernels.mrope import mrope_fwd
from ..spec import RopeSpec
from .rope import Rope


class MRope(Rope):
    """Multimodal RoPE (Qwen2-VL / Qwen3-VL / Qwen3.5).

    Uses the same 1D tables as ``Rope``; each frequency takes its angle from the temporal, height
    or width position of the token, as laid out by ``spec.mrope_section`` and
    ``spec.mrope_interleaved``. ``positions`` is ``[3, T]``.
    """

    def __init__(self, spec: RopeSpec, cos_cached: torch.Tensor, sin_cached: torch.Tensor):
        assert spec.mrope_section is not None, "MRope needs RopeSpec.mrope_section"
        assert spec.is_neox_style, "MRope only supports the NeoX layout"
        super().__init__(spec, cos_cached, sin_cached)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> None:
        mrope_fwd(
            q,
            k,
            self.cos_cached,
            self.sin_cached,
            positions,
            self.spec.rotary_dim,
            self.spec.mrope_section,
            self.spec.mrope_interleaved,
        )
