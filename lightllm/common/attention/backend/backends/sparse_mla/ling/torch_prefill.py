from __future__ import annotations
from typing import TYPE_CHECKING, Callable
import torch
from lightllm.common.attention.backend.backend import PrefillAttentionBackend
from . import LingCSAConfig, LingCSAInputs, attend, request_pages

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class LingCSAPrefillBackend(PrefillAttentionBackend[LingCSAConfig, list[tuple[int, torch.Tensor]], LingCSAInputs]):
    def create_att_metadata(self, infer_state: InferStateInfo) -> list[tuple[int, torch.Tensor]]:
        return request_pages(infer_state=infer_state)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: list[tuple[int, torch.Tensor]],
        att_inputs: LingCSAInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
        return attend(config=self.att_config, pages=att_metadata, inputs=att_inputs, out=out)
