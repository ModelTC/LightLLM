"""Mixed-task readout PostLayerInfer for SenseNova-Decision-4B.

Supports packing ``decision`` (choice / noul / score) and ``bbox`` sub-requests into the
same varlen GPU batch. Each sub-request's task type is identified deterministically from
its trailing readout marker token IDs:
  - ``bbox``: trailing 4 tokens equal ``bbox_marker_token_ids`` (``<|bbox_x1..y2|>``)
  - ``decision``: otherwise, reads the single last valid token (``<|fim_suffix|>``)

Unified output layout per batch row (``[batch_size, 256]``, float32):
  - ``decision`` row: ``out[i, :num_classes] = logits`` (up to 255), ``out[i, 255] = 0.0``
  - ``bbox`` row:     ``out[i, 0:4] = canonical_xyxy``, ``out[i, 4] = pred_iou`` (or -1.0),
                      ``out[i, 5:9] = raw_xyxy``, ``out[i, 255] = 1.0``
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lightllm.common.basemodel.batch_objs import PostLayerOutput
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from lightllm.models.sensenova_decision.infer_struct import SenseNovaDecisionInferStateInfo
from lightllm.models.sensenova_decision.layer_weights.pre_and_post_layer_weight import (
    SenseNovaDecisionPreAndPostLayerWeight,
    _MLPHeadTensors,
)

DECISION_OUTPUT_WIDTH = 256
TASK_TAG_INDEX = 255
TASK_TAG_DECISION = 0.0
TASK_TAG_BBOX = 1.0

DEFAULT_BBOX_MARKER_IDS = (248077, 248078, 248079, 248080)


def canonicalize_bbox(raw_box: torch.Tensor) -> torch.Tensor:
    """Ensure ``x1 <= x2`` and ``y1 <= y2`` on ``[..., 4]`` normalized xyxy coordinates."""
    x1, y1, x2, y2 = raw_box.unbind(-1)
    return torch.stack(
        [
            torch.minimum(x1, x2),
            torch.minimum(y1, y2),
            torch.maximum(x1, x2),
            torch.maximum(y1, y2),
        ],
        dim=-1,
    )


def run_bbox_head(states: torch.Tensor, head: _MLPHeadTensors) -> torch.Tensor:
    """Shared scalar regression MLP over ``[N, 4, hidden]`` -> ``[N, 4]`` float32 in ``[0, 1]``."""
    h = F.layer_norm(states, (states.shape[-1],), head.norm_weight, head.norm_bias)
    h = F.silu(F.linear(h, head.in_proj_weight, head.in_proj_bias))
    return F.linear(h, head.out_proj_weight, head.out_proj_bias).squeeze(-1).float().sigmoid()


def run_bbox_confidence_head(states: torch.Tensor, head: _MLPHeadTensors) -> torch.Tensor:
    """Ordered-concatenation IoU quality MLP over ``[N, 4, hidden]`` -> ``[N]`` float32 in ``[0, 1]``."""
    h = F.layer_norm(states, (states.shape[-1],), head.norm_weight, head.norm_bias).flatten(1)
    h = F.silu(F.linear(h, head.in_proj_weight, head.in_proj_bias))
    return F.linear(h, head.out_proj_weight, head.out_proj_bias).squeeze(-1).float().sigmoid()


class SenseNovaDecisionPostLayerInfer(LlamaPostLayerInfer):
    """Slices only readout token positions, applies final RMSNorm, and runs decision/bbox heads."""

    def __init__(self, network_config):
        super().__init__(network_config)
        marker_ids = network_config.get("decision_bbox_marker_ids", DEFAULT_BBOX_MARKER_IDS)
        self.bbox_marker_ids_ = tuple(int(x) for x in marker_ids)

    def _classify_batch_tasks(
        self,
        input_ids: torch.Tensor,
        ends: torch.Tensor,
        seq_lens: torch.Tensor,
        bbox_enabled: bool,
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Partition batch rows into decision rows and bbox rows using readout marker token IDs.

        BBox prompts end with ``"\\n".join(MARKERS)`` (i.e. ``<|bbox_x1|>\\n<|bbox_y1|>\\n<|bbox_x2|>\\n<|bbox_y2|>``),
        so the trailing token is ``<|bbox_y2|>`` and the 4 markers lie within the trailing tail window.
        """
        batch_size = int(ends.shape[0])
        decision_rows: list[int] = []
        decision_token_indices: list[int] = []
        bbox_rows: list[int] = []
        bbox_token_indices: list[int] = []

        ends_cpu = ends.tolist()
        lens_cpu = seq_lens.tolist()

        if bbox_enabled and len(self.bbox_marker_ids_) == 4:
            last_indices = torch.tensor([e - 1 for e in ends_cpu], dtype=torch.long, device=input_ids.device)
            last_token_ids = input_ids[last_indices].tolist()
            y2_id = self.bbox_marker_ids_[3]
        else:
            last_token_ids = []
            y2_id = -1

        for i in range(batch_size):
            end_i = ends_cpu[i]
            start_i = end_i - lens_cpu[i]
            if bbox_enabled and last_token_ids[i] == y2_id and lens_cpu[i] >= 4:
                # Search the trailing window (up to 32 tokens) for the exact 4 ordered markers.
                win_start = max(start_i, end_i - 32)
                tail = input_ids[win_start:end_i].tolist()
                positions: list[int] = []
                search_from = 0
                for m_id in self.bbox_marker_ids_:
                    try:
                        rel = tail.index(m_id, search_from)
                    except ValueError:
                        positions = []
                        break
                    positions.append(win_start + rel)
                    search_from = rel + 1
                if len(positions) == 4 and positions[-1] == end_i - 1:
                    bbox_rows.append(i)
                    bbox_token_indices.extend(positions)
                    continue

            decision_rows.append(i)
            decision_token_indices.append(end_i - 1)

        return decision_rows, decision_token_indices, bbox_rows, bbox_token_indices

    def token_forward(
        self,
        input_embdings: torch.Tensor,
        infer_state: SenseNovaDecisionInferStateInfo,
        layer_weight: SenseNovaDecisionPreAndPostLayerWeight,
    ) -> PostLayerOutput:
        assert infer_state.is_prefill, "SenseNova-Decision-4B only supports prefill steps"
        device = input_embdings.device
        batch_size = int(infer_state.batch_size)
        seq_lens = infer_state.b_seq_len - infer_state.b_ready_cache_len
        ends = torch.cumsum(seq_lens, dim=0, dtype=torch.long)

        decision_rows, decision_token_indices, bbox_rows, bbox_token_indices = self._classify_batch_tasks(
            input_ids=infer_state.input_ids,
            ends=ends,
            seq_lens=seq_lens,
            bbox_enabled=layer_weight.bbox_enabled_,
        )

        out = torch.zeros((batch_size, DECISION_OUTPUT_WIDTH), dtype=torch.float32, device=device)

        if decision_rows:
            idx = torch.tensor(decision_token_indices, dtype=torch.long, device=device)
            readout_hidden = input_embdings[idx]
            normed = self._norm(readout_hidden, infer_state, layer_weight)
            logits = F.linear(normed, layer_weight.decision_lm_head_weight_).float()
            num_classes = min(logits.shape[-1], TASK_TAG_INDEX)
            row_idx = torch.tensor(decision_rows, dtype=torch.long, device=device)
            out[row_idx, :num_classes] = logits[:, :num_classes]
            out[row_idx, TASK_TAG_INDEX] = TASK_TAG_DECISION

        if bbox_rows:
            idx = torch.tensor(bbox_token_indices, dtype=torch.long, device=device)
            readout_hidden = input_embdings[idx]  # [N_bbox * 4, hidden]
            normed = self._norm(readout_hidden, infer_state, layer_weight)
            states = normed.view(len(bbox_rows), 4, -1)
            raw_box = run_bbox_head(states, layer_weight.bbox_head_)
            canon_box = canonicalize_bbox(raw_box)
            if layer_weight.bbox_confidence_enabled_:
                conf = run_bbox_confidence_head(states, layer_weight.bbox_confidence_head_)
            else:
                conf = torch.full((len(bbox_rows),), -1.0, dtype=torch.float32, device=device)

            row_idx = torch.tensor(bbox_rows, dtype=torch.long, device=device)
            out[row_idx, 0:4] = canon_box
            out[row_idx, 4] = conf
            out[row_idx, 5:9] = raw_box
            out[row_idx, TASK_TAG_INDEX] = TASK_TAG_BBOX

        return PostLayerOutput(logits=out)
