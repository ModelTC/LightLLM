import torch

from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo


class MiniCPMOInferState(Qwen35InferStateInfo):
    def get_mrope_position(self, multimodal_params: list[dict]) -> torch.Tensor:
        # Prefix hits and chunked prefills may begin inside a canvas. Work in absolute request coordinates.
        ids = self.position_ids
        positions = ids.unsqueeze(0).expand(3, -1)
        if not any(request["images"] for request in multimodal_params):
            return positions
        positions = positions.clone()
        offsets = torch.arange(ids.numel(), device=ids.device)
        for index, request in enumerate(multimodal_params):
            if not request["images"]:
                continue
            begin = self.b_q_start_loc[index]
            active = (offsets >= begin) & (offsets < begin + self.b_q_seq_len[index])
            delta = 0
            for image in request["images"]:
                _, rows, cols, shift = image["grid_thwd"]
                start = image["start_idx"]
                end = start + image["token_num"]
                base = start - 1 + delta
                in_canvas = active & (ids >= start - 1) & (ids <= end)
                offset = ids - start
                row = torch.where(ids == end, rows, offset // cols)
                col = torch.where(ids == end, cols, offset % cols)
                col = torch.where(ids == start - 1, -1, col)
                positions[0] = torch.where(in_canvas, base, positions[0])
                positions[1] = torch.where(in_canvas, (row + base).clamp_min(0), positions[1])
                positions[2] = torch.where(in_canvas, (col + base).clamp_min(0), positions[2])
                delta += shift
                positions += (active & (ids > end)).to(ids.dtype) * shift
        return positions
