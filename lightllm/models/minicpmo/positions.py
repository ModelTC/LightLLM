from functools import lru_cache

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
                grid = image["grid_thwd"]
                start = image["start_idx"] - 1
                local = canvas_coordinates(grid=tuple(grid)).to(device=ids.device, dtype=ids.dtype, non_blocking=True)
                end = start + local.shape[1]
                base = start + delta
                image_positions = local[:, (ids - start).clamp(0, local.shape[1] - 1).long()]
                mask = active & (ids >= start) & (ids < end)
                positions = torch.where(mask, (image_positions + base).clamp_min(0), positions)
                delta += grid[3]
                positions += (active & (ids >= end)).to(ids.dtype) * grid[3]
        return positions


@lru_cache(maxsize=128)
def canvas_coordinates(grid: tuple[int, ...]) -> torch.Tensor:
    """Place the thumbnail and its row-major tiles on the same spatial canvas."""
    with torch.device("cpu"):
        _, height, width, _, rows, cols, sh, sw = grid
        h, w = (rows * sh, cols * sw) if rows else (height, width)
        ys = torch.linspace(0, h - 1, height).round().int().repeat_interleave(width)
        xs = torch.linspace(0, w - 1, width).round().int().repeat(height)
        coords = [torch.tensor([[-1], [-1]]), torch.stack([ys, xs]), torch.tensor([[h], [w]])]
        if rows:
            tile = torch.stack([torch.arange(sh).repeat_interleave(sw), torch.arange(sw).repeat(sh)])
            bordered = torch.cat([tile[:, :1], tile, tile[:, -1:]], dim=1)
            for row in range(rows):
                if row:
                    coords.append(torch.tensor([[row * sh - 1], [w]]))
                for col in range(cols):
                    coords.append(bordered + torch.tensor([[row * sh], [col * sw]]))
        spatial = torch.cat(coords, dim=1)
        return torch.cat([torch.zeros_like(spatial[:1]), spatial], dim=0)
