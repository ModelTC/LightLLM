import json
from pathlib import Path

import torch
from safetensors import safe_open

from lightllm.models.qwen2_vl.vision_process import Qwen2VLImageProcessor
from lightllm.models.qwen3_vl.qwen3_visual import Qwen3VisionTransformerPretrainedModel


class LingVision(Qwen3VisionTransformerPretrainedModel):
    """The Ling projector takes the place of Qwen's patch merger MLP."""

    def __init__(self, kvargs: dict, model_cfg: dict):
        config = dict(model_cfg["vision_config"])
        if not config["disable_merger_proj"] or config["deepstack_visual_indexes"]:
            raise ValueError("Unsupported Ling vision merger")
        dim = model_cfg["text_config"]["hidden_size"]
        config["out_hidden_size"] = dim
        super().__init__(kvargs=kvargs, **config)
        self.merger.linear_fc1 = torch.nn.Linear(in_features=self.merger.hidden_size, out_features=dim)
        self.merger.linear_fc2 = torch.nn.Linear(in_features=dim, out_features=dim)

    def load_model(self, weight_dir: str) -> None:
        root = Path(weight_dir)
        self.processor = Qwen2VLImageProcessor(**json.loads((root / "preprocessor_config.json").read_text()))
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {}
        for name, filename in index.items():
            if name.startswith("model.visual."):
                target = name.removeprefix("model.visual.")
            elif name.startswith("linear_proj."):
                _, index_id, field = name.split(".")
                target = "merger." + {"0": "linear_fc1.", "2": "linear_fc2."}[index_id] + field
            else:
                continue
            shards.setdefault(filename, {})[name] = target
        states = {}
        for filename, keys in shards.items():
            with safe_open(root / filename, framework="pt", device="cpu") as shard:
                for name, target in keys.items():
                    states[target] = shard.get_tensor(name)
        self.load_state_dict(state_dict=states, strict=True)
