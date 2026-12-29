"""Read only a rank's tensor slices from Tencent's unquantized checkpoint."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


from lightllm.common.basemodel import PreAndPostLayerWeight, TransformerLayerWeight
from lightllm.common.quantization import Quantcfg


class HyFlashPreAndPostWeight(PreAndPostLayerWeight):
    def __init__(self, data_type: torch.dtype, network_config: dict, weight_dir: str):
        from accelerate import init_empty_weights
        from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashConfig, HYV4FlashTextModel

        super().__init__(data_type=data_type, network_config=network_config)
        self.config = HYV4FlashConfig.from_pretrained(weight_dir)
        cfg = self.config.text_config
        cfg._attn_implementation = "eager"
        with init_empty_weights(include_buffers=False):
            self.text = HYV4FlashTextModel(config=cfg)
            self.text.lm_head = nn.Linear(in_features=cfg.hidden_size, out_features=cfg.vocab_size, bias=False)

    def load_checkpoint(self, directory: str) -> None:
        load_tower(module=self.text, directory=directory, vision=False, rank=self.tp_rank_, world=self.tp_world_size_)


class HyFlashTransformerWeight(TransformerLayerWeight):
    def __init__(
        self, layer_num: int, data_type: torch.dtype, network_config: dict, quant_cfg: Quantcfg, block: nn.Module
    ):
        super().__init__(layer_num=layer_num, data_type=data_type, network_config=network_config, quant_cfg=quant_cfg)
        self.block = block

    def bind_shards(self) -> None:
        block = self.block
        rank, world = self.tp_rank_, self.tp_world_size_
        engram = block.engram_layer
        if engram is not None:
            # 官方映射表有重复 ID，哈希乘数依赖压缩后的词表大小，不能使用原表行数。
            multipliers = engram.draw_hash_multipliers(compressed_vocab_size=int(engram.lookup_table.max()) + 1)
            engram.hash_multipliers.copy_(multipliers)
            if world > 1:
                table = engram.multi_head_embedding.embedding
                engram.multi_head_embedding.embedding = _EmbeddingShard(
                    weight=table.weight, start=table.num_embeddings * rank // world
                )
        if world == 1:
            return
        attention = block.self_attn
        attention.num_heads //= world
        attention.o_proj = _RowParallel(weight=attention.o_proj.weight)
        if self.network_config_["mlp_layer_types"][self.layer_num_] == "sparse":
            block.mlp.experts = _ExpertShard(experts=block.mlp.experts, rank=rank, world=world)


def load_tower(module: nn.Module, directory: str, vision: bool, rank: int, world: int) -> None:
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import apply_renamings

    rules = get_checkpoint_conversion_mapping(model_type="hy_v4_flash")
    prefix = "model.vision_tower." if vision else "model.language_model."
    root = Path(directory)
    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = defaultdict(dict)
    expected = module.state_dict()
    for source, file in mapping.items():
        if source.startswith("model.dfly") or source.startswith("vit.") != vision:
            continue
        target = apply_renamings(source_key=source, weight_renamings=rules).removeprefix(prefix)
        if target not in expected:
            raise ValueError(f"Unexpected HY tensor {source} -> {target}")
        files[file][source] = target

    for file, names in files.items():
        with safe_open(str(root / file), framework="pt", device="cpu") as handle:
            for source, target in names.items():
                weight = handle.get_slice(source)
                proto = expected.pop(target)
                if tuple(weight.get_shape()) != proto.shape:
                    raise ValueError(f"Incorrect shape for {source}: {weight.get_shape()}, expected {proto.shape}")
                value = _slice(weight=weight, name=target, rank=rank, world=world)
                dtype = value.dtype
                if value.is_floating_point():
                    fp32 = (".attn_hc.", ".ffn_hc.", "hc_head.", ".mlp.gate.", ".sinks", ".key_compressor.")
                    keep_fp32 = target == "lm_head.weight" or any(key in target for key in fp32)
                    dtype = torch.float32 if keep_fp32 else torch.bfloat16
                value = value.to(device="cuda", dtype=dtype).contiguous()
                path, field = target.rsplit(".", 1)
                parent = module.get_submodule(path)
                if isinstance(getattr(parent, field), nn.Parameter):
                    value = nn.Parameter(value, requires_grad=False)
                setattr(parent, field, value)
    if expected:
        raise ValueError(f"Missing HY weights: {list(expected)[:8]}")
    module.cuda().eval()


def _slice(weight: object, name: str, rank: int, world: int) -> torch.Tensor:
    row = name.endswith(".self_attn.o_proj.weight")
    embedding = name.endswith(".multi_head_embedding.embedding.weight")
    column = name.endswith(
        (
            ".self_attn.q_b_proj.weight",
            ".self_attn.kv_b_proj.weight",
            ".self_attn.gate_proj.weight",
            ".self_attn.sinks",
            ".mlp.experts.down_proj",
            ".mlp.experts.gate_up_proj",
        )
    )
    if world == 1 or not (row or column or embedding):
        return weight[:]
    size = weight.get_shape()[1 if row else 0]
    if not embedding and size % world:
        raise ValueError(f"Cannot shard {name} over {world} ranks")
    part = slice(size * rank // world, size * (rank + 1) // world)
    return weight[:, part] if row else weight[part]


def _reduce(output: torch.Tensor) -> torch.Tensor:
    from lightllm.distributed.communication_op import all_reduce, dist_group_manager

    all_reduce(input_=output, group=dist_group_manager.get_default_group())
    return output


class _RowParallel(nn.Module):
    def __init__(self, weight: nn.Parameter):
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(input=x, weight=self.weight)
        return _reduce(output=out)


class _EmbeddingShard(nn.Module):
    def __init__(self, weight: nn.Parameter, start: int):
        super().__init__()
        self.weight = weight
        self.start = start

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        local = indices - self.start
        valid = (local >= 0) & (local < self.weight.size(0))
        out = self.weight[local.masked_fill(~valid, 0)]
        out.masked_fill_(~valid.unsqueeze(-1), 0)
        return _reduce(output=out)


class _ExpertShard(nn.Module):
    def __init__(self, experts: nn.Module, rank: int, world: int):
        super().__init__()
        self.experts = experts
        self.experts.num_experts //= world
        self.start = rank * self.experts.num_experts

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        local = top_k_index - self.start
        # 分组和批量矩阵实现都要求索引有效，非本地路由置零并赋予合法索引。
        remote = (local < 0) | (local >= self.experts.num_experts)
        local.masked_fill_(remote, 0)
        top_k_weights = top_k_weights.masked_fill(remote, 0)
        out = self.experts(hidden_states=hidden_states, top_k_index=local, top_k_weights=top_k_weights)
        return _reduce(output=out)
