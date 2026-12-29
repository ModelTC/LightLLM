"""Ling token-budget CSA with weighted, nonoverlapping index blocks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class LingCSAConfig:
    # 每个完整索引块的原始 token 数，用于池化及展开候选块。
    ratio: int
    # 每个 query 的完整块预算，单位是 token，未满的尾块另算。
    topk: int
    # MLA 中兼作 value 的低秩通道数，不含旋转通道。
    latent: int
    # 主注意力末尾及索引开头的旋转通道数。
    rope: int
    # 原始 QK 头宽的平方根倒数，吸收投影后保持不变。
    scale: float
    # 池化后 index key 的 LayerNorm 稳定项。
    eps: float

    def __post_init__(self) -> None:
        if self.ratio <= 0 or self.topk <= 0 or self.topk % self.ratio:
            raise ValueError("Ling index_topk must be a positive multiple of index_compress_ratio")


@dataclass(frozen=True)
class LingCSAInputs:
    # 吸收 w_kc 后的查询，形状 [tokens, local_heads, latent + rope]。
    query: torch.Tensor
    # 复制式 MLA 缓存，按槽保存 latent、旋转 key、原始索引 key/gate 和旋转频率。
    cache: torch.Tensor
    # 已旋转的索引查询，形状 [tokens, index_heads, index_dim]。
    index_query: torch.Tensor
    # 每个查询的索引头权重，形状 [tokens, index_heads]。
    head_weights: torch.Tensor
    # 加权池化的位置偏置，形状 [ratio, index_dim]。
    ape: torch.Tensor
    # 索引 key 的 LayerNorm 权重，形状 [index_dim]。
    norm_weight: torch.Tensor
    # 索引 key 的 LayerNorm 偏置，形状 [index_dim]。
    norm_bias: torch.Tensor


def rotate_pairs(x: torch.Tensor, trig: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channels with concatenated half-width cos and sin."""
    cos, sin = trig.chunk(2, dim=-1)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def request_pages(infer_state: InferStateInfo) -> list[tuple[int, torch.Tensor]]:
    # 每步仅同步一次请求边界，所有 CSA 层共享。物理槽表留在 GPU。
    q_len = infer_state.b_q_seq_len if infer_state.is_prefill else torch.ones_like(infer_state.b_seq_len)
    bounds = torch.stack((infer_state.b_req_idx, infer_state.b_seq_len, q_len), dim=1).tolist()
    table = infer_state.req_manager.req_to_token_indexs
    return [(count, table[req, :length]) for req, length, count in bounds]


def attend(
    config: LingCSAConfig, pages: list[tuple[int, torch.Tensor]], inputs: LingCSAInputs, out: torch.Tensor
) -> torch.Tensor:
    start = 0
    width = config.latent + config.rope
    for count, slots in pages:
        length = slots.numel()
        cache = inputs.cache[slots.long(), 0]
        keys = cache[:, :width]
        blocks = length // config.ratio
        pooled = None
        if blocks > config.topk // config.ratio:
            pooled = _pool(config=config, inputs=inputs, features=cache[: blocks * config.ratio, width:])
        # 逐块计算限制长序列的临时 logits 和选中 KV 的占用。
        chunk = 32 if pooled is not None else 128
        for offset in range(0, count, chunk):
            size = min(chunk, count - offset)
            rows = slice(start + offset, start + offset + size)
            q = inputs.query[rows]
            visible = torch.arange(size, device=q.device) + (length - count + offset + 1)
            if pooled is None:
                keep = torch.arange(length, device=q.device)[None, :] < visible[:, None]
                kv = keys
            else:
                selected, keep = _select(
                    config=config,
                    query=inputs.index_query[rows],
                    weights=inputs.head_weights[rows],
                    pooled=pooled,
                    visible=visible,
                )
                kv = keys[selected.masked_fill(~keep, 0)]
            logits = torch.matmul(q.float(), kv.float().transpose(-2, -1))
            logits.mul_(config.scale).masked_fill_(~keep[:, None, :], float("-inf"))
            weights = logits.softmax(dim=-1).to(q.dtype)
            torch.matmul(weights, kv[..., : config.latent], out=out[rows])
        start += count
    return out


def _pool(config: LingCSAConfig, inputs: LingCSAInputs, features: torch.Tensor) -> torch.Tensor:
    dim = inputs.index_query.size(-1)
    blocks = features.reshape(-1, config.ratio, features.size(-1))
    raw, gate, trig = blocks.split([dim, dim, config.rope], dim=-1)
    weights = (gate.float() + inputs.ape.float()).softmax(dim=1)
    pooled = (raw.float() * weights).sum(dim=1).to(raw.dtype)
    keys = F.layer_norm(
        input=pooled, normalized_shape=(dim,), weight=inputs.norm_weight, bias=inputs.norm_bias, eps=config.eps
    )
    rotated = rotate_pairs(x=keys[:, : config.rope], trig=trig[:, 0])
    return torch.cat((rotated, keys[:, config.rope :]), dim=-1)


def _select(
    config: LingCSAConfig, query: torch.Tensor, weights: torch.Tensor, pooled: torch.Tensor, visible: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.matmul(query.float(), pooled.float().T).relu_()
    scores = (scores * weights.float().unsqueeze(-1)).sum(dim=1)
    complete = visible[:, None] // config.ratio
    scores.masked_fill_(torch.arange(len(pooled), device=query.device)[None, :] >= complete, -torch.inf)
    winners = scores.topk(config.topk // config.ratio, dim=1).indices
    lanes = torch.arange(config.ratio, device=query.device)
    selected = (winners[:, :, None] * config.ratio + lanes).flatten(1)
    # 当可见完整块少于预算时，topk 的补位可能与尾块重复，必须先屏蔽。
    valid = selected < complete * config.ratio
    tail = complete * config.ratio + lanes
    return torch.cat((selected, tail), dim=1), torch.cat((valid, tail < visible[:, None]), dim=1)
