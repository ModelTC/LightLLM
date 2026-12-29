"""Bridge Hy's eager MLA and compressed indexer to the scheduler's token slots."""

import torch
from torch.nn import functional as F


class HyPagedCache:
    """One immutable slot map per request step. Shared prefixes are read-only.

    Each row stores [MLA latent, RoPE key, unpooled index key+cos+sin,
    compressed group key, token ID]. The last token owns the pooled key.
    This also permits branching at any token inside a compression group.
    """

    @staticmethod
    def width(config: dict) -> int:
        return config["kv_lora_rank"] + 5 * config["qk_rope_head_dim"] + 3 * config["index_head_dim"] + 2

    def __init__(self, storage: torch.Tensor, slots: torch.Tensor, ready: int, config: dict):
        self.storage = storage[:, :, 0]
        self.slots = slots.long()
        self.ready = ready
        self.group_size = config["compressed_indexer_compress_ratio"]
        self.window = config["sliding_window"]
        self.layer_types = config["layer_types"]
        self.latent_end = config["kv_lora_rank"] + config["qk_rope_head_dim"]
        self.tail_end = self.latent_end + 2 * config["index_head_dim"] + 4 * config["qk_rope_head_dim"]

    def ngrams(self, ids: torch.Tensor, order: int, pad: int) -> torch.Tensor:
        # 保存真实 token ID，确保跨 chunk、命中前缀及 decode 的哈希均使用正确的前文。
        tokens = self.storage[0, :, -2:].view(torch.int32).flatten()
        tokens[self.slots[self.ready :]] = ids.to(torch.int32)
        start = max(0, self.ready - order + 1)
        history = tokens[self.slots[start:]].long()
        history = F.pad(history, (order - 1 - self.ready + start, 0), value=pad)
        return history.unfold(0, order, 1).flip(-1).unsqueeze(0)

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, kwargs: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.storage[layer_idx, :, : self.latent_end]
        new = torch.cat((key_states, value_states), dim=-1)
        row[self.slots[self.ready :]] = new[0, 0]
        start = max(0, self.ready + 1 - self.window) if self.layer_types[layer_idx] == "sliding_attention" else 0
        history = row[self.slots[start:]][None, None]
        return history.split((key_states.size(-1), value_states.size(-1)), dim=-1)

    def get_compression_tail(self, layer_idx: int) -> torch.Tensor | None:
        size = self.ready % self.group_size
        if not size:
            return None
        tail = self.storage[layer_idx, self.slots[self.ready - size : self.ready], self.latent_end : self.tail_end]
        return F.pad(tail.view(torch.float32), (0, 0, 0, self.group_size - size)).unsqueeze(0)

    def update_compressed_states(
        self,
        states: torch.Tensor,
        layer_idx: int,
        attention_mask: torch.Tensor,
        seq_length: int,
        group_size: int,
        tail: torch.Tensor,
        groups: torch.Tensor,
    ) -> torch.Tensor:
        assert group_size == self.group_size
        row = self.storage[layer_idx]
        complete = len(self.slots) // group_size - self.ready // group_size
        # groups 中可能已有补零的不完整分组。只拼接完整组和实际剩余的 tail。
        raw = torch.cat((groups[0, :complete].flatten(0, 1), tail[0]), dim=0)
        offset = self.ready % group_size
        row[self.slots[self.ready :], self.latent_end : self.tail_end] = (
            raw[offset : offset + seq_length].float().view(torch.bfloat16)
        )
        ends = self.slots[group_size - 1 :: group_size]
        if complete:
            row[ends[-complete:], self.tail_end : -2] = states[0, :complete]
        return row[ends, self.tail_end : -2].unsqueeze(0)
