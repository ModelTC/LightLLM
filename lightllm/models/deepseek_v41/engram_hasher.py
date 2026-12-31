"""V4.1 conditional memory, following DeepSeek's MIT-licensed inference/engram.py."""

from itertools import islice

import numpy as np
import torch

from lightllm.platform import get_device
from lightllm.common.basemodel.layer_weights.meta_weights.engram import prime_bucket_counts
from lightllm.common.basemodel.triton_kernel.engram_hash import compute_engram_row_ids, restore_engram_history


def _build_compressed_token_id_map(tokenizer):
    from tokenizers import Regex, normalizers

    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), "\ue000"),
            normalizers.Strip(),
            normalizers.Replace("\ue000", " "),
        ]
    )
    backend_tokenizer = tokenizer.backend_tokenizer
    normalized_text_to_id = {}
    token_id_to_compressed_id = []
    for token_id in range(len(tokenizer)):
        decoded_text = backend_tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in decoded_text:
            # Incomplete byte sequences can decode to the same replacement character.
            normalized_text = backend_tokenizer.id_to_token(token_id)
        else:
            normalized_text = normalizer.normalize_str(decoded_text) or decoded_text
        compressed_id = normalized_text_to_id.setdefault(normalized_text, len(normalized_text_to_id))
        token_id_to_compressed_id.append(compressed_id)
    return token_id_to_compressed_id, len(normalized_text_to_id)


class EngramHasher:
    def __init__(self, config, tokenizer, num_kv_token_slots):
        token_id_to_compressed_id, compressed_vocab_size = _build_compressed_token_id_map(tokenizer)
        expected_compressed_vocab_size = config["engram_compressed_vocab_size"]
        if compressed_vocab_size != expected_compressed_vocab_size:
            raise ValueError(
                f"Engram tokenizer has {compressed_vocab_size} compressed IDs, "
                f"checkpoint expects {expected_compressed_vocab_size}"
            )
        device: torch.device = get_device()
        self.token_id_to_compressed_id = torch.tensor(token_id_to_compressed_id, dtype=torch.int64, device=device)
        self.has_vision = config.get("vision_n_layers", 0) > 0
        self.compressed_pad_token_id = token_id_to_compressed_id[config["engram_pad_token_id"]]
        # One compressed token ID per physical KV slot on this rank, including the HOLD page.
        self.compressed_token_ids_by_slot = torch.zeros(num_kv_token_slots, dtype=torch.int64, device=device)
        self.max_ngram_size = config["engram_max_ngram_size"]
        self.num_hash_heads = config["engram_n_heads"]
        bucket_counts_by_layer = []
        row_offsets_by_layer = []
        hash_multipliers_by_layer = []
        bucket_counts = prime_bucket_counts(config["engram_vocab_size"])
        buckets_per_layer = (self.max_ngram_size - 1) * self.num_hash_heads
        multiplier_sample_limit = max(1, (np.iinfo(np.int64).max // compressed_vocab_size) // 2)
        for layer_id in config["engram_layer_ids"]:
            # Reproduce the layer-specific odd multipliers used to address the checkpoint table.
            layer_rng = np.random.default_rng(10007 * layer_id)
            multiplier_samples = layer_rng.integers(
                0, multiplier_sample_limit, size=self.max_ngram_size, dtype=np.int64
            )
            hash_multipliers_by_layer.append(multiplier_samples * 2 + 1)
            layer_bucket_counts = list(islice(bucket_counts, buckets_per_layer))
            bucket_counts_by_layer.append(layer_bucket_counts)
            # Each hash head owns a consecutive range of rows in the layer's embedding table.
            row_offsets_by_layer.append(np.cumsum([0, *layer_bucket_counts[:-1]]))
        self.head_bucket_counts = torch.tensor(bucket_counts_by_layer, device=device)
        self.head_row_offsets = torch.tensor(np.asarray(row_offsets_by_layer), device=device)
        self.hash_multipliers = torch.tensor(np.asarray(hash_multipliers_by_layer), device=device)

    def restore_token_history(self, history_rows: list[tuple[int, int, int]], request_to_kv_slots: torch.Tensor):
        restore_engram_history(
            history_rows,
            request_to_kv_slots,
            self.compressed_token_ids_by_slot,
            token_id_map=self.token_id_to_compressed_id,
            vocab_size=self.token_id_to_compressed_id.numel(),
            image_token_id=-1 if self.has_vision else None,
        )

    def compute_embedding_row_ids(self, input_ids, mem_index, position_ids, request_ids, request_to_kv_slots):
        """Record current tokens and return [tokens, Engram layers, n-gram orders * heads] row IDs."""
        return compute_engram_row_ids(
            input_ids,
            mem_index,
            position_ids,
            request_ids,
            request_to_kv_slots,
            self.compressed_token_ids_by_slot,
            self.hash_multipliers,
            self.head_bucket_counts,
            self.head_row_offsets,
            pad_token_id=self.compressed_pad_token_id,
            num_hash_heads=self.num_hash_heads,
            token_id_map=self.token_id_to_compressed_id,
            vocab_size=self.token_id_to_compressed_id.numel(),
            image_token_id=-1 if self.has_vision else None,
        )
