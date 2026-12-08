import torch

from lightllm.common.basemodel.triton_kernel.engram_hash import compute_engram_row_ids, restore_engram_history


class Qwen4EngramHasher:
    def __init__(self, config, layers, num_kv_token_slots):
        eos_token_id = config["eos_token_id"]
        self.eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
        self.vocab_size = config["vocab_size"]
        self.image_token_id = config.get("image_token_id")
        self.heads_per_ngram = config["heads_per_ngram"]
        self.layer_indices = {weight.layer_num_: index for index, weight in enumerate(layers)}
        self.hash_multipliers = torch.stack([weight.ngram_multipliers.weight for weight in layers])
        self.head_bucket_counts = torch.stack([weight.ngram_vocab_sizes.weight for weight in layers])
        self.head_row_offsets = torch.stack([weight.ngram_offsets.weight for weight in layers])
        # The full-attention allocator also reserves slots for CUDA graph padding.
        self.token_ids_by_slot = self.hash_multipliers.new_empty((num_kv_token_slots,))

    def restore_token_history(self, history_rows, request_to_kv_slots):
        restore_engram_history(
            history_rows,
            request_to_kv_slots,
            self.token_ids_by_slot,
            vocab_size=self.vocab_size,
            image_token_id=self.image_token_id,
        )

    def compute_embedding_row_ids(self, token_ids, kv_slots, visible_lengths, request_ids, request_to_kv_slots):
        return compute_engram_row_ids(
            token_ids,
            kv_slots,
            visible_lengths,
            request_ids,
            request_to_kv_slots,
            self.token_ids_by_slot,
            self.hash_multipliers,
            self.head_bucket_counts,
            self.head_row_offsets,
            pad_token_id=self.eos_token_id,
            num_hash_heads=self.heads_per_ngram,
            vocab_size=self.vocab_size,
            image_token_id=self.image_token_id,
            positions_are_lengths=True,
            stop_at_eos=True,
        )
