from types import SimpleNamespace

import pytest
import torch

from lightllm.models import get_model_class
from lightllm.models.hy_v4_flash.cache import HyPagedCache


def test_cache_branch_in_partial_group():
    cfg = dict(
        kv_lora_rank=2,
        qk_rope_head_dim=2,
        index_head_dim=2,
        layer_types=["indexed_attention"],
        compressed_indexer_compress_ratio=4,
        sliding_window=4,
    )
    slots = torch.tensor([4, 2, 5, 1, 0])
    storage = torch.empty((1, 6, 1, HyPagedCache.width(config=cfg)), dtype=torch.bfloat16)
    state = HyPagedCache(storage=storage, slots=slots, ready=0, config=cfg)
    state.ngrams(ids=torch.tensor([17, 120120, 123, 543, 2]), order=3, pad=8)
    groups = torch.arange(24, dtype=torch.float32).view(1, 1, 4, 6)
    tail = torch.zeros_like(groups[:, 0])
    state.update_compressed_states(
        states=torch.ones(1, 1, 2, dtype=torch.bfloat16),
        layer_idx=0,
        attention_mask=torch.arange(6),
        seq_length=5,
        group_size=4,
        tail=tail,
        groups=groups,
    )
    fork = HyPagedCache(storage=storage, slots=torch.tensor([4, 2, 3]), ready=2, config=cfg)
    actual = fork.ngrams(ids=torch.tensor([21]), order=3, pad=8)
    assert actual.tolist() == [[[21, 120120, 17]]]
    prefix = fork.get_compression_tail(layer_idx=0)
    torch.testing.assert_close(prefix[0, :2], groups[0, 0, :2])
    assert not prefix[0, 2:].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HY BF16 eager path requires CUDA")
@torch.no_grad()
def test_hy_matches_full_transformers_prefill_chunk_decode():
    hy = pytest.importorskip("transformers.models.hy_v4_flash.modeling_hy_v4_flash")
    from lightllm.common.basemodel.batch_objs import ModelInput

    torch.manual_seed(127)
    cfg = hy.HYV4FlashTextConfig(
        vocab_size=256,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=3,
        hidden_size=48,
        intermediate_size=96,
        moe_intermediate_size=32,
        moe_hidden_size=24,
        num_attention_heads=4,
        num_key_value_heads=4,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        q_lora_rank=32,
        kv_lora_rank=16,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        hc_mult=2,
        swa_num_attention_heads=8,
        sliding_window=8,
        index_head_dim=8,
        index_n_heads=2,
        index_topk=8,
        index_kpool=4,
        ple_layer_ids=[2],
        ngram_size=3,
        heads_per_ngram=2,
        ple_embed_dim_per_ngram=16,
        ple_layer_head_vocab_sizes={"2": [[101, 103], [107, 109]]},
        ple_pad_id=0,
        pad_token_id=0,
        ple_lookup_table_size=250,
        rope_parameters={
            k: {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [2, 1, 1]}
            for k in ["indexed_attention", "sliding_attention"]
        },
        layer_types=["indexed_attention", "indexed_attention", "sliding_attention"],
    )
    cls = get_model_class(model_cfg={"model_type": "hy_v4_flash"})
    model = cls.__new__(cls)
    model.config = dict(cfg.to_dict(), compressed_indexer_compress_ratio=4)
    model.text = hy.HYV4FlashTextModel(config=cfg).cuda().bfloat16().eval()
    model.text.lm_head = torch.nn.Linear(48, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    model.hy_config = SimpleNamespace(image_token_id=1, video_token_id=2)
    model.args = SimpleNamespace(enable_prefill_decode_mixed=False)
    model.return_all_prompt_logics = True
    model.req_manager = SimpleNamespace(req_to_token_indexs=torch.randperm(64, device="cuda").view(2, 32))
    model.cache_state = SimpleNamespace(
        storage=torch.empty((3, 64, 1, HyPagedCache.width(config=model.config)), device="cuda", dtype=torch.bfloat16)
    )
    ids = torch.randint(3, 256, (2, 19), device="cuda")
    reference = model.text(input_ids=ids, use_cache=False)
    expected = model.text.lm_head(reference.last_hidden_state).float()
    for start, end in [(0, 3), (3, 14), (14, 16), (16, 17), (17, 18), (18, 19)]:
        length = end - start
        prefill = length > 1
        zeros = torch.zeros(2, dtype=torch.int32)
        step = ModelInput(
            batch_size=2,
            total_token_num=end * 2,
            max_q_seq_len=length,
            max_kv_seq_len=end,
            input_ids=ids[:, start:end].reshape(-1),
            is_prefill=prefill,
            b_req_idx=torch.arange(2),
            b_mtp_index=zeros,
            b_seq_len=zeros + end,
            multimodal_params=[{"images": []}] * 2,
            b_ready_cache_len=zeros + start,
            b_prefill_start_loc=torch.tensor([0, length]),
            max_cache_len=start,
            b_is_decode_req=zeros.bool(),
            b_prefill_has_output_cpu=[True, True],
            b_shared_seq_len=zeros,
            b_shared_radix_node_id=zeros,
            b_position_delta=None if prefill else zeros,
        )
        (out,) = model.forward(model_inputs=[step])
        logits = out.prompt_logics.view(2, length, 256) if prefill else out.logits[:, None]
        torch.testing.assert_close(logits, expected[:, start:end], atol=0.025, rtol=0.01)


def test_hy_image_newlines_and_positions_across_chunk_boundaries():
    from lightllm.models.hy_v4_flash.vision import HyFlashTokenizer
    import numpy as np

    class Processor:
        size = {"shortest_edge": 4096, "longest_edge": 4194304}
        patch_size = 16
        merge_size = 2

        def get_number_of_image_patches(self, height: int, width: int) -> tuple[int, int]:
            return height // self.patch_size, width // self.patch_size

    tokenizer = HyFlashTokenizer(
        tokenizer=None,
        image_processor=Processor(),
        model_cfg={"image_start_token_id": 10, "image_end_token_id": 11, "image_token_id": 12},
    )
    item = SimpleNamespace(image_w=64, image_h=64, token_id=300)
    item.token_num = tokenizer.get_image_token_length(img=item)
    assert item.grid_thwd == (1, 2, 3, -3)
    expanded = tokenizer.expand_multimodal_token_ids(
        prompt_ids=np.array([5, 10, 12, 11, 9]), multimodal_params=SimpleNamespace(images=[item])
    )
    assert expanded.tolist() == [5, 10, 300, 301, 302, 303, 304, 305, 11, 9]
    cls = get_model_class(model_cfg={"model_type": "hy_v4_flash"})
    model = cls.__new__(cls)
    model.hy_config = SimpleNamespace(image_token_id=12)
    positions = torch.arange(10).expand(3, -1).clone()
    ids = torch.from_numpy(expanded)
    for start, end in [(0, 4), (4, 7), (7, 10)]:
        model._image_positions(
            ids=ids[start:end], start=start, position_ids=positions[:, start:end], images=[vars(item)]
        )
    assert ids.tolist() == [5, 10, 12, 12, 12, 12, 12, 12, 11, 9]
    assert positions.tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
    ]
