from types import SimpleNamespace

import numpy as np
import pytest
import torch


VISION_CONFIG = {
    "vision_n_layers": 32,
    "vision_patch_size": 14,
    "vision_downsample_ratio": 3,
    "vision_max_n_token": 384,
    "vision_min_pixels": 147456,
    "vision_max_wh_ratio": 8,
}


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        assert token == "<｜deepseek_image｜>"
        return 99

    def encode(self, prompt, **kwargs):
        return prompt


@pytest.mark.parametrize("prefix_len", range(8))
def test_tokenizer_uses_position_dependent_canonical_suffix(prefix_len):
    from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer
    from lightllm.server.multimodal_params import MultimodalParams

    tokenizer = DeepSeekV4Tokenizer(_Tokenizer(), "/unused", VISION_CONFIG)
    params = MultimodalParams(images=[{"type": "url", "data": "unused"}])
    image = params.images[0]
    image.token_id, image.token_num = 100_000, 13
    prompt = np.asarray([7] * prefix_len + [99, 8], dtype=np.int64)

    result = tokenizer.expand_multimodal_token_ids(prompt_ids=prompt, multimodal_params=params)

    cache_skip = prefix_len % 4
    assert result.tolist() == [7] * prefix_len + list(range(image.token_id + cache_skip, image.token_id + 13)) + [8]
    assert image.start_idx == prefix_len
    image_end = prefix_len + image.token_num - cache_skip
    assert result[image.start_idx : image_end].tolist() == list(
        range(image.token_id + cache_skip, image.token_id + image.token_num)
    )

    from lightllm.utils.multimodal_chunk_utils import get_mm_input_spans

    assert get_mm_input_spans(result, params.to_dict()) == [(image.start_idx, image_end)]


def test_tokenizer_keeps_dsv4_on_one_dimensional_positions():
    from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer

    tokenizer = DeepSeekV4Tokenizer(_Tokenizer(), "/unused", VISION_CONFIG)
    image = SimpleNamespace(image_h=64, image_w=64, grid_thwd=None)

    assert tokenizer.get_image_token_length(image) > 0
    assert image.grid_thwd is None


def test_chunk_boundary_moves_before_complete_image_block():
    from lightllm.server.router.model_infer.infer_batch import InferReq

    req = InferReq.__new__(InferReq)
    req.args = SimpleNamespace(chunked_prefill_size=8192, batch_max_tokens=8192)
    req.cur_kv_len = 0
    req.cur_output_len = 0
    req.shm_req = SimpleNamespace(input_len=10_000)
    req.mm_input_spans = [(8100, 8400)]

    assert req.get_chuncked_input_token_len() == 8100

    req.cur_kv_len = 8100
    assert req.get_chuncked_input_token_len() == 10_000


def test_chunk_boundary_between_adjacent_images_never_splits_the_previous_image():
    from lightllm.server.router.model_infer.infer_batch import InferReq

    req = InferReq.__new__(InferReq)
    req.args = SimpleNamespace(chunked_prefill_size=640, batch_max_tokens=640)
    req.cur_kv_len = 0
    req.cur_output_len = 0
    req.shm_req = SimpleNamespace(input_len=768)
    req.mm_input_spans = [(0, 384), (384, 768)]

    assert req.get_chuncked_input_token_len() == 384

    req.cur_kv_len = 384
    assert req.get_chuncked_input_token_len() == 768


def test_atomic_image_block_can_exceed_chunk_size():
    from lightllm.server.router.model_infer.infer_batch import InferReq

    req = InferReq.__new__(InferReq)
    req.args = SimpleNamespace(chunked_prefill_size=256, batch_max_tokens=1024)
    req.cur_kv_len = 0
    req.cur_output_len = 0
    req.shm_req = SimpleNamespace(input_len=1000)
    req.mm_input_spans = [(100, 800)]

    assert req.get_chuncked_input_token_len() == 100

    req.cur_kv_len = 100
    assert req.get_chuncked_input_token_len() == 800


def test_vision_model_allows_cpu_cache():
    from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
    from lightllm.server.core.objs import StartArgs

    model = SimpleNamespace(
        load_way="HF",
        tp_world_size_=1,
        config={
            "num_attention_heads": 8,
            "o_groups": 8,
            "index_n_heads": 8,
            "vision_n_layers": 1,
        },
        args=StartArgs(enable_cpu_cache=True),
    )

    DeepseekV4TpPartModel._verify_params(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("is_hash", [False, True])
def test_router_uses_bias_vl_only_for_image_tokens(is_hash):
    from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer

    router = DeepseekV4TransformerLayerInfer.__new__(DeepseekV4TransformerLayerInfer)
    router.has_vision = True
    router.is_hash = is_hash
    router.vocab_size = 32
    router.num_experts_per_tok = 6
    router.routed_scaling_factor = 1.5
    router.alloc_tensor = torch.empty

    torch.manual_seed(0)
    logits = torch.randn((2, 256), dtype=torch.float32, device="cuda")
    hash_table = torch.zeros((router.vocab_size, 6), dtype=torch.int64, device="cuda")
    hash_table[2] = torch.tensor([1, 4, 7, 10, 13, 16], device="cuda")
    text_bias = torch.zeros(256, dtype=torch.float32, device="cuda")
    text_bias[20:26] = torch.tensor([60.0, 55.0, 50.0, 45.0, 40.0, 35.0], device="cuda")
    vision_bias = torch.zeros(256, dtype=torch.float32, device="cuda")
    vision_bias[200:206] = torch.tensor([60.0, 55.0, 50.0, 45.0, 40.0, 35.0], device="cuda")
    layer_weight = SimpleNamespace(
        n_routed_experts=256,
        gate_weight_=SimpleNamespace(mm=lambda x, out: out.copy_(x)),
        gate_tid2eid_=SimpleNamespace(weight=hash_table),
        gate_bias_=SimpleNamespace(weight=text_bias),
        gate_bias_vl_=SimpleNamespace(weight=vision_bias),
    )
    infer_state = SimpleNamespace(is_prefill=True, input_ids=torch.tensor([2, 100_000], device="cuda"))

    weights, indices = router._select_experts(logits, infer_state, layer_weight)

    scores = torch.sqrt(torch.nn.functional.softplus(logits))
    text_indices = hash_table[infer_state.input_ids[0]] if is_hash else (scores[0] + text_bias).topk(6).indices
    image_indices = (scores[1] + vision_bias).topk(6).indices
    expected_indices = torch.stack((text_indices, image_indices))
    torch.testing.assert_close(indices, expected_indices)
    expected = scores.gather(1, expected_indices)
    expected = expected / expected.sum(dim=-1, keepdim=True) * 1.5
    torch.testing.assert_close(weights, expected, rtol=2e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_image_visibility_scatter():
    from lightllm.models.deepseek_v4.triton_kernel.build_swa_indices import build_image_visibility

    image_spans = torch.tensor([[0, 1, 4], [0, 7, 3], [1, 6, 3]], dtype=torch.int32, device="cuda")
    b_q_start_loc = torch.tensor([0, 6], dtype=torch.int32, device="cuda")
    b_ready_cache_len = torch.tensor([2, 5], dtype=torch.int32, device="cuda")
    b_q_seq_len = torch.tensor([6, 5], dtype=torch.int32, device="cuda")
    image_left = torch.zeros(11, dtype=torch.int32, device="cuda")
    image_right = torch.zeros(11, dtype=torch.int32, device="cuda")

    build_image_visibility(
        image_spans,
        b_q_start_loc,
        b_ready_cache_len,
        b_q_seq_len,
        image_left,
        image_right,
    )

    assert image_left.cpu().tolist() == [1, 2, 3, 0, 0, 0, 0, 0, 1, 2, 0]
    assert image_right.cpu().tolist() == [2, 1, 0, 0, 0, 2, 0, 2, 1, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_swa_index_adds_bidirectional_image_visibility():
    from lightllm.models.deepseek_v4.triton_kernel.build_swa_indices import build_swa_indices

    positions = torch.tensor([5, 8, 10], dtype=torch.int32, device="cuda")
    req_idx = torch.zeros(3, dtype=torch.int32, device="cuda")
    prefill_state = SimpleNamespace(
        prefill_token_ranges=torch.tensor([[0, 128]], dtype=torch.int32, device="cuda"),
        swa_prefill_workspace_offsets=torch.tensor([128], dtype=torch.int32, device="cuda"),
        HOLD_SWA_SLOT=256,
    )
    requests = SimpleNamespace(
        config=SimpleNamespace(page_token_size=128),
        swa_capacity_tokens=128,
        HOLD_SWA_SLOT=128,
        HOLD_REQUEST_ID=1,
    )
    write_slots = torch.empty_like(positions)
    output = torch.empty((3, 8), dtype=torch.int32, device="cuda")
    lengths = torch.empty(3, dtype=torch.int32, device="cuda")
    image_left = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    image_right = torch.tensor([0, 2, 0], dtype=torch.int32, device="cuda")

    build_swa_indices(
        req_idx,
        positions,
        requests,
        output,
        lengths,
        write_slots,
        sliding_window=4,
        image_left=image_left,
        image_right=image_right,
        prefill_state=prefill_state,
    )

    assert output.cpu().tolist() == [
        [133, 132, 131, 130, -1, -1, -1, -1],
        [133, 134, 135, 136, 137, 138, -1, -1],
        [134, 135, 136, 137, 138, -1, -1, -1],
    ]
    assert lengths.cpu().tolist() == [4, 6, 5]


@pytest.mark.parametrize(
    "loaded_start,load_end,spans,expected",
    [
        (0, 4096, [], 4096),
        (0, 2048, [(2048, 2500)], 2048),
        (0, 4096, [(3500, 4096)], 4096),
        (0, 4096, [(3500, 4500)], 2048),
        (0, 4096, [(1000, 2500), (3500, 4500)], 0),
        (2304, 4096, [(3000, 4500)], 2304),
    ],
)
def test_common_cpu_cache_load_never_splits_an_image(monkeypatch, loaded_start, load_end, spans, expected):
    from lightllm.server.router.model_infer.mode_backend import multi_level_kv_cache as common

    ends = list(range(2048, load_end + 1, 2048))
    page_ids = list(range(10, 10 + len(ends)))
    released, loaded = [], []
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=loaded_start,
        hold_kv_len=loaded_start,
        mm_input_spans=spans,
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        shm_req=SimpleNamespace(
            input_len=8192,
            disk_prompt_cache_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: page_ids),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: ends),
        ),
    )
    table = torch.arange(8192, dtype=torch.int32).view(1, -1)

    def allocate(alloc_token_num):
        if alloc_token_num == 0:
            return None
        start = req.cur_kv_len
        req.hold_kv_len += alloc_token_num
        return torch.arange(start, start + alloc_token_num, dtype=torch.int32)

    req.args = SimpleNamespace(page_size=256)
    req.token_index = SimpleNamespace(get_gpu_token_indexes=lambda start, end: table[0, start:end])
    req.kv_cache_alloc_need = lambda target: max(0, target - req.hold_kv_len)
    req.alloc_kv_mem = allocate

    from collections import deque

    module = common.MultiLevelKvCacheModule.__new__(common.MultiLevelKvCacheModule)
    module.load_tasks = deque()
    module.args = SimpleNamespace(page_size=256, run_mode="normal")
    module.backend = SimpleNamespace(
        is_master_in_dp=True,
        dp_world_size=1,
        is_hybrid_att_model=False,
        model=SimpleNamespace(
            req_manager=SimpleNamespace(
                req_to_token_indexs=table, alloc_token_indexes=allocate, wait_token_indexes=lambda: None
            ),
            att_state_manager=SimpleNamespace(
                get_cpu_cache_operator=lambda: SimpleNamespace(
                    need_stores_bounded_state=False,
                    get_page_layouts=lambda: {},
                    read_req=lambda **kwargs: loaded.append(req.cur_kv_len + kwargs["token_indices"].numel()),
                ),
                full_att_allocator=None,
            ),
        ),
    )
    module.cpu_cache_client = SimpleNamespace(
        lock=SimpleNamespace(acquire_sleep1ms=lambda: None, release=lambda: None),
        deref_pages=lambda page_list: released.extend(page_list),
    )
    module.cpu_cache_client.cpu_kv_cache_tensor = torch.empty((1, 1))
    module.init_sync_group = None
    module.need_sync_compute_stream = lambda: False
    monkeypatch.setattr(common.g_infer_context, "get_can_alloc_token_num", lambda: 8192)
    monkeypatch.setattr(common.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    module.load_cpu_cache_to_reqs([req])
    for task in getattr(module, "load_tasks", ()):
        task.event.synchronize()
    module.update_cpu_cache_load_task_states()
    assert req.cur_kv_len == req.hold_kv_len == expected
    assert loaded == ([expected] if expected > loaded_start else [])
    assert released == page_ids
