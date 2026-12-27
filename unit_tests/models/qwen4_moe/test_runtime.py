from datetime import timedelta
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightllm.common.basemodel.batch_objs import ModelInput
from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.models import get_model_class
from lightllm.models.draft_registry import get_draft_model_class
from lightllm.models.qwen4_moe.layer_infer.transformer_layer_infer import Qwen4MoeTransformerLayerInfer
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe_mtp.model import Qwen4MoeMTPModel
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.envs_utils import get_env_start_args

from .helpers import make_state, qwen4_config, qwen4_runtime, qwen4_weight_environment

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_qwen4_checkpoint_types():
    for model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"):
        assert get_model_class({"model_type": model_type}) is Qwen4MoeTpPartModel
        assert get_draft_model_class({"model_type": model_type}, "eagle_with_att") is Qwen4MoeMTPModel


def fresh_logits(model, first, second):
    state = make_state(model, [2, 3], [len(first), len(second)], first + second, prefix=[0, 0])
    return model._prefill_forward((state,))[0].logits.clone()


@requires_cuda
@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param({}, id="native"),
        pytest.param(
            {"page_size": 4, "ssm_state_mode": "replay", "offload_ngram_embedding": True}, id="offload-replay"
        ),
    ],
    indirect=True,
)
def test_cached_decode_and_interleaved_graph_match_fresh_prefill(runtime):
    (model,) = runtime
    prompts = ([7, 63, 13, 17, 19], [23, 29, 31])
    model._prefill_forward((make_state(model, [0, 1], [5, 3], prompts[0] + prompts[1], prefix=[0, 0]),))
    eager = make_state(model, [1, 0], [4, 6], [37, 41])
    actual = model._decode_forward((eager,))[0].logits.clone()
    prompts[0].append(41)
    prompts[1].append(37)
    torch.testing.assert_close(actual, fresh_logits(model, *prompts).flip(0), atol=0.025, rtol=0.025)

    def step(tokens, mode):
        return [
            make_state(model, [row], [len(prompt) + 1], [token], mode=mode)
            for row, (prompt, token) in enumerate(zip(prompts, tokens))
        ]

    captured = step([43, 47], GraphMode.CAPTURE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = model._decode_forward(tuple(captured))
    graph.replay()
    if model.args.offload_ngram_embedding:
        assert model.trans_layers_weight[0].ngram_embedding.weight.is_pinned()
        assert captured[0].engram_prefetch is not captured[1].engram_prefetch
    prompts[0].append(43)
    prompts[1].append(47)
    for old, new in zip(captured, step([53, 59], GraphMode.REPLAY)):
        old.copy_for_cuda_graph(new)
    graph.replay()
    prompts[0].append(53)
    prompts[1].append(59)
    logits = torch.cat([output.logits for output in outputs])
    torch.testing.assert_close(logits, fresh_logits(model, *prompts), atol=0.025, rtol=0.025)
    slots = model.req_manager.req_to_token_indexs
    history = model.engram_hasher.token_ids_by_slot
    for request, prompt in enumerate(prompts):
        assert history[slots[request, : len(prompt)]].tolist() == prompt
    graph.reset()


@requires_cuda
@pytest.mark.parametrize("runtime", [{"page_size": 4, "ssm_state_mode": "replay"}], indirect=True)
def test_prefill_graph_handles_longer_cached_prefix(runtime, monkeypatch):
    from lightllm.common.basemodel.prefill_cuda_graph import PrefillCudaGraph

    (model,) = runtime
    all_tokens = [29, 31, 37, 41, 43, 47]
    expected = model._prefill_forward((make_state(model, [3], [6], all_tokens, prefix=[0]),))[0].logits.clone()
    model.att_state_manager.reset_bounded_att_state([3])
    expected_split = model._prefill_forward(
        (make_state(model, [2, 3], [2, 2], [19, 23] + all_tokens[:2], prefix=[0, 0]),)
    )[0].logits.clone()
    from lightllm.models.qwen4_moe.layer_infer.indexer import Qwen4QSAIndexer

    forward_calls = []
    core_calls = []
    qsa_forward = Qwen4MoeTransformerLayerInfer._qsa_attention_forward
    select_slots = Qwen4QSAIndexer.select_cache_slots

    def track_qsa_forward(self, *args):
        forward_calls.append(torch.cuda.is_current_stream_capturing())
        return qsa_forward(self, *args)

    def track_select_slots(self, *args, **kwargs):
        core_calls.append(torch.cuda.is_current_stream_capturing())
        return select_slots(self, *args, **kwargs)

    monkeypatch.setattr(Qwen4MoeTransformerLayerInfer, "_qsa_attention_forward", track_qsa_forward)
    monkeypatch.setattr(Qwen4QSAIndexer, "select_cache_slots", track_select_slots)
    model.prefill_graph = PrefillCudaGraph(None, 1)
    model._prefill_forward((make_state(model, [0], [4], [7, 11, 13, 17], prefix=[0]),))
    model.att_state_manager.reset_bounded_att_state([0])
    replay_logits = model._prefill_forward(
        (make_state(model, [0, 1], [2, 2], [19, 23] + all_tokens[:2], prefix=[0, 0]),)
    )[0].logits
    torch.testing.assert_close(replay_logits, expected_split, atol=0.025, rtol=0.025)
    # A prefix loaded from CPU or PD can have KV and convolution history without local token IDs.
    slots = model.req_manager.req_to_token_indexs[1, :2]
    model.engram_hasher.token_ids_by_slot[slots] = 0
    model.hidden_collector_prototype = NoopHiddenCollector()
    model.return_all_prompt_logics = False
    monkeypatch.setattr(dist_group_manager, "groups", [None])
    model_input = ModelInput(
        batch_size=1,
        total_token_num=6,
        max_q_seq_len=4,
        max_kv_seq_len=6,
        max_cache_len=2,
        input_ids=torch.tensor(all_tokens[2:], device="cuda"),
        b_req_idx=torch.tensor([1], dtype=torch.int32, device="cuda"),
        b_mtp_index=torch.zeros(1, dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([6], dtype=torch.int32, device="cuda"),
        b_is_decode_req=torch.zeros(1, dtype=torch.bool, device="cuda"),
        is_prefill=True,
        b_ready_cache_len=torch.tensor([2], dtype=torch.int32, device="cuda"),
        b_prefill_start_loc=torch.zeros(1, dtype=torch.int32, device="cuda"),
        multimodal_params=[{}],
        b_prefill_has_output_cpu=[True],
        token_lookback=[(1, position, token) for position, token in enumerate(all_tokens[:2])],
    )
    state = model._create_inferstate(model_input)
    state.attention_backend_manager = model.attention_backend_manager
    state.init_some_extra_state(model)
    (state.att_metadata,) = model.attention_backend_manager.create_att_metadata((state,))
    actual = model._prefill_forward((state,))[0].logits
    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
    assert model.engram_hasher.token_ids_by_slot[slots].tolist() == all_tokens[:2]
    assert forward_calls == [True]
    assert core_calls == [False, False, False]


@requires_cuda
@pytest.mark.parametrize(
    "runtime",
    [
        {"mtp_step": 3, "mtp_mode": "eagle_with_att", "page_size": 4, "llm_kv_type": "fp8kv_spt"},
        {"mtp_step": 3, "mtp_mode": "eagle_with_att", "page_size": 4, "llm_kv_type": "fp8kv_sph"},
    ],
    indirect=True,
)
def test_mtp_draft_cached_graph_matches_fresh_prefill(runtime):
    main, draft = runtime
    assert draft.pre_post_weight.wte_weight_ is main.pre_post_weight.wte_weight_
    assert draft.pre_post_weight.lm_head_weight_ is main.pre_post_weight.lm_head_weight_
    with open(main.args.kv_quant_calibration_config_path) as calibration:
        calib_data = json.load(calibration)
    scales = calib_data["scales"]
    q_calib_scales = calib_data.get("q_calibration", {}).get("scales")
    from lightllm.common.attention.state.full_att import FullAttentionState

    for layer_idx, (model, layer_scales) in enumerate(zip(runtime, scales)):
        (qsa_layer,) = tuple(layer for layer in model.layers_infer if not layer.is_linear_attention_layer)
        cache = model.att_state_manager.get_state(
            model_role=model.att_state_role,
            state_type_filter="qsa_",
            logical_layer_id=qsa_layer.layer_num_,
            state_class=FullAttentionState,
        )
        if main.args.llm_kv_type == "fp8kv_spt":
            assert cache.get_kv_descales(logical_layer_id=qsa_layer.layer_num_)[:, 0].tolist() == layer_scales
        else:
            head_num = cache.config.local_head_num
            expected_kv = [layer_scales[:head_num], layer_scales[head_num:]]
            assert cache.get_kv_descales(logical_layer_id=qsa_layer.layer_num_).tolist() == expected_kv
            assert cache.get_q_scale(logical_layer_id=qsa_layer.layer_num_).tolist() == q_calib_scales[layer_idx]
    hidden = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16)
    tokens = [7, 11, 13, 17, 19]
    draft._prefill_forward((make_state(draft, [0], [4], tokens[:4], prefix=[0], hidden=hidden[:4]),))
    expected = draft._prefill_forward((make_state(draft, [1], [5], tokens, prefix=[0], hidden=hidden),))[0]
    state = make_state(draft, [0], [5], tokens[-1:], hidden=hidden[-1:], mode=GraphMode.CAPTURE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        (actual,) = draft._decode_forward((state,))
    graph.replay()
    torch.testing.assert_close(actual.logits, expected.logits, atol=0.025, rtol=0.025)
    torch.testing.assert_close(
        actual.mtp_collector.spec_hidden, expected.mtp_collector.spec_hidden[-1:], atol=0.016, rtol=0.016
    )
    graph.reset()


def check_tp_sp(rank, rendezvous):
    torch.cuda.set_device(rank)
    args = StartArgs(enable_tpsp_mix_mode=False)
    os.environ["LIGHTLLM_START_ARGS"] = json.dumps(vars(args))
    get_env_start_args.cache_clear()
    dist.init_process_group(
        "nccl", init_method="file://" + rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        layer = Qwen4MoeTransformerLayerInfer.__new__(Qwen4MoeTransformerLayerInfer)
        layer.tp_world_size_, layer.tp_rank_ = 4, rank
        state = SimpleNamespace(dist_group=dist.group.WORLD)
        value = torch.full((8, 16), (256.0, 1.0, -256.0, 0.25)[rank], dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(layer._reduce_linear_output(value.clone(), state), torch.full_like(value, 1.25))

        get_env_start_args().enable_tpsp_mix_mode = True
        value += torch.arange(8, device="cuda", dtype=torch.bfloat16)[:, None] * 2
        expected = torch.arange(8, device="cuda", dtype=torch.bfloat16)[:, None].expand_as(value) * 8 + 1.25
        shard = layer._tpsp_reduce(value, state)
        torch.testing.assert_close(shard, expected.chunk(4)[rank], atol=0, rtol=0)
        torch.testing.assert_close(layer._tpsp_allgather(shard, state), expected, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4 or not dist.is_nccl_available(), reason="Four CUDA GPUs are required")
def test_tp_sp_reduction_and_gather(tmp_path):
    mp.spawn(check_tp_sp, args=(str(tmp_path / "nccl-rendezvous"),), nprocs=4, join=True)
