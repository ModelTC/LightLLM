from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state import (
    FP8E8M0SlidingWindowConfig,
    FP8E8M0SlidingWindowState,
)
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
from lightllm.models.deepseek_v41.layer_infer.post_layer_infer import DeepseekV41PostLayerInfer
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.models.deepseek_v41.model import (
    DeepseekV41LayerHiddenCollector,
    DeepseekV41TpPartModel,
)
from lightllm.utils.envs_utils import (
    is_yoco_encoder_only_swa_checkpoint_enabled,
    is_yoco_skip_intermediate_decoder_enabled,
)


def test_yoco_env_flags_default_off_and_toggle(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", raising=False)
    monkeypatch.delenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", raising=False)
    assert not is_yoco_skip_intermediate_decoder_enabled()
    assert not is_yoco_encoder_only_swa_checkpoint_enabled()

    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", "true")
    assert is_yoco_skip_intermediate_decoder_enabled()
    assert is_yoco_encoder_only_swa_checkpoint_enabled()


@pytest.mark.parametrize(
    "enabled,has_output,peer_has_decoder,all_prompt_logics,expect_skip,expect_dummy",
    [
        (False, [False, False], False, False, False, False),
        (True, [False, False], False, False, True, False),
        (True, [False, True], True, False, False, False),
        (True, [False, False], True, False, False, True),
        (True, [False, False], False, True, False, False),
    ],
)
def test_create_inferstate_sets_yoco_skip_and_dummy_flags(
    monkeypatch, enabled, has_output, peer_has_decoder, all_prompt_logics, expect_skip, expect_dummy
):
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1" if enabled else "0")

    base_state = SimpleNamespace(
        is_prefill=True,
        b_prefill_has_output_cpu=None,
        skip_decoder=False,
        decoder_is_dummy=False,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.model.DeepseekV4TpPartModel._create_inferstate",
        lambda self, model_input, microbatch_index=0: base_state,
    )

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.is_mtp_draft_model = False
    model.return_all_prompt_logics = all_prompt_logics
    model._sync_prefill_has_decoder = lambda local: bool(local or peer_has_decoder)

    model_input = SimpleNamespace(b_prefill_has_output_cpu=has_output)
    state = model._create_inferstate(model_input)
    assert state.skip_decoder is expect_skip
    assert state.decoder_is_dummy is expect_dummy


def test_sync_prefill_has_decoder_uses_gloo_max_all_reduce(monkeypatch):
    calls = []
    fake_group = object()

    def fake_all_reduce(tensor, op, group):
        calls.append((int(tensor[0].item()), op, group))
        tensor[0] = 1

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.dist_group_manager",
        SimpleNamespace(dp_control_group=fake_group),
    )

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.args = SimpleNamespace(dp=8, enable_ep_moe=True)
    model._decoder_sync_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")

    assert model._sync_prefill_has_decoder(False) is True
    assert calls == [(0, torch.distributed.ReduceOp.MAX, fake_group)]


def test_yoco_skip_decoder_writes_global_kv_on_boundary_and_skips_decoder_layers():
    events = []

    def make_layer(layer_num, is_kv_source):
        layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
        layer.layer_num_ = layer_num
        layer.decoder_start_layer = 20
        layer.is_kv_source = is_kv_source
        layer.next_engram = None
        layer.hc_mult = 2
        layer.embed_dim_ = 4
        layer._hc_attn_in = lambda x, st, lw: (
            events.append((layer_num, "hc_attn_in")) or (x[0] if isinstance(x, tuple) else x),
            x,
            x,
            x,
            x,
        )
        layer._write_global_kv = lambda x, st, lw: events.append((layer_num, "write_global_kv", x.shape[0]))
        layer.context_attention_forward = lambda x, st, lw: events.append((layer_num, "attn", x.shape[0])) or x
        layer._hc_ffn_in = lambda x, res, rm, pm, ap, lw: (x, res, rm, pm, ap)
        layer._ffn = lambda x, st, lw: events.append((layer_num, "ffn", x.shape[0])) or x
        layer._hc_ffn_out = lambda x, res, rm, pm, fp: (x, fp)
        return layer

    state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=True,
        decoder_is_dummy=False,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream=None,
        input_ids=torch.zeros((6,), dtype=torch.int64),
    )
    x = torch.ones((6, 8))
    lw = SimpleNamespace()

    # Layer 19 (encoder kv_source): runs full encoder + global KV.
    out19 = make_layer(19, is_kv_source=True).context_forward(x, state, lw)
    # Layer 20 (boundary kv_source = decoder_start_layer): writes global KV, then skips attn + ffn.
    out20 = make_layer(20, is_kv_source=True).context_forward(out19, state, lw)
    # Layer 21 (decoder): completely skipped.
    out21 = make_layer(21, is_kv_source=False).context_forward(out20, state, lw)

    assert out20[0].shape == (0, 8)
    assert out21 is out20
    assert events == [
        (19, "hc_attn_in"),
        (19, "write_global_kv", 6),
        (19, "attn", 6),
        (19, "ffn", 6),
        (20, "hc_attn_in"),
        (20, "write_global_kv", 6),
    ]


def test_yoco_dummy_decoder_slices_to_one_hold_row_after_global_kv():
    events = []
    dummy_state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=False,
        decoder_is_dummy=False,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream=None,
        input_ids=torch.ones((1,), dtype=torch.int64),
    )

    state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=False,
        decoder_is_dummy=True,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream=None,
        input_ids=torch.zeros((6,), dtype=torch.int64),
        init_dummy_decoder_state=lambda: setattr(state, "decoder_state", dummy_state) or dummy_state,
    )

    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.layer_num_ = 20
    layer.decoder_start_layer = 20
    layer.is_kv_source = True
    layer.next_engram = None
    layer.hc_mult = 2
    layer.embed_dim_ = 4
    layer._hc_attn_in = lambda x, st, lw: (x, x, x, x, x)
    layer._write_global_kv = lambda x, st, lw: events.append(("write_global_kv", x.shape[0]))
    layer.context_attention_forward = lambda x, st, lw: events.append(("attn", x.shape[0])) or x
    layer._hc_ffn_in = lambda x, res, rm, pm, ap, lw: (x, res, rm, pm, ap)
    layer._ffn = lambda x, st, lw: events.append(("ffn", x.shape[0])) or x
    layer._hc_ffn_out = lambda x, res, rm, pm, fp: (x, fp)

    out, _ = layer.context_forward(torch.ones((6, 8)), state, SimpleNamespace())
    assert out.shape == (1, 8)
    assert events == [("write_global_kv", 6), ("attn", 1), ("ffn", 1)]


def test_post_layer_and_hidden_collector_skip_work_on_skipped_decoder():
    post = DeepseekV41PostLayerInfer.__new__(DeepseekV41PostLayerInfer)
    state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=True,
        decoder_is_dummy=False,
        batch_size=3,
        b_req_idx=torch.zeros((3,), dtype=torch.int32),
    )
    lw = SimpleNamespace(lm_head_weight_=SimpleNamespace(vocab_size=32))
    out = post.token_forward((torch.empty((0, 8)), torch.empty((0, 2))), state, lw)
    assert out.logits.shape == (3, 32)
    assert torch.all(out.logits == 0)

    collector = DeepseekV41LayerHiddenCollector.__new__(DeepseekV41LayerHiddenCollector)
    collector.layer_ids = frozenset({10, 20})
    collector.model = SimpleNamespace(config={"hidden_size": 16}, data_type=torch.bfloat16)
    collector.layer_hiddens = [torch.ones((6, 16), dtype=torch.bfloat16)]
    mtp_out = collector.finish_output(state)
    assert mtp_out.spec_hidden.shape == (0, 32)
    assert collector.layer_hiddens == []

    # Same empty spec_hidden contract when this rank ran a 1-row dummy decoder.
    dummy_rank_state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=False,
        decoder_is_dummy=True,
        batch_size=2,
        b_req_idx=torch.zeros((2,), dtype=torch.int32),
    )
    collector.layer_hiddens = [
        torch.ones((6, 16), dtype=torch.bfloat16),
        torch.ones((1, 16), dtype=torch.bfloat16),
    ]
    mtp_out_dummy = collector.finish_output(dummy_rank_state)
    assert mtp_out_dummy.spec_hidden.shape == (0, 32)
    assert collector.layer_hiddens == []


def test_encoder_only_swa_checkpoint_shrinks_page_pools_but_preserves_runtime_and_pd(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", "1")
    monkeypatch.setattr(
        "lightllm.common.attention_state.bounded_att.utils.get_env_start_args",
        lambda: SimpleNamespace(enable_dp_prompt_cache_fetch=False),
    )
    model_config = {
        "kv_source_layer_ids": [19, 20],
        "compress_ratios": [0] * 19 + [2, 1] + [0] * 19,
        "sliding_window": 128,
        "head_dim": 576,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
    }
    args = SimpleNamespace(mtp_step=0, enable_prompt_logprobs=False)
    states = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=model_config,
        args=args,
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=4,
        device="cpu",
    )
    swa_state = next(s for s in states if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_state.config.checkpoint_layer_count == 20
    assert swa_state.swa_buffer.shape[0] == 40

    swa_state.initialize_page_pools(big_page_capacity=2, small_page_capacity=2, device="cpu", pin_memory=False)
    assert swa_state.big_pages_pool.buffer.shape[1] == 20
    assert swa_state.small_pages_pool.buffer.shape[1] == 20
    assert swa_state.get_cpu_transfer_regions()[0].shape[0] == 20
    # PD transfer always carries the full 40 runtime layers for decode.
    assert swa_state.get_pd_transfer_regions()[0].shape[0] == 40

    # Prompt logprobs disables encoder-only SWA checkpoints.
    args_lp = SimpleNamespace(mtp_step=0, enable_prompt_logprobs=True)
    states_lp = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=model_config,
        args=args_lp,
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=4,
        device="cpu",
    )
    swa_lp = next(s for s in states_lp if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_lp.config.checkpoint_layer_count is None
    assert swa_lp.config.effective_checkpoint_layer_count == 40

    # chunked_prefill_size < required_decoder_tail (2541 for 20 decoder layers, W=128) disables encoder-only checkpoints.
    args_small_chunk = SimpleNamespace(
        mtp_step=0, enable_prompt_logprobs=False, chunked_prefill_size=2048, disable_chunked_prefill=False
    )
    states_small = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=model_config,
        args=args_small_chunk,
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=4,
        device="cpu",
    )
    swa_small = next(s for s in states_small if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_small.config.checkpoint_layer_count is None
    assert swa_small.config.effective_checkpoint_layer_count == 40

    # chunked_prefill_size >= 2541 keeps encoder-only SWA checkpoints enabled.
    args_ok_chunk = SimpleNamespace(
        mtp_step=0, enable_prompt_logprobs=False, chunked_prefill_size=4096, disable_chunked_prefill=False
    )
    states_ok = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=model_config,
        args=args_ok_chunk,
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=4,
        device="cpu",
    )
    swa_ok = next(s for s in states_ok if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_ok.config.checkpoint_layer_count == 20


def _make_real_prefill_infer_state(v41_sparse_selection):
    class FakePrefillAttState:
        HOLD_SWA_SLOT = 999

        def __init__(self):
            self.init_calls = 0

        def init_state(self):
            self.init_calls += 1

    state = DeepseekV41InferStateInfo()
    state.is_prefill = True
    state.batch_size = 2
    state.total_token_num = 6
    state.max_q_seq_len = 4
    state.max_kv_seq_len = 128
    state.max_cache_len = 124
    state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=7)
    state.prefill_att_state = FakePrefillAttState()
    state.b_req_idx = torch.tensor([1, 2], dtype=torch.int32)
    state.b_seq_len = torch.tensor([4, 2], dtype=torch.int32)
    state.b_q_seq_len = torch.tensor([4, 2], dtype=torch.int32)
    state.b_ready_cache_len = torch.tensor([0, 0], dtype=torch.int32)
    state.b_q_start_loc = torch.tensor([0, 4], dtype=torch.int32)
    state.b1_cu_q_seq_len = torch.tensor([0, 4, 6], dtype=torch.int32)
    state.input_ids = torch.arange(10, 16, dtype=torch.int64)
    state.position_ids = torch.arange(6, dtype=torch.int32)
    state.mem_index = torch.arange(100, 106, dtype=torch.int32)
    state.dsv4_sparse_req_idx = torch.tensor([1, 1, 1, 1, 2, 2], dtype=torch.int32)
    state._dsv4_token_to_batch_idx = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32)
    state.position_cos_sliding = torch.ones((6, 8), dtype=torch.float32)
    state.position_sin_sliding = torch.zeros((6, 8), dtype=torch.float32)
    state.position_cos_compress = torch.ones((6, 8), dtype=torch.float32)
    state.position_sin_compress = torch.zeros((6, 8), dtype=torch.float32)
    state.dsv4_swa_write_slots = torch.arange(6, dtype=torch.int32)
    state.dsv4_swa_runtime_write_slots = torch.arange(6, dtype=torch.int32)
    state.dsv4_swa_indices = torch.full((6, 16), -1, dtype=torch.int32)
    state.dsv4_swa_lengths = torch.full((6,), 4, dtype=torch.int32)
    state.indexer_metadata = object()
    state.c4_indexer_metadata = object()
    state.v41_sparse_selection = v41_sparse_selection
    state.candidate_block_indices = torch.arange(48, dtype=torch.int32).view(6, 8)
    state.engram_embedding_row_ids = torch.arange(12, dtype=torch.int64).view(6, 2)
    state.engram_prefetch = (torch.zeros((6, 4)), object())
    return state


def test_init_dummy_decoder_state_slices_tuple_sparse_selection_and_resets_metadata():
    indices = torch.arange(6 * 16, dtype=torch.int32).view(6, 1, 16)
    lengths = torch.tensor([3, 4, 5, 6, 7, 8], dtype=torch.int32)
    state = _make_real_prefill_infer_state((indices, lengths))

    dummy = state.init_dummy_decoder_state()
    assert state.decoder_state is dummy
    assert dummy.batch_size == 1
    assert dummy.total_token_num == 1
    assert dummy.max_q_seq_len == 1
    assert dummy.max_kv_seq_len == 1
    assert dummy.b_req_idx.tolist() == [7]
    assert dummy.dsv4_sparse_req_idx.tolist() == [7]
    assert dummy.dsv4_moe_valid_rows.tolist() == [False]
    assert dummy.dsv4_swa_write_slots.tolist() == [999]
    assert dummy.dsv4_swa_runtime_write_slots is None
    assert dummy.dsv4_swa_indices.shape == (1, 16)
    assert dummy.dsv4_swa_indices[0, 0].item() == 999
    assert dummy.dsv4_swa_lengths.tolist() == [1]
    assert dummy.indexer_metadata is None
    assert dummy.c4_indexer_metadata is None
    assert dummy.engram_prefetch is None
    assert dummy.prefill_att_state is not state.prefill_att_state
    assert dummy.prefill_att_state.init_calls == 1
    assert state.prefill_att_state.init_calls == 0

    assert isinstance(dummy.v41_sparse_selection, tuple)
    assert len(dummy.v41_sparse_selection) == 2
    sel_indices, sel_lengths = dummy.v41_sparse_selection
    assert sel_indices.shape == (1, 1, 16)
    assert torch.equal(sel_indices, indices[:1])
    assert sel_lengths.tolist() == [3]
    assert dummy.candidate_block_indices.shape == (1, 8)
    assert torch.equal(dummy.candidate_block_indices, state.candidate_block_indices[:1])
    assert dummy.engram_embedding_row_ids.shape == (1, 2)
    assert torch.equal(dummy.engram_embedding_row_ids, state.engram_embedding_row_ids[:1])


@pytest.mark.parametrize(
    "selection,expected",
    [
        (None, None),
        ((None, None), (None, None)),
        ({"extra_indices": torch.arange(6, dtype=torch.int32), "empty": None}, "dict"),
    ],
)
def test_init_dummy_decoder_state_handles_none_and_dict_sparse_selection(selection, expected):
    state = _make_real_prefill_infer_state(selection)
    dummy = state.init_dummy_decoder_state()
    if expected == "dict":
        assert isinstance(dummy.v41_sparse_selection, dict)
        assert dummy.v41_sparse_selection["extra_indices"].tolist() == [0]
        assert dummy.v41_sparse_selection["empty"] is None
    else:
        assert dummy.v41_sparse_selection == expected


def test_dspark_fill_draft_kv_skips_zero_row_yoco_chunk_and_forwards_final_chunk():
    from lightllm.common.basemodel.batch_objs import ModelMtpOutputCollector
    from lightllm.server.router.model_infer.mtp_speculative.proposers.dspark import DSparkProposer

    forwarded = []
    draft_model = SimpleNamespace(forward=lambda inp: forwarded.append(inp))
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer.backend = SimpleNamespace(draft_models=[draft_model])

    # Intermediate YoCo-skipped chunk: 8192 input tokens, 0-row spec_hidden -> returns early without calling draft_model.
    skipped_input = SimpleNamespace(
        is_prefill=True,
        b_position_delta=None,
        b_req_idx=torch.tensor([1], dtype=torch.int32),
        input_ids=torch.arange(8192, dtype=torch.int64),
        mtp_draft_input_hiddens=None,
    )
    skipped_output = SimpleNamespace(
        mtp_collector=ModelMtpOutputCollector(spec_hidden=torch.empty((0, 32), dtype=torch.bfloat16))
    )
    proposer.fill_draft_model_kv_state(
        target_model_input=skipped_input,
        target_model_output=skipped_output,
        target_next_token_ids=torch.tensor([42], dtype=torch.int64),
    )
    assert forwarded == []

    # Final chunk (>4096 tokens): full spec_hidden rows match input_ids -> forwarded via shallow copy.
    final_hidden = torch.ones((4097, 32), dtype=torch.bfloat16)
    final_input = SimpleNamespace(
        is_prefill=True,
        b_position_delta=None,
        b_req_idx=torch.tensor([1], dtype=torch.int32),
        input_ids=torch.arange(4097, dtype=torch.int64),
        mtp_draft_input_hiddens=None,
    )
    final_output = SimpleNamespace(mtp_collector=ModelMtpOutputCollector(spec_hidden=final_hidden))
    proposer.fill_draft_model_kv_state(
        target_model_input=final_input,
        target_model_output=final_output,
        target_next_token_ids=torch.tensor([42], dtype=torch.int64),
    )
    assert len(forwarded) == 1
    assert forwarded[0] is not final_input
    assert forwarded[0].mtp_draft_input_hiddens is final_hidden
    assert final_input.mtp_draft_input_hiddens is None

    # Non-empty row mismatch still fails fast.
    bad_output = SimpleNamespace(
        mtp_collector=ModelMtpOutputCollector(spec_hidden=torch.ones((1, 32), dtype=torch.bfloat16))
    )
    with pytest.raises(AssertionError):
        proposer.fill_draft_model_kv_state(
            target_model_input=final_input,
            target_model_output=bad_output,
            target_next_token_ids=torch.tensor([42], dtype=torch.int64),
        )


def _make_tail_slice_state(b_q_lens, b_ready_lens, has_output_cpu, window=128, tail_token_num=None):
    class FakePrefillAttState:
        HOLD_SWA_SLOT = 999

        def __init__(self):
            self.init_calls = 0

        def init_state(self):
            self.init_calls += 1

    b_q = torch.tensor(b_q_lens, dtype=torch.int32)
    b_ready = torch.tensor(b_ready_lens, dtype=torch.int32)
    b_seq = b_ready + b_q
    cu_q = torch.zeros((len(b_q_lens) + 1,), dtype=torch.int32)
    cu_q[1:] = torch.cumsum(b_q, dim=0)
    total_q = int(cu_q[-1].item())

    pos_list = []
    batch_list = []
    req_list = []
    for idx, (r, q) in enumerate(zip(b_ready_lens, b_q_lens)):
        pos_list.append(torch.arange(r, r + q, dtype=torch.int32))
        batch_list.append(torch.full((q,), idx, dtype=torch.int32))
        req_list.append(torch.full((q,), idx + 1, dtype=torch.int32))
    positions = torch.cat(pos_list)
    tok_to_batch = torch.cat(batch_list)
    sparse_req = torch.cat(req_list)

    swa_indices = torch.full((total_q, window), -1, dtype=torch.int32)
    swa_lengths = torch.empty((total_q,), dtype=torch.int32)
    for row in range(total_q):
        p = int(positions[row].item())
        length = min(p + 1, window)
        swa_lengths[row] = length
        # Newest-to-oldest layout matching build_swa_indices.py
        swa_indices[row, :length] = torch.arange(p, p - length, -1, dtype=torch.int32)

    state = DeepseekV41InferStateInfo()
    state.is_prefill = True
    state.return_all_prompt_logics = False
    state.batch_size = len(b_q_lens)
    state.total_token_num = int(b_seq.sum().item())
    state.max_q_seq_len = max(b_q_lens)
    state.max_kv_seq_len = int(b_seq.max().item())
    state.max_cache_len = max(b_ready_lens)
    state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=99)
    state.att_state_manager = SimpleNamespace(
        get_state=lambda **_kw: SimpleNamespace(config=SimpleNamespace(window_size=window))
    )
    state.att_state_role = "main"
    state.first_logical_layer_id = 0
    state.prefill_att_state = FakePrefillAttState()
    state.b_req_idx = torch.arange(1, len(b_q_lens) + 1, dtype=torch.int32)
    state.b_seq_len = b_seq
    state.b_q_seq_len = b_q
    state.b_ready_cache_len = b_ready
    state.b_q_start_loc = cu_q[:-1]
    state.b1_cu_q_seq_len = cu_q
    state.input_ids = torch.arange(1000, 1000 + total_q, dtype=torch.int64)
    state.position_ids = positions
    state.mem_index = torch.arange(total_q, dtype=torch.int32)
    state.dsv4_sparse_req_idx = sparse_req
    state._dsv4_token_to_batch_idx = tok_to_batch
    state.position_cos_sliding = torch.ones((total_q, 4))
    state.position_sin_sliding = torch.zeros((total_q, 4))
    state.position_cos_compress = torch.ones((total_q, 4))
    state.position_sin_compress = torch.zeros((total_q, 4))
    state.dsv4_swa_write_slots = torch.arange(total_q, dtype=torch.int32)
    state.dsv4_swa_runtime_write_slots = torch.arange(2000, 2000 + total_q, dtype=torch.int32)
    state.dsv4_swa_indices = swa_indices
    state.dsv4_swa_lengths = swa_lengths
    state.dsv4_image_left = None
    state.dsv4_image_right = None
    state.v41_sparse_selection = (
        torch.arange(total_q * 4, dtype=torch.int32).view(total_q, 1, 4),
        torch.full((total_q,), 4, dtype=torch.int32),
    )
    state.candidate_block_indices = torch.arange(total_q * 2, dtype=torch.int32).view(total_q, 2)
    state.engram_embedding_row_ids = torch.arange(total_q * 2, dtype=torch.int64).view(total_q, 2)
    state.engram_prefetch = (torch.zeros((total_q, 4)), object())
    state.b_prefill_has_output_cpu = list(has_output_cpu)
    state.prefill_tail_token_num = tail_token_num
    state.yoco_decoder_tail_slice = True
    return state


def test_init_decoder_state_tail_slices_single_long_finishing_req():
    state = _make_tail_slice_state([512], [0], [True], window=128, tail_token_num=128)
    rows = state.init_decoder_state()
    assert rows == slice(-128, None)
    dec = state.decoder_state
    assert dec.input_ids.shape == (128,)
    assert dec.input_ids[0].item() == 1384
    assert dec.b_q_seq_len.tolist() == [128]
    assert dec.b_ready_cache_len.tolist() == [384]
    assert dec.max_q_seq_len == 128
    assert dec.dsv4_swa_lengths.tolist() == list(range(1, 129))
    assert dec.dsv4_swa_indices[0, 0].item() == 384
    assert dec.dsv4_swa_indices[0, 1].item() == -1
    assert dec.v41_sparse_selection[0].shape == (128, 1, 4)
    assert dec.v41_sparse_selection[1].shape == (128,)
    assert dec.engram_embedding_row_ids.shape == (128, 2)
    assert dec.engram_prefetch is None
    assert dec.prefill_att_state.init_calls == 1


def test_tail_slice_mixed_batch_end_to_end_post_collector_and_dspark(monkeypatch):
    from lightllm.server.router.model_infer.mtp_speculative.proposers.dspark import DSparkProposer

    # Req 0: intermediate chunk (400 tok, has_output=False) -> 0 decoder rows.
    # Req 1: finishing chunk (200 tok, has_output=True) -> last 128 decoder rows.
    state = _make_tail_slice_state([400, 200], [0, 0], [False, True], window=128, tail_token_num=128)
    rows = state.init_decoder_state()
    dec = state.decoder_state
    assert torch.equal(rows, torch.arange(472, 600, dtype=torch.int64))
    assert dec.b_q_seq_len.tolist() == [0, 128]
    assert dec.b_ready_cache_len.tolist() == [400, 72]
    assert dec.b_q_start_loc.tolist() == [0, 0]
    assert dec.decoder_active_req_indices.tolist() == [1]
    assert dec.decoder_active_cu_q_lens.tolist() == [0, 128]
    assert dec.dsv4_swa_lengths.tolist() == list(range(1, 129))
    assert dec.dsv4_swa_runtime_write_slots[0].item() == 2472

    # PostLayerInfer computes logits only for active Req 1 and scatters to index 1.
    from lightllm.common.basemodel.batch_objs import PostLayerOutput

    post = DeepseekV41PostLayerInfer.__new__(DeepseekV41PostLayerInfer)
    seen_cu_lens = []

    def fake_super_token_forward(self_post, emb, st, lw):
        seen_cu_lens.append(st.decoder_active_cu_q_lens.tolist())
        return PostLayerOutput(logits=torch.full((1, 16), 7.0))

    monkeypatch.setattr(
        "lightllm.models.llama.layer_infer.post_layer_infer.LlamaPostLayerInfer.token_forward",
        fake_super_token_forward,
    )
    post_out = post.token_forward((torch.zeros((128, 8)), torch.ones((128, 2))), state, SimpleNamespace())
    assert seen_cu_lens == [[0, 128]]
    assert post_out.logits.shape == (2, 16)
    assert torch.all(post_out.logits[0] == 0)
    assert torch.all(post_out.logits[1] == 7.0)

    # HiddenCollector slices encoder layer (layer 10, 600 rows) to 128 rows and keeps decoder layer (layer 25, 128 rows).
    collector = DeepseekV41LayerHiddenCollector.__new__(DeepseekV41LayerHiddenCollector)
    collector.layer_ids = frozenset({10, 25})
    collector.model = SimpleNamespace(
        config={"hidden_size": 16, "kv_source_layer_ids": [19, 20]},
        data_type=torch.bfloat16,
        pre_infer=SimpleNamespace(_tpsp_allgather=lambda input, infer_state: input),
    )
    dec.need_dp_prefill_balance = False
    collector.layer_hiddens = [
        torch.arange(600 * 16, dtype=torch.bfloat16).view(600, 16),
        torch.ones((128, 16), dtype=torch.bfloat16),
    ]
    mtp_out = collector.finish_output(state)
    assert mtp_out.spec_hidden.shape == (128, 32)
    assert torch.equal(mtp_out.spec_hidden[:, :16], torch.arange(472 * 16, 600 * 16, dtype=torch.bfloat16).view(128, 16))
    assert mtp_out.spec_hidden_prefill_ready_cache_len.tolist() == [400, 72]
    assert mtp_out.spec_hidden_prefill_input_ids.shape == (128,)
    assert mtp_out.spec_hidden_prefill_start_loc.tolist() == [0, 0]

    # unpad_prefill preserves tail fields cleanly.
    unpadded = mtp_out.unpad_prefill(origin_handle_token_num=600, origin_batch_size=2)
    assert unpadded.spec_hidden.shape == (128, 32)
    assert unpadded.spec_hidden_prefill_ready_cache_len.tolist() == [400, 72]

    # DSparkProposer remaps draft_input to the 128-row tail layout and forwards cleanly.
    forwarded = []
    draft_model = SimpleNamespace(config={"sliding_window": 128}, forward=lambda inp: forwarded.append(inp))
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer.backend = SimpleNamespace(draft_models=[draft_model])
    target_input = SimpleNamespace(
        is_prefill=True,
        b_position_delta=None,
        b_req_idx=state.b_req_idx,
        input_ids=state.input_ids,
        b_ready_cache_len=state.b_ready_cache_len,
        b_prefill_start_loc=state.b_q_start_loc,
        max_q_seq_len=400,
        max_kv_seq_len=400,
        max_cache_len=0,
        b_prefill_has_output_cpu=[False, True],
        mtp_draft_input_hiddens=None,
    )
    proposer.fill_draft_model_kv_state(
        target_model_input=target_input,
        target_model_output=SimpleNamespace(mtp_collector=unpadded),
        target_next_token_ids=torch.tensor([1, 2], dtype=torch.int64),
    )
    assert len(forwarded) == 1
    assert forwarded[0].input_ids.shape == (128,)
    assert forwarded[0].b_ready_cache_len.tolist() == [400, 72]
    assert forwarded[0].b_prefill_start_loc.tolist() == [0, 0]
    assert forwarded[0].max_q_seq_len == 128
    assert forwarded[0].max_cache_len == 400
    assert forwarded[0].mtp_draft_input_hiddens.shape == (128, 32)


def test_prepare_prefill_inputs_computes_prefill_tail_token_num_when_enabled(monkeypatch):
    import numpy as np
    from lightllm.server.router.model_infer.mode_backend import generic_pre_process

    def fake_req(req_idx, total_len, chunk_len, cur_kv_len=0):
        tokens = np.arange(chunk_len, dtype=np.int64)
        return SimpleNamespace(
            req_idx=req_idx,
            cur_kv_len=cur_kv_len,
            multimodal_params={"images": [], "audios": []},
            take_token_lookback=lambda: [],
            get_chuncked_input_token_ids=lambda: tokens,
            get_input_token_ids=lambda: tokens,
            get_cur_total_len=lambda: total_len,
        )

    fake_ctx = SimpleNamespace(backend=SimpleNamespace(model=SimpleNamespace(prefill_decoder_window=128)))
    monkeypatch.setattr(generic_pre_process, "g_infer_context", fake_ctx)
    orig_empty = torch.empty
    monkeypatch.setattr(
        generic_pre_process.torch,
        "empty",
        lambda *args, pin_memory=False, **kwargs: orig_empty(*args, **kwargs),
    )
    reqs = [fake_req(1, total_len=1000, chunk_len=400), fake_req(2, total_len=200, chunk_len=200)]

    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")
    mi_on, _ = generic_pre_process.prepare_prefill_inputs(reqs, is_chuncked_mode=True)
    assert mi_on.b_prefill_has_output_cpu == [False, True]
    assert mi_on.prefill_tail_token_num == 128

    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "0")
    mi_off, _ = generic_pre_process.prepare_prefill_inputs(reqs, is_chuncked_mode=True)
    assert mi_off.prefill_tail_token_num is None




