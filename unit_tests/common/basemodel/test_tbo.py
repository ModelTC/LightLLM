"""Exercise scheduling and layer completion without distributed workers."""

import copy
import inspect
import sys
from contextlib import nullcontext
from threading import get_ident
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel import TpPartBaseModel, basemodel_tbo_infer
from lightllm.common.basemodel.batch_objs import PostLayerOutput
from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe import fused_moe_weight
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl import deepgemm_impl
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    entry as ep_entry,
    fp4_mega,
    prefill_decode_overlap as ep_overlap,
    prefill_decode_sync as ep,
)
from lightllm.models.deepseek2.layer_infer import transformer_layer_infer as ds2
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer as v4
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.models.mixtral.layer_infer.transformer_layer_infer import MixtralTransformerLayerInfer
from lightllm.models.qwen3_moe.layer_infer import transformer_layer_infer as qwen3
from lightllm.models.qwen3_moe_mtp.layer_infer.transformer_layer_infer import Qwen3MOEMTPTransformerLayerInfer
from lightllm.models.qwen3_vl_moe.layer_infer.transformer_layer_infer import Qwen3VLMOETransformerLayerInfer
from lightllm.models.qwen3next.layer_infer.transformer_layer_infer import Qwen3NextTransformerLayerInfer


def _run_tbo(fn, states):
    runner = TpPartBaseModel.__new__(TpPartBaseModel)
    return runner._run_tbo_microbatches(fn=fn, infer_states=tuple(states))


@pytest.mark.parametrize("steps", [(0, 0), (0, 3), (3, 1), (2, 2)])
def test_scheduler_preserves_order_and_drains_uneven_forwards(steps):
    events = []

    caller = get_ident()

    def forward(state):
        batch = state.microbatch_index
        for _ in range(steps[batch]):
            events.append(batch)
            state.yield_microbatch()
            assert get_ident() == caller
        return batch

    states = [_state(i, False) for i in range(2)]
    assert _run_tbo(forward, states) == (0, 1)
    assert all(state.peer_greenlet is None for state in states)
    assert events == [batch for step in range(max(steps)) for batch in range(2) if step < steps[batch]]


def test_only_yield_microbatch_suspends_nested_calls():
    trace = []

    def dense(x):
        return x + 1

    def moe(x, state):
        trace.append(("dispatch", x))
        state.yield_microbatch()
        trace.append(("combine", x))
        state.yield_microbatch()
        return x * 2

    def forward(state):
        x = state.microbatch_index
        trace.append(("attention", x))
        hidden = dense(x)
        output = moe(hidden, state)
        return x + output

    single_state = _state(0, False)
    assert forward(single_state) == 2
    assert single_state.peer_greenlet is None
    trace.clear()
    states = [_state(i, False) for i in range(2)]
    assert _run_tbo(forward, states) == (2, 5)
    assert all(state.peer_greenlet is None for state in states)
    assert trace == [
        ("attention", 0),
        ("dispatch", 1),
        ("attention", 1),
        ("dispatch", 2),
        ("combine", 1),
        ("combine", 2),
    ]


def test_error_closes_both_forwards():
    closed = []

    def forward(state):
        try:
            state.yield_microbatch()
            raise RuntimeError("boom")
        finally:
            closed.append(state.microbatch_index)

    states = [_state(i, False) for i in range(2)]
    with pytest.raises(RuntimeError, match="boom"):
        _run_tbo(forward, states)
    assert closed == [0, 1]
    assert all(state.peer_greenlet is None for state in states)


def _state(index, prefill):
    state = InferStateInfo()
    state.microbatch_index = index
    state.is_prefill = prefill
    state.input_ids = torch.full((index + 1, 4), float(index + 1))
    state.hidden_collector = NoopHiddenCollector()
    return state


def _model(layers, weights):
    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.pre_post_weight = model.prefill_graph = None
    model.pre_infer = SimpleNamespace(
        context_forward=lambda ids, *_: ids.clone(),
        token_forward=lambda ids, *_: ids.clone(),
        _tpsp_sp_split=lambda input, infer_state: input,
    )
    model.layers_num = len(layers)
    model.layers_infer = layers
    model.trans_layers_weight = weights
    model.post_infer = SimpleNamespace(
        _tpsp_allgather=lambda input, infer_state: input,
        token_forward=lambda hidden, *_: PostLayerOutput(hidden),
    )
    return model


def test_prefill_error_closes_suspended_peer_before_leaving_cache(monkeypatch):
    events = []
    monkeypatch.setattr(basemodel_tbo_infer.g_cache_manager, "cache_env_in", lambda: events.append("enter"))
    monkeypatch.setattr(basemodel_tbo_infer.g_cache_manager, "cache_env_out", lambda: events.append("exit"))

    def fail(hidden, state, weight):
        if state.microbatch_index:
            raise ValueError("dispatch failed")
        try:
            state.yield_microbatch()
        finally:
            events.append("release")

    model = _model([SimpleNamespace(context_forward=fail)], [None])
    states = (_state(0, True), _state(1, True))
    with pytest.raises(ValueError, match="dispatch failed"):
        model._prefill_forward(states)
    assert events == ["enter", "release", "exit"]
    assert all(state.peer_greenlet is None for state in states)


def test_tbo_prefill_leaves_cache_before_post_infer(monkeypatch):
    events = []
    monkeypatch.setattr(basemodel_tbo_infer.g_cache_manager, "cache_env_in", lambda: events.append("enter"))
    monkeypatch.setattr(basemodel_tbo_infer.g_cache_manager, "cache_env_out", lambda: events.append("exit"))
    layer = SimpleNamespace(
        context_forward=lambda hidden, state, weight: events.append(f"layer{state.microbatch_index}") or hidden
    )
    model = _model([layer], [None])
    model.pre_infer = SimpleNamespace(
        context_forward=lambda ids, state, *_: events.append(f"pre{state.microbatch_index}") or ids.clone(),
        _tpsp_sp_split=lambda input, infer_state: input,
    )
    model.post_infer = SimpleNamespace(
        _tpsp_allgather=lambda input, infer_state: input,
        token_forward=lambda hidden, state, *_: events.append(f"post{state.microbatch_index}")
        or PostLayerOutput(hidden),
    )
    states = (_state(0, True), _state(1, True))
    model._prefill_forward(states)
    assert events == ["pre0", "pre1", "enter", "layer0", "layer1", "exit", "post0", "post1"]


def test_direct_run_prefill_and_decode_disable_grad():
    seen = []
    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.args = SimpleNamespace(enable_prefill_decode_mixed=False, enable_tpsp_mix_mode=False)
    model.prefill_graph = None
    model.graph = None
    model.tp_world_size_ = 1
    model._align_decode_batch_size = lambda batch_size: batch_size
    model._create_padded_prefill_model_input = lambda model_input, new_handle_token_num: model_input
    model._create_padded_decode_model_input = lambda model_input, new_batch_size: model_input
    model._create_inferstate = lambda model_input, microbatch_index=0, graph_mode=GraphMode.EAGER: _state(
        microbatch_index, model_input.is_prefill
    )
    model.attention_backend_manager = SimpleNamespace(create_att_metadata=lambda states: tuple({} for _ in states))
    model._create_unpad_prefill_model_output = lambda padded_model_output, **_: padded_model_output
    model._create_unpad_decode_model_output = lambda model_output, **_: model_output

    def record_forward(infer_states):
        seen.append((infer_states[0].is_prefill, torch.is_grad_enabled()))
        return (SimpleNamespace(logits=torch.zeros((1, 1)), mtp_collector=SimpleNamespace()),)

    model._prefill_forward = record_forward
    model._decode_forward = record_forward
    prefill_input = SimpleNamespace(is_prefill=True, batch_size=1, input_ids=torch.zeros((1,), dtype=torch.int64))
    decode_input = SimpleNamespace(
        is_prefill=False, batch_size=1, input_ids=torch.zeros((1,), dtype=torch.int64), max_kv_seq_len=2
    )
    with torch.enable_grad():
        model._run_prefill([prefill_input])
        model._run_decode([decode_input])
    assert seen == [(True, False), (False, False)]


def _mock_experts(monkeypatch, events, prefill, is_v4):
    # Simulate the Hopper backend even when this test runs without a CUDA device.
    monkeypatch.setattr(fp4_mega, "is_sm100_gpu", lambda: False)
    impl = deepgemm_impl.FuseMoeDeepGEMM.__new__(deepgemm_impl.FuseMoeDeepGEMM)
    impl.n_routed_experts = 4
    impl.total_expert_num_contain_redundancy = 8
    impl.quant_method = SimpleNamespace(method_name="fp8w8a8-b128-deepgemm", block_size=128)
    experts = fused_moe_weight.FusedMoeWeight.__new__(fused_moe_weight.FusedMoeWeight)
    experts.fuse_moe_impl = impl
    experts.enable_ep_moe = True
    experts.w13 = experts.w2 = SimpleNamespace(weight=torch.ones(4, 4, 4), weight_scale=None)
    experts.e_score_correction_bias = experts.per_expert_scale = None
    experts.scoring_func, experts.layer_num_, experts.quant_method = "softmax", 0, impl.quant_method
    impl._select_experts = lambda **kwargs: _routes(kwargs["input_tensor"])
    impl._prepare_expert_execution = lambda topk_weights, topk_ids, **_: (topk_weights, topk_ids + 1)
    captured = []
    monkeypatch.setattr(fused_moe_weight, "get_moe_capture_callback", lambda *_: captured.append)
    monkeypatch.setattr(ep_overlap, "per_token_group_quant_fp8", lambda x, *args, **kw: (x, None))
    monkeypatch.setattr(ep_overlap, "get_mk_alignment_for_contiguous_layout", lambda: 128)
    monkeypatch.setattr(ep_overlap, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", lambda: 128)
    monkeypatch.setattr(ep_overlap, "get_deepep_num_max_dispatch_tokens_per_rank_decode", lambda: 16)
    monkeypatch.setattr(ep_overlap, "use_full_deepgemm_sms", lambda *args, **kw: nullcontext())
    captures = iter(range(8))
    monkeypatch.setitem(
        sys.modules, "deep_ep", SimpleNamespace(ElasticBuffer=SimpleNamespace(capture=captures.__next__))
    )

    def dispatch(x, **kw):
        batch = len(x[0]) - 1
        assert torch.all(kw["topk_idx"] == 1) and torch.all(captured[-1] == 0)
        assert kw["do_cpu_sync"] == prefill and kw.get("do_zero_padding", False) != prefill
        assert kw["async_with_compute_stream"] and kw["allocate_on_comm_stream"] == prefill
        assert kw["num_experts"] == 8
        if prefill:
            assert kw["previous_event"] % 4 == batch
        else:
            assert kw.get("previous_event") is None
        events.append(f"dispatch{batch}")
        handle = SimpleNamespace(
            expert_alignment=128,
            num_recv_tokens_per_expert_list=[len(x[0])],
            psum_num_recv_tokens_per_scaleup_rank=[len(x[0])],
            psum_num_recv_tokens_per_expert=None,
            topk_idx=None,
            num_unaligned_recv_tokens_per_expert=None,
            recv_src_metadata=None,
            dst_buffer_slot_idx=None,
            token_metadata_at_forward=None,
            channel_linked_list=None,
        )
        event = SimpleNamespace(current_stream_wait=lambda: events.append(f"ready{batch}"))
        return x, None, kw["topk_weights"], handle, event

    def gemm(**kw):
        x, _ = kw["recv_x"]
        batch = len(x) - 1
        assert events[-1] == f"ready{batch}"
        assert kw["hidden_dtype" if prefill else "dtype"] == x.dtype
        if not prefill:
            assert kw["expected_m"] == len(x)
        assert kw["alpha"] == (1.0 if is_v4 else None)
        assert kw["limit"] == (7.0 if is_v4 else None)
        assert kw["clamp_up_add_one"] != is_v4
        events.append(f"gemm{batch}")
        return x * 2

    def combine(x, handle, **kw):
        batch = len(x) - 1
        assert kw["async_with_compute_stream"] and kw["allocate_on_comm_stream"] == prefill
        if prefill:
            assert kw["previous_event"] % 4 == batch + 2
        else:
            assert kw.get("previous_event") is None
        events.append(f"combine{batch}")
        result = torch.full_like(x, torch.nan)

        def wait():
            events.append(f"done{batch}")
            result.copy_(x)

        return result, None, SimpleNamespace(current_stream_wait=wait)

    buffer = SimpleNamespace(dispatch=dispatch, combine=combine, num_ranks=4)
    monkeypatch.setattr(ep_entry.dist_group_manager, "ep_buffer", buffer, raising=False)
    monkeypatch.setattr(ep_overlap, "decode_masked_group_gemm", gemm)
    monkeypatch.setattr(ep_overlap, "chunked_expanded_moe_forward", gemm)
    monkeypatch.setattr(ep_overlap, "ep_reduce_decode_output", lambda **kw: (kw["expert_output"], None))
    return experts


def _routes(x):
    return torch.ones(len(x), 1), torch.zeros(len(x), 1, dtype=torch.int32)


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("is_v4", [False, True])
def test_deepep_schedule_waits_before_collecting_and_crosses_layer_boundary(monkeypatch, prefill, is_v4):
    events = []
    experts = _mock_experts(monkeypatch, events, prefill, is_v4)
    weight = SimpleNamespace(
        experts=experts, moe_gate=SimpleNamespace(mm=lambda x: x, data_type_=torch.float32), num_fused_shared_experts=0
    )

    def attention(x, state, _):
        events.append(f"attn{state.microbatch_index}")
        return x

    def shared(x, *_):
        events.append(f"shared{len(x) - 1}")
        return x * 3

    if is_v4:
        layer = v4.DeepseekV4TransformerLayerInfer.__new__(v4.DeepseekV4TransformerLayerInfer)
        layer.enable_ep_moe = True
        layer.swiglu_limit = 7.0
        layer._tpsp_allgather = lambda input, infer_state: input
        layer._select_experts = lambda x, *_: _routes(x)
        layer._ffn_shared_expert = shared
        layer._hc_attn_in = lambda x, _: (x, x, None, None) if torch.is_tensor(x) else x
        layer._hc_ffn_in = lambda x, residual, *args: (x, residual, None, None)
        monkeypatch.setattr(v4, "hc_post", lambda x, residual, *_: x + residual)
        layer.hc_mult = 4
        layer.is_last_layer = False
        last = copy.copy(layer)
        last.is_last_layer = True
    else:
        monkeypatch.setattr(LlamaTransformerLayerInfer, "_ffn_tp", lambda self, input, *_, **__: shared(input))
        layer = ds2.Deepseek2TransformerLayerInfer.__new__(ds2.Deepseek2TransformerLayerInfer)
        layer.n_shared_experts = layer.num_experts_per_tok = layer.n_group = layer.topk_group = 1
        layer.norm_topk_prob = True
        layer._att_norm = layer._ffn_norm = lambda x, *_: x
        layer.is_moe = True
        monkeypatch.setattr(ds2, "get_env_start_args", lambda: SimpleNamespace(enable_ep_moe=True))
        layer._bind_ffn()
        last = layer
    for item in (layer, last):
        item.embed_dim_ = 4
        item.context_attention_forward = item.token_attention_forward = attention

    states = [_state(i, prefill) for i in range(2)]

    def collect(layer_index, hidden):
        x = hidden[0] if isinstance(hidden, tuple) else hidden
        assert torch.isfinite(x).all()
        events.append(f"collect{len(x) - 1}")

    for state in states:
        state.hidden_collector.add = collect
    model = _model([layer, last], [weight, weight])
    forward = model._prefill_forward if prefill else model._decode_forward
    outputs = forward(tuple(states))
    for state, output in zip(states, outputs):
        torch.testing.assert_close(output.logits, state.input_ids * (26 if is_v4 else 144))

    if not prefill:
        layer_order = "attn0 shared0 dispatch0 attn1 shared1 dispatch1 ready0 gemm0 combine0 ready1 gemm1 combine1"
    else:
        layer_order = "attn0 attn1 dispatch0 shared0 ready0 gemm0 dispatch1 shared1 ready1 gemm1 combine0 combine1"
    order = layer_order.split()
    switch = order.index("attn1")
    finish0 = ["done0", "collect0"]
    finish1 = ["done1", "collect1"]
    # The second combine remains in flight through the first batch's next attention.
    assert events == [
        *order,
        *finish0,
        *order[:switch],
        *finish1,
        *order[switch:],
        *finish0,
        *finish1,
    ]


@pytest.mark.parametrize("cls", [ds2.Deepseek2TransformerLayerInfer, qwen3.Qwen3MOETransformerLayerInfer])
@pytest.mark.parametrize("is_moe", [False, True])
def test_two_batch_forward_preserves_tp_and_dense_ffn(monkeypatch, cls, is_moe):
    layer = cls.__new__(cls)
    layer.is_moe = is_moe
    layer.embed_dim_, layer.num_experts_per_tok, layer.norm_topk_prob = 4, 1, True
    if cls is ds2.Deepseek2TransformerLayerInfer:
        layer.n_shared_experts = layer.n_group = layer.topk_group = 1
    layer._tpsp_allgather = lambda input, infer_state: input + 1
    layer._tpsp_reduce = lambda input, infer_state: input + 7
    monkeypatch.setattr(LlamaTransformerLayerInfer, "_ffn_tp", lambda self, input, infer_state, layer_weight: input * 3)
    module = ds2 if cls is ds2.Deepseek2TransformerLayerInfer else qwen3
    monkeypatch.setattr(module, "get_env_start_args", lambda: SimpleNamespace(enable_ep_moe=False))
    layer._bind_ffn()

    # TP can overwrite its input. The shared expert needs the original gathered tensor.
    weight = SimpleNamespace(
        moe_gate=SimpleNamespace(mm=lambda x: x, data_type_=torch.float32),
        experts=SimpleNamespace(enable_ep_moe=False, experts=lambda x, **kwargs: x.mul_(2)),
        num_fused_shared_experts=0,
    )
    states = [_state(i, False) for i in range(2)]
    outputs = _run_tbo(lambda state: layer._ffn(state.input_ids, state, weight), states)
    for output, state in zip(outputs, states):
        gathered = state.input_ids + 1
        expected = gathered * 2 if is_moe else gathered * 3
        if is_moe and cls is ds2.Deepseek2TransformerLayerInfer:
            expected += gathered * 3
        torch.testing.assert_close(output, expected + 7)


@pytest.mark.parametrize("cls", [MixtralTransformerLayerInfer, Qwen3NextTransformerLayerInfer])
def test_routed_output_is_ready_before_ffn_postprocessing(monkeypatch, cls):
    events = []
    experts = _mock_experts(monkeypatch, events, False, False)
    weight = SimpleNamespace(experts=experts, moe_gate=SimpleNamespace(mm=lambda x: x))
    layer = cls.__new__(cls)
    layer.embed_dim_, layer.num_experts_per_tok = 4, 1
    if cls is MixtralTransformerLayerInfer:
        layer._tpsp_allgather = lambda input, infer_state: input
        layer.renormalize = True
        scale = 2
    else:
        layer._ffn = layer._ffn_ep_impl
        layer.norm_topk_prob = True
        layer._compute_shared_expert = lambda x, *_: x * 3
        scale = 5
    states = [_state(i, False) for i in range(2)]
    results = _run_tbo(lambda state: layer._ffn(state.input_ids, state, weight), states)
    for result, state in zip(results, states):
        torch.testing.assert_close(result, state.input_ids * scale)
    assert events[-2:] == ["done0", "done1"]


def test_single_microbatch_runs_inline_without_greenlet(monkeypatch):
    monkeypatch.setitem(sys.modules, "greenlet", None)
    layer = SimpleNamespace(token_forward=lambda hidden, state, weight: hidden + 1)
    model = _model([layer], [None])
    single_state = _state(0, False)
    (out,) = model._decode_forward((single_state,))
    torch.testing.assert_close(out.logits, single_state.input_ids + 1)

    pair = (_state(0, False), _state(1, False))
    with pytest.raises(ModuleNotFoundError, match="greenlet"):
        model._decode_forward(pair)
    assert all(state.peer_greenlet is None for state in pair)


def test_unrelated_outer_greenlet_does_not_activate_tbo():
    greenlet = pytest.importorskip("greenlet")
    observed = []

    def token_forward(hidden, state, weight):
        observed.append((state.is_microbatch_overlap, state.peer_greenlet is None))
        state.yield_microbatch()
        return hidden + 1

    model = _model([SimpleNamespace(token_forward=token_forward)], [None])

    def outer():
        state = _state(0, False)
        observed.append((state.is_microbatch_overlap, state.peer_greenlet is None))
        state.yield_microbatch()
        (output,) = model._decode_forward((state,))
        return output.logits

    result = greenlet.greenlet(outer).switch()
    torch.testing.assert_close(result, torch.full((1, 4), 2.0))
    assert observed == [(False, True), (False, True)]


def test_first_runner_error_before_peer_starts_skips_unstarted_peer():
    events = []

    def forward(state):
        batch = state.microbatch_index
        events.append(("start", batch))
        try:
            if batch == 0:
                raise RuntimeError("early failure")
            return batch
        finally:
            events.append(("finally", batch))

    states = [_state(i, False) for i in range(2)]
    with pytest.raises(RuntimeError, match="early failure"):
        _run_tbo(forward, states)
    assert events == [("start", 0), ("finally", 0)]
    assert all(state.peer_greenlet is None for state in states)


@pytest.mark.parametrize("draft", [False, True])
def test_qwen_moe_subclass_finishes_its_own_forward_after_combine(draft):
    cls = Qwen3MOEMTPTransformerLayerInfer if draft else Qwen3VLMOETransformerLayerInfer
    layer = cls.__new__(cls)
    layer.embed_dim_ = 4
    layer._ffn_norm = lambda x, *_: x

    def ffn(x, state, _):
        state.yield_microbatch()
        return x * 2

    layer._ffn = ffn
    if not draft:
        layer._att_norm = lambda x, *_: x
        layer._get_qkv = lambda x, *_: (x, None)
        layer._post_cache_kv = lambda *_: None
        layer._context_attention_wrapper_run = layer._get_o = lambda x, *_: x
        layer.layer_num_ = 0
        layer._tpsp_allgather = layer._tpsp_sp_split = lambda input, infer_state: input
        layer._apply_deepstack_features_wrapper_run = lambda input_embeddings, **_: input_embeddings.add_(1)
    states = [_state(i, True) for i in range(2)]
    outputs = _model([layer], [None])._prefill_forward(tuple(states))
    for output, state in zip(outputs, states):
        expected = state.input_ids * 3 if draft else state.input_ids * 6 + 1
        torch.testing.assert_close(output.logits, expected)


def test_mega_moe_bypasses_split_dispatch_and_returns_a_tensor(monkeypatch):
    layer = qwen3.Qwen3MOETransformerLayerInfer.__new__(qwen3.Qwen3MOETransformerLayerInfer)
    layer.embed_dim_, layer.num_experts_per_tok, layer.norm_topk_prob = 4, 1, True
    layer.is_moe = True
    monkeypatch.setattr(qwen3, "get_env_start_args", lambda: SimpleNamespace(enable_ep_moe=True))
    layer._bind_ffn()
    layer._att_norm = layer._ffn_norm = lambda x, *_: x
    layer.token_attention_forward = lambda x, *_: x
    events = []
    experts = _mock_experts(monkeypatch, events, False, False)
    weight = SimpleNamespace(moe_gate=SimpleNamespace(mm=lambda x: x, data_type_=torch.float32), experts=experts)
    model = _model([layer], [weight])
    states = [_state(i, False) for i in range(2)]
    monkeypatch.setattr(ep_entry, "use_sm100_mega_moe", lambda _: True)
    monkeypatch.setattr(ep_entry, "mega_moe_impl", lambda x, *_: events.append(len(x)) or x * 2)
    results = model._decode_forward(tuple(states))
    assert events == [1, 2]
    for result, state in zip(results, states):
        torch.testing.assert_close(result.logits, state.input_ids * 6)
    torch.testing.assert_close(model._decode_forward((states[0],))[0].logits, results[0].logits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires a GPU")
def test_decode_graph_replays_two_suspended_forwards_with_independent_outputs():
    comm = torch.cuda.Stream()

    def forward(hidden, state, weight):
        compute = torch.cuda.current_stream()
        comm.wait_stream(compute)
        with torch.cuda.stream(comm):
            received = hidden * 2
        state.yield_microbatch()
        compute.wait_stream(comm)
        return hidden + received

    layer = SimpleNamespace(token_forward=forward)
    model = _model([layer, layer], [None, None])
    states = [_state(i, False) for i in range(2)]
    for state in states:
        state.input_ids = torch.ones(2, 4, device="cuda")
        state.graph_mode = GraphMode.CAPTURE
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = model._decode_forward(tuple(states))
    assert all(state.peer_greenlet is None for state in states)
    assert outputs[0].logits.data_ptr() != outputs[1].logits.data_ptr()
    for step in (1, 2):
        for index, state in enumerate(states):
            state.input_ids.fill_(step + index)
        graph.replay()
        for state, output in zip(states, outputs):
            torch.testing.assert_close(output.logits, state.input_ids * 9)
    graph.reset()


def test_single_batch_decode_uses_logical_expert_count_for_expected_m(monkeypatch, runtime_start_args):
    hidden = torch.ones(2, 4)
    topk_weights = torch.ones(2, 1)
    topk_idx = torch.zeros(2, 1, dtype=torch.int64)
    seen_expected_m = []

    monkeypatch.setattr(ep, "per_token_group_quant_fp8", lambda x, *args, **kw: (x, x))
    monkeypatch.setattr(ep, "get_mk_alignment_for_contiguous_layout", lambda: 128)
    monkeypatch.setattr(ep, "get_deepep_num_max_dispatch_tokens_per_rank_decode", lambda: 16)
    monkeypatch.setattr(ep, "get_ep_num_sms", lambda overlap_with_compute: 8)
    monkeypatch.setattr(ep, "use_full_deepgemm_sms", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(ep, "ep_reduce_decode_output", lambda **kw: (kw["expert_output"], None))

    def dispatch(x, **kw):
        assert kw["num_experts"] == 8
        handle = SimpleNamespace(
            psum_num_recv_tokens_per_expert=None,
            expert_alignment=128,
            recv_src_metadata=None,
            psum_num_recv_tokens_per_scaleup_rank=[2],
        )
        return x, None, kw["topk_weights"], handle, None

    def gemm(**kw):
        seen_expected_m.append(kw["expected_m"])
        return hidden

    monkeypatch.setattr(ep, "decode_masked_group_gemm", gemm)
    buffer = SimpleNamespace(dispatch=dispatch, combine=lambda x, *a, **kw: (x, None, None), num_ranks=4)
    ep.fused_experts_impl(
        hidden,
        torch.ones(8, 8, 4),
        torch.ones(8, 4, 4),
        topk_weights,
        topk_idx,
        num_experts=8,
        origin_num_routed_experts=4,
        buffer=buffer,
        is_prefill=False,
        use_fp8_w8a8=True,
        use_fp8_all2all=True,
    )
    # cdiv(2 tokens * 4 ranks * topk 1, 4 logical experts) == 2 (not 1 using 8 redundant slots).
    assert seen_expected_m == [2]


def test_fused_experts_impl_exposes_explicit_signature():
    assert not hasattr(fused_moe_weight.FusedMoeWeight, "forward")
    for fn in (ep.fused_experts_impl, ep_overlap.fused_experts_overlap_impl):
        impl_params = inspect.signature(fn).parameters
        assert "hidden_states" in impl_params and "origin_num_routed_experts" in impl_params
        assert all(
            param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for param in impl_params.values()
        )
    assert "yield_microbatch_fn" not in inspect.signature(ep.fused_experts_impl).parameters
    assert "yield_microbatch_fn" in inspect.signature(ep_overlap.fused_experts_overlap_impl).parameters


@pytest.mark.parametrize("prefill", [False, True])
def test_single_batch_moe_skips_overlap_and_greenlet(monkeypatch, prefill):
    monkeypatch.setitem(sys.modules, "greenlet", None)
    seen_full_sms = []
    monkeypatch.setattr(ep, "per_token_group_quant_fp8", lambda x, *args, **kw: (x, x))
    monkeypatch.setattr(ep, "get_mk_alignment_for_contiguous_layout", lambda: 128)
    monkeypatch.setattr(ep, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", lambda: 16)
    monkeypatch.setattr(ep, "get_deepep_num_max_dispatch_tokens_per_rank_decode", lambda: 16)
    monkeypatch.setattr(ep, "get_ep_num_sms", lambda overlap_with_compute: 8)
    monkeypatch.setattr(
        ep,
        "use_full_deepgemm_sms",
        lambda device, enabled=True: seen_full_sms.append(enabled) or nullcontext(),
    )
    monkeypatch.setattr(ep, "ep_reduce_decode_output", lambda **kw: (kw["expert_output"], None))
    monkeypatch.setattr(ep, "decode_masked_group_gemm", lambda **kw: kw["recv_x"][0])
    monkeypatch.setattr(ep, "chunked_expanded_moe_forward", lambda **kw: kw["recv_x"][0])

    seen_async = []

    def dispatch(x, **kw):
        seen_async.append(kw["async_with_compute_stream"])
        handle = SimpleNamespace(
            num_recv_tokens_per_expert_list=[len(x[0])],
            num_unaligned_recv_tokens_per_expert=None,
            recv_src_metadata=None,
            psum_num_recv_tokens_per_expert=None,
            psum_num_recv_tokens_per_scaleup_rank=[len(x[0])],
            expert_alignment=128,
        )
        return x, None, kw["topk_weights"], handle, None

    def combine(x, *args, **kw):
        seen_async.append(kw["async_with_compute_stream"])
        return x, None, None

    buffer = SimpleNamespace(dispatch=dispatch, combine=combine, num_ranks=4)
    hidden = torch.ones(2, 4)
    out = ep.fused_experts_impl(
        hidden,
        torch.ones(8, 8, 4),
        torch.ones(8, 4, 4),
        torch.ones(2, 1),
        torch.zeros(2, 1, dtype=torch.int64),
        num_experts=8,
        buffer=buffer,
        is_prefill=prefill,
        use_fp8_w8a8=True,
        use_fp8_all2all=True,
    )
    assert torch.equal(out, hidden)
    assert seen_async == [False, False]
    assert seen_full_sms == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires a GPU")
def test_cuda_graph_capture_decode_and_replay_two_microbatches(monkeypatch):
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    monkeypatch.setattr(
        "lightllm.common.basemodel.cuda_graph.get_env_start_args",
        lambda: SimpleNamespace(enable_torch_memory_saver=False, enable_tpsp_mix_mode=False),
    )
    comm = torch.cuda.Stream()

    def forward(hidden, state, weight):
        compute = torch.cuda.current_stream()
        comm.wait_stream(compute)
        with torch.cuda.stream(comm):
            received = hidden * 2
        state.yield_microbatch()
        compute.wait_stream(comm)
        return hidden + received

    layer = SimpleNamespace(token_forward=forward)
    model = _model([layer, layer], [None, None])
    captured_states = tuple(_state(i, False) for i in range(2))
    for i, state in enumerate(captured_states):
        state.input_ids = torch.full((2, 4), float(i + 1), device="cuda")
        state.graph_mode = GraphMode.CAPTURE

    cuda_graph = CudaGraph(
        batch_step_size_before_split=1,
        split_batch_size=4,
        batch_step_size_after_split=1,
        max_batch_size=4,
        max_len_in_batch=16,
    )
    captured = cuda_graph.capture_decode(model._decode_forward, captured_states)
    assert all(state.peer_greenlet is None for state in captured_states)
    assert captured[0].logits.data_ptr() != captured[1].logits.data_ptr()
    for state, output in zip(captured_states, captured):
        torch.testing.assert_close(output.logits, state.input_ids * 9)

    for step in (3, 7):
        replay_states = tuple(_state(i, False) for i in range(2))
        for i, state in enumerate(replay_states):
            state.input_ids = torch.full((2, 4), float(step + i), device="cuda")
            state.graph_mode = GraphMode.REPLAY
        replayed = cuda_graph.replay(replay_states)
        for state, output in zip(replay_states, replayed):
            torch.testing.assert_close(output.logits, state.input_ids * 9)
    cuda_graph.graph[2][0].reset()
