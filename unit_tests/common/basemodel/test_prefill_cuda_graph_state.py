import gc
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

import lightllm.common.basemodel.hidden_collector as hidden_collector_module
from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.basemodel import prefill_cuda_graph as prefill_graph_mod
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.prefill_cuda_graph import (
    BreakableCudaGraph,
    PrefillCudaGraph,
    _CapturedPrefillGraph,
    eager_on_prefill_graph,
)
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor


class _GraphInferState:
    def __init__(self, hidden_collector):
        self.hidden_collector = hidden_collector
        self.input_ids = torch.empty(4, dtype=torch.int64)
        self.copied_from = None

    def copy_for_prefill_cuda_graph(self, new_infer_state):
        self.copied_from = new_infer_state


class _FakeBreakableGraph:
    def __init__(self):
        self.replayed_with = None

    def replay(self, infer_state):
        self.replayed_with = infer_state


class _IdentityPreInfer:
    @staticmethod
    def _tpsp_allgather(input, infer_state):
        del infer_state
        return input


def _create_layer_collector(monkeypatch):
    monkeypatch.setattr(
        hidden_collector_module,
        "get_env_start_args",
        lambda: SimpleNamespace(mtp_draft_model_dir=["/models/draft"]),
    )
    monkeypatch.setattr(
        hidden_collector_module.PretrainedConfig,
        "get_config_dict",
        lambda _: ({"target_layer_ids": [0]}, {}),
    )
    model = SimpleNamespace(layers_num=2, pre_infer=_IdentityPreInfer())
    return LayerHiddenCollector(model=model)


def _patch_fake_cuda_graph(monkeypatch, events):
    depth = [0]

    class FakeCUDAGraph:
        def __init__(self):
            self.index = sum(1 for event in events if event[0] == "new_graph")
            events.append(("new_graph", self.index))

        def replay(self):
            events.append(("replay_graph", self.index))

    @contextmanager
    def fake_graph_ctx(graph_obj, pool=None):
        depth[0] += 1
        events.append(("enter", graph_obj.index, pool))
        try:
            yield
        finally:
            depth[0] -= 1
            events.append(("exit", graph_obj.index))

    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeCUDAGraph)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: depth[0] > 0)
    monkeypatch.setattr(prefill_graph_mod, "tensor_to_no_ref_tensor", lambda tensor: tensor)


def test_replay_restores_captured_hidden_state_into_request_collector(monkeypatch):
    graph_collector = _create_layer_collector(monkeypatch)
    graph_collector.add(layer_index=0, hidden=torch.randn(2, 3))
    request_collector = graph_collector.new_instance()
    graph_infer_state = _GraphInferState(hidden_collector=graph_collector)
    request_infer_state = SimpleNamespace(
        input_ids=torch.empty(4, dtype=torch.int64),
        hidden_collector=request_collector,
    )
    graph_output = torch.randn(2, 3)
    graph = _FakeBreakableGraph()
    prefill_graph = PrefillCudaGraph.__new__(PrefillCudaGraph)
    prefill_graph.graph = {
        4: _CapturedPrefillGraph(
            graph=graph,
            infer_state=graph_infer_state,
            input_tensors=[],
            output_tensors=[graph_output],
            hidden_collector=graph_collector,
        )
    }

    outputs = prefill_graph._replay(input_tensors=[], infer_state=request_infer_state)

    assert len(outputs) == 1
    assert outputs[0] is graph_output
    assert request_infer_state.hidden_collector is request_collector
    assert request_collector.layer_hiddens is not graph_collector.layer_hiddens
    assert request_collector.layer_hiddens[0] is graph_collector.layer_hiddens[0]
    assert graph_infer_state.copied_from is request_infer_state
    assert graph.replayed_with is request_infer_state


def test_first_replay_replaces_capture_collector_with_runtime_instance(monkeypatch):
    graph_collector = _create_layer_collector(monkeypatch)
    graph_collector.add(layer_index=0, hidden=torch.randn(2, 3))
    graph_infer_state = _GraphInferState(hidden_collector=graph_collector)
    graph_output = torch.randn(2, 3)
    graph = _FakeBreakableGraph()
    prefill_graph = PrefillCudaGraph.__new__(PrefillCudaGraph)
    prefill_graph.graph = {
        4: _CapturedPrefillGraph(
            graph=graph,
            infer_state=graph_infer_state,
            input_tensors=[],
            output_tensors=[graph_output],
            hidden_collector=graph_collector,
        )
    }

    prefill_graph._replay(input_tensors=[], infer_state=graph_infer_state)

    assert graph_infer_state.hidden_collector is not graph_collector
    assert graph_infer_state.hidden_collector.layer_hiddens[0] is graph_collector.layer_hiddens[0]


def test_eager_on_prefill_graph_bypasses_outside_capture_scope(monkeypatch):
    # Even during decode CUDA graph capture, calls outside BreakableCudaGraph run directly.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    seen = []

    @eager_on_prefill_graph
    def op(q: torch.Tensor, infer_state: SimpleNamespace, dst: torch.Tensor) -> None:
        seen.append((infer_state, dst.data_ptr()))
        dst.copy_(q + 1.0)

    @eager_on_prefill_graph
    def inplace_op(x: torch.Tensor, infer_state: SimpleNamespace) -> None:
        seen.append((infer_state, None))
        x.mul_(2.0)

    x = torch.arange(6, dtype=torch.float32).view(2, 3)
    dst = torch.empty_like(x)
    sentinel_state = SimpleNamespace()
    assert op(x, sentinel_state, dst) is None
    assert torch.equal(dst, x + 1.0)
    assert op(q=x, infer_state=sentinel_state, dst=dst) is None
    inplace_op(x, sentinel_state)
    assert torch.equal(x, torch.arange(6, dtype=torch.float32).view(2, 3) * 2.0)
    assert seen == [(sentinel_state, dst.data_ptr()), (sentinel_state, dst.data_ptr()), (sentinel_state, None)]


def test_eager_on_prefill_graph_capture_and_replay_modes(monkeypatch):
    events = []
    _patch_fake_cuda_graph(monkeypatch, events)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    single_dst_seen = []
    multi_dst_seen = []
    inplace_seen = []

    @eager_on_prefill_graph
    def single_dst_op(q: torch.Tensor, infer_state: SimpleNamespace, dst: torch.Tensor) -> None:
        single_dst_seen.append((infer_state, dst.data_ptr()))
        dst.copy_(q * 3.0)

    @eager_on_prefill_graph
    def multi_dst_op(
        q: torch.Tensor,
        infer_state: SimpleNamespace,
        out_a: torch.Tensor,
        out_b: torch.Tensor,
    ) -> None:
        multi_dst_seen.append(infer_state)
        out_a.copy_(q + 5.0)
        out_b.copy_(q + 7.0)

    @eager_on_prefill_graph
    def inplace_op(x: torch.Tensor, infer_state: SimpleNamespace) -> None:
        inplace_seen.append((infer_state, x.data_ptr()))

    x = torch.ones((2, 3), dtype=torch.float32)
    dst = torch.empty_like(x)
    out_a = torch.empty_like(x)
    out_b = torch.empty_like(x)
    capture_state = SimpleNamespace()
    replay_state = SimpleNamespace()
    replay_state_2 = SimpleNamespace()

    with BreakableCudaGraph(mem_pool=object()) as graph:
        assert isinstance(graph, BreakableCudaGraph)
        assert BreakableCudaGraph.current is graph
        assert single_dst_op(x, capture_state, dst) is None
        assert multi_dst_op(q=x, infer_state=capture_state, out_a=out_a, out_b=out_b) is None
        assert inplace_op(x, capture_state) is None

    assert BreakableCudaGraph.current is None
    assert len(graph.steps) == 7
    assert [callable(step) for step in graph.steps] == [False, True, False, True, False, True, False]
    assert single_dst_seen == []
    assert multi_dst_seen == []
    assert inplace_seen == []

    events.clear()
    graph.replay(replay_state)
    graph.replay(replay_state_2)

    assert [event[0] for event in events] == ["replay_graph"] * 8
    assert single_dst_seen == [
        (replay_state, dst.data_ptr()),
        (replay_state_2, dst.data_ptr()),
    ]
    assert multi_dst_seen == [replay_state, replay_state_2]
    assert inplace_seen == [(replay_state, x.data_ptr()), (replay_state_2, x.data_ptr())]
    assert torch.equal(dst, torch.full_like(x, 3.0))
    assert torch.equal(out_a, torch.full_like(x, 6.0))
    assert torch.equal(out_b, torch.full_like(x, 8.0))


def test_eager_on_prefill_graph_requires_infer_state_parameter():
    with pytest.raises(AssertionError, match="infer_state"):

        @eager_on_prefill_graph
        def bad_op(q: torch.Tensor, dst: torch.Tensor) -> None:
            dst.copy_(q)


def test_capture_breakable_graph_cleans_state_on_enter_and_body_errors(monkeypatch):
    events = []
    _patch_fake_cuda_graph(monkeypatch, events)

    with pytest.raises(RuntimeError, match="boom"):
        with BreakableCudaGraph(mem_pool=object()) as graph:
            assert BreakableCudaGraph.current is graph
            raise RuntimeError("boom")

    assert BreakableCudaGraph.current is None
    assert ("exit", 0) in events

    @contextmanager
    def failing_enter(graph_obj, pool=None):
        raise RuntimeError("enter failed")
        yield

    monkeypatch.setattr(torch.cuda, "graph", failing_enter)
    with pytest.raises(RuntimeError, match="enter failed"):
        with BreakableCudaGraph(mem_pool=object()):
            pass
    assert BreakableCudaGraph.current is None


def test_prefill_backend_auto_wraps_and_refreshes_metadata(monkeypatch):
    events = []
    _patch_fake_cuda_graph(monkeypatch, events)

    @dataclass
    class NestedInputs:
        # 嵌套测试输入里的缩放系数张量。
        scale: torch.Tensor

    @dataclass
    class DummyInputs:
        # 测试用 query 张量。
        q: torch.Tensor
        # 测试用嵌套输入对象。
        nested: NestedInputs

    calls = []

    class DummyPrefillBackend(PrefillAttentionBackend):
        def create_att_metadata(self, infer_state: SimpleNamespace):
            return infer_state.meta

        def forward(
            self,
            infer_state: SimpleNamespace,
            att_metadata: float,
            att_inputs: DummyInputs,
            out: torch.Tensor,
            alloc_func=torch.empty,
        ) -> torch.Tensor:
            calls.append((infer_state, att_metadata, att_inputs, out.data_ptr(), alloc_func))
            out.copy_(att_inputs.q * att_inputs.nested.scale + att_metadata)
            return out

    class DummyDecodeBackend(DecodeAttentionBackend):
        def create_att_metadata(self, infer_state: SimpleNamespace):
            return None

        def forward(
            self,
            infer_state: SimpleNamespace,
            att_metadata: object,
            att_inputs: DummyInputs,
            out: torch.Tensor,
            alloc_func=torch.empty,
        ) -> torch.Tensor:
            out.copy_(att_inputs.q)
            return out

    backend = DummyPrefillBackend(role="main", microbatch_index=0, att_config="cfg", build_info=None)
    decode_backend = DummyDecodeBackend(role="main", microbatch_index=0, att_config="cfg", build_info=None)
    q = torch.ones((2, 3), dtype=torch.float32)
    scale = torch.full((2, 3), 2.0, dtype=torch.float32)
    inputs = DummyInputs(q=q, nested=NestedInputs(scale=scale))
    out = torch.empty_like(q)
    capture_state = SimpleNamespace(att_metadata={"cfg": 10.0})

    # Stream capture outside BreakableCudaGraph (e.g., decode graph capture) must run directly.
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        direct_out = torch.empty_like(q)
        backend.forward(capture_state, 5.0, inputs, out=direct_out)
        assert torch.equal(direct_out, torch.full_like(q, 7.0))
        assert len(calls) == 1
        calls.clear()

    with BreakableCudaGraph(mem_pool=object()) as graph:
        with pytest.raises(AssertionError, match="preallocated Tensor out"):
            backend.forward(capture_state, 10.0, inputs, out=None)
        ret = backend.forward(capture_state, 10.0, inputs, out=out)
        # DecodeAttentionBackend must not break prefill graph capture.
        decode_backend.forward(capture_state, None, inputs, out=torch.empty_like(q))

    assert ret is out
    assert len(graph.steps) == 3
    assert calls == []

    # Post-capture monkey-patching of backend.forward must execute on replay.
    original_forward = backend.forward
    patched_hits = []

    def patched_forward(infer_state, att_metadata, att_inputs, *, out, alloc_func=torch.empty):
        patched_hits.append(att_metadata)
        return original_forward(infer_state, att_metadata, att_inputs, out=out, alloc_func=alloc_func)

    backend.forward = patched_forward
    replay_state_1 = SimpleNamespace(att_metadata={"cfg": 100.0})
    replay_state_2 = SimpleNamespace(att_metadata={"cfg": 200.0})
    graph.replay(replay_state_1)
    assert torch.equal(out, torch.full_like(q, 102.0))
    graph.replay(replay_state_2)
    assert torch.equal(out, torch.full_like(q, 202.0))
    assert patched_hits == [100.0, 200.0]
    assert [c[0] for c in calls] == [replay_state_1, replay_state_2]
    assert [c[1] for c in calls] == [100.0, 200.0]


def test_prefill_backend_supports_kwonly_out_class_patch_and_no_capture_state_pin(monkeypatch):
    events = []
    _patch_fake_cuda_graph(monkeypatch, events)

    class KwOnlyPrefillBackend(PrefillAttentionBackend):
        def create_att_metadata(self, infer_state: SimpleNamespace):
            return infer_state.scale

        def forward(
            self,
            infer_state: SimpleNamespace,
            att_metadata: float,
            att_inputs: torch.Tensor,
            *,
            out: torch.Tensor,
            alloc_func=torch.empty,
        ) -> torch.Tensor:
            out.copy_(att_inputs * att_metadata)
            return out

    backend = KwOnlyPrefillBackend(role="main", microbatch_index=0, att_config="k_cfg", build_info=None)
    assert "forward" not in backend.__dict__
    x = torch.full((2, 3), 2.0)
    direct_out = torch.empty_like(x)
    backend.forward(SimpleNamespace(), 3.0, x, out=direct_out)
    assert torch.equal(direct_out, torch.full_like(x, 6.0))

    # Class-level monkeypatch after instantiation must not be shadowed by an instance attribute.
    class_hits = []
    orig_cls_forward = KwOnlyPrefillBackend.forward

    def class_patched_forward(self, infer_state, att_metadata, att_inputs, *, out, alloc_func=torch.empty):
        class_hits.append(att_metadata)
        return orig_cls_forward(self, infer_state, att_metadata, att_inputs, out=out, alloc_func=alloc_func)

    monkeypatch.setattr(KwOnlyPrefillBackend, "forward", class_patched_forward)
    backend.forward(SimpleNamespace(), 4.0, x, out=direct_out)
    assert class_hits == [4.0]
    assert torch.equal(direct_out, torch.full_like(x, 8.0))

    # @eager_on_prefill_graph must not pin the capture-time infer_state.
    class _EphemeralState:
        pass

    @eager_on_prefill_graph
    def write_val(src: torch.Tensor, infer_state: object, dst: torch.Tensor) -> None:
        dst.copy_(src + infer_state.bias)

    capture_state = _EphemeralState()
    capture_ref = weakref.ref(capture_state)
    dst = torch.empty_like(x)
    with BreakableCudaGraph(mem_pool=object()) as graph:
        write_val(src=x, infer_state=capture_state, dst=dst)
    del capture_state
    gc.collect()
    assert capture_ref() is None
    graph.replay(SimpleNamespace(bias=5.0))
    assert torch.equal(dst, torch.full_like(x, 7.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_zero_copy_strided_detach_and_backend_capture():
    torch.cuda.synchronize()
    mem_pool = torch.cuda.graph_pool_handle()

    # Verify tensor_to_no_ref_tensor preserves non-contiguous strides with zero copy.
    base = torch.arange(16 * 128, dtype=torch.float32, device="cuda").view(16, 128)
    strided_view = base[:, 48:80]
    assert not strided_view.is_contiguous()
    detached = tensor_to_no_ref_tensor(strided_view)
    assert detached.data_ptr() == strided_view.data_ptr()
    assert detached.shape == strided_view.shape
    assert detached.stride() == strided_view.stride()
    assert torch.equal(detached, strided_view)

    @dataclass
    class StridedInputs:
        # 非连续输入张量 a。
        a: torch.Tensor
        # 非连续输入张量 b。
        b: torch.Tensor
        # 非连续输入张量 c。
        c: torch.Tensor

    class StridedPrefillBackend(PrefillAttentionBackend):
        def create_att_metadata(self, infer_state: SimpleNamespace):
            return infer_state.bias

        def forward(
            self,
            infer_state: SimpleNamespace,
            att_metadata: float,
            att_inputs: StridedInputs,
            out: torch.Tensor,
            alloc_func=torch.empty,
        ) -> torch.Tensor:
            assert not att_inputs.a.is_contiguous()
            assert not att_inputs.b.is_contiguous()
            assert not att_inputs.c.is_contiguous()
            out.copy_(att_inputs.a + att_inputs.b * 10.0 + att_inputs.c * 100.0 + att_metadata)
            return out

    @eager_on_prefill_graph
    def strided_inplace(x: torch.Tensor, infer_state: SimpleNamespace) -> None:
        assert not x.is_contiguous()
        x.add_(1.0)

    backend = StridedPrefillBackend(role="main", microbatch_index=0, att_config="s_cfg", build_info=None)
    src = torch.empty((16, 128), dtype=torch.float32, device="cuda")
    capture_state = SimpleNamespace(att_metadata={"s_cfg": 0.0})
    with BreakableCudaGraph(mem_pool=mem_pool) as graph:
        graph_src = torch.empty_like(src)
        a, b, c = (graph_src * 1.0).split([40, 40, 40, 8], dim=-1)[:3]
        out = torch.empty_like(a)
        backend.forward(
            infer_state=capture_state,
            att_metadata=0.0,
            att_inputs=StridedInputs(a=a, b=b, c=c),
            out=out,
        )
        strided_inplace(out[:, :16], capture_state)
        final = out + 2.0

    for step in (1.0, 2.0, 5.0):
        graph_src[:, :40].fill_(step)
        graph_src[:, 40:80].fill_(step + 3.0)
        graph_src[:, 80:120].fill_(step + 7.0)
        graph.replay(SimpleNamespace(att_metadata={"s_cfg": step}))
        base_val = step + (step + 3.0) * 10.0 + (step + 7.0) * 100.0 + step
        expected = torch.full_like(final, base_val + 2.0)
        expected[:, :16] += 1.0
        torch.testing.assert_close(final, expected)
