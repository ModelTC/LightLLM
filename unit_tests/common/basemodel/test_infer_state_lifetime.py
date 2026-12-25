"""An InferStateInfo and its attention attention state are freed by reference counting, without cycle GC."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.cuda_graph import CudaGraph
from lightllm.common.basemodel.ep_decode_graph import EPDecodeGraphs
from lightllm.common.attention.backend.manager import AttentionBackendManager
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig
from lightllm.common.attention.backend.backends.gqa.gqa_noquant.triton_prefill import TritonGQAPrefillBackend
from lightllm.common.attention.backend.backends.mla import MLAPrefillAttConfig
from lightllm.common.attention.backend.backends.mla.triton_prefill import TritonMLAPrefillBackend
from lightllm.common.attention.backend.backends.sparse_mla.nope import NopeSparseMLAAttConfig
from lightllm.common.attention.backend.backends.sparse_mla.nope.fa3_prefill import NopeFA3SparseMLAPrefillBackend
from unit_tests.common.attention.build_info import build_info


class _AttMetadata:
    def __init__(self, positions):
        self.positions = positions


@pytest.fixture
def no_cycle_gc():
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.collect()
        if enabled:
            gc.enable()


def _runtime(groups: dict) -> AttentionBackendManager:
    """A manager whose main role has the given state groups per phase, without registering layers."""
    runtime = AttentionBackendManager()
    runtime.group_backends["main"] = {"prefill": {}, "decode": {}, **groups}
    runtime.finish_backend_registration()
    runtime.init_shared_workspace()
    return runtime


def _create_state(is_prefill):
    owner = InferStateInfo()
    owner.is_prefill = is_prefill
    owner.position_ids = torch.arange(4)
    owner.b_req_idx = owner.position_ids
    owner.req_manager = SimpleNamespace(req_to_token_indexs=None)
    backend = SimpleNamespace(
        create_att_metadata=lambda infer_state: _AttMetadata(infer_state.b_req_idx),
        get_scratch_buffer_bytes=lambda: 0,
        get_reused_buffer_bytes=lambda: 0,
    )
    phase = "prefill" if is_prefill else "decode"
    runtime = _runtime({phase: {0: {"group": backend}}})
    owner.att_metadata = runtime.create_att_metadata_by_group(owner)
    return owner


@pytest.mark.parametrize("is_prefill", [False, True])
def test_att_metadata_does_not_keep_their_infer_state_alive(no_cycle_gc, is_prefill):
    owner = _create_state(is_prefill)
    att_metadata = owner.att_metadata["group"]
    owner_ref = weakref.ref(owner)
    tensor_ref = weakref.ref(owner.position_ids)

    # An external reference to the attention state must not retain their InferStateInfo.
    del owner
    assert owner_ref() is None
    assert tensor_ref() is not None
    metadata_ref = weakref.ref(att_metadata)
    del att_metadata
    assert metadata_ref() is None
    assert tensor_ref() is None


def test_infer_state_without_attention_builds_no_att_metadata():
    owner = InferStateInfo()
    owner.is_prefill = False
    owner.att_metadata = _runtime({}).create_att_metadata_by_group(owner)
    assert owner.att_metadata == {}


@pytest.mark.parametrize(
    ("backend_cls", "config", "field"),
    [
        (TritonGQAPrefillBackend, GQAAttConfig(8, 2, 64, torch.bfloat16), "b_req_idx"),
        (
            TritonMLAPrefillBackend,
            MLAPrefillAttConfig(8, 128, 64, 128, 0.125, torch.bfloat16),
            "b_seq_len",
        ),
        (
            NopeFA3SparseMLAPrefillBackend,
            NopeSparseMLAAttConfig(8, 512, 0.125, torch.bfloat16, kv_cache_format="fp8_group64_e8m0"),
            "b_req_idx",
        ),
    ],
)
def test_prefill_backend_state_outlives_step(no_cycle_gc, backend_cls, config, field):
    owner = InferStateInfo()
    owner.is_prefill = True
    owner.req_manager = SimpleNamespace(req_to_token_indexs=None)
    tensor = torch.arange(4, device="cuda" if torch.cuda.is_available() else "cpu")
    setattr(owner, field, tensor)
    device = tensor.device
    if field != "position_ids":
        owner.position_ids = torch.arange(4, device=device)
    if field != "b_seq_len":
        owner.b_seq_len = torch.tensor([4], device=device)
    if field != "b1_cu_q_seq_len":
        owner.b1_cu_q_seq_len = torch.tensor([0, 4], device=device)
    if field != "b1_cu_kv_seq_len":
        owner.b1_cu_kv_seq_len = torch.tensor([0, 4], device=device)
    backend = backend_cls(role="main", att_config=config, build_info=build_info(), microbatch_index=0)
    runtime = _runtime({"prefill": {0: {backend.att_config: backend}}})
    owner.att_metadata = runtime.create_att_metadata_by_group(owner)
    att_metadata = owner.att_metadata[backend.att_config]
    owner_ref = weakref.ref(owner)
    del owner
    assert owner_ref() is None
    assert getattr(att_metadata, field) is tensor


def test_decode_graph_replay_preserves_capture_buffers_and_owner_lifetime(no_cycle_gc):
    captured = _create_state(is_prefill=False)
    captured.input_ids = torch.zeros(4, dtype=torch.int64)
    captured_ref = weakref.ref(captured)
    capture_positions_ptr = captured.position_ids.data_ptr()
    replay_calls = []

    graph = CudaGraph.__new__(CudaGraph)
    graph.ep_decode_graphs = EPDecodeGraphs()
    output = object()
    graph.graph = {4: (SimpleNamespace(replay=lambda: replay_calls.append(True)), captured, output)}
    del captured
    assert captured_ref() is not None

    runtime = _create_state(is_prefill=False)
    runtime.input_ids = torch.ones(4, dtype=torch.int64)
    runtime.position_ids.add_(7)
    runtime_ref = weakref.ref(runtime)
    assert graph._replay(runtime) is output
    assert replay_calls == [True]
    # Replay copies the step's tensors into the captured state's, which its attention state read.
    assert captured_ref().position_ids.data_ptr() == capture_positions_ptr
    assert captured_ref().att_metadata["group"].positions is captured_ref().position_ids
    torch.testing.assert_close(captured_ref().position_ids, runtime.position_ids)

    del runtime
    assert runtime_ref() is None
    graph.graph.clear()
    assert captured_ref() is None
