"""DeepSeek V3.2 indexer coordinates are built with the sparse MLA step metadata."""

from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention_backend.backends.sparse_mla.rope.dsv32_indexer import (
    build_dsv32_indexer_tensors,
    dsv32_ragged_reused_bytes,
)
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import gen_nsa_ks_ke

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


class _ReusedWorkspace:
    """Reused cursor. A new step resets it before metadata is built."""

    def __init__(self):
        self.storage = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        self.cursor = 0

    def alloc_reused_bytes(self, *, nbytes: int) -> torch.Tensor:
        offset = self.cursor
        end = (offset + nbytes + 255) // 256 * 256
        self.cursor = end
        return self.storage[offset : offset + nbytes]

    def reset(self) -> None:
        self.cursor = 0


def make_state(prefill, lengths, q_lens):
    s = SimpleNamespace()
    s.is_prefill = prefill
    s.attention_backend_manager = _ReusedWorkspace()
    s.microbatch_index = 0
    s.graph_mode = GraphMode.EAGER
    s.batch_size = len(lengths)
    s.b_req_idx = torch.arange(len(lengths), device="cuda", dtype=torch.int32)
    s.b_seq_len = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    s.b_q_seq_len = torch.tensor(q_lens, device="cuda", dtype=torch.int32)
    s.max_kv_seq_len, s.total_token_num = max(lengths), sum(lengths)
    s.input_ids = torch.zeros(sum(q_lens), device="cuda", dtype=torch.int64)
    token_map = torch.randperm(len(lengths) * 64, device="cuda", dtype=torch.int32).view(len(lengths), 64)
    s.req_manager = SimpleNamespace(req_to_token_indexs=token_map, HOLD_REQUEST_ID=63)
    return s


def make_backend(graph_batch, graph_kv, max_seq, rope=64):
    backend = SimpleNamespace(
        att_config=SimpleNamespace(qk_rope_head_dim=rope),
        max_decode_rows=64,
        graph_max_kv_seq_len=graph_kv,
        max_seq_len=max_seq,
    )
    backend.get_reused_buffer_bytes = lambda: dsv32_ragged_reused_bytes(backend)
    return backend


def expected(s, q_token_num):
    ragged = torch.empty(s.total_token_num, dtype=torch.int32, device="cuda")
    ks, ke, lengths = gen_nsa_ks_ke(
        b_seq_len=s.b_seq_len,
        b_q_seq_len=s.b_q_seq_len,
        b_req_idx=s.b_req_idx,
        req_to_token_index=s.req_manager.req_to_token_indexs,
        q_token_num=q_token_num,
        ragged_mem_index=ragged,
        hold_req_idx=63,
    )
    return ks, ke, lengths, ragged


@pytest.mark.parametrize("prefill", [True, False])
def test_indexer_metadata_matches_gen_nsa_ks_ke(prefill):
    # Batch is larger than the graph, so this step allocates its own slot map.
    backend = make_backend(graph_batch=2, graph_kv=64, max_seq=64)
    lengths = [17, 40, 5]
    s = make_state(prefill, lengths, [9, 40, 2] if prefill else [1, 1, 1])
    built = build_dsv32_indexer_tensors(backend=backend, infer_state=s)
    ks, ke, lens, ragged = expected(s, s.input_ids.shape[0] if prefill else 3)
    for actual, ref in ((built[0], ks), (built[1], ke), (built[2], lens)):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(built[3][: s.total_token_num], ragged, rtol=0, atol=0)


def test_decode_graph_steps_reuse_this_backends_buffer():
    backend = make_backend(graph_batch=4, graph_kv=64, max_seq=64)
    other = make_backend(graph_batch=4, graph_kv=64, max_seq=64)
    s = make_state(False, [17, 40], [1, 1])
    other_state = make_state(False, [17, 40], [1, 1])
    other_state.attention_backend_manager = s.attention_backend_manager
    other_state.microbatch_index = 1
    first = build_dsv32_indexer_tensors(backend=backend, infer_state=s)
    third = build_dsv32_indexer_tensors(backend=other, infer_state=other_state)
    s.attention_backend_manager.reset()
    second = build_dsv32_indexer_tensors(backend=backend, infer_state=s)
    assert first[3].data_ptr() == second[3].data_ptr() != third[3].data_ptr()
    ks, ke, lens, ragged = expected(s, 2)
    for actual, ref in ((first[0], ks), (first[1], ke), (first[2], lens)):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(first[3][: s.total_token_num], ragged, rtol=0, atol=0)
    # Longer than the graph KV limit: same storage, only this step's slots are visible.
    long_backend = make_backend(graph_batch=4, graph_kv=32, max_seq=64)
    s.attention_backend_manager.reset()
    built = build_dsv32_indexer_tensors(backend=long_backend, infer_state=s)
    assert built[3].data_ptr() == first[3].data_ptr()
    assert built[3].numel() == s.total_token_num


def test_graph_step_exposes_graph_capacity_not_this_steps_token_count():
    backend = make_backend(graph_batch=4, graph_kv=64, max_seq=64)
    s = make_state(False, [5, 6], [1, 1])
    s.graph_mode = GraphMode.CAPTURE
    captured = build_dsv32_indexer_tensors(backend=backend, infer_state=s)
    assert captured[3].numel() == s.batch_size * backend.graph_max_kv_seq_len
    s.attention_backend_manager.reset()
    s.graph_mode = GraphMode.REPLAY
    s.b_seq_len = torch.tensor([20, 30], device="cuda", dtype=torch.int32)
    s.max_kv_seq_len, s.total_token_num = 30, 50
    replayed = build_dsv32_indexer_tensors(backend=backend, infer_state=s)
    assert replayed[3].numel() == captured[3].numel()
    assert replayed[3].data_ptr() == captured[3].data_ptr()


def test_nope_config_still_builds_indexer_coordinates():
    backend = make_backend(graph_batch=4, graph_kv=64, max_seq=64, rope=0)
    s = make_state(False, [17, 40], [1, 1])
    built = build_dsv32_indexer_tensors(backend=backend, infer_state=s)
    ks, ke, lens, ragged = expected(s, 2)
    for actual, ref in ((built[0], ks), (built[1], ke), (built[2], lens)):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(built[3][: s.total_token_num], ragged, rtol=0, atol=0)
