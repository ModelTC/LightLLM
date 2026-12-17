from __future__ import annotations

import shutil
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.attention.paged_mqa import guarded_paged_mqa_lengths
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo


def _deep_gemm_runtime_available() -> bool:
    return torch.cuda.is_available() and shutil.which("nvcc") is not None


def _assert_trailing_guard_row(tensor: torch.Tensor, expected_sentinel: int = 1) -> None:
    assert tensor.ndim == 2
    num_rows, cols = tensor.shape
    elem_bytes = tensor.element_size()
    storage_bytes = tensor.untyped_storage().nbytes()
    min_bytes = (tensor.storage_offset() + (num_rows + 1) * cols) * elem_bytes
    assert (
        storage_bytes >= min_bytes
    ), f"Expected at least {min_bytes} backing storage bytes for trailing guard row, got {storage_bytes}"
    backing = torch.empty((), dtype=tensor.dtype, device=tensor.device).set_(
        tensor.untyped_storage(),
        storage_offset=tensor.storage_offset(),
        size=(num_rows + 1, cols),
        stride=(cols, 1),
    )
    assert torch.all(backing[num_rows] == expected_sentinel).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_guarded_lengths_graph_replay():
    lengths = torch.zeros(3, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        guarded = guarded_paged_mqa_lengths(lengths, minimum=1)
    lengths.copy_(torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda"))
    graph.replay()
    assert guarded.flatten().tolist() == [1, 2, 3]
    assert lengths.tolist() == [0, 2, 3]
    _assert_trailing_guard_row(guarded)


@pytest.mark.skipif(not _deep_gemm_runtime_available(), reason="CUDA and nvcc required for deep_gemm")
def test_v41_get_indexer_metadata_guard_row_and_deepgemm(monkeypatch):
    deep_gemm = pytest.importorskip("deep_gemm")

    def _make_state(*, is_prefill: bool, num_rows: int, ratio: int = 2):
        st = DeepseekV41InferStateInfo()
        st.is_prefill = is_prefill
        st.att_state_role = "main"
        st.req_manager = SimpleNamespace(
            HOLD_REQUEST_ID=3,
            req_to_token_indexs=torch.arange(4 * 512, dtype=torch.int32, device="cuda").view(4, 512),
        )
        st.b_req_idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        st.b_seq_len = torch.tensor([256, 256], dtype=torch.int32, device="cuda")
        # Include CP pad rows (HOLD_REQUEST_ID) with valid_lengths == 0.
        sparse_req = torch.zeros((num_rows,), dtype=torch.int32, device="cuda")
        sparse_req[num_rows // 2 :] = 1
        sparse_req[-1] = 3
        st.dsv4_sparse_req_idx = sparse_req
        st._dsv4_token_to_batch_idx = (sparse_req == 1).to(torch.int32)
        st.position_ids = torch.arange(num_rows, dtype=torch.int32, device="cuda") % 256
        st.att_state_manager = SimpleNamespace(
            get_state=lambda **kwargs: SimpleNamespace(
                config=SimpleNamespace(compress_ratio=ratio, block_token_size=128)
            )
        )
        return st

    # Prefill next_n=1 with multi-chunk tail slice (nonzero storage offset, tail chunk < 132 SMs —
    # the exact DP2xCP4 trigger where chunk_ctx = context_lengths[start:end] ends at the backing tail).
    st_prefill = _make_state(is_prefill=True, num_rows=15, ratio=2)
    meta_p = st_prefill.get_indexer_metadata(logical_layer_id=2, capacity=256, request_pages=False)
    assert meta_p.valid_lengths[-1].item() == 0
    assert meta_p.context_lengths[-1].item() == 1
    assert meta_p.context_lengths.shape == (15, 1)
    _assert_trailing_guard_row(meta_p.context_lengths, expected_sentinel=1)

    kv = torch.zeros((64, 64, 1, 132), dtype=torch.uint8, device="cuda")
    tail_ctx = meta_p.context_lengths[8:15]
    assert tail_ctx.storage_offset() == 8
    _assert_trailing_guard_row(tail_ctx, expected_sentinel=1)
    tail_sched = deep_gemm.get_paged_mqa_logits_metadata(tail_ctx, 64, deep_gemm.get_num_sms())
    q_tail = torch.zeros((7, 1, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    w_tail = torch.ones((7, 32), dtype=torch.float32, device="cuda")
    logits = deep_gemm.fp8_paged_mqa_logits(
        q_tail, kv, w_tail, tail_ctx, meta_p.row_page_table[8:15], tail_sched, 256, False
    )
    torch.cuda.synchronize()
    assert logits.shape[0] == 7


@pytest.mark.skipif(not _deep_gemm_runtime_available(), reason="CUDA and nvcc required for deep_gemm")
def test_v4_get_c4_indexer_metadata_has_trailing_guard_row():
    pytest.importorskip("deep_gemm")
    from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo

    st = DeepseekV4InferStateInfo()
    st.is_prefill = True
    st.att_state_role = "main"
    st.first_c4_logical_layer_id = 0
    st.req_manager = SimpleNamespace(
        HOLD_REQUEST_ID=3,
        req_to_token_indexs=torch.arange(4 * 512, dtype=torch.int32, device="cuda").view(4, 512),
    )
    st.dsv4_sparse_req_idx = torch.zeros((15,), dtype=torch.int32, device="cuda")
    st.position_ids = torch.arange(15, dtype=torch.int32, device="cuda") * 4 + 3
    st.dsv4_c4_indices = torch.empty((15, 512), dtype=torch.int32, device="cuda")
    st.dsv4_c4_lengths = torch.empty((15,), dtype=torch.int32, device="cuda")
    st.att_state_manager = SimpleNamespace(
        get_state=lambda **kwargs: SimpleNamespace(config=SimpleNamespace(block_token_size=256))
    )
    meta = st.get_c4_indexer_metadata(c4_cap=256)
    assert meta.context_lengths.shape == (15, 1)
    _assert_trailing_guard_row(meta.context_lengths, expected_sentinel=1)


def test_glm5_next_decode_indices_passes_guarded_context_lens():
    from lightllm.models.glm5_next.indexer import Glm5NextNsaInfer

    indexer = object.__new__(Glm5NextNsaInfer)
    indexer.index_topk = 256
    captured = {}

    def _fake_gather_paged_pools(indexer_k, table, req_idx, q_pool_seq_len, max_pools):
        return torch.empty((4, 64, 1, 132), dtype=torch.uint8), torch.zeros(
            (q_pool_seq_len.shape[0], 4), dtype=torch.int32
        )

    def _fake_meta(ctx, page_size, num_sms):
        captured["meta_ctx"] = ctx
        return torch.zeros((133, 2), dtype=torch.int32)

    def _fake_paged(q, kv, w, ctx, bt, sched, max_pools, clean_logits=False):
        captured["paged_ctx"] = ctx
        return torch.zeros((q.shape[0], max_pools), dtype=torch.float32)

    indexer.select_topk_indices = lambda logits, lens, out: out.zero_()
    fake_dg = SimpleNamespace(
        get_num_sms=lambda: 132,
        get_paged_mqa_logits_metadata=_fake_meta,
        fp8_paged_mqa_logits=_fake_paged,
    )
    infer_state = SimpleNamespace(
        req_manager=SimpleNamespace(req_to_token_indexs=torch.zeros((4, 64), dtype=torch.int32)),
        b_req_idx=torch.zeros((5,), dtype=torch.int32),
    )
    infer_state.b_seq_len = torch.tensor([0, 32, 48, 64, 80], dtype=torch.int32)
    with (
        patch.dict("sys.modules", {"deep_gemm": fake_dg}),
        patch("lightllm.models.glm5_next.indexer.gather_paged_pools", _fake_gather_paged_pools),
    ):
        indexer._get_decode_indices(
            q_fp8=torch.zeros((5, 32, 128), dtype=torch.float8_e4m3fn),
            weights=torch.ones((5, 32), dtype=torch.float32),
            indexer_k=torch.zeros((4, 64, 132), dtype=torch.uint8),
            infer_state=infer_state,
            max_pools=64,
        )
    assert captured["meta_ctx"].flatten().tolist() == [0, 8, 12, 16, 20]
    assert captured["paged_ctx"].data_ptr() == captured["meta_ctx"].data_ptr()
    _assert_trailing_guard_row(captured["paged_ctx"])
