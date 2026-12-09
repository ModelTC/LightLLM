"""Regression tests for DeepGEMM paged MQA guard row, multi-chunk MoE scale repack, and CP replica sync.

Covers:
1. DeepGEMM PagedMQALogitsScheduler constructor reading context_lens[batch_size] on idle SMs
   (when schedule_meta[sm_idx].x == batch_size), which caused single-GPU FAULT_PDE Xid 31 on
   DP2xCP4 when context_lengths landed at the tail of a 2 MiB-aligned CUDACachingAllocator segment.
2. DeepseekV41InferStateInfo.get_indexer_metadata (next_n=1 and next_n=2), DeepseekV4InferStateInfo
   get_c4_indexer_metadata, and glm5_next.indexer._get_decode_indices backing storage guard rows.
3. chunked_expanded_moe_forward repacking TMA column-major scales when all_tokens > max_chunk_rows.
4. DPBackend._sync_prefill_cp_replica_writes stream-ordering peer CP replicas before sync_event.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo, pack_decode_next2_groups


def _assert_trailing_guard_row(tensor: torch.Tensor, expected_sentinel: int = 1) -> None:
    assert tensor.ndim == 2
    num_rows, cols = tensor.shape
    elem_bytes = tensor.element_size()
    storage_bytes = tensor.untyped_storage().nbytes()
    min_bytes = (tensor.storage_offset() + (num_rows + 1) * cols) * elem_bytes
    assert storage_bytes >= min_bytes, (
        f"Expected at least {min_bytes} backing storage bytes for trailing guard row, got {storage_bytes}"
    )
    backing = torch.empty((), dtype=tensor.dtype, device=tensor.device).set_(
        tensor.untyped_storage(),
        storage_offset=tensor.storage_offset(),
        size=(num_rows + 1, cols),
        stride=(cols, 1),
    )
    assert torch.all(backing[num_rows] == expected_sentinel).item()


def test_pack_decode_next2_groups_cpu_has_trailing_guard_row():
    req_idx = torch.tensor([1, 1, 2, 2, 3, 999], dtype=torch.int32)
    valid_lens = torch.tensor([64, 65, 128, 129, 32, 0], dtype=torch.int32)
    _, _, ctx, _, _, _, _ = pack_decode_next2_groups(req_idx, valid_lens, rows_per_chunk=4, hold_req_id=999)
    assert ctx.shape == (6, 2)
    _assert_trailing_guard_row(ctx, expected_sentinel=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_decode_next2_groups_cuda_has_trailing_guard_row():
    req_idx = torch.tensor([1, 1, 2, 2, 3, 999, 4], dtype=torch.int32, device="cuda")
    valid_lens = torch.tensor([64, 65, 128, 129, 32, 0, 16], dtype=torch.int32, device="cuda")
    _, _, ctx, _, _, _, _ = pack_decode_next2_groups(req_idx, valid_lens, rows_per_chunk=4, hold_req_id=999)
    assert ctx.shape == (7, 2)
    _assert_trailing_guard_row(ctx, expected_sentinel=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v41_get_indexer_metadata_next1_and_next2_guard_row_and_deepgemm(monkeypatch):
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
    assert meta_p.next_n == 1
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

    # Decode next_n=2 forced into 2 chunks (8 + 7) so the final chunk has a nonzero storage offset.
    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", "1")
    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", "8")
    st_decode = _make_state(is_prefill=False, num_rows=15, ratio=2)
    meta_d = st_decode.get_indexer_metadata(logical_layer_id=2, capacity=256, request_pages=False)
    assert meta_d.next_n == 2
    assert meta_d.rows_per_chunk == 8
    assert len(meta_d.schedulers) == 2
    assert meta_d.context_lengths.shape == (15, 2)
    tail_ctx2 = meta_d.context_lengths[8:15]
    assert tail_ctx2.storage_offset() == 16
    _assert_trailing_guard_row(tail_ctx2, expected_sentinel=1)

    q2 = torch.zeros((7, 2, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    w2 = torch.ones((14, 32), dtype=torch.float32, device="cuda")
    logits2 = deep_gemm.fp8_paged_mqa_logits(
        q2, kv, w2, tail_ctx2, meta_d.row_page_table[8:15], meta_d.schedulers[-1], 256, False
    )
    torch.cuda.synchronize()
    assert logits2.shape[0] == 14

    # Verify both next_n=1 and next_n=2 metadata construction are CUDA-graph capture/replay safe
    # and pick up mutated input lengths on replay while keeping the trailing sentinel row intact.
    for next_n_env in ("0", "1"):
        monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", next_n_env)
        st_cg = _make_state(is_prefill=False, num_rows=15, ratio=2)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(g):
                meta_cg = st_cg.get_indexer_metadata(logical_layer_id=2, capacity=256, request_pages=False)
        torch.cuda.current_stream().wait_stream(s)
        g.replay()
        torch.cuda.synchronize()
        before = meta_cg.context_lengths.clone()
        _assert_trailing_guard_row(meta_cg.context_lengths, expected_sentinel=1)
        # Mutate position_ids in place and replay; updated lengths must propagate and sentinel stay 1.
        st_cg.position_ids.add_(16)
        g.replay()
        torch.cuda.synchronize()
        assert not torch.equal(meta_cg.context_lengths, before)
        _assert_trailing_guard_row(meta_cg.context_lengths, expected_sentinel=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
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
        return torch.empty((4, 64, 1, 132), dtype=torch.uint8), torch.zeros((q_pool_seq_len.shape[0], 4), dtype=torch.int32)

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
    att_state = SimpleNamespace(q_kv_seq_len=torch.tensor([16, 32, 48, 64, 80], dtype=torch.int32))
    with (
        patch.dict("sys.modules", {"deep_gemm": fake_dg}),
        patch("lightllm.models.glm5_next.indexer.gather_paged_pools", _fake_gather_paged_pools),
    ):
        indexer._get_decode_indices(
            q_fp8=torch.zeros((5, 32, 128), dtype=torch.float8_e4m3fn),
            weights=torch.ones((5, 32), dtype=torch.float32),
            indexer_k=torch.zeros((4, 64, 132), dtype=torch.uint8),
            infer_state=infer_state,
            att_state=att_state,
            max_pools=64,
        )
    assert captured["meta_ctx"].shape == (5, 1)
    assert captured["paged_ctx"].data_ptr() == captured["meta_ctx"].data_ptr()
    _assert_trailing_guard_row(captured["paged_ctx"], expected_sentinel=1)


@pytest.mark.parametrize("mxfp8_mode", [False, True])
def test_chunked_expanded_moe_forward_repacks_tma_scale_for_multi_chunk(monkeypatch, mxfp8_mode):
    from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import deepgemm as dg_mod

    if mxfp8_mode:
        # SM100 MXFP8 uses fixed 32768-row chunks; use 32768 + 128 to force 2 chunks.
        chunk_rows_list = [32768, 128]
        all_tokens = 32896
        hidden_size = 128
        intermediate_size = 128
        block_size_k = 32
        w_scale_dtype = torch.int32
    else:
        monkeypatch.setenv("LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS", "128")
        chunk_rows_list = [128, 128]
        all_tokens = 256
        hidden_size = 256
        intermediate_size = 256
        block_size_k = 128
        w_scale_dtype = torch.float32
    num_local_experts = 2
    scale_cols = hidden_size // block_size_k

    # Construct a column-major TMA-aligned scale tensor [all_tokens, scale_cols] with stride (1, all_tokens).
    sf_storage = torch.arange(scale_cols * all_tokens, dtype=torch.float32).view(scale_cols, all_tokens)
    recv_sf = sf_storage.T  # shape (all_tokens, scale_cols), stride (1, all_tokens)
    recv_x0 = torch.zeros((all_tokens, hidden_size), dtype=torch.float8_e4m3fn)
    recv_weights = torch.ones((all_tokens,), dtype=torch.float32)
    recv_src_meta = torch.zeros((4, 4), dtype=torch.int32)
    expert_ends = torch.tensor([chunk_rows_list[0] - 28, all_tokens - 36], dtype=torch.int32)
    w1 = torch.zeros((num_local_experts, 2 * intermediate_size, hidden_size), dtype=torch.float8_e4m3fn)
    w1_scale = torch.ones((num_local_experts, 4, scale_cols), dtype=w_scale_dtype)
    w2 = torch.zeros((num_local_experts, hidden_size, intermediate_size), dtype=torch.float8_e4m3fn)
    w2_scale = torch.ones((num_local_experts, 2, scale_cols), dtype=w_scale_dtype)

    seen_sfa = []

    def _fake_grouped_gemm(input_tuple, w_tuple, out, m_indices, **kwargs):
        if input_tuple[0].shape[1] == hidden_size and out.shape[1] == 2 * intermediate_size:
            seen_sfa.append((input_tuple[1].shape, input_tuple[1].stride(), input_tuple[1].clone()))
        out.zero_()

    monkeypatch.setattr(dg_mod, "HAS_DEEPGEMM", True)
    monkeypatch.setattr(dg_mod, "is_sm90_gpu", lambda: not mxfp8_mode)
    monkeypatch.setattr(dg_mod, "is_sm100_gpu", lambda: mxfp8_mode)
    monkeypatch.setattr(
        dg_mod,
        "deep_gemm",
        SimpleNamespace(
            m_grouped_fp8_gemm_nt_contiguous=lambda *a, **k: None,
            m_grouped_fp8_fp4_gemm_nt_contiguous=lambda *a, **k: None,
        ),
    )
    monkeypatch.setattr(dg_mod, "get_mk_alignment_for_contiguous_layout", lambda: 128)
    monkeypatch.setattr(dg_mod, "ep_build_m_indices", lambda *a, **k: None)
    monkeypatch.setattr(dg_mod, "ep_zero_padding", lambda *a, **k: None)
    monkeypatch.setattr(dg_mod, "deepgemm_grouped_fp8_nt_contiguous", _fake_grouped_gemm)
    monkeypatch.setattr(dg_mod, "deepgemm_grouped_fp8_fp4_nt_contiguous", _fake_grouped_gemm)
    monkeypatch.setattr(
        dg_mod,
        "silu_and_mul_quant_fp8",
        lambda input, group_size, dtype, **k: (
            torch.zeros((input.shape[0], intermediate_size), dtype=dtype),
            torch.ones((input.shape[0], intermediate_size // group_size), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(dg_mod, "ep_gather_chunk", lambda *a, **k: None)
    monkeypatch.setattr(dg_mod, "ep_compact_metadata", lambda *a, **k: None)

    dg_mod.chunked_expanded_moe_forward(
        num_recv_tokens_per_expert_list=chunk_rows_list,
        num_unaligned_recv_tokens_per_expert=torch.tensor([chunk_rows_list[0] - 28, chunk_rows_list[1] - 36], dtype=torch.int32),
        recv_x=(recv_x0, recv_sf),
        recv_topk_weights=recv_weights,
        recv_src_metadata=recv_src_meta,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        block_size_k=block_size_k,
        hidden_dtype=torch.bfloat16,
        expert_ends=expert_ends,
        expert_alignment=128,
        use_ue8m0_scales=True,
    )

    assert len(seen_sfa) == 2
    offset = 0
    for chunk_idx, ((shape, stride, vals), expected_rows) in enumerate(zip(seen_sfa, chunk_rows_list)):
        assert shape == (expected_rows, scale_cols)
        assert stride == (1, expected_rows), (
            f"chunk {chunk_idx} scale must be TMA-repacked to stride (1, {expected_rows}), got {stride}"
        )
        expected = recv_sf[offset : offset + expected_rows]
        assert torch.equal(vals, expected)
        offset += expected_rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend_kind", ["dp_normal", "dp_mtp", "dp_empty", "chunked_normal", "chunked_mtp"])
def test_prefill_cp_replica_sync_runs_between_hybrid_save_and_event_record(monkeypatch, backend_kind):
    from lightllm.server.router.model_infer.mode_backend import base_backend as bb_mod
    from lightllm.server.router.model_infer.mode_backend.chunked_prefill import impl as cp_impl_mod
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl_mod

    events = []
    fake_group = object()
    fake_dgm = SimpleNamespace(groups=[fake_group], get_default_group=lambda: fake_group)

    def _fake_all_reduce(buf, group=None, async_op=False):
        assert group is fake_group and async_op is False
        assert buf.dtype == torch.int32 and buf.shape == (1,) and buf.device.type == "cuda"
        events.append("all_reduce")

    class _FakeEvent:
        def record(self):
            events.append("event_record")

        def synchronize(self):
            events.append("event_sync")

    class _FakeEventPack:
        def notify_post_handle_and_wait_pre_post_handle(self):
            pass

        def notify_forward_and_wait_post_handle(self):
            pass

        def notify_pre_post_handle(self):
            pass

    class _FakeContext:
        is_hybrid_att_model = True

        def get_overlap_stream(self):
            return torch.cuda.current_stream()

        def save_hybrid_state_to_cache(self, **kwargs):
            events.append("save_hybrid")

    is_empty = backend_kind == "dp_empty"
    req_list = [] if is_empty else [SimpleNamespace(req_idx=0)]
    model_input = SimpleNamespace(
        b_req_idx=torch.zeros((len(req_list),), dtype=torch.int32, device="cuda"),
        b_mtp_index=torch.zeros((len(req_list),), dtype=torch.int32, device="cuda"),
        b_prefill_has_output_cpu=[True] * len(req_list),
        to_cuda=lambda: None,
    )
    model_output = SimpleNamespace(
        logits=torch.zeros((max(1, len(req_list)), 4), dtype=torch.bfloat16, device="cuda"),
        prompt_logics=None,
    )

    if backend_kind.startswith("dp_"):
        backend = object.__new__(dp_impl_mod.DPChunkedPrefillBackend)
        backend.prefill_timelog = None
        backend._forward_prefill_with_fused_decoder_vote = lambda mi, pf=None: model_output
        backend._read_prefill_radix_stats = lambda: {}
        impl_mod = dp_impl_mod
    else:
        backend = object.__new__(cp_impl_mod.ChunkedPrefillBackend)
        impl_mod = cp_impl_mod

    backend.model = SimpleNamespace(enable_prefill_cp=True, forward=lambda mi: model_output)
    backend.disable_chunked_prefill = False
    backend.extra_post_req_handle_func = None
    backend.pd_prefill_chunked_handle_func = None
    backend._capture_prompt_logprobs_if_needed = lambda *a, **k: None
    backend._sample_and_scatter_token = lambda **k: (
        torch.zeros((len(req_list),), dtype=torch.int64, device="cuda"),
        [0] * len(req_list),
        [0.0] * len(req_list),
        [0] * len(req_list),
        None,
    )
    backend._pre_post_handle = lambda *a, **k: []
    backend._post_handle = lambda **k: None
    backend.spec_engine = SimpleNamespace(
        fill_draft_model_kv_state=lambda **k: events.append("fill_draft_kv")
    )

    fake_ctx = _FakeContext()
    monkeypatch.setattr(bb_mod, "dist_group_manager", fake_dgm)
    monkeypatch.setattr(bb_mod, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(impl_mod, "g_infer_context", fake_ctx)
    monkeypatch.setattr(impl_mod, "prepare_prefill_inputs", lambda reqs, **k: (model_input, req_list))
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    if backend_kind in ("dp_normal", "dp_empty"):
        backend.prefill_normal(_FakeEventPack(), req_list)
    elif backend_kind == "dp_mtp":
        backend.prefill_mtp(_FakeEventPack(), req_list)
    elif backend_kind == "chunked_normal":
        backend.prefill_normal(_FakeEventPack(), req_list)
    elif backend_kind == "chunked_mtp":
        backend.prefill_mtp(_FakeEventPack(), req_list)

    if is_empty:
        assert "all_reduce" not in events
    else:
        assert "save_hybrid" in events and "all_reduce" in events and "event_record" in events
        assert events.index("save_hybrid") < events.index("all_reduce") < events.index("event_record")
        if backend_kind.endswith("_mtp"):
            assert events.index("fill_draft_kv") < events.index("all_reduce")
