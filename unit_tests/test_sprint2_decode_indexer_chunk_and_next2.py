from types import SimpleNamespace

import pytest
import torch

from lightllm.models.deepseek_v4.triton_kernel.build_c4_indexer_page_table import build_c4_indexer_page_table
from lightllm.models.deepseek_v41.infer_struct import (
    DeepseekV41InferStateInfo,
    _decode_indexer_group_next_n_enabled,
    _resolve_decode_indexer_rows_per_chunk,
    pack_decode_next2_groups,
)
from lightllm.models.deepseek_v41.layer_infer.indexer import DeepseekV41IndexInfer
from lightllm.utils import vllm_utils


def _install_fake_vllm_topk(monkeypatch):
    """Install a CUDA-graph-safe PyTorch reference for vllm_ops.top_k_per_row_decode when vllm is absent."""
    if getattr(vllm_utils, "vllm_ops", None) is not None:
        return

    def _top_k_per_row_decode(logits, next_n, lengths, out_indices, num_rows, stride, _unused, topk):
        # Match vllm_ops semantics: rows with length <= topk are handled by _paged_topk_transform/_sort_candidates;
        # rows with length > topk select top-k valid indices in [0, length).
        width = logits.shape[1]
        col = torch.arange(width, device=logits.device, dtype=torch.int32)[None, :]
        mask = col < lengths[:, None]
        masked = torch.where(mask, logits, torch.full_like(logits, float("-inf")))
        k = min(topk, width)
        idx = masked.topk(k, dim=1, sorted=False).indices.to(torch.int32)
        out_indices[:, :k].copy_(idx)

    monkeypatch.setattr(vllm_utils, "vllm_ops", SimpleNamespace(top_k_per_row_decode=_top_k_per_row_decode))


def test_decode_indexer_chunk_and_next_n_env_flags(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", raising=False)
    monkeypatch.delenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", raising=False)

    assert _decode_indexer_group_next_n_enabled() is True
    # 256 MiB budget -> 1M cap gives 32 rows (next_n=2) or 64 rows (next_n=1).
    assert _resolve_decode_indexer_rows_per_chunk(352, 1048576, next_n=2) == 32
    assert _resolve_decode_indexer_rows_per_chunk(352, 1048576, next_n=1) == 64
    assert _resolve_decode_indexer_rows_per_chunk(352, 524288, next_n=2) == 64
    assert _resolve_decode_indexer_rows_per_chunk(352, 524288, next_n=1) == 128
    assert _resolve_decode_indexer_rows_per_chunk(20, 1048576, next_n=2) == 20
    assert _resolve_decode_indexer_rows_per_chunk(256, 2048, next_n=2) == 256

    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", "16")
    assert _resolve_decode_indexer_rows_per_chunk(352, 1048576, next_n=2) == 16
    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", "0")
    assert _resolve_decode_indexer_rows_per_chunk(352, 1048576, next_n=2) == 352

    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", "0")
    assert _decode_indexer_group_next_n_enabled() is False
    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", "bad")
    with pytest.raises(ValueError):
        _decode_indexer_group_next_n_enabled()


def test_init_decoder_state_compacts_active_indexer_metadata_and_handles_all_skipped():
    def _make_state(q_lens, ready_lens, has_output, window=128):
        state = DeepseekV41InferStateInfo()
        state.is_prefill = True
        state.b_req_idx = torch.tensor([10 + i for i in range(len(q_lens))], dtype=torch.int32)
        state.b_q_seq_len = torch.tensor(q_lens, dtype=torch.int32)
        state.b_ready_cache_len = torch.tensor(ready_lens, dtype=torch.int32)
        state.b_seq_len = state.b_q_seq_len + state.b_ready_cache_len
        state.b1_cu_q_seq_len = torch.nn.functional.pad(state.b_q_seq_len.cumsum(0), (1, 0))
        state.b_q_start_loc = state.b1_cu_q_seq_len[:-1]
        state.max_q_seq_len = max(q_lens)
        state.max_kv_seq_len = int(state.b_seq_len.max().item())
        state.total_token_num = int(state.b_seq_len.sum().item())
        state.batch_size = len(q_lens)
        total_q = sum(q_lens)
        state.input_ids = torch.arange(total_q, dtype=torch.int64)
        state.mem_index = torch.arange(total_q, dtype=torch.int32)
        pos_parts = [torch.arange(r, r + q, dtype=torch.int32) for q, r in zip(q_lens, ready_lens)]
        state.position_ids = torch.cat(pos_parts)
        state.dsv4_sparse_req_idx = torch.repeat_interleave(state.b_req_idx, state.b_q_seq_len)
        state._dsv4_token_to_batch_idx = torch.repeat_interleave(
            torch.arange(len(q_lens), dtype=torch.int32), state.b_q_seq_len
        )
        for name in (
            "position_cos_sliding",
            "position_sin_sliding",
            "position_cos_compress",
            "position_sin_compress",
        ):
            setattr(state, name, torch.zeros((total_q, 4)))
        state.dsv4_swa_write_slots = torch.arange(total_q, dtype=torch.int32)
        state.dsv4_swa_runtime_write_slots = torch.arange(total_q, dtype=torch.int32)
        state.dsv4_swa_indices = torch.full((total_q, window), -1, dtype=torch.int32)
        state.dsv4_swa_lengths = torch.ones((total_q,), dtype=torch.int32)
        state.dsv4_image_left = None
        state.dsv4_image_right = None
        state.v41_sparse_selection = None
        state.candidate_block_indices = None
        state.att_state_manager = SimpleNamespace(
            get_state=lambda **kwargs: SimpleNamespace(config=SimpleNamespace(window_size=window))
        )
        state.att_state_role = "main"
        state.first_logical_layer_id = 0
        state.prefill_att_state = SimpleNamespace(init_state=lambda: None, HOLD_SWA_SLOT=0)
        state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=999)
        state.b_prefill_has_output_cpu = list(has_output)
        state.prefill_tail_token_num = sum(min(q, window) for q, keep in zip(q_lens, has_output) if keep)
        state.yoco_decoder_tail_slice = True
        return state

    # Mixed batch: req0 is a 500K intermediate chunk (skipped), req1 is a 2K finishing req, req2 is 300K skipped, req3 is 1.5K finishing.
    st = _make_state(
        q_lens=[256, 200, 256, 100],
        ready_lens=[500000, 1800, 300000, 1400],
        has_output=[False, True, False, True],
    )
    rows = st.init_decoder_state()
    dec = st.decoder_state
    assert rows.numel() == 128 + 100
    # Uncompacted scheduler/SWA/DSpark fields stay intact.
    assert dec.b_q_seq_len.tolist() == [0, 128, 0, 100]
    assert dec.decoder_active_req_indices.tolist() == [1, 3]
    # Compact indexer metadata drops the 500K & 300K skipped requests!
    assert dec.max_kv_seq_len == 2000
    assert dec.total_token_num == 2000 + 1500
    assert dec.indexer_b_req_idx.tolist() == [11, 13]
    assert dec.indexer_b_seq_len.tolist() == [2000, 1500]
    assert dec.indexer_token_to_batch_idx[:128].tolist() == [0] * 128
    assert dec.indexer_token_to_batch_idx[128:].tolist() == [1] * 100

    # All-skipped batch safely falls back to 1-row HOLD dummy decoder state and sets decoder_is_dummy=True.
    st_all_skip = _make_state(q_lens=[256, 256], ready_lens=[500000, 300000], has_output=[False, False])
    dummy_rows = st_all_skip.init_decoder_state()
    assert st_all_skip.decoder_is_dummy is True
    assert dummy_rows == slice(0, 1)
    assert st_all_skip.decoder_state.batch_size == 1
    assert st_all_skip.decoder_state.max_kv_seq_len == 1
    assert st_all_skip.decoder_state.b_req_idx.tolist() == [999]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_c4_indexer_page_table_zero_inactive_false_writes_only_active_and_sentinel():
    device = "cuda"
    hold_id = 3
    page_cap = 260  # spans >2 BLOCK_PAGES (128) to exercise early-exit CTA path
    req_to_token = torch.zeros((4, page_cap * 64 * 2), dtype=torch.int32, device=device)
    # Give req 0 slots mapped cleanly to physical pages 10, 11, 12...
    req_to_token[0] = torch.arange(page_cap * 64 * 2, dtype=torch.int32, device=device) + 10 * 128
    req_to_token[1] = torch.arange(page_cap * 64 * 2, dtype=torch.int32, device=device) + 40 * 128

    token_req_idx = torch.tensor([0, 1, hold_id, 0], dtype=torch.int32, device=device)
    c4_lengths = torch.tensor([130, 1, 200, 0], dtype=torch.int32, device=device)  # 3 pages, 1 page, HOLD, 0-len

    sentinel_poison = -77
    out = torch.full((4, page_cap), sentinel_poison, dtype=torch.int32, device=device)
    build_c4_indexer_page_table(
        token_req_idx,
        c4_lengths,
        page_cap * 64,
        req_to_token,
        hold_id,
        out=out,
        compress_ratio=2,
        zero_inactive=False,
    )
    # Row 0: active pages 0, 1, 2 written; pages >= 3 left untouched (sentinel_poison)!
    assert out[0, :3].tolist() == [10, 11, 12]
    assert (out[0, 3:] == sentinel_poison).all()
    # Row 1: active page 0 written; pages >= 1 left untouched.
    assert out[1, 0].item() == 40
    assert (out[1, 1:] == sentinel_poison).all()
    # Row 2 (HOLD): col 0 written as sentinel 0; cols >= 1 untouched.
    assert out[2, 0].item() == 0
    assert (out[2, 1:] == sentinel_poison).all()
    # Row 3 (zero-len non-HOLD): col 0 written as sentinel 0; cols >= 1 untouched.
    assert out[3, 0].item() == 0
    assert (out[3, 1:] == sentinel_poison).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_decode_next2_groups_cuda_matches_cpu_across_ragged_cases():
    hold_id = 99
    # Ragged MTP: req0 (3), req1 (1), req2 (4), HOLD (2), req3 (2, reverse order), req4 (5 across chunk boundary), HOLD
    req_list = [0, 0, 0, 1, 2, 2, 2, 2, hold_id, hold_id, 3, 3, 4, 4, 4, 4, 4, hold_id]
    len_list = [65, 66, 67, 120, 0, 1, 2, 3, 0, 0, 200, 195, 10, 11, 12, 13, 14, 0]
    req_cpu = torch.tensor(req_list, dtype=torch.int32)
    len_cpu = torch.tensor(len_list, dtype=torch.int32)

    for rpc in (1, 4, 8, 18):
        cpu_out = pack_decode_next2_groups(req_cpu, len_cpu, rpc, hold_id)
        gpu_out = pack_decode_next2_groups(req_cpu.cuda(), len_cpu.cuda(), rpc, hold_id)
        for c, g in zip(cpu_out, gpu_out):
            torch.testing.assert_close(g.cpu(), c, rtol=0, atol=0)
        # Scheduler context lengths must ALWAYS be >= 1 (avoiding SM90 all-zero scheduler OOB),
        # while grouped_valid_lengths retains exact 0 for HOLD / unused / pos=0 rows.
        assert (gpu_out[2] >= 1).all()
        assert (gpu_out[4] >= 0).all()

    # All-HOLD batch must also emit context_lens >= 1 everywhere and grouped_valid_lengths == 0 everywhere.
    hold_only = torch.full((12,), hold_id, dtype=torch.int32, device="cuda")
    zero_lens = torch.zeros((12,), dtype=torch.int32, device="cuda")
    _, group_max_len, ctx_lens, _, grouped_valid, _, _ = pack_decode_next2_groups(hold_only, zero_lens, 4, hold_id)
    assert (group_max_len == 0).all()
    assert (ctx_lens == 1).all()
    assert (grouped_valid == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA H200")
@pytest.mark.parametrize("ratio,layer_idx,candidate_source,cand_blocks", [(2, 2, 20, 2048), (1, 20, 20, 8)])
def test_decode_indexer_next2_chunked_bit_exact_vs_next1_and_cudagraph_replay(
    monkeypatch, ratio, layer_idx, candidate_source, cand_blocks
):
    """Verify bit-exactness of chunked Decode next_n=2 vs next_n=1 AND CUDA-graph long->short->HOLD->long replay."""
    _install_fake_vllm_topk(monkeypatch)
    device = "cuda"
    torch.manual_seed(123)

    H = 32
    D = 128
    page_size = 64
    capacity = 1024  # 16 pages; > 512 topk and > cand_blocks*8 (=64 for L20 build test)
    num_pages = 64
    hold_id = 7
    B = 20

    # Build packed FP8 indexer K cache.
    packed_k = torch.zeros((num_pages, page_size * (D + 4)), dtype=torch.uint8, device=device)
    kv_view = packed_k.view(num_pages, page_size, 1, D + 4)
    kv_view[:, :, 0, :D] = (
        (torch.randn((num_pages, page_size, D), device=device, dtype=torch.bfloat16) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    kv_view[:, :, 0, D:] = (
        (torch.rand((num_pages, page_size, 1), device=device, dtype=torch.float32) * 0.5 + 0.5).view(torch.uint8)
    )

    # Disjoint physical page mappings per request.
    max_full_len = capacity * ratio
    req_to_token = torch.zeros((hold_id + 1, max_full_len), dtype=torch.int32, device=device)
    for rid in range(hold_id):
        # Assign distinct cyclic page indices in [0, num_pages)
        pages_for_req = (torch.arange(capacity // page_size, device=device, dtype=torch.int32) + rid * 7) % num_pages
        slot_base = pages_for_req * page_size * ratio
        full_slots = slot_base[:, None] + torch.arange(page_size * ratio, device=device, dtype=torch.int32)[None, :]
        req_to_token[rid] = full_slots.reshape(-1)

    query_fp8 = (torch.randn((B, H, D), device=device, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
    weights = torch.rand((B, H), device=device, dtype=torch.float32)

    net_cfg = {
        "compress_ratios": [0] * 40,
        "index_topk": 512,
        "index_n_heads": H,
        "index_head_dim": D,
        "rms_norm_eps": 1e-6,
        "index_source_layer_ids": [2, 8, 14, 20, 24],
        "candidate_source_layer_id": candidate_source,
        "candidate_topk_blocks": cand_blocks,
    }
    net_cfg["compress_ratios"][layer_idx] = ratio
    net_cfg["compress_ratios"][24] = 1

    indexer = DeepseekV41IndexInfer(layer_idx, net_cfg)
    indexer.alloc_tensor = lambda shape, dtype, device=device: torch.empty(shape, dtype=dtype, device=device)
    monkeypatch.setattr(indexer, "_project_indexer_q", lambda x, ql, st, lw: (query_fp8, weights))

    def _make_infer_state(req_ids, pos_ids):
        st = DeepseekV41InferStateInfo()
        st.is_prefill = False
        st.max_kv_seq_len = max_full_len
        st.total_token_num = max_full_len
        st.dsv4_sparse_req_idx = torch.tensor(req_ids, dtype=torch.int32, device=device)
        st.b_req_idx = st.dsv4_sparse_req_idx
        st.position_ids = torch.tensor(pos_ids, dtype=torch.int32, device=device)
        st.req_manager = SimpleNamespace(req_to_token_indexs=req_to_token, HOLD_REQUEST_ID=hold_id)
        st.get_compressed_kv_state = lambda lid: SimpleNamespace(
            config=SimpleNamespace(compress_ratio=ratio, block_token_size=page_size * ratio)
        )
        st.get_compressed_kv_view = lambda lid: SimpleNamespace(indexer_k=packed_k)
        st.candidate_block_indices = None
        return st

    # Scenarios to replay sequentially (long -> short -> all-HOLD -> singletons -> long)
    scenarios = [
        # Long ragged MTP (req0: 6, req1: 3, req2: 5, req3: 2, HOLD: 4)
        (
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, hold_id, hold_id, hold_id, hold_id],
            [900, 901, 902, 903, 904, 905, 700, 701, 702, 1000, 1001, 1002, 1003, 1004, 0, 1, 0, 0, 0, 0],
        ),
        # Short batch
        (
            [4, 4, 5, 5, 5, 6, hold_id] + [hold_id] * 13,
            [12, 13, 80, 81, 82, 5, 0] + [0] * 13,
        ),
        # All HOLD
        ([hold_id] * B, [0] * B),
        # All singletons (worst-case num_groups == chunk_len)
        ([i % hold_id for i in range(B)], [600 + i * 10 for i in range(B)]),
        # Back to Long
        (
            [2, 2, 2, 2, 0, 0, 0, 1, 1, 1, 1, 1, 3, 3, 4, 5, 5, 6, 6, hold_id],
            [950, 951, 952, 953, 850, 851, 852, 750, 751, 752, 753, 754, 150, 151, 10, 600, 601, 990, 991, 0],
        ),
    ]

    x_dummy = torch.empty((B, 16), dtype=torch.bfloat16, device=device)

    # Capture ONE CUDA graph for next_n=2 with rows_per_chunk=8 (3 chunks: 8, 8, 4)!
    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", "1")
    monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", "8")

    cap_state = _make_infer_state(scenarios[0][0], scenarios[0][1])
    # Warmup outside graph capture
    indexer._select_indices(x_dummy, x_dummy, cap_state, None)
    cap_state.indexer_metadata = None
    torch.cuda.synchronize()

    # Capture with fresh state (simulating LightLLM CUDA graph capture)
    graph_state = _make_infer_state(scenarios[0][0], scenarios[0][1])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_slots, graph_lens = indexer._select_indices(x_dummy, x_dummy, graph_state, None)
        if layer_idx == 20:
            sparse_indexer = DeepseekV41IndexInfer(24, net_cfg)
            sparse_indexer.alloc_tensor = indexer.alloc_tensor
            monkeypatch.setattr(sparse_indexer, "_project_indexer_q", lambda x, ql, st, lw: (query_fp8, weights))
            sparse_slots, sparse_lens = sparse_indexer._select_indices(x_dummy, x_dummy, graph_state, None)
    torch.cuda.synchronize()

    # Replay every scenario and compare bit-exact against eager next_n=1 reference!
    for idx, (req_ids, pos_ids) in enumerate(scenarios):
        # Stage inputs into captured graph tensors (just like copy_for_cuda_graph)
        graph_state.dsv4_sparse_req_idx.copy_(torch.tensor(req_ids, dtype=torch.int32, device=device))
        graph_state.position_ids.copy_(torch.tensor(pos_ids, dtype=torch.int32, device=device))
        graph.replay()
        torch.cuda.synchronize()

        # Eager next_n=1 reference (unchunked)
        monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_GROUP_NEXT_N", "0")
        monkeypatch.setenv("LIGHTLLM_DECODE_INDEXER_ROWS_PER_CHUNK", "0")
        ref_state = _make_infer_state(req_ids, pos_ids)
        ref_slots, ref_lens = indexer._select_indices(x_dummy, x_dummy, ref_state, None)
        torch.testing.assert_close(graph_lens, ref_lens, rtol=0, atol=0, msg=f"scenario {idx} lens mismatch")
        torch.testing.assert_close(graph_slots, ref_slots, rtol=0, atol=0, msg=f"scenario {idx} slots mismatch")
        if layer_idx == 20:
            torch.testing.assert_close(
                graph_state.candidate_block_indices,
                ref_state.candidate_block_indices,
                rtol=0,
                atol=0,
                msg=f"scenario {idx} candidates mismatch",
            )
            ref_sparse = DeepseekV41IndexInfer(24, net_cfg)
            ref_sparse.alloc_tensor = indexer.alloc_tensor
            monkeypatch.setattr(ref_sparse, "_project_indexer_q", lambda x, ql, st, lw: (query_fp8, weights))
            ref_s_slots, ref_s_lens = ref_sparse._select_indices(x_dummy, x_dummy, ref_state, None)
            torch.testing.assert_close(
                sparse_lens, ref_s_lens, rtol=0, atol=0, msg=f"scenario {idx} sparse lens mismatch"
            )
            torch.testing.assert_close(
                sparse_slots, ref_s_slots, rtol=0, atol=0, msg=f"scenario {idx} sparse slots mismatch"
            )
