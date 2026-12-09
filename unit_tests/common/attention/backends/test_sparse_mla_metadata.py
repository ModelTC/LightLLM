"""Sparse MLA decode state: per-step lengths and the storage kept for CUDA graph replays."""

import sys
from types import SimpleNamespace

import pytest
import torch

from unit_tests.common.attention.backends.step_fixture import make_infer_state
from lightllm.common.attention.backends.sparse_mla import SparseMLAAttConfig
from lightllm.common.attention.backends.sparse_mla.fa3_decode import FA3SparseMLADecodeBackend
from lightllm.common.attention.backends.cx_swa import CxSWAAttConfig
from lightllm.common.attention.backends.cx_swa.flashmla_decode import FlashMLACxSWADecodeBackend
from lightllm.common.basemodel.infer_struct import GraphMode
from unit_tests.common.attention.build_info import build_info

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOPK = 2048


def test_cx_swa_allocates_separate_metadata_only_for_capture(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "flash_mla",
        SimpleNamespace(get_mla_metadata=lambda: (object(), None)),
    )
    config = CxSWAAttConfig(
        num_heads=64,
        v_head_dim=512,
        softmax_scale=0.1,
        dtype=torch.bfloat16,
        compress_ratio=4,
    )
    backend = FlashMLACxSWADecodeBackend(role="main", att_config=config, build_info=build_info(), microbatch_index=0)
    for mode in (GraphMode.EAGER, GraphMode.CAPTURE, GraphMode.REPLAY):
        state = backend.create_att_metadata(SimpleNamespace(graph_mode=mode))
        if mode is GraphMode.CAPTURE:
            assert state.capture_sched_meta is not state.sched_meta
        else:
            assert state.capture_sched_meta is None


def fa3_decode(kpool, causal=True):
    config = SparseMLAAttConfig(
        num_heads=16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=0.1,
        dtype=torch.bfloat16,
        topk=TOPK,
        kpool=kpool,
        causal=causal,
    )
    # The reused slot map is max_decode_rows * max_seq_len. The length cases below exceed the default 8 * 512.
    return FA3SparseMLADecodeBackend(
        role="main",
        att_config=config,
        build_info=build_info(max_seq_len=16384, max_decode_rows=16),
        microbatch_index=0,
    )


def make_batch(lengths, *, capacity=None, microbatch=0):
    cu = torch.arange(len(lengths) + 1, device=DEVICE, dtype=torch.int32)
    width = max(lengths)
    return make_infer_state(
        pad_req_idx=-1,
        req_to_token_indexs=torch.zeros((len(lengths), width), device=DEVICE, dtype=torch.int32),
        b_req_idx=torch.arange(len(lengths), device=DEVICE, dtype=torch.int32),
        b_seq_len=torch.tensor(lengths, device=DEVICE, dtype=torch.int32),
        b_q_seq_len=torch.ones(len(lengths), device=DEVICE, dtype=torch.int32),
        batch_size=len(lengths),
        max_kv_seq_len=max(lengths),
        total_token_num=sum(lengths),
        b1_cu_q_seq_len=cu,
        max_q_seq_len=1,
        cuda_graph_max_kv_seq_len=capacity,
        microbatch_index=microbatch,
    )


def expected_lengths(lengths, kpool):
    # The indexer selects whole kpool pools within the top-k width plus the newest partial pool.
    selected = [min(n // kpool * kpool, TOPK) + n % kpool for n in lengths]
    prefix = [0]
    for n in selected:
        prefix.append(prefix[-1] + n)
    as_tensor = lambda values: torch.tensor(values, device=DEVICE, dtype=torch.int32)  # noqa: E731
    return as_tensor(selected), as_tensor(prefix)


def assert_att_state(att_metadata, lengths, kpool):
    cache_seqlens, cu_seqlens_k = expected_lengths(lengths, kpool)
    assert att_metadata.b1_cu_nsa_seq_len.dtype == torch.int32
    torch.testing.assert_close(att_metadata.nsa_cache_seqlens.int(), cache_seqlens, rtol=0, atol=0)
    torch.testing.assert_close(att_metadata.b1_cu_nsa_seq_len, cu_seqlens_k, rtol=0, atol=0)


@pytest.mark.parametrize("kpool", [1, 4])
def test_fa3_sparse_decode_lengths_follow_the_indexer_selection(kpool):
    lengths = [1, 3, 5, 2047, 2048, 2049, 2051, 2052, 9000]
    att_metadata = fa3_decode(kpool, causal=kpool == 1).create_att_metadata(make_batch(lengths))
    assert_att_state(att_metadata, lengths, kpool)
    assert att_metadata.max_q_seq_len == 1
