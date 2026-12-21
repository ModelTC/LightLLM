from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from lightllm.common.attention.backend.backend import AttentionBuildInfo
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_head import FP8PerHeadQSAAttConfig
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_head.fa3_decode import FP8PerHeadFA3QSADecodeBackend
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_head.fa3_prefill import FP8PerHeadFA3QSAPrefillBackend
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_head.utils import qsa_fp8_per_head_fa3_attention
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_tensor import FP8PerTensorQSAAttConfig
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_tensor.fa3_decode import FP8PerTensorFA3QSADecodeBackend
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_tensor.fa3_prefill import (
    FP8PerTensorFA3QSAPrefillBackend,
)
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_tensor.utils import qsa_fp8_per_tensor_fa3_attention
from lightllm.common.attention.backend.backends.qsa.qsa_noquant import QSAAttConfig
from lightllm.common.attention.backend.backends.qsa.qsa_noquant.fa3_decode import FA3QSADecodeBackend
from lightllm.common.attention.backend.backends.qsa.qsa_noquant.fa3_prefill import FA3QSAPrefillBackend
from lightllm.common.attention.backend.backends.qsa.qsa_noquant.utils import qsa_fa3_attention
from lightllm.common.attention.backend.backends.qsa.utils import (
    build_qsa_decode_att_seq_len,
    build_qsa_prefill_att_seq_len,
)
from lightllm.models.qwen4_moe.infer_struct import PackedBatchMetadata
from lightllm.models.qwen4_moe.layer_infer.indexer import Qwen4QSAIndexer
from lightllm.utils.device_utils import is_hopper
from lightllm.utils.sgl_utils import flash_attn_with_kvcache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_hopper() or flash_attn_with_kvcache is None,
    reason="QSA FA3 requires a Hopper GPU and sgl_kernel",
)


@pytest.mark.parametrize(
    "dtype,variant",
    [
        (torch.float16, "noquant"),
        (torch.bfloat16, "fp8_per_tensor"),
        (torch.bfloat16, "fp8_per_head"),
        (torch.bfloat16, "fp8_per_head_qscale"),
    ],
)
def test_qsa_fa3_graph_matches_sdpa_with_changed_selection(dtype, variant):
    torch.manual_seed(437)
    slots, width, dim = 4096, 2051, 256
    query = torch.randn(3, 9, dim, device="cuda", dtype=dtype)[:, :-1]
    key, value = torch.randn(slots, 4, dim, device="cuda", dtype=dtype).chunk(2, dim=1)
    reference_key, reference_value = key.float(), value.float()
    kv_descales = None
    q_scale = None
    fp8 = variant != "noquant"
    if variant == "fp8_per_tensor":
        k_scale, v_scale = 0.0625, 0.025
        kv_descales = torch.tensor([[k_scale] * 2, [v_scale] * 2], dtype=torch.float32, device="cuda")
        key = (reference_key / k_scale).to(torch.float8_e4m3fn)
        value = (reference_value / v_scale).to(torch.float8_e4m3fn)
        reference_key, reference_value = key.float() * k_scale, value.float() * v_scale
        key, value = key.view(torch.uint8), value.view(torch.uint8)
    elif variant in ("fp8_per_head", "fp8_per_head_qscale"):
        k_scale = torch.tensor([0.0625, 0.03125], dtype=torch.float32, device="cuda")
        v_scale = torch.tensor([0.025, 0.05], dtype=torch.float32, device="cuda")
        kv_descales = torch.stack((k_scale, v_scale), dim=0)
        key = (reference_key / k_scale[None, :, None]).to(torch.float8_e4m3fn)
        value = (reference_value / v_scale[None, :, None]).to(torch.float8_e4m3fn)
        reference_key = key.float() * k_scale[None, :, None]
        reference_value = value.float() * v_scale[None, :, None]
        key, value = key.view(torch.uint8), value.view(torch.uint8)
        if variant == "fp8_per_head_qscale":
            fp8_max = torch.finfo(torch.float8_e4m3fn).max
            q_scale = query.abs().reshape(query.shape[0], 2, -1).amax(dim=(0, 2)).float().clamp_min(1e-6) / fp8_max
    lengths = torch.tensor([0, 73, width], dtype=torch.int32, device="cuda")
    pages = torch.randint(slots, (3, width), dtype=torch.int32, device="cuda")

    def attend():
        if variant == "fp8_per_tensor":
            return qsa_fp8_per_tensor_fa3_attention(
                query=query,
                key=key,
                value=value,
                page_table=pages,
                cache_seqlens=lengths,
                kv_descales=kv_descales,
            )
        if variant in ("fp8_per_head", "fp8_per_head_qscale"):
            return qsa_fp8_per_head_fa3_attention(
                query=query,
                key=key,
                value=value,
                page_table=pages,
                cache_seqlens=lengths,
                kv_descales=kv_descales,
                q_scale=q_scale,
            )
        return qsa_fa3_attention(
            query=query,
            key=key,
            value=value,
            page_table=pages,
            cache_seqlens=lengths,
        )

    attend()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = attend()
    lengths.copy_(torch.tensor([2048, 0, 17], dtype=torch.int32, device="cuda"))
    pages.random_(slots)
    pages.masked_fill_(torch.arange(width, device="cuda") >= lengths[:, None], -1)
    graph.replay()

    safe_slots = pages.clamp_min(0)
    expected = F.scaled_dot_product_attention(
        query.float().unsqueeze(2),
        reference_key[safe_slots].transpose(1, 2),
        reference_value[safe_slots].transpose(1, 2),
        attn_mask=(pages >= 0)[:, None, None, :],
        enable_gqa=True,
    ).squeeze(2)
    atol, rtol = (0.035, 0.06) if fp8 else (0.004, 0.02)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)
    assert torch.count_nonzero(actual[1]) == 0
    graph.reset()


def check_tp_selection(rank, world, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method="file://" + rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=120)
    )
    try:
        torch.manual_seed(3519)
        indexer = Qwen4QSAIndexer(
            dict(
                indexer_head_dim=128,
                indexer_n_heads=4,
                indexer_budget=2048,
                indexer_compress_ratio=4,
                rms_norm_eps=1e-6,
            ),
            rotary_dim=64,
        )
        cache = torch.randn(8192, 128, dtype=torch.bfloat16, device="cuda")
        pages = torch.randperm(8192, device="cuda").reshape(4, -1)
        table = (pages[:, :, None] * 4 + torch.arange(4, device="cuda")).reshape(4, -1).int()
        for tokens in (4 * world, 4 * world + 1):
            query = torch.randn(tokens, 4, 128, dtype=cache.dtype, device="cuda")
            q_req_idx = (torch.arange(tokens, device="cuda") // 4 % 4).int()
            q_kv_seq_len = torch.full((tokens,), table.shape[1], device="cuda", dtype=torch.int32)
            indexer.select_sharded(
                query=query,
                cache=cache,
                q_req_idx=q_req_idx,
                q_kv_seq_len=q_kv_seq_len,
                req_to_token_indexs=table,
                decode=True,
                max_visible_length=None,
                pool_slot_stride=4,
                tp_world_size=world,
                tp_rank=rank,
                dist_group=dist.group.WORLD,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = indexer.select_sharded(
                    query=query,
                    cache=cache,
                    q_req_idx=q_req_idx,
                    q_kv_seq_len=q_kv_seq_len,
                    req_to_token_indexs=table,
                    decode=True,
                    max_visible_length=None,
                    pool_slot_stride=4,
                    tp_world_size=world,
                    tp_rank=rank,
                    dist_group=dist.group.WORLD,
                )
            q_kv_seq_len.copy_((torch.arange(tokens, device="cuda") * 137 + 19) % table.shape[1])
            q_req_idx.add_(1).remainder_(4)
            expected = indexer.select_sharded(
                query=query,
                cache=cache,
                q_req_idx=q_req_idx,
                q_kv_seq_len=q_kv_seq_len,
                req_to_token_indexs=table,
                decode=True,
                max_visible_length=None,
                pool_slot_stride=4,
                tp_world_size=1,
                tp_rank=0,
                dist_group=None,
            )
            graph.replay()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA GPUs are required")
def test_qsa_graph_tp_selection_matches_replicated(tmp_path):
    mp.spawn(check_tp_selection, args=(2, str(tmp_path / "qsa-rendezvous")), nprocs=2, join=True)


def test_qsa_att_metadata_builds_b_att_seq_len_independently():
    from types import SimpleNamespace

    hold_req = 7
    compress_ratio, token_budget = 4, 8
    req_manager = SimpleNamespace(HOLD_REQUEST_ID=hold_req)

    # Prefill with merged repeated requests and a HOLD row.
    p_reqs = torch.tensor([1, 1, 2, hold_req], dtype=torch.int32, device="cuda")
    p_lens = torch.tensor([6, 7, 13, 0], dtype=torch.int32, device="cuda")
    p_q_lens = torch.tensor([2, 1, 5, 1], dtype=torch.int32, device="cuda")
    p_state = SimpleNamespace(
        b_req_idx=p_reqs,
        b_seq_len=p_lens,
        b_q_seq_len=p_q_lens,
        input_ids=torch.empty(8, dtype=torch.int64, device="cuda"),
        req_manager=req_manager,
    )
    packed_p = PackedBatchMetadata.prepare(p_reqs, p_lens, p_q_lens, 8, hold_req, decode=False)
    tail_p = packed_p.visible_lengths % compress_ratio
    expected_p = (packed_p.visible_lengths - tail_p).clamp_max(token_budget) + tail_p
    actual_p = build_qsa_prefill_att_seq_len(p_state, compress_ratio=compress_ratio, token_budget=token_budget)
    torch.testing.assert_close(actual_p, expected_p)

    # Decode with multi-row speculative tokens and HOLD padding.
    d_reqs = torch.tensor([0, 0, 0, 3, hold_req], dtype=torch.int32, device="cuda")
    d_lens = torch.tensor([9, 10, 11, 15, 0], dtype=torch.int32, device="cuda")
    d_state = SimpleNamespace(b_req_idx=d_reqs, b_seq_len=d_lens, req_manager=req_manager)
    packed_d = PackedBatchMetadata.prepare(d_reqs, d_lens, None, 5, hold_req, decode=True)
    tail_d = packed_d.visible_lengths % compress_ratio
    expected_d = (packed_d.visible_lengths - tail_d).clamp_max(token_budget) + tail_d
    actual_d = build_qsa_decode_att_seq_len(d_state, compress_ratio=compress_ratio, token_budget=token_budget)
    torch.testing.assert_close(actual_d, expected_d)

    # Verify backend create_att_metadata works directly without Qwen4 metadata.
    build_info = AttentionBuildInfo(
        page_size=4,
        max_seq_len=32,
        graph_max_batch_size=8,
        diverse_mode=False,
        max_decode_rows=8,
        graph_max_kv_seq_len=32,
        max_decode_rows_per_request=1,
        dynamic_verify=False,
    )
    for cfg_cls, pre_cls, dec_cls in (
        (QSAAttConfig, FA3QSAPrefillBackend, FA3QSADecodeBackend),
        (FP8PerTensorQSAAttConfig, FP8PerTensorFA3QSAPrefillBackend, FP8PerTensorFA3QSADecodeBackend),
        (FP8PerHeadQSAAttConfig, FP8PerHeadFA3QSAPrefillBackend, FP8PerHeadFA3QSADecodeBackend),
    ):
        cfg = cfg_cls(
            num_heads=4, head_dim=128, dtype=torch.bfloat16, compress_ratio=compress_ratio, token_budget=token_budget
        )
        torch.testing.assert_close(
            pre_cls("main", 0, cfg, build_info).create_att_metadata(p_state).q_att_seq_len, expected_p
        )
        torch.testing.assert_close(
            dec_cls("main", 0, cfg, build_info).create_att_metadata(d_state).q_att_seq_len, expected_d
        )
