from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from lightllm.common.attention.backends.qsa.qsa_fp8kv.utils import qsa_fp8_fa3_attention
from lightllm.common.attention.backends.qsa.qsa_noquant.utils import qsa_fa3_attention
from lightllm.models.qwen4_moe.layer_infer.indexer import Qwen4QSAIndexer
from lightllm.utils.device_utils import is_hopper
from lightllm.utils.sgl_utils import flash_attn_with_kvcache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_hopper() or flash_attn_with_kvcache is None,
    reason="QSA FA3 requires a Hopper GPU and sgl_kernel",
)


@pytest.mark.parametrize("dtype,fp8", [(torch.float16, False), (torch.bfloat16, True)])
def test_qsa_fa3_graph_matches_sdpa_with_changed_selection(dtype, fp8):
    torch.manual_seed(437)
    slots, width, dim = 4096, 2051, 256
    query = torch.randn(3, 9, dim, device="cuda", dtype=dtype)[:, :-1]
    key, value = torch.randn(slots, 4, dim, device="cuda", dtype=dtype).chunk(2, dim=1)
    reference_key, reference_value = key.float(), value.float()
    kv_descales = None
    if fp8:
        k_scale, v_scale = 0.0625, 0.025
        kv_descales = torch.tensor([[k_scale] * 2, [v_scale] * 2], dtype=torch.float32, device="cuda")
        key = (reference_key / k_scale).to(torch.float8_e4m3fn)
        value = (reference_value / v_scale).to(torch.float8_e4m3fn)
        reference_key, reference_value = key.float() * k_scale, value.float() * v_scale
        key, value = key.view(torch.uint8), value.view(torch.uint8)
    lengths = torch.tensor([0, 73, width], dtype=torch.int32, device="cuda")
    pages = torch.randint(slots, (3, width), dtype=torch.int32, device="cuda")

    def attend():
        if fp8:
            return qsa_fp8_fa3_attention(
                query=query,
                key=key,
                value=value,
                page_table=pages,
                cache_seqlens=lengths,
                kv_descales=kv_descales,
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
            )
        )
        cache = torch.randn(8192, 128, dtype=torch.bfloat16, device="cuda")
        pages = torch.randperm(8192, device="cuda").reshape(4, -1)
        table = (pages[:, :, None] * 4 + torch.arange(4, device="cuda")).reshape(4, -1).int()
        for tokens in (4 * world, 4 * world + 1):
            query = torch.randn(tokens, 4, 128, dtype=cache.dtype, device="cuda")
            batch = SimpleNamespace(
                q_req_idx=(torch.arange(tokens, device="cuda") // 4 % 4).int(),
                q_kv_seq_len=torch.full((tokens,), table.shape[1], device="cuda", dtype=torch.int32),
                req_to_token_indexs=table,
            )
            indexer.select_sharded(
                query=query,
                cache=cache,
                batch=batch,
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
                    batch=batch,
                    decode=True,
                    max_visible_length=None,
                    pool_slot_stride=4,
                    tp_world_size=world,
                    tp_rank=rank,
                    dist_group=dist.group.WORLD,
                )
            batch.q_kv_seq_len.copy_((torch.arange(tokens, device="cuda") * 137 + 19) % table.shape[1])
            batch.q_req_idx.add_(1).remainder_(4)
            expected = indexer.select_sharded(
                query=query,
                cache=cache,
                batch=batch,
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
