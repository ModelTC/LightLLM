import pytest
import torch

from lightllm.common.attention.backend.kernels.qsa.compress import pool_with_ring
from lightllm.models.qwen4_moe.infer_struct import PackedBatchMetadata
from lightllm.models.qwen4_moe.layer_infer.indexer import Qwen4QSAIndexer, _load_flashinfer_topk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_long_context_grouped_selection_keeps_visible_pools_and_tail():
    torch.manual_seed(337)
    context = 1048579
    indexer = Qwen4QSAIndexer(
        dict(indexer_head_dim=128, indexer_n_heads=4, indexer_budget=2048, indexer_compress_ratio=4, rms_norm_eps=1e-6),
        rotary_dim=64,
    )
    cache = torch.rand(context // 4, 128, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(context, device="cuda", dtype=torch.int32)
    aligned = context - context % 4
    table = torch.stack((slots, torch.cat((slots[:aligned].roll(4), slots[aligned:]))))
    queries = torch.rand(4, 4, 128, device="cuda", dtype=cache.dtype) - 0.2
    requests = torch.tensor([0, 0, 1, 0], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([3, 2047, 262147, context], dtype=torch.int32, device="cuda")
    selected = indexer.select(queries, cache, requests, lengths, table, query_chunk_size=3, physical_stride=4)
    for query, ids, request, length in zip(queries, selected, requests.tolist(), lengths.tolist()):
        full = length // 4
        slots = table[request, :length]
        key_rows = slots[3 : full * 4 : 4].long() // 4
        scores = (query.float() @ cache[key_rows].float().T).relu().sum(0)
        heads = scores.topk(min(full, 512)).indices
        pools = slots[: full * 4].view(-1, 4)[heads].flatten()
        expected = torch.cat((pools, slots[full * 4 :])).sort().values
        torch.testing.assert_close(ids[ids >= 0].sort().values, expected)


@pytest.mark.parametrize("stride", [1, 4])
def test_pool_ring_rewrites_rejected_suffix_with_graph(stride):
    torch.manual_seed(2437)
    dim, dtype = 128, torch.bfloat16
    cache = torch.empty(32 // stride, dim, dtype=dtype, device="cuda")
    ring = torch.zeros(2, 7, dim + 8, dtype=dtype, device="cuda")
    norm = torch.randn(dim, dtype=dtype, device="cuda") * 0.1
    table = (torch.randperm(8, device="cuda")[:, None] * 4 + torch.arange(4, device="cuda")).view(1, -1).int()
    raw = torch.randn(8, dim, dtype=dtype, device="cuda")
    angle = torch.randn(8, 2, device="cuda").repeat(1, 2)
    cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)

    def make_metadata(start, end):
        return PackedBatchMetadata.prepare(
            torch.tensor([0], device="cuda", dtype=torch.int32),
            torch.tensor([end], device="cuda", dtype=torch.int32),
            torch.tensor([end - start], device="cuda", dtype=torch.int32),
            end - start,
            1,
        )

    def pool(start, end, metadata):
        pool_with_ring(
            raw_keys=raw[start:end],
            indexer_tail=ring,
            pooled_keys=cache,
            pool_slot_stride=stride,
            key_norm_weight=norm,
            compress_ratio=4,
            eps=1e-6,
            position_cos=cos[start:end],
            position_sin=sin[start:end],
            mem_index=table[0, start:end],
            q_req_idx=metadata.query_rows,
            q_kv_seq_len=metadata.visible_lengths,
            b1_cu_q_seq_len=metadata.b1_cu_q_seq_len,
            active_req_idx=metadata.active_rows,
            active_kv_seq_len=metadata.key_lengths,
        )

    pool(0, 5, make_metadata(0, 5))
    first = cache[table[0, 3] // stride].clone()
    suffix_metadata = make_metadata(5, 8)
    pool(5, 8, suffix_metadata)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pool(5, 8, suffix_metadata)
    raw[5:].normal_()
    graph.replay()

    pooled = raw[4:].float().mean(0).to(dtype).float()
    expected = (pooled * torch.rsqrt(pooled.square().mean() + 1e-6) * (1 + norm.float())).to(dtype)
    left, right = expected[:4].chunk(2)
    expected[:4] = expected[:4] * cos[4] + torch.cat((-right, left)) * sin[4]
    torch.testing.assert_close(cache[table[0, 7] // stride], expected, atol=0, rtol=0)
    torch.testing.assert_close(cache[table[0, 3] // stride].float(), first.float(), atol=0, rtol=0)
    graph.reset()


def test_flashinfer_ragged_graph_respects_visible_length_and_tie_break():
    if torch.cuda.get_device_capability() != (9, 0) or _load_flashinfer_topk() is None:
        pytest.skip("FlashInfer graph-safe TopK on Hopper is required")
    torch.manual_seed(3987)
    indexer = Qwen4QSAIndexer(
        dict(indexer_head_dim=128, indexer_n_heads=4, indexer_budget=2048, indexer_compress_ratio=4, rms_norm_eps=1e-6),
        rotary_dim=64,
    )
    cache = torch.zeros(4096, 128, dtype=torch.bfloat16, device="cuda")
    cache[:, 0] = torch.randint(8, (4096,), device="cuda")
    query = cache.new_zeros((3, 4, 128))
    query[:, 0, 0] = 1
    table = torch.arange(4096 * 4, dtype=torch.int32, device="cuda").view(1, -1)
    requests = torch.zeros(3, dtype=torch.int32, device="cuda")
    visible = torch.zeros_like(requests)

    def select():
        return indexer.select(query, cache, requests, visible, table, query_chunk_size=2, physical_stride=4)

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = select()
    visible.copy_(torch.tensor([3, 2047, 12003], dtype=torch.int32, device="cuda"))
    cache[3000:, 0] = 100
    graph.replay()
    for row, length in enumerate((3, 2047)):
        torch.testing.assert_close(selected[row, :length].sort().values, table[0, :length])
        assert (selected[row, length:] == -1).all()
    ranked = torch.argsort(cache[:3000, 0].float(), descending=True, stable=True)[:512]
    pools = table[0, :12000].view(3000, 4)[ranked].flatten()
    expected = torch.cat((pools, table[0, 12000:12003]))
    torch.testing.assert_close(selected[2].sort().values, expected.sort().values)
    graph.reset()
