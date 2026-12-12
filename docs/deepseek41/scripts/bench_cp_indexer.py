"""Step927 CP4 H200 mixed indexer benchmark with precomputed queries and randomized physical pages."""

import os
import statistics as st
import torch
from types import SimpleNamespace as NS
from lightllm.models.deepseek_v41.layer_infer.indexer import DeepseekV41IndexInfer
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
from lightllm.models.deepseek_v41.triton_kernel import attention


def bench(fn):
    for _ in range(4):
        fn()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(14)]
    ev[0].record()
    for e in ev[1:]:
        fn()
        e.record()
    torch.cuda.synchronize()
    return [round(a.elapsed_time(b), 4) for a, b in zip(ev, ev[1:])]


config = dict(
    compress_ratios=[2] * 20 + [1] * 20,
    index_topk=512,
    index_n_heads=32,
    index_head_dim=128,
    rms_norm_eps=1e-6,
    index_source_layer_ids=[2, 8, 14, 20],
    candidate_source_layer_id=20,
    candidate_topk_blocks=2048,
)


def run(m, n, layer, divisor=2):
    idx = DeepseekV41IndexInfer(layer, config)
    ratio = idx.compress_ratio
    b = 2
    h = 32
    d = 128
    q = torch.randn(m, h, d).to(torch.float8_e4m3fn)
    w = torch.randn(m, h)
    idx._project_indexer_q = lambda *args: (q, w)
    s = DeepseekV41InferStateInfo()
    s.is_prefill = True
    s.cp_plan = NS(local_real_tokens=m - 1)
    s.b_req_idx = torch.arange(b, dtype=torch.int32)
    s.b_seq_len = torch.tensor([n - 13, n // divisor - 17], dtype=torch.int32)
    s.max_kv_seq_len = n
    s.max_q_seq_len = m * 2 + 4
    s.total_token_num = int(s.b_seq_len.sum())
    s.batch_size = b
    p = m // divisor + 1
    s._dsv4_token_to_batch_idx = torch.tensor([0] * p + [1] * (m - p - 1) + [0], dtype=torch.int32)
    s.dsv4_sparse_req_idx = s._dsv4_token_to_batch_idx.clone()
    s.dsv4_sparse_req_idx[-1] = 2
    s.position_ids = torch.cat(
        [
            torch.arange(n - 14 - 4 * (p - 1), n - 13, 4),
            torch.arange(n // divisor - 18 - 4 * (m - p - 2), n // divisor - 17, 4),
            torch.zeros(1),
        ]
    ).int()
    np = b * n // 64 // ratio
    cache = torch.empty(np, 8448, dtype=torch.uint8)
    cache[:, :8192].copy_(torch.randn(np, 8192).to(torch.float8_e4m3fn).view(torch.uint8))
    cache[:, 8192:].view(torch.float32).uniform_(0.01, 2.0)
    table = (
        torch.randperm(np, dtype=torch.int32)[:, None] * (64 * ratio) + torch.arange(64 * ratio, dtype=torch.int32)
    ).reshape(b, n)
    s.req_manager = NS(HOLD_REQUEST_ID=2, req_to_token_indexs=table)
    s.get_compressed_kv_view = lambda _: NS(indexer_k=cache)
    s.get_compressed_kv_state = lambda _: NS(config=NS(block_token_size=64 * ratio, compress_ratio=ratio))

    def call():
        s.indexer_metadata = None
        z, l = idx._select_indices(q, None, s, None)
        return z, l, getattr(s, "candidate_block_indices", None)

    timings = []
    for flag in ["paged", "1"]:
        os.environ["LIGHTLLM_CP_DENSE_INDEXER"] = flag
        out = call()
        torch.cuda.synchronize()
        print(m, n, layer, flag, s.indexer_metadata.dense_mqa, s.indexer_metadata.rows_per_chunk)
        if flag == "paged":
            ref = out
        else:
            for x, y in zip(ref, out):
                if x is not None:
                    print("diff", x.shape, (x != y).sum().item(), (x[:-1] != y[:-1]).sum().item())
                    assert torch.equal(x, y)
        assert s.indexer_metadata.dense_mqa == (
            flag == "1" and layer == 2 and m >= 4096 and m * n >= 2**29 and divisor == 2
        )
        t = bench(call)
        print("ms", t)
        timings.append(st.median(t))
    print("ratio", m, n, layer, timings, round(timings[0] / timings[1], 3))


if __name__ == "__main__":
    attention.get_env_start_args = lambda: NS(run_mode="prefill")
    torch.set_default_device("cuda")
    torch.manual_seed(96)
    for m, n in [
        (8192, 65536),
        (8192, 131072),
        (8192, 131200),
        (8192, 262144),
        (8192, 262272),
        (4096, 262144),
        (8192, 524288),
        (8192, 524416),
        (8192, 1048576),
        (512, 131072),
        (2048, 32768),
    ]:
        run(m, n, 2)
    run(8192, 262144, 2, 8)
    run(8192, 65536, 20)
