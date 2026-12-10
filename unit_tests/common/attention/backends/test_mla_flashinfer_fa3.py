"""FlashInfer and FA3 MLA backends: numerics, CUDA graph state and supported AttConfigs."""

import pytest
import torch

from lightllm.common.attention_backend.manager import AttentionBackendManager
from lightllm.common.basemodel.infer_struct import InferStateInfo
from unit_tests.common.attention.backends.attention_runner import (
    init_backend,
    shared_workspace,
)

from unit_tests.common.attention.backends.step_fixture import (
    configure_infer_state,
    make_infer_state,
)
from lightllm.common.attention_backend.backends.mla import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
    MLAPrefillAttConfig,
    MLAPrefillAttInputs,
)
from lightllm.common.attention_backend.backends.mla.fa3_decode import FA3MLADecodeBackend
from lightllm.common.attention_backend.backends.mla.fa3_prefill import FA3MLAPrefillBackend
from lightllm.common.attention_backend.backends.mla.flashinfer_decode import FlashInferMLADecodeBackend
from lightllm.common.attention_backend.backends.mla.flashinfer_prefill import FlashInferMLAPrefillBackend
from lightllm.common.attention_backend.backends.mla.triton_decode import TritonMLADecodeBackend
from lightllm.common.attention_backend.backends.mla.triton_prefill import TritonMLAPrefillBackend
from unit_tests.common.attention.build_info import build_info

RANK, ROPE, NOPE, V_DIM, SCALE = 512, 64, 128, 128, 0.1


def prefill_config(heads=16, causal=True):
    return MLAPrefillAttConfig(heads, NOPE, ROPE, V_DIM, SCALE, torch.bfloat16, causal=causal)


def decode_config(heads=16, causal=True):
    return MLADecodeAttConfig(heads, RANK, ROPE, SCALE, torch.bfloat16, causal=causal)


def test_non_causal_mla_is_rejected_except_by_fa3():
    for backend in (TritonMLAPrefillBackend, FlashInferMLAPrefillBackend):
        with pytest.raises(NotImplementedError, match="causal"):
            backend.check_att_config_supported("main", prefill_config(causal=False), build_info())
    for backend in (TritonMLADecodeBackend, FlashInferMLADecodeBackend):
        with pytest.raises(NotImplementedError, match="causal"):
            backend.check_att_config_supported("main", decode_config(causal=False), build_info())
    FA3MLAPrefillBackend.check_att_config_supported("main", prefill_config(causal=False), build_info())
    FA3MLAPrefillBackend(
        role="main",
        att_config=prefill_config(causal=False),
        build_info=build_info(),
        microbatch_index=0,
    )
    FA3MLADecodeBackend.check_att_config_supported("main", decode_config(causal=False), build_info())
    FA3MLADecodeBackend(
        role="main",
        att_config=decode_config(causal=False),
        build_info=build_info(),
        microbatch_index=0,
    )


# ---- GPU ----

pytestmark_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def paged_token_map(requests, page_size, max_len, seed=0):
    pages = torch.randperm(
        requests * max_len // page_size,
        device="cuda",
        dtype=torch.int32,
        generator=gen(seed),
    )
    pages = pages.view(requests, -1)
    return (pages[:, :, None] * page_size + torch.arange(page_size, device="cuda")).reshape(requests, max_len)


def make_batch(token_map, req_ids, lengths, *, prefill=False, ready=None, capacity=None, microbatch=0):
    q_lens = [n - r for n, r in zip(lengths, ready)] if prefill else [1] * len(lengths)
    cu = lambda xs: torch.tensor([0, *xs], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)  # noqa: E731
    return make_infer_state(
        req_to_token_indexs=token_map,
        b_req_idx=torch.tensor(req_ids, device="cuda", dtype=torch.int32),
        b_seq_len=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        batch_size=len(lengths),
        max_kv_seq_len=max(lengths),
        total_token_num=sum(lengths),
        b1_cu_q_seq_len=cu(q_lens),
        b1_cu_kv_seq_len=cu(lengths),
        b_q_start_loc=cu(q_lens)[:-1],
        b_ready_cache_len=torch.tensor(ready or [n - 1 for n in lengths], device="cuda", dtype=torch.int32),
        max_q_seq_len=max(q_lens),
        pad_req_idx=7,
        cuda_graph_max_kv_seq_len=capacity,
        microbatch_index=microbatch,
    )


def prefill_reference(q, k_nope, k_rope, v, lengths, ready, causal=True):
    out, q_off, kv_off = [], 0, 0
    for length, cached in zip(lengths, ready):
        count = length - cached
        keys = torch.cat(
            (
                k_nope[kv_off : kv_off + length],
                k_rope[kv_off : kv_off + length].expand(-1, q.shape[1], -1),
            ),
            -1,
        )
        scores = torch.einsum("qhd,khd->hqk", q[q_off : q_off + count].float(), keys.float()) * SCALE
        if causal:
            mask = torch.arange(length, device="cuda")[None, :] <= torch.arange(cached, length, device="cuda")[:, None]
            scores = scores.masked_fill(~mask[None], float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v[kv_off : kv_off + length].float()))
        q_off, kv_off = q_off + count, kv_off + length
    return torch.cat(out)


def decode_reference(q_nope, q_rope, cache, token_map, req_ids, lengths):
    out = []
    for row, (req_id, length) in enumerate(zip(req_ids, lengths)):
        kv = cache[token_map[req_id, :length].long(), 0].float()
        scores = (q_nope[row].float() @ kv[:, :RANK].T + q_rope[row].float() @ kv[:, RANK:].T) * SCALE
        out.append(scores.softmax(-1) @ kv[:, :RANK])
    return torch.stack(out)


def prefill_inputs(lengths, ready, heads=16):
    rows = sum(n - r for n, r in zip(lengths, ready))
    kv_tokens = sum(lengths)
    return MLAPrefillAttInputs(
        q=torch.randn(
            rows,
            heads,
            NOPE + ROPE,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen(2),
        ),
        k_nope=torch.randn(
            kv_tokens,
            heads,
            NOPE,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen(3),
        ),
        k_rope=torch.randn(kv_tokens, 1, ROPE, device="cuda", dtype=torch.bfloat16, generator=gen(4)),
        v=torch.randn(
            kv_tokens,
            heads,
            V_DIM,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen(5),
        ),
    )


def model_capacities(page_size=16, max_seq_len=512, **extra):
    """Capacities register_backends would copy onto a backend. Page indices cover every decode row."""
    return dict(page_size=page_size, max_seq_len=max_seq_len, graph_max_batch_size=8, max_decode_rows=8, **extra)


def model_fields():
    return dict(attention_backend_manager=AttentionBackendManager())


@pytestmark_cuda
@pytest.mark.parametrize("backend", ["flashinfer", "fa3"])
def test_prefill_with_cached_prefix_matches_reference(backend):
    lengths, ready = [33, 9, 259], [16, 5, 128]
    batch = make_batch(paged_token_map(3, 1, 512), [2, 0, 1], lengths, prefill=True, ready=ready)
    state = configure_infer_state(batch, **model_fields())
    capacities = model_capacities(page_size=1)
    if backend == "flashinfer":
        pytest.importorskip("flashinfer")
        backend = init_backend(FlashInferMLAPrefillBackend, prefill_config(), **capacities)
    else:
        backend = init_backend(FA3MLAPrefillBackend, prefill_config(), **capacities)
    inputs = prefill_inputs(lengths, ready)
    out = torch.empty(inputs.q.shape[0], 16, V_DIM, device="cuda", dtype=torch.bfloat16)
    shared_workspace(backend, state)
    assert backend.forward(InferStateInfo(), backend.create_att_metadata(state), inputs, out=out) is out
    expected = prefill_reference(inputs.q, inputs.k_nope, inputs.k_rope, inputs.v, lengths, ready)
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)


@pytestmark_cuda
@pytest.mark.usefixtures("runtime_start_args")
@pytest.mark.parametrize(
    "backend,page_size",
    [("flashinfer", 1), ("flashinfer", 16), ("fa3", 1), ("fa3", 16)],
)
def test_decode_matches_reference(backend, page_size):
    token_map = paged_token_map(8, page_size, 512)
    cache = torch.randn(8 * 512, 1, RANK + ROPE, device="cuda", dtype=torch.bfloat16, generator=gen(1))
    req_ids, lengths = [2, 0, 1, 3], [34, 10, 260, 512]
    batch = make_batch(token_map, req_ids, lengths)
    state = configure_infer_state(batch, **model_fields())
    capacities = model_capacities(page_size=page_size)
    if backend == "flashinfer":
        pytest.importorskip("flashinfer")
        backend = init_backend(FlashInferMLADecodeBackend, decode_config(), **capacities)
    else:
        backend = init_backend(FA3MLADecodeBackend, decode_config(), **capacities)
    q_nope = torch.randn(4, 16, RANK, device="cuda", dtype=torch.bfloat16, generator=gen(2))
    q_rope = torch.randn(4, 16, ROPE, device="cuda", dtype=torch.bfloat16, generator=gen(3))
    out = torch.empty_like(q_nope)
    shared_workspace(backend, state)
    att_metadata = backend.create_att_metadata(state)
    backend.forward(InferStateInfo(), att_metadata, MLADecodeAttInputs(q_nope, q_rope, cache), out=out)
    expected = decode_reference(q_nope, q_rope, cache, token_map, req_ids, lengths)
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)


@pytestmark_cuda
@pytest.mark.parametrize("page_size", [1, 3, 4, 16, 64, 128])
@pytest.mark.parametrize("lengths,num_heads", [([5, 64, 65], 32), ([1000, 32768], 32), ([1000, 131073], 128)])
def test_flashinfer_decode_graph_replays_refill_the_captured_plan(lengths, num_heads, page_size):
    """Replays refill the captured wrapper's plan on the GPU; it must match a fresh host plan.

    The graph is captured with short lengths and replayed with long ones, all-ones and long again,
    covering page-table changes, partial last pages and the switch between split and exact plans.
    """
    pytest.importorskip("flashinfer")
    max_len = max(lengths)
    padded = -(-max_len // page_size) * page_size
    batch_size = len(lengths)
    token_map = paged_token_map(batch_size, page_size, padded)
    cache = torch.randn(
        batch_size * padded,
        1,
        RANK + ROPE,
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen(1),
    )
    q_nope = torch.randn(
        batch_size,
        num_heads,
        RANK,
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen(2),
    )
    q_rope = torch.randn(
        batch_size,
        num_heads,
        ROPE,
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen(3),
    )
    inputs = MLADecodeAttInputs(q_nope, q_rope, cache)
    batch_fields = model_fields()
    capacities = model_capacities(page_size=page_size, max_seq_len=padded)
    req_ids = list(range(batch_size))

    def graph_batch(step_lengths):
        return make_batch(token_map, req_ids, step_lengths, capacity=padded)

    # The caller rewrites the captured step's b_seq_len in place before each replay.
    captured_batch = graph_batch([2] * batch_size)
    captured_state = configure_infer_state(captured_batch, **batch_fields)
    backend = init_backend(FlashInferMLADecodeBackend, decode_config(num_heads), **capacities)
    shared_workspace(backend, captured_state)
    att_metadata = backend.create_att_metadata(captured_state)
    graph_out = torch.empty_like(q_nope)
    backend.forward(InferStateInfo(), att_metadata, inputs, out=graph_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.forward(InferStateInfo(), att_metadata, inputs, out=graph_out)

    # The eager reference plans with its own workspace and buffers, which the graph does not read.
    eager_state = configure_infer_state(make_batch(token_map, req_ids, [2] * batch_size), **batch_fields)
    eager_backend = init_backend(FlashInferMLADecodeBackend, decode_config(num_heads), **capacities)
    shared_workspace(eager_backend, eager_state)
    for replay_lengths in (lengths, [1] * batch_size, lengths):
        replay_batch = graph_batch(replay_lengths)
        assert (
            backend.create_att_metadata(configure_infer_state(replay_batch, **batch_fields)).wrapper
            is att_metadata.wrapper
        )
        captured_batch.b_seq_len.copy_(replay_batch.b_seq_len)
        graph.replay()
        expected = torch.empty_like(q_nope)
        backend.forward(
            InferStateInfo(),
            eager_backend.create_att_metadata(
                configure_infer_state(make_batch(token_map, req_ids, replay_lengths), **batch_fields),
            ),
            inputs,
            out=expected,
        )
        torch.testing.assert_close(graph_out, expected, atol=1e-2, rtol=1e-2)


@pytestmark_cuda
def test_flashinfer_decode_keeps_one_graph_wrapper_per_microbatch_and_batch_size():
    pytest.importorskip("flashinfer")
    token_map = paged_token_map(2, 16, 512)
    batch_fields = model_fields()
    state = configure_infer_state(make_batch(token_map, [0, 1], [33, 17]), **batch_fields)
    backend = init_backend(FlashInferMLADecodeBackend, decode_config(), **model_capacities())

    shared_workspace(backend, state)

    def wrapper(*args, **kwargs):
        return backend.create_att_metadata(
            configure_infer_state(make_batch(token_map, *args, **kwargs), **batch_fields),
        ).wrapper

    captured = wrapper([0, 1], [33, 17], capacity=512)
    assert wrapper([0, 1], [300, 257], capacity=512) is captured
    other_backend = init_backend(FlashInferMLADecodeBackend, decode_config(), microbatch_index=1, **model_capacities())
    shared_workspace(other_backend, state)
    other = other_backend.create_att_metadata(
        configure_infer_state(make_batch(token_map, [0, 1], [33, 17], capacity=512, microbatch=1), **batch_fields)
    ).wrapper
    assert other is not captured
    eager = [wrapper([0, 1], [33, 17]) for _ in range(2)]
    assert eager[0] is not eager[1] and all(wrapper is not captured for wrapper in eager)


@pytestmark_cuda
def test_flashinfer_decode_page_indices_are_a_prefix_of_one_reused_cut():
    """Every batch that fits views a prefix of the same cut. A second cut in the same session is separate.

    A buffer per captured batch size would hold batch_size * max_pages entries for each size, which
    for a long context and a large graph batch range costs gigabytes after the KV cache is sized.
    """
    pytest.importorskip("flashinfer")
    token_map = paged_token_map(8, 16, 512)
    batch_fields = model_fields()
    manager = batch_fields["attention_backend_manager"]
    state = configure_infer_state(make_batch(token_map, [0], [33]), **batch_fields)
    backend = init_backend(FlashInferMLADecodeBackend, decode_config(), **model_capacities())
    shared_workspace(backend, state)

    def cut(*, reset):
        if reset:
            manager._reused_cursor = 0
        batch = make_batch(token_map, [0], [33], capacity=512)
        batch.attention_backend_manager = manager
        return backend._fixed_page_indices(batch)

    first = cut(reset=True)
    second = cut(reset=False)
    assert first.data_ptr() != second.data_ptr()
    for batch_size in (1, 2, 5, 8):
        for capacity in (None, 512):
            manager._reused_cursor = 0
            req_ids = list(range(batch_size))
            batch = make_batch(token_map, req_ids, [33] * batch_size, capacity=capacity)
            batch.attention_backend_manager = manager
            assert backend._fixed_page_indices(batch).data_ptr() == first.data_ptr()
    with pytest.raises(AssertionError, match="exceeds the page-index capacity"):
        backend.create_att_metadata(
            configure_infer_state(
                make_batch(paged_token_map(9, 16, 512), list(range(9)), [33] * 9, capacity=512), **batch_fields
            ),
        )


@pytestmark_cuda
@pytest.mark.usefixtures("runtime_start_args")
def test_fa3_decode_groups_speculative_rows_of_a_request():
    # Two rows per request: the first sees its request's prefix without the last token.
    token_map = paged_token_map(8, 16, 512)
    cache = torch.randn(8 * 512, 1, RANK + ROPE, device="cuda", dtype=torch.bfloat16, generator=gen(1))
    req_ids, lengths = [2, 2, 0, 0], [40, 41, 299, 300]
    backend = init_backend(FA3MLADecodeBackend, decode_config(), **model_capacities(max_decode_rows_per_request=2))
    q_nope = torch.randn(4, 16, RANK, device="cuda", dtype=torch.bfloat16, generator=gen(2))
    q_rope = torch.randn(4, 16, ROPE, device="cuda", dtype=torch.bfloat16, generator=gen(3))
    out = torch.empty_like(q_nope)
    backend.forward(
        InferStateInfo(),
        backend.create_att_metadata(configure_infer_state(make_batch(token_map, req_ids, lengths), **model_fields())),
        MLADecodeAttInputs(q_nope, q_rope, cache),
        out=out,
    )
    expected = decode_reference(q_nope, q_rope, cache, token_map, req_ids, lengths)
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)
