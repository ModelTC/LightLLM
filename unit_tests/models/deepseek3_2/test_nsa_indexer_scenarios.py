"""One hundred layouts of the DeepSeek V3.2 indexer metadata.

Each case checks the step tensors against gen_nsa_ks_ke, and whether the decode CUDA-graph
slot map is reused, skipped, or sized for the longer of max_seq_len and the graph KV limit.
"""

from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.backends.sparse_mla.rope.dsv32_indexer import (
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


def _add(cases, **fields):
    cases.append(fields)


def _scenarios():
    cases = []
    # Every length is at least 4, so full, one-token, and half-length queries stay distinct.
    prefill_lengths = (
        [4],
        [5, 6],
        [8, 4, 7],
        [9],
        [12, 5],
        [6, 6, 6],
        [15, 4],
        [7, 8, 4],
        [10],
        [4, 9, 5, 6],
        [20, 8],
        [11, 4],
    )
    for lengths in prefill_lengths:
        queries = (
            ("full", list(lengths)),
            ("ones", [1] * len(lengths)),
            ("half", [max(1, n // 2) for n in lengths]),
        )
        for label, q_lens in queries:
            _add(
                cases,
                name=f"prefill-{lengths}-{label}",
                prefill=True,
                lengths=lengths,
                q_lens=q_lens,
                req_idx=None,
                hold_id=10 ** 6,
                graph_batch=1,
                graph_kv=1,
                max_seq=64,
                rope=64,
            )

    decode_specs = (
        ([1], 1, 1, 4),
        ([4, 4], 2, 4, 4),
        ([8, 3, 1], 3, 8, 16),
        ([5, 5, 5], 8, 5, 5),
        ([20, 20], 2, 32, 8),
        ([2, 9, 4, 1], 4, 9, 64),
    )
    for lengths, graph_batch, graph_kv, max_seq in decode_specs:
        batch, longest = len(lengths), max(lengths)
        modes = (
            ("fit", graph_batch, graph_kv, max_seq),
            ("batch-over", max(graph_batch - 1, 0), graph_kv, max_seq),
            ("kv-over", graph_batch, longest - 1, max_seq),
            ("wide-kv", batch, longest, longest + 7),
        )
        for mode, mode_batch, mode_kv, mode_seq in modes:
            _add(
                cases,
                name=f"decode-{lengths}-{mode}",
                prefill=False,
                lengths=lengths,
                q_lens=[1] * len(lengths),
                req_idx=None,
                hold_id=10 ** 6,
                graph_batch=mode_batch,
                graph_kv=mode_kv,
                max_seq=mode_seq,
                rope=64,
            )

    mtp = (
        ([0, 0], [10, 11]),
        ([0, 0, 0], [4, 5, 6]),
        ([1, 1, 2], [3, 4, 8]),
        ([0, 0, 1, 1], [2, 3, 4, 5]),
        ([3, 3, 3, 4, 5, 5], [12, 13, 14, 8, 20, 21]),
        ([0, 1, 1, 2, 2, 2], [1, 2, 3, 4, 5, 6]),
    )
    for req_idx, lengths in mtp:
        longest = max(lengths)
        for mode, graph_batch, graph_kv in (
            ("fit", len(lengths), longest),
            ("over", len(lengths) - 1, longest),
        ):
            _add(
                cases,
                name=f"mtp-{req_idx}-{mode}",
                prefill=False,
                lengths=lengths,
                q_lens=[1] * len(lengths),
                req_idx=req_idx,
                hold_id=10 ** 6,
                graph_batch=graph_batch,
                graph_kv=graph_kv,
                max_seq=longest,
                rope=64,
            )

    holds = (
        ([0, 7], [4, 2], 7),
        ([7, 1, 7], [3, 5, 1], 7),
        ([0, 1, 9], [6, 6, 2], 9),
        ([2, 2, 4], [8, 9, 1], 4),
    )
    for req_idx, lengths, hold_id in holds:
        longest = max(lengths)
        for mode, graph_batch in (("fit", len(lengths)), ("over", len(lengths) - 1)):
            _add(
                cases,
                name=f"hold-{req_idx}-{mode}",
                prefill=False,
                lengths=lengths,
                q_lens=[1] * len(lengths),
                req_idx=req_idx,
                hold_id=hold_id,
                graph_batch=graph_batch,
                graph_kv=longest,
                max_seq=longest,
                rope=64,
            )

    nope_specs = (
        (False, [3, 4]),
        (True, [6]),
        (False, [1, 1, 8]),
        (True, [5, 5]),
        (False, [9]),
        (True, [2, 7, 3]),
        (False, [4, 4]),
        (True, [12, 1]),
    )
    for index, (prefill, lengths) in enumerate(nope_specs):
        _add(
            cases,
            name=f"nope-{index}-{lengths}",
            prefill=prefill,
            lengths=lengths,
            q_lens=[1] * len(lengths) if not prefill else list(lengths),
            req_idx=None,
            hold_id=10 ** 6,
            graph_batch=8,
            graph_kv=64,
            max_seq=64,
            rope=0,
        )

    no_graph_lengths = ([2, 5, 1], [3, 3], [8], [4, 2, 6], [9], [1, 7], [12, 1], [5])
    for index, lengths in enumerate(no_graph_lengths):
        prefill = index % 2 == 0
        _add(
            cases,
            name=f"no-graph-{index}-{lengths}",
            prefill=prefill,
            lengths=list(lengths),
            q_lens=list(lengths) if prefill else [1] * len(lengths),
            req_idx=None,
            hold_id=10 ** 6,
            graph_batch=8,
            graph_kv=None,
            max_seq=64,
            rope=64,
        )

    _add(
        cases,
        name="prefill-chunk-48",
        prefill=True,
        lengths=[48],
        q_lens=[17],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=2,
        graph_kv=64,
        max_seq=64,
        rope=64,
    )
    _add(
        cases,
        name="mtp-hold-mix",
        prefill=False,
        lengths=[7, 8, 9, 2],
        q_lens=[1, 1, 1, 1],
        req_idx=[5, 5, 5, 9],
        hold_id=9,
        graph_batch=4,
        graph_kv=9,
        max_seq=9,
        rope=64,
    )
    _add(
        cases,
        name="decode-max-seq-above-graph",
        prefill=False,
        lengths=[6, 6],
        q_lens=[1, 1],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=2,
        graph_kv=6,
        max_seq=40,
        rope=64,
    )
    _add(
        cases,
        name="decode-single-at-graph-kv",
        prefill=False,
        lengths=[31],
        q_lens=[1],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=1,
        graph_kv=31,
        max_seq=10,
        rope=64,
    )
    return cases


SCENARIOS = _scenarios()


def _signature(case):
    req_idx = tuple(range(len(case["lengths"]))) if case["req_idx"] is None else tuple(case["req_idx"])
    return (
        case["prefill"],
        tuple(case["lengths"]),
        tuple(case["q_lens"]),
        req_idx,
        case["hold_id"],
        case["graph_batch"],
        case["graph_kv"],
        case["max_seq"],
        case["rope"],
    )


assert len(SCENARIOS) == 100, len(SCENARIOS)
assert len({_signature(case) for case in SCENARIOS}) == 100


def _state(case):
    lengths, q_lens = case["lengths"], case["q_lens"]
    req_idx = list(range(len(lengths))) if case["req_idx"] is None else list(case["req_idx"])
    width = max(lengths)
    rows = max(req_idx) + 1
    token_map = torch.arange(rows * width, device="cuda", dtype=torch.int32).view(rows, width) + 1
    state = SimpleNamespace(
        is_prefill=case["prefill"],
        batch_size=len(lengths),
        b_req_idx=torch.tensor(req_idx, device="cuda", dtype=torch.int32),
        b_seq_len=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        b_q_seq_len=torch.tensor(q_lens, device="cuda", dtype=torch.int32),
        max_kv_seq_len=max(lengths),
        total_token_num=sum(lengths),
        input_ids=torch.zeros(sum(q_lens), device="cuda", dtype=torch.int64),
        req_manager=SimpleNamespace(req_to_token_indexs=token_map, HOLD_REQUEST_ID=case["hold_id"]),
        attention_backend_manager=_ReusedWorkspace(),
        microbatch_index=0,
        graph_mode=GraphMode.EAGER,
    )
    return state


def _backend(case):
    backend = SimpleNamespace(
        att_config=SimpleNamespace(qk_rope_head_dim=case["rope"]),
        max_decode_rows=64,
        graph_max_kv_seq_len=case["graph_kv"],
        max_seq_len=case["max_seq"],
    )
    backend.get_reused_buffer_bytes = lambda: dsv32_ragged_reused_bytes(backend)
    return backend


def _reference(state, q_token_num):
    ragged = torch.empty(state.total_token_num, dtype=torch.int32, device="cuda")
    ks, ke, lengths = gen_nsa_ks_ke(
        b_seq_len=state.b_seq_len,
        b_q_seq_len=state.b_q_seq_len,
        b_req_idx=state.b_req_idx,
        req_to_token_index=state.req_manager.req_to_token_indexs,
        q_token_num=q_token_num,
        ragged_mem_index=ragged,
        hold_req_idx=state.req_manager.HOLD_REQUEST_ID,
    )
    return ks, ke, lengths, ragged


def _ragged_written(state) -> int:
    """Slots gen_nsa_ks_ke writes: every HOLD row, and the last row of each other request."""
    req_idx = state.b_req_idx.tolist()
    lengths = state.b_seq_len.tolist()
    hold = state.req_manager.HOLD_REQUEST_ID
    written = 0
    for index, req in enumerate(req_idx):
        if req == hold or req not in req_idx[index + 1 :]:
            written += lengths[index]
    return written


def _q_token_num(case, state):
    if case["prefill"]:
        return state.input_ids.shape[0]
    return state.b_seq_len.shape[0]


@pytest.mark.parametrize("case", SCENARIOS, ids=[case["name"] for case in SCENARIOS])
def test_indexer_scenario(case):
    backend = _backend(case)
    state = _state(case)
    ks, ke, lengths, ragged = build_dsv32_indexer_tensors(backend=backend, infer_state=state)
    q_token_num = _q_token_num(case, state)
    ref_ks, ref_ke, ref_lengths, ref_ragged = _reference(state, q_token_num)
    for actual, ref in ((ks, ref_ks), (ke, ref_ke), (lengths, ref_lengths)):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    written = _ragged_written(state)
    torch.testing.assert_close(ragged[:written], ref_ragged[:written], rtol=0, atol=0)
    assert getattr(backend, "ragged_mem_buffer", None) is None

    if case["prefill"]:
        assert ragged.numel() == state.total_token_num
        again = build_dsv32_indexer_tensors(backend=backend, infer_state=state)
        assert again[3].data_ptr() != ragged.data_ptr()
        return

    assert ragged.data_ptr() == state.attention_backend_manager.storage.data_ptr()
    assert ragged.numel() == state.total_token_num
    state.attention_backend_manager.reset()
    again = build_dsv32_indexer_tensors(backend=backend, infer_state=state)
    assert again[3].data_ptr() == ragged.data_ptr()
    torch.testing.assert_close(again[0], ref_ks, rtol=0, atol=0)


def test_two_decode_backends_keep_separate_graph_buffers():
    case = dict(
        prefill=False,
        lengths=[6, 7],
        q_lens=[1, 1],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=4,
        graph_kv=16,
        max_seq=16,
        rope=64,
    )
    first = _backend(case)
    second = _backend(case)
    state = _state(case)
    other = _state(case)
    other.attention_backend_manager = state.attention_backend_manager
    other.microbatch_index = 1
    left = build_dsv32_indexer_tensors(backend=first, infer_state=state)
    right = build_dsv32_indexer_tensors(backend=second, infer_state=other)
    assert left[3].data_ptr() != right[3].data_ptr()


def test_shorter_replay_rewrites_the_graph_buffer_prefix():
    long_case = dict(
        prefill=False,
        lengths=[12, 18],
        q_lens=[1, 1],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=2,
        graph_kv=32,
        max_seq=8,
        rope=64,
    )
    short_case = dict(long_case, lengths=[3, 4])
    backend = _backend(long_case)
    workspace = _ReusedWorkspace()
    long_state = _state(long_case)
    long_state.attention_backend_manager = workspace
    long_built = build_dsv32_indexer_tensors(backend=backend, infer_state=long_state)
    short_state = _state(short_case)
    short_state.attention_backend_manager = workspace
    workspace.reset()
    ks, ke, lengths, ragged = build_dsv32_indexer_tensors(backend=backend, infer_state=short_state)
    assert ragged.data_ptr() == long_built[3].data_ptr()
    ref_ks, ref_ke, ref_lengths, ref_ragged = _reference(short_state, 2)
    for actual, ref in ((ks, ref_ks), (ke, ref_ke), (lengths, ref_lengths)):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(ragged, ref_ragged, rtol=0, atol=0)
    assert ragged.numel() == short_state.total_token_num


def test_fa3_decode_metadata_keeps_topk_seqlens_apart_from_indexer_lengths():
    from lightllm.common.attention.backend.backend import AttentionBuildInfo
    from lightllm.common.attention.backend.backends.sparse_mla.rope import RopeSparseMLAAttConfig
    from lightllm.common.attention.backend.backends.sparse_mla.rope.fa3_decode import RopeFA3SparseMLADecodeBackend

    config = RopeSparseMLAAttConfig(
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        dtype=torch.bfloat16,
        kv_cache_format="bf16",
        topk=2048,
    )
    backend = RopeFA3SparseMLADecodeBackend(
        role="main",
        microbatch_index=0,
        att_config=config,
        build_info=AttentionBuildInfo(
            page_size=1,
            max_seq_len=8,
            graph_max_batch_size=2,
            diverse_mode=False,
            max_decode_rows=2,
            graph_max_kv_seq_len=32,
            max_decode_rows_per_request=1,
            dynamic_verify=False,
        ),
    )
    case = dict(
        prefill=False,
        lengths=[10, 12],
        q_lens=[1, 1],
        req_idx=[0, 0],
        hold_id=10 ** 6,
        graph_batch=2,
        graph_kv=32,
        max_seq=8,
        rope=64,
    )
    state = _state(case)
    state.b1_cu_q_seq_len = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    state.max_q_seq_len = 1
    metadata = backend.create_att_metadata(infer_state=state)
    expected_cache = torch.tensor([10, 12], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(metadata.nsa_cache_seqlens, expected_cache, rtol=0, atol=0)
    assert not torch.equal(metadata.lengths, metadata.nsa_cache_seqlens)
    assert metadata.ragged_mem_index.numel() >= 22
    assert metadata.ks.shape == (2,)


def test_flashmla_prefill_metadata_carries_ks_ke():
    from lightllm.common.attention.backend.backend import AttentionBuildInfo
    from lightllm.common.attention.backend.backends.sparse_mla.rope import RopeSparseMLAAttConfig
    from lightllm.common.attention.backend.backends.sparse_mla.rope.flashmla_prefill import (
        RopeFlashMLASparsePrefillBackend,
    )

    config = RopeSparseMLAAttConfig(
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        dtype=torch.bfloat16,
        kv_cache_format="bf16",
        topk=16,
    )
    backend = RopeFlashMLASparsePrefillBackend(
        role="main",
        microbatch_index=1,
        att_config=config,
        build_info=AttentionBuildInfo(
            page_size=1,
            max_seq_len=64,
            graph_max_batch_size=4,
            diverse_mode=False,
            max_decode_rows=4,
            graph_max_kv_seq_len=64,
            max_decode_rows_per_request=1,
            dynamic_verify=False,
        ),
    )
    case = dict(
        prefill=True,
        lengths=[6, 4],
        q_lens=[2, 4],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=4,
        graph_kv=64,
        max_seq=64,
        rope=64,
    )
    state = _state(case)
    state.mem_index = torch.arange(6, device="cuda", dtype=torch.int32)
    state.max_cache_len = 4
    metadata = backend.create_att_metadata(infer_state=state)
    ref_ks, ref_ke, ref_lengths, ref_ragged = _reference(state, 6)
    torch.testing.assert_close(metadata.ks, ref_ks, rtol=0, atol=0)
    torch.testing.assert_close(metadata.ke, ref_ke, rtol=0, atol=0)
    torch.testing.assert_close(metadata.lengths, ref_lengths, rtol=0, atol=0)
    torch.testing.assert_close(metadata.ragged_mem_index, ref_ragged, rtol=0, atol=0)
    assert metadata.has_cached_prefix is True
    assert not hasattr(backend, "ragged_mem_buffer")


def test_cuda_graph_replay_copies_ks_into_the_captured_metadata():
    from lightllm.common.attention.backend.backends.sparse_mla.rope.fa3_decode import RopeFA3SparseMLADecodeMetadata
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    case = dict(
        prefill=False,
        lengths=[5, 6],
        q_lens=[1, 1],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=2,
        graph_kv=16,
        max_seq=16,
        rope=64,
    )
    backend = _backend(case)
    workspace = _ReusedWorkspace()
    captured_state = _state(case)
    captured_state.attention_backend_manager = workspace
    ks, ke, lengths, ragged = build_dsv32_indexer_tensors(backend=backend, infer_state=captured_state)
    config_key = ("sparse", 64)
    captured = RopeFA3SparseMLADecodeMetadata(
        nsa_cache_seqlens=torch.tensor([5, 6], device="cuda", dtype=torch.int32),
        b1_cu_q_seq_len=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
        b1_cu_nsa_seq_len=torch.tensor([0, 5, 11], device="cuda", dtype=torch.int32),
        max_q_seq_len=1,
        ks=ks,
        ke=ke,
        lengths=lengths,
        ragged_mem_index=ragged,
    )
    replay_case = dict(case, lengths=[7, 8])
    replay_state = _state(replay_case)
    replay_state.attention_backend_manager = workspace
    workspace.reset()
    replay_ks, replay_ke, replay_lengths, replay_ragged = build_dsv32_indexer_tensors(
        backend=backend, infer_state=replay_state
    )
    replay = RopeFA3SparseMLADecodeMetadata(
        nsa_cache_seqlens=torch.tensor([7, 8], device="cuda", dtype=torch.int32),
        b1_cu_q_seq_len=captured.b1_cu_q_seq_len.clone(),
        b1_cu_nsa_seq_len=torch.tensor([0, 7, 15], device="cuda", dtype=torch.int32),
        max_q_seq_len=1,
        ks=replay_ks,
        ke=replay_ke,
        lengths=replay_lengths,
        ragged_mem_index=replay_ragged,
    )
    holder = InferStateInfo.__new__(InferStateInfo)
    holder.att_metadata = {config_key: captured}
    holder._copy_att_metadata({config_key: replay})
    torch.testing.assert_close(captured.ks, replay_ks, rtol=0, atol=0)
    torch.testing.assert_close(captured.ke, replay_ke, rtol=0, atol=0)
    torch.testing.assert_close(captured.lengths, replay_lengths, rtol=0, atol=0)
    assert captured.ragged_mem_index.data_ptr() == replay_ragged.data_ptr()
    ref_ks, _, _, ref_ragged = _reference(replay_state, 2)
    torch.testing.assert_close(captured.ks, ref_ks, rtol=0, atol=0)
    visible = captured.ragged_mem_index.numel()
    torch.testing.assert_close(captured.ragged_mem_index, ref_ragged[:visible], rtol=0, atol=0)


def test_fp8_decode_metadata_carries_indexer_fields():
    from lightllm.common.attention.backend.backend import AttentionBuildInfo
    from lightllm.common.attention.backend.backends.sparse_mla.rope import RopeSparseMLAAttConfig
    from lightllm.common.attention.backend.backends.sparse_mla.rope.flashmla_decode import RopeFP8SparseMLADecodeBackend
    from lightllm.common.basemodel.infer_struct import GraphMode

    config = RopeSparseMLAAttConfig(
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        dtype=torch.bfloat16,
        kv_cache_format="fp8_ds_mla",
        topk=16,
    )
    backend = RopeFP8SparseMLADecodeBackend(
        role="main",
        microbatch_index=0,
        att_config=config,
        build_info=AttentionBuildInfo(
            page_size=1,
            max_seq_len=8,
            graph_max_batch_size=2,
            diverse_mode=False,
            max_decode_rows=2,
            graph_max_kv_seq_len=32,
            max_decode_rows_per_request=1,
            dynamic_verify=False,
        ),
    )
    case = dict(
        prefill=False,
        lengths=[20, 12],
        q_lens=[1, 1],
        req_idx=None,
        hold_id=10 ** 6,
        graph_batch=2,
        graph_kv=32,
        max_seq=8,
        rope=64,
    )
    state = _state(case)
    state.graph_mode = GraphMode.EAGER
    metadata = backend.create_att_metadata(infer_state=state)
    ref_ks, ref_ke, ref_lengths, ref_ragged = _reference(state, 2)
    torch.testing.assert_close(metadata.ks, ref_ks, rtol=0, atol=0)
    torch.testing.assert_close(metadata.ke, ref_ke, rtol=0, atol=0)
    torch.testing.assert_close(metadata.lengths, ref_lengths, rtol=0, atol=0)
    torch.testing.assert_close(metadata.ragged_mem_index[: state.total_token_num], ref_ragged, rtol=0, atol=0)
    assert metadata.ragged_mem_index.numel() >= state.total_token_num
