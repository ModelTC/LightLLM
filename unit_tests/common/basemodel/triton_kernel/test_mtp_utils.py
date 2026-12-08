import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

from lightllm.common.basemodel.triton_kernel import mtp_utils


@pytest.mark.parametrize(
    "max_group_size,req_indexes,expected_markers",
    [
        (2, [7, 7, 7, 11, 11, 20], [0, 2, 1, 0, 2, 1]),
        (8, [7, 7, 7, 11, 11, 11, 20, 20, 20], [0, 0, 3, 0, 0, 3, 0, 0, 3]),
        (3, [7, 7, 7, 7, 7, 7], [0, 0, 3, 0, 0, 3]),
        (3, [7, 7, -1, -1, 11, 11], [0, 2, 1, 1, 0, 2]),
    ],
)
def test_build_mtp_shared_group_markers(monkeypatch, max_group_size, req_indexes, expected_markers):
    monkeypatch.setattr(mtp_utils, "get_diverse_max_batch_shared_group_size", lambda: max_group_size)
    b_req_idx = torch.tensor(req_indexes, dtype=torch.int32, device="cuda")

    markers = mtp_utils.build_mtp_shared_group_markers(b_req_idx, hold_req_id=-1)

    assert markers.cpu().tolist() == expected_markers


def test_pack_dspark_confidence_features_preserves_rounding_and_graph_inputs():
    hidden = torch.randn(5, 3, 130, device="cuda", dtype=torch.bfloat16)[:, :, ::2]
    anchors = torch.randint(17, (5, 3), device="cuda")[:, 0]
    sampled = torch.randint(17, (5, 3), device="cuda")
    embeddings = torch.randn(17, 31, device="cuda")

    def run():
        return mtp_utils.pack_dspark_confidence_features(hidden, anchors, sampled, embeddings)

    def check(features):
        prev = torch.cat((anchors[:, None], sampled[:, :-1]), dim=1)
        expected = torch.cat((hidden, embeddings[prev].to(hidden.dtype)), dim=-1).flatten(0, 1).float()
        torch.testing.assert_close(features, expected, atol=0, rtol=0)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    anchors.random_(17)
    sampled.random_(17)
    graph.replay()
    check(captured)


@pytest.mark.parametrize("pinned", [False, True])
def test_mtp_verify_scatter_and_start_locations(pinned):
    req_to_next_token_ids = torch.tensor(
        [[1, 2, -2, -1, -1], [1, 2, 0, -1, -1], [1, 3, 4, 4, 5]],
        dtype=torch.int64,
        device="cpu" if pinned else "cuda",
        pin_memory=pinned,
    )
    b_req_idx = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32, device="cuda")
    b_mtp_index = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int32, device="cuda")
    b_req_mtp_start_loc = mtp_utils.gen_b_req_mtp_start_loc(b_mtp_index, num_reqs=2)
    new_next_token_ids = torch.tensor([1, 4, 2, 4, 13], dtype=torch.int64, device="cuda")
    draft_token_ids = torch.tensor(
        [[2, 3], [8, 9]],
        dtype=torch.int64,
        device="cuda",
    )
    req_to_next_token_scores = torch.full((3, 5), -1.0, dtype=torch.float32, device="cuda")
    schedule_scores = torch.tensor(
        [[0.9, 0.8], [0.7, 0.6]],
        dtype=torch.float32,
        device="cuda",
    )

    mtp_accept_len, accepted_index = mtp_utils.mtp_verify(
        req_to_next_token_ids, b_req_mtp_start_loc, new_next_token_ids, b_req_idx
    )
    assert mtp_accept_len.is_cuda and accepted_index.is_cuda
    mtp_utils.mtp_scatter_next_token_ids(
        req_to_next_token_ids=req_to_next_token_ids,
        b_req_mtp_start_loc=b_req_mtp_start_loc,
        target_next_token_ids=new_next_token_ids,
        draft_token_ids=draft_token_ids,
        b_req_idx=b_req_idx,
        mtp_accept_len=mtp_accept_len,
        req_to_next_token_scores=req_to_next_token_scores,
        schedule_scores=schedule_scores,
    )
    torch.cuda.synchronize()

    assert torch.equal(b_req_mtp_start_loc.cpu(), torch.tensor([0, 2], dtype=torch.int64))
    assert torch.equal(mtp_accept_len.cpu(), torch.tensor([1, 1], dtype=torch.int32))
    assert torch.equal(accepted_index.cpu(), torch.tensor([1, 0, 1, 0, 0], dtype=torch.int32))
    assert torch.equal(
        req_to_next_token_ids.cpu(),
        torch.tensor(
            [[1, 2, 3, 1, 1], [1, 2, 0, -1, -1], [2, 8, 9, 1, 1]],
            dtype=torch.int64,
        ),
    )
    torch.testing.assert_close(
        req_to_next_token_scores.cpu(),
        torch.tensor(
            [[1.0, 0.9, 0.8, 0.0, 0.0], [-1.0, -1.0, -1.0, -1.0, -1.0], [1.0, 0.7, 0.6, 0.0, 0.0]],
            dtype=torch.float32,
        ),
    )


@pytest.mark.parametrize("pinned", [False, True])
def test_mtp_scatter_handles_zero_draft_step(pinned):
    req_to_next_token_ids = torch.full(
        (1, 4), -1, dtype=torch.int64, device="cpu" if pinned else "cuda", pin_memory=pinned
    )
    req_to_next_token_scores = torch.full((1, 4), -1.0, dtype=torch.float32, device="cuda")

    mtp_utils.mtp_scatter_next_token_ids(
        req_to_next_token_ids=req_to_next_token_ids,
        b_req_mtp_start_loc=torch.tensor([0], dtype=torch.int32, device="cuda"),
        target_next_token_ids=torch.tensor([42], dtype=torch.int64, device="cuda"),
        draft_token_ids=torch.empty((1, 0), dtype=torch.int64, device="cuda"),
        b_req_idx=torch.tensor([0], dtype=torch.int32, device="cuda"),
        mtp_accept_len=torch.tensor([1], dtype=torch.int32, device="cuda"),
        req_to_next_token_scores=req_to_next_token_scores,
        schedule_scores=torch.empty((1, 0), dtype=torch.float32, device="cuda"),
    )
    torch.cuda.synchronize()

    assert req_to_next_token_ids.cpu().tolist() == [[42, 1, 1, 1]]
    assert req_to_next_token_scores.cpu().tolist() == [[1.0, 0.0, 0.0, 0.0]]


@pytest.mark.parametrize("width", [4, 5, 6])
@pytest.mark.parametrize("eos_dtype", [torch.bool, torch.int32])
def test_stage_next_dspark_target_masks_only_finished_requests(width, eos_dtype):
    def gpu(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="cuda")

    hold_id = 5
    requests = gpu([4, 2, 0, 1]).repeat_interleave(width)
    step = torch.arange(width, device="cuda", dtype=torch.int32).repeat(4)
    seq = gpu([1023, 1024, 131070, 12]).repeat_interleave(width) + step
    position_delta = gpu([0, -3, 2, 7]).repeat_interleave(width)
    shared = gpu([1022, 1000, 0, 0]).repeat_interleave(width)
    radix = gpu([37, 21, -1, -1], torch.int64).repeat_interleave(width)
    sampled = torch.full((4, width), 7, device="cuda", dtype=torch.int64)
    sampled[0, 0] = 240
    sampled[1, 0] = 2
    sampled[2, 2] = 2  # EOS fell outside the accepted prefix.
    token_table = torch.arange(5 * width, device="cuda", dtype=torch.int64).reshape(5, width) + 10
    outputs = mtp_utils.stage_next_dspark_target_rows(
        (requests, seq, step, position_delta, shared, radix),
        gpu([width, 1, 2, 3]),
        sampled.flatten(),
        gpu([width + 1, 2, 5, 3]),
        gpu([False, True, True, True], eos_dtype),
        gpu([2, 240], torch.int64),
        token_table,
        width,
        hold_id,
    )
    live = gpu([True, False, True, False], torch.bool).repeat_interleave(width)
    expected = (
        torch.where(live, requests, hold_id),
        torch.where(live, seq + gpu([width, 1, 2, 3]).repeat_interleave(width), 2),
        torch.where(live, step, 0),
        torch.where(live, position_delta, 0),
        torch.where(live, shared, 0),
        torch.where(live, radix, -1),
        torch.where(live, token_table[requests, step], 1),
    )
    for output, reference in zip(outputs, expected):
        torch.testing.assert_close(output, reference, atol=0, rtol=0)


@pytest.mark.parametrize("empty_current", [False, True])
def test_stage_next_dspark_target_remaps_current_verification(empty_current):
    def gpu(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="cuda")

    width, hold = 4, 8
    reqs = gpu([7, 4, 1]).repeat_interleave(width)
    step = gpu([0, 1, 2, 3]).repeat(3)
    seq = gpu([101, 2048, 65536]).repeat_interleave(width) + step
    token_table = torch.arange(32, device="cuda", dtype=torch.int64).view(8, width) + 10
    # The current roster's first group was removed. Its third group occupies
    # the first output row group. Slot 4 is a new admission.
    source = gpu([-1, -1, -1] if empty_current else [2, -1, 1])
    accepted = gpu([] if empty_current else [2, 1, 3])
    sampled = gpu([] if empty_current else [9, 9, 9, 9, 2, 7, 8, 9, 11, 12, 13, 14], torch.int64)
    next_req, next_seq, next_step, _, _, _, next_tokens = mtp_utils.stage_next_dspark_target_rows(
        (reqs, seq, step, torch.zeros_like(step), torch.zeros_like(step), reqs.long()),
        accepted,
        sampled,
        gpu([10, 10, 10]),
        gpu([True, True, True], torch.bool),
        gpu([2], torch.int64),
        token_table,
        width,
        hold,
        source_groups=source,
    )
    live = gpu([True, True, empty_current], torch.bool).repeat_interleave(width)
    offsets = gpu([0 if empty_current else 3, 0, 0]).repeat_interleave(width)
    for got, expected in (
        (next_req, torch.where(live, reqs, hold)),
        (next_seq, torch.where(live, seq + offsets, 2)),
        (next_step, torch.where(live, step, 0)),
        (next_tokens, torch.where(live, token_table[reqs, step], 1)),
    ):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_stage_next_dspark_target_supports_compacted_source_starts():
    def gpu(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="cuda")

    width, hold = 4, 8
    reqs = gpu([3, 5, 6]).repeat_interleave(width)
    step = gpu([0, 1, 2, 3]).repeat(3)
    seq = gpu([100, 200, 300]).repeat_interleave(width) + step
    token_table = torch.arange(32, device="cuda", dtype=torch.int64).view(8, width) + 10
    # Dynamic verify compacted current batch: group 0 had 2 rows, group 1 had 3 rows, group 2 had 1 row.
    source_groups = gpu([0, 1, 2])
    source_starts = gpu([0, 2, 5])
    accepted = gpu([2, 2, 1])
    # Group 0: [11, 12] (no EOS); Group 1: [13, 2 (EOS!), 14]; Group 2: [15] (no EOS, 1 row only!)
    sampled = gpu([11, 12, 13, 2, 14, 15], torch.int64)
    next_req, next_seq, next_step, _, _, _, next_tokens = mtp_utils.stage_next_dspark_target_rows(
        (reqs, seq, step, torch.zeros_like(step), torch.zeros_like(step), reqs.long()),
        accepted,
        sampled,
        gpu([10, 10, 10]),
        gpu([True, True, True], torch.bool),
        gpu([2], torch.int64),
        token_table,
        width,
        hold,
        source_groups=source_groups,
        source_starts=source_starts,
    )
    live = gpu([True, False, True], torch.bool).repeat_interleave(width)
    offsets = gpu([2, 0, 1]).repeat_interleave(width)
    for got, expected in (
        (next_req, torch.where(live, reqs, hold)),
        (next_seq, torch.where(live, seq + offsets, 2)),
        (next_step, torch.where(live, step, 0)),
        (next_tokens, torch.where(live, token_table[reqs, step], 1)),
    ):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_dynamic_mtp_row_mask_isolates_hold_requests():
    from lightllm.common.basemodel.triton_kernel.dynamic_mtp_utils import sample_dynamic_mtp_row_mask

    hold_id = 3
    max_draft_step = 3
    width = max_draft_step + 1
    b_req_idx = torch.tensor([0, 0, 0, 0, hold_id, hold_id, hold_id, hold_id, 1, 1, 1, 1], dtype=torch.int32, device="cuda")
    scores = torch.tensor(
        [
            [1.0, 0.8, 0.7, 0.6],
            [1.0, 0.5, 0.4, 0.3],
            [0.0, 0.0, 0.0, 0.0],
            [0.9, 0.9, 0.9, 0.9],  # Sentinel on HOLD row; must never be read or overwritten.
        ],
        dtype=torch.float32,
        device="cuda",
    )
    hold_before = scores[hold_id].clone()
    mask = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=6,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores,
        max_draft_step=max_draft_step,
        hold_req_id=hold_id,
    )
    torch.testing.assert_close(scores[hold_id], hold_before, atol=0, rtol=0)
    # 3 anchors + top 3 draft slots all from live requests (0 and 1), never from HOLD.
    assert mask.sum().item() == 6
    assert mask[width : 2 * width].cpu().tolist() == [1, 0, 0, 0]
