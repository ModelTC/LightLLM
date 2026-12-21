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

    def run() -> torch.Tensor:
        return mtp_utils.pack_dspark_confidence_features(
            block_hidden=hidden,
            anchor_token_ids=anchors,
            sampled_tokens=sampled,
            embed_weight=embeddings,
        )

    def check(features: torch.Tensor) -> None:
        prev = torch.cat((anchors[:, None], sampled[:, :-1]), dim=1)
        expected = torch.cat((hidden, embeddings[prev].to(hidden.dtype)), dim=-1).flatten(0, 1).float()
        torch.testing.assert_close(actual=features, expected=expected, atol=0, rtol=0)

    check(features=run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    anchors.random_(17)
    sampled.random_(17)
    graph.replay()
    check(features=captured)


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
