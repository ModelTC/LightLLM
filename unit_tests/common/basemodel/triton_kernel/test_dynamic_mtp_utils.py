import json

import torch
import pytest
import triton
import numpy as np

from lightllm.common.basemodel.batch_objs import ModelInput
from lightllm.common.basemodel.mtp_manager import MtpManager
from lightllm.common.basemodel.triton_kernel import dynamic_mtp_utils
from lightllm.common.basemodel.triton_kernel.dynamic_mtp_utils import (
    _fwd_kernel_cumprod_scores,
    sample_dynamic_mtp_row_mask,
)
from lightllm.utils.envs_utils import get_env_start_args


@pytest.fixture(autouse=True)
def _reset_mtp_manager():
    MtpManager._instance = None
    yield
    MtpManager._instance = None


def test_compact_dynamic_mtp_model_input(monkeypatch):
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(
            {
                "diverse_mode": False,
                "llm_kv_type": "fp16",
                "mtp_mode": "eagle3",
                "mtp_dynamic_verify": True,
                "mtp_step": 3,
            }
        ),
    )
    monkeypatch.setenv("LIGHTLLM_MAX_BATCH_SHARED_GROUP_SIZE", "4")
    get_env_start_args.cache_clear()

    model_input = ModelInput(
        batch_size=12,
        total_token_num=54,
        max_q_seq_len=1,
        max_kv_seq_len=6,
        input_ids=torch.arange(12, dtype=torch.int64, device="cuda") + 1000,
        b_req_idx=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int32, device="cuda"),
        b_mtp_index=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6], dtype=torch.int32, device="cuda"),
        b_position_delta=torch.arange(12, dtype=torch.int32, device="cuda") + 200,
        b_shared_seq_len=torch.tensor([0, 0, 0, 0, 7, 7, 7, 7, 9, 9, 9, 9], dtype=torch.int32, device="cuda"),
        b_shared_radix_node_id=torch.tensor(
            [10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12], dtype=torch.int64, device="cuda"
        ),
        is_prefill=False,
        multimodal_params=[{"row": i, "images": [], "audios": []} for i in range(12)],
        mtp_draft_input_hiddens=(torch.arange(12 * 5, dtype=torch.float32, device="cuda").reshape(12, 5) + 0.5),
    )
    req_to_next_token_scores = torch.tensor(
        [
            [1.0, 0.95, 0.90, 0.10, 0.0, 0.0],
            [1.0, 0.20, 0.80, 0.80, 0.0, 0.0],
            [1.0, 0.99, 0.99, 0.99, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device="cuda",
    )

    compacted_input, selected_row_mask = dynamic_mtp_utils.prepare_dynamic_mtp_model_input(
        model_input=model_input,
        req_num=3,
        dynamic_batch_size=8,
        req_to_next_token_scores=req_to_next_token_scores,
    )
    torch.cuda.synchronize()

    expected_selected_mask = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32)
    expected_selected_rows = torch.where(expected_selected_mask == 1)[0]

    assert torch.equal(selected_row_mask.cpu(), expected_selected_mask)
    assert compacted_input.batch_size == 8
    assert compacted_input.max_q_seq_len == 1
    assert compacted_input.multimodal_params == [{"images": [], "audios": []}] * 8

    assert torch.equal(
        compacted_input.input_ids.cpu(), torch.arange(12, dtype=torch.int64)[expected_selected_rows] + 1000
    )
    assert torch.equal(compacted_input.b_req_idx.cpu(), torch.tensor([0, 0, 0, 1, 2, 2, 2, 2], dtype=torch.int32))
    assert torch.equal(compacted_input.b_mtp_index.cpu(), torch.tensor([0, 1, 2, 0, 0, 1, 2, 3], dtype=torch.int32))
    assert torch.equal(compacted_input.b_seq_len.cpu(), torch.tensor([3, 4, 5, 3, 3, 4, 5, 6], dtype=torch.int32))
    assert torch.equal(
        compacted_input.b_position_delta.cpu(),
        torch.tensor([200, 201, 202, 204, 208, 209, 210, 211], dtype=torch.int32),
    )
    assert torch.equal(
        compacted_input.b_shared_seq_len.cpu(), torch.tensor([0, 0, 0, 7, 9, 9, 9, 9], dtype=torch.int32)
    )
    assert torch.equal(
        compacted_input.b_shared_radix_node_id.cpu(),
        torch.tensor([10, 10, 10, 11, 12, 12, 12, 12], dtype=torch.int64),
    )
    expected_hiddens = (torch.arange(12 * 5, dtype=torch.float32).reshape(12, 5) + 0.5)[expected_selected_rows]
    assert torch.equal(compacted_input.mtp_draft_input_hiddens.cpu(), expected_hiddens)


def test_compaction_preserves_shared_radix_metadata():
    model_input = ModelInput(
        batch_size=5,
        total_token_num=36,
        max_q_seq_len=1,
        max_kv_seq_len=6,
        input_ids=None,
        b_req_idx=torch.tensor([0, 0, 0, 0, 0], dtype=torch.int32, device="cuda"),
        b_mtp_index=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([3, 4, 5, 6, 7], dtype=torch.int32, device="cuda"),
        b_position_delta=torch.zeros(5, dtype=torch.int32, device="cuda"),
        b_shared_seq_len=torch.full((5,), 7, dtype=torch.int32, device="cuda"),
        b_shared_radix_node_id=torch.full((5,), 10, dtype=torch.int64, device="cuda"),
        is_prefill=False,
        multimodal_params=[{"images": [], "audios": []} for _ in range(5)],
    )
    selected_row_mask = torch.ones((5,), dtype=torch.int32, device="cuda")

    compacted_input = dynamic_mtp_utils._compact_decode_model_input(
        model_input=model_input,
        selected_row_mask=selected_row_mask,
        dynamic_batch_size=5,
    )
    torch.cuda.synchronize()

    assert torch.equal(compacted_input.b_req_idx.cpu(), torch.tensor([0, 0, 0, 0, 0], dtype=torch.int32))
    assert torch.equal(compacted_input.b_mtp_index.cpu(), torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32))
    assert torch.equal(compacted_input.b_shared_seq_len.cpu(), torch.full((5,), 7, dtype=torch.int32))
    assert torch.equal(compacted_input.b_shared_radix_node_id.cpu(), torch.full((5,), 10, dtype=torch.int64))


def _reference_cumprod_scores(req_to_next_token_scores, b_req_idx, max_draft_step: int) -> torch.Tensor:
    scores = req_to_next_token_scores.clone()
    req_num = b_req_idx.shape[0] // (max_draft_step + 1)
    for req_i in range(req_num):
        req_idx = int(b_req_idx[req_i * (max_draft_step + 1)].item())
        row = scores[req_idx, : max_draft_step + 1].clone()
        row[0] = 1.0
        row[1:] = torch.clamp(row[1:], min=0.01, max=0.99)
        scores[req_idx, : max_draft_step + 1] = torch.cumprod(row, dim=0)
    return scores


def _flat_cumprod_scores(
    b_req_idx: torch.Tensor,
    req_to_next_token_scores: torch.Tensor,
    max_draft_step: int,
) -> torch.Tensor:
    scores = _reference_cumprod_scores(req_to_next_token_scores, b_req_idx, max_draft_step)
    req_num = b_req_idx.shape[0] // (max_draft_step + 1)
    all_num = req_num * (max_draft_step + 1)
    flat_scores = []
    for offset in range(all_num):
        req_idx = int(b_req_idx[offset].item())
        mtp_index = offset % (max_draft_step + 1)
        flat_scores.append(scores[req_idx, mtp_index])
    return torch.stack(flat_scores)


def _assert_topk_mask(select: torch.Tensor, flat_scores: torch.Tensor, dynamic_batch_size: int) -> None:
    k = dynamic_batch_size
    assert int(select.sum().item()) == k
    selected_scores = flat_scores[select.bool()]
    unselected_scores = flat_scores[(select == 0).bool()]
    if unselected_scores.numel() > 0:
        assert selected_scores.min() >= unselected_scores.max() - 1e-5


def _make_batch_scores(req_num: int, max_draft_step: int, rows):
    max_req = req_num
    scores = torch.zeros((max_req + 1, 16), dtype=torch.float32, device="cuda")
    for req_idx, row in enumerate(rows):
        scores[req_idx, : max_draft_step + 1] = torch.tensor(row, dtype=torch.float32, device="cuda")
    b_req_idx = torch.arange(req_num, dtype=torch.int32, device="cuda").repeat_interleave(max_draft_step + 1)
    return scores, b_req_idx


@pytest.mark.parametrize("max_draft_step", [1, 3])
def test_cumprod_scores_kernel(max_draft_step: int):
    req_num = 2
    scores, b_req_idx = _make_batch_scores(
        req_num,
        max_draft_step,
        rows=[
            [1.0] + [0.5] * max_draft_step,
            [1.0] + [0.2] * max_draft_step,
        ],
    )
    scores_clone = scores.clone()
    packed_scores = torch.empty(
        size=(req_num * (max_draft_step + 1),),
        dtype=scores_clone.dtype,
        device=scores_clone.device,
    )
    _fwd_kernel_cumprod_scores[(req_num,)](
        req_to_next_token_scores=scores_clone,
        req_to_next_token_scores_stride=scores_clone.stride(0),
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
        packed_scores=packed_scores,
        BLOCK_SIZE=triton.next_power_of_2(max_draft_step + 1),
        PACKED_ROWS_PER_REQ=max_draft_step + 1,
        num_warps=1,
        num_stages=1,
    )
    expected = _reference_cumprod_scores(scores, b_req_idx, max_draft_step)
    assert torch.equal(input=scores_clone, other=scores)
    assert torch.allclose(
        input=packed_scores,
        other=expected[:req_num, : max_draft_step + 1].flatten(),
        rtol=1e-5,
        atol=1e-5,
    )


def test_cumprod_scores_clamps_invalid_values():
    max_draft_step = 2
    req_num = 1
    scores, b_req_idx = _make_batch_scores(req_num, max_draft_step, rows=[[1.0, 0.0, 1.5]])
    raw_scores = scores.clone()
    packed_scores = torch.empty(
        size=(req_num * (max_draft_step + 1),),
        dtype=scores.dtype,
        device=scores.device,
    )
    _fwd_kernel_cumprod_scores[(req_num,)](
        req_to_next_token_scores=scores,
        req_to_next_token_scores_stride=scores.stride(0),
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
        packed_scores=packed_scores,
        BLOCK_SIZE=triton.next_power_of_2(max_draft_step + 1),
        PACKED_ROWS_PER_REQ=max_draft_step + 1,
        num_warps=1,
        num_stages=1,
    )
    # Input scores remain untouched; clamping applies only to drafts in packed_scores.
    assert torch.equal(input=scores, other=raw_scores)
    assert packed_scores[0].item() == pytest.approx(1.0)
    assert packed_scores[1].item() == pytest.approx(0.01, rel=1e-4)
    assert packed_scores[2].item() == pytest.approx(0.01 * 0.99, rel=1e-4)


def test_cumprod_scores_clamps_boundary_values():
    max_draft_step = 3
    req_num = 1
    scores, b_req_idx = _make_batch_scores(req_num, max_draft_step, rows=[[1.0, 0.995, 0.005, 0.5]])
    raw_scores = scores.clone()
    packed_scores = torch.empty(
        size=(req_num * (max_draft_step + 1),),
        dtype=scores.dtype,
        device=scores.device,
    )
    _fwd_kernel_cumprod_scores[(req_num,)](
        req_to_next_token_scores=scores,
        req_to_next_token_scores_stride=scores.stride(0),
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
        packed_scores=packed_scores,
        BLOCK_SIZE=triton.next_power_of_2(max_draft_step + 1),
        PACKED_ROWS_PER_REQ=max_draft_step + 1,
        num_warps=1,
        num_stages=1,
    )
    expected = _reference_cumprod_scores(raw_scores, b_req_idx, max_draft_step)
    assert torch.equal(input=scores, other=raw_scores)
    assert torch.allclose(input=packed_scores, other=expected[0, : max_draft_step + 1], rtol=1e-5, atol=1e-5)
    # Draft scores 0.995 and 0.005 clamp to 0.99 and 0.01.
    assert packed_scores[0].item() == pytest.approx(1.0)
    assert packed_scores[1].item() == pytest.approx(0.99, rel=1e-4)
    assert packed_scores[2].item() == pytest.approx(0.99 * 0.01, rel=1e-4)
    assert packed_scores[3].item() == pytest.approx(0.99 * 0.01 * 0.5, rel=1e-4)


def test_sample_select_count():
    max_draft_step = 3
    req_num = 3
    scores, b_req_idx = _make_batch_scores(
        req_num,
        max_draft_step,
        rows=[
            [1.0, 0.95, 0.90, 0.10],
            [1.0, 0.20, 0.80, 0.80],
            [1.0, 0.99, 0.99, 0.99],
        ],
    )
    all_num = req_num * (max_draft_step + 1)
    for dynamic_batch_size in [3, 8, all_num]:
        select = sample_dynamic_mtp_row_mask(
            dynamic_batch_size=dynamic_batch_size,
            b_req_idx=b_req_idx,
            req_to_next_token_scores=scores.clone(),
            max_draft_step=max_draft_step,
        )
        assert select.dtype == torch.int32
        assert select.shape[0] == all_num
        assert int(select.sum().item()) == dynamic_batch_size
        assert torch.all((select == 0) | (select == 1))


def test_sample_accepts_numpy_scalar_dynamic_batch_size():
    max_draft_step = 3
    scores, b_req_idx = _make_batch_scores(
        3,
        max_draft_step,
        rows=[
            [1.0, 0.95, 0.90, 0.10],
            [1.0, 0.20, 0.80, 0.80],
            [1.0, 0.99, 0.99, 0.99],
        ],
    )
    select = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=np.int64(8),
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores,
        max_draft_step=np.int64(max_draft_step),
    )
    assert int(select.sum().item()) == 8


def test_sample_topk_by_cumprod_score():
    max_draft_step = 3
    scores, b_req_idx = _make_batch_scores(
        3,
        max_draft_step,
        rows=[
            [1.0, 0.95, 0.90, 0.10],
            [1.0, 0.20, 0.80, 0.80],
            [1.0, 0.99, 0.99, 0.99],
        ],
    )
    flat_scores = _flat_cumprod_scores(b_req_idx, scores, max_draft_step)
    for dynamic_batch_size in [1, 4, 8, 12]:
        select = sample_dynamic_mtp_row_mask(
            dynamic_batch_size=dynamic_batch_size,
            b_req_idx=b_req_idx,
            req_to_next_token_scores=scores.clone(),
            max_draft_step=max_draft_step,
        )
        _assert_topk_mask(select, flat_scores, dynamic_batch_size)


def test_sample_picks_highest_cumprod_rows():
    max_draft_step = 1
    scores, b_req_idx = _make_batch_scores(
        2,
        max_draft_step,
        rows=[
            [1.0, 0.9],
            [1.0, 0.1],
        ],
    )
    flat_scores = _flat_cumprod_scores(b_req_idx, scores, max_draft_step)
    select = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=2,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores.clone(),
        max_draft_step=max_draft_step,
    )
    _assert_topk_mask(select, flat_scores, 2)
    # top-2 scores are both 0.99 at mtp_index==0 (req0 and req1 main rows)
    assert select[0].item() == 1
    assert select[2].item() == 1


@pytest.mark.parametrize(
    argnames="max_draft_step,pre_draft_step,dynamic_batch_size",
    argvalues=[(3, 0, 2), (3, 2, 0), (3, 2, 5), (3, 3, 0), (3, 3, 6), (2, 1, 3)],
)
def test_packed_scores_with_reordered_slots_and_short_drafts(
    max_draft_step: int,
    pre_draft_step: int,
    dynamic_batch_size: int,
):
    full_rows_per_req = max_draft_step + 1
    raw_scores = torch.tensor(
        data=[[0.0, 0.0, 0.5, 0.2], [0.0, 0.7, 0.5, 0.4], [0.0, 1.2, 0.8, 0.7]],
        device="cuda",
        dtype=torch.float32,
    )[:, :full_rows_per_req].contiguous()
    scores = raw_scores.clone()
    req_slot_ids = torch.tensor(data=[2, 0], device="cuda", dtype=torch.int32)
    b_req_idx = req_slot_ids.repeat_interleave(repeats=full_rows_per_req)
    expected_scores = _reference_cumprod_scores(
        req_to_next_token_scores=raw_scores,
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
    )
    packed_rows_per_req = pre_draft_step + 1
    packed_topk_indices = (
        expected_scores.index_select(dim=0, index=req_slot_ids.long())[:, :packed_rows_per_req]
        .flatten()
        .topk(k=dynamic_batch_size)
        .indices
    )
    expected_mask = torch.zeros(size=(req_slot_ids.numel() * full_rows_per_req,), dtype=torch.int32, device="cuda")
    expected_mask[
        (packed_topk_indices // packed_rows_per_req) * full_rows_per_req + packed_topk_indices % packed_rows_per_req
    ] = 1

    actual_mask = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=dynamic_batch_size,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores,
        max_draft_step=max_draft_step,
        pre_draft_step=pre_draft_step,
    )
    torch.testing.assert_close(actual=scores, expected=raw_scores)
    assert torch.equal(input=actual_mask, other=expected_mask)


@pytest.mark.parametrize(
    argnames="max_draft_step,pre_draft_step,dynamic_batch_size",
    argvalues=[(5, 2, 129), (4, 4, 129)],
)
def test_sample_dynamic_mtp_row_mask_multi_cta(
    max_draft_step: int,
    pre_draft_step: int,
    dynamic_batch_size: int,
):
    req_num = 50
    pool_size = 64
    full_rows_per_req = max_draft_step + 1
    packed_rows_per_req = pre_draft_step + 1

    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    raw_scores = (
        torch.rand(
            size=(pool_size, full_rows_per_req + 2),
            generator=generator,
            device="cuda",
            dtype=torch.float32,
        )
        * 1.4
        - 0.1
    )
    scores = raw_scores.clone()
    req_slot_ids = torch.randperm(n=pool_size, generator=generator, device="cuda", dtype=torch.int32)[:req_num]
    b_req_idx = req_slot_ids.repeat_interleave(repeats=full_rows_per_req)

    expected_scores = _reference_cumprod_scores(
        req_to_next_token_scores=raw_scores,
        b_req_idx=b_req_idx,
        max_draft_step=max_draft_step,
    )
    expected_flat_scores = expected_scores.index_select(dim=0, index=req_slot_ids.long())[
        :, :packed_rows_per_req
    ].flatten()

    actual_mask = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=dynamic_batch_size,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores,
        max_draft_step=max_draft_step,
        pre_draft_step=pre_draft_step,
    )
    actual_mask_repeat = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=dynamic_batch_size,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores,
        max_draft_step=max_draft_step,
        pre_draft_step=pre_draft_step,
    )

    assert torch.equal(input=scores, other=raw_scores)
    assert torch.equal(input=actual_mask, other=actual_mask_repeat)
    assert int(actual_mask.sum().item()) == dynamic_batch_size
    assert bool(torch.all((actual_mask == 0) | (actual_mask == 1)).item())
    actual_mask_2d = actual_mask.view(req_num, full_rows_per_req)
    if pre_draft_step < max_draft_step:
        assert int(actual_mask_2d[:, packed_rows_per_req:].sum().item()) == 0
    _assert_topk_mask(
        select=actual_mask_2d[:, :packed_rows_per_req].flatten(),
        flat_scores=expected_flat_scores,
        dynamic_batch_size=dynamic_batch_size,
    )


def test_sample_single_request():
    max_draft_step = 2
    scores, b_req_idx = _make_batch_scores(1, max_draft_step, rows=[[1.0, 0.5, 0.25]])
    flat_scores = _flat_cumprod_scores(b_req_idx, scores, max_draft_step)
    select = sample_dynamic_mtp_row_mask(
        dynamic_batch_size=2,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=scores.clone(),
        max_draft_step=max_draft_step,
    )
    _assert_topk_mask(select, flat_scores, 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
