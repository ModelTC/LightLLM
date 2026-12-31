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


def _reference_padded_decode_model_input(model_input: ModelInput, new_batch_size: int, hold_req_id: int) -> ModelInput:
    import copy
    import torch.nn.functional as F
    from lightllm.utils.custom_kernel_utis import pad2dim_tensor_to_new_batch

    if model_input.batch_size == new_batch_size:
        return model_input
    padded_batch_size = new_batch_size - model_input.batch_size
    out = copy.copy(model_input)
    out.batch_size = new_batch_size
    out.total_token_num += padded_batch_size * 2
    out.max_kv_seq_len = max(2, model_input.max_kv_seq_len)
    out.input_ids = F.pad(out.input_ids, (0, padded_batch_size), mode="constant", value=1)
    out.b_req_idx = F.pad(out.b_req_idx, (0, padded_batch_size), mode="constant", value=hold_req_id)
    out.b_mtp_index = F.pad(out.b_mtp_index, (0, padded_batch_size), mode="constant", value=0)
    out.b_seq_len = F.pad(out.b_seq_len, (0, padded_batch_size), mode="constant", value=2)
    if out.b_position_delta is not None:
        out.b_position_delta = F.pad(out.b_position_delta, (0, padded_batch_size), mode="constant", value=0)
    out.b_shared_seq_len = F.pad(out.b_shared_seq_len, (0, padded_batch_size), mode="constant", value=0)
    out.b_shared_radix_node_id = F.pad(out.b_shared_radix_node_id, (0, padded_batch_size), mode="constant", value=-1)
    out.multimodal_params = out.multimodal_params + [{"images": [], "audios": []} for _ in range(padded_batch_size)]
    if out.mtp_draft_input_hiddens is not None:
        out.mtp_draft_input_hiddens = pad2dim_tensor_to_new_batch(
            input=out.mtp_draft_input_hiddens,
            new_batch_size=new_batch_size,
        )
    out.check_input()
    return out


def _make_decode_model_input(
    batch_size: int,
    device: str = "cuda",
    with_draft_hidden: bool = False,
    radix_base: int = 2 ** 44,
    req_dtype: torch.dtype = torch.int32,
    radix_dtype: torch.dtype = torch.int64,
    offset: int = 0,
) -> ModelInput:
    idx = torch.arange(batch_size + offset, device=device, dtype=torch.int32)[offset : offset + batch_size]
    hiddens = None
    if with_draft_hidden:
        hiddens = torch.arange(batch_size * 8, device=device, dtype=torch.bfloat16).reshape(batch_size, 8)
    return ModelInput(
        batch_size=batch_size,
        total_token_num=batch_size * 64,
        max_q_seq_len=1,
        max_kv_seq_len=64 if batch_size > 0 else 0,
        input_ids=(torch.arange(batch_size + offset, device=device, dtype=torch.int64) + 5)[
            offset : offset + batch_size
        ],
        b_req_idx=idx.to(req_dtype) + 3,
        b_mtp_index=idx % 3,
        b_seq_len=idx + 4,
        b_position_delta=-idx,
        b_shared_seq_len=idx + 1,
        b_shared_radix_node_id=(torch.arange(batch_size + offset, device=device, dtype=radix_dtype) + radix_base)[
            offset : offset + batch_size
        ],
        is_prefill=False,
        multimodal_params=[{"images": [], "audios": []} for _ in range(batch_size)],
        mtp_draft_input_hiddens=hiddens,
    )


def _assert_model_input_equal(actual: ModelInput, expected: ModelInput) -> None:
    for name, exp_val in vars(expected).items():
        act_val = getattr(actual, name)
        if torch.is_tensor(exp_val):
            assert torch.is_tensor(act_val), name
            assert act_val.dtype == exp_val.dtype, name
            assert act_val.device == exp_val.device, name
            assert act_val.shape == exp_val.shape, name
            assert torch.equal(act_val, exp_val), name
        else:
            assert act_val == exp_val, name


def _track_fused_pad_launches(monkeypatch) -> list[int]:
    """Count actual Triton kernel launches performed by pad_decode_model_input_meta."""
    calls = [0]
    orig_kernel = dynamic_mtp_utils._pad_decode_model_input_meta_kernel

    class _TrackedKernel:
        def __getitem__(self, grid):
            launcher = orig_kernel[grid]

            def launch(*args, **kwargs):
                calls[0] += 1
                return launcher(*args, **kwargs)

            return launch

    monkeypatch.setattr(dynamic_mtp_utils, "_pad_decode_model_input_meta_kernel", _TrackedKernel())
    return calls


@pytest.mark.parametrize(
    argnames="old_batch,new_batch",
    argvalues=[
        (0, 0),
        (0, 1),
        (0, 3),
        (1, 4),
        (31, 32),
        (63, 64),
        (125, 128),
        (253, 256),
        (256, 257),
        (257, 320),
        (511, 512),
        (513, 544),
        (32, 32),
    ],
)
@pytest.mark.parametrize("with_draft_hidden", [False, True])
def test_padded_decode_fused_matches_reference(old_batch: int, new_batch: int, with_draft_hidden: bool, monkeypatch):
    from types import SimpleNamespace
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    hold_req_id = 88
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    model_input = _make_decode_model_input(batch_size=old_batch, with_draft_hidden=with_draft_hidden)
    fused_launches = _track_fused_pad_launches(monkeypatch)

    expected = _reference_padded_decode_model_input(model_input, new_batch, hold_req_id)
    actual = TpPartBaseModel._create_padded_decode_model_input(model, model_input, new_batch)
    _assert_model_input_equal(actual, expected)
    if old_batch != new_batch:
        assert fused_launches[0] == 1
        assert actual.input_ids is not model_input.input_ids
        assert actual.b_req_idx is not model_input.b_req_idx
        assert actual.multimodal_params is not model_input.multimodal_params
    else:
        assert fused_launches[0] == 0
        assert actual is model_input


def test_padded_decode_int64_req_id_and_radix_id(monkeypatch):
    from types import SimpleNamespace
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    hold_req_id = (1 << 33) + 17
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    model_input = _make_decode_model_input(
        batch_size=13,
        radix_base=(1 << 44),
        req_dtype=torch.int64,
        radix_dtype=torch.int64,
    )
    fused_launches = _track_fused_pad_launches(monkeypatch)
    expected = _reference_padded_decode_model_input(model_input, 20, hold_req_id)
    actual = TpPartBaseModel._create_padded_decode_model_input(model, model_input, 20)
    assert fused_launches[0] == 1
    _assert_model_input_equal(actual, expected)
    assert torch.equal(actual.b_req_idx[13:], torch.full((7,), hold_req_id, dtype=torch.int64, device="cuda"))


def test_padded_decode_noncontiguous_and_dtype_fallback(monkeypatch):
    import copy
    from types import SimpleNamespace
    from lightllm.common.basemodel import basemodel as basemodel_mod

    hold_req_id = 91
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    base_input = _make_decode_model_input(batch_size=16)
    fused_launches = _track_fused_pad_launches(monkeypatch)

    for key in (
        "input_ids",
        "b_req_idx",
        "b_mtp_index",
        "b_seq_len",
        "b_position_delta",
        "b_shared_seq_len",
        "b_shared_radix_node_id",
    ):
        noncontig = copy.copy(base_input)
        setattr(noncontig, key, getattr(noncontig, key).repeat_interleave(2)[::2])
        assert not getattr(noncontig, key).is_contiguous()
        expected = _reference_padded_decode_model_input(noncontig, 24, hold_req_id)
        actual = basemodel_mod.TpPartBaseModel._create_padded_decode_model_input(model, noncontig, 24)
        _assert_model_input_equal(actual, expected)
    assert fused_launches[0] == 0

    # Fallback when a metadata tensor uses a dtype outside (int32, int64).
    int16_input = copy.copy(base_input)
    int16_input.b_shared_seq_len = int16_input.b_shared_seq_len.to(torch.int16)
    expected = _reference_padded_decode_model_input(int16_input, 24, hold_req_id)
    actual = basemodel_mod.TpPartBaseModel._create_padded_decode_model_input(model, int16_input, 24)
    _assert_model_input_equal(actual, expected)
    assert fused_launches[0] == 0

    # Fallback when tensors are on CPU.
    cpu_input = _make_decode_model_input(batch_size=16, device="cpu")
    expected = _reference_padded_decode_model_input(cpu_input, 24, hold_req_id)
    actual = basemodel_mod.TpPartBaseModel._create_padded_decode_model_input(model, cpu_input, 24)
    _assert_model_input_equal(actual, expected)
    assert fused_launches[0] == 0


def test_padded_decode_rejects_mismatched_input_ids_length(monkeypatch):
    import copy
    from types import SimpleNamespace
    from lightllm.common.basemodel import basemodel as basemodel_mod

    hold_req_id = 77
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    base_input = _make_decode_model_input(batch_size=8)
    mismatched = copy.copy(base_input)
    # Force an input_ids length mismatch after ModelInput.__post_init__.
    mismatched.input_ids = torch.arange(5, device="cuda", dtype=torch.int64)
    fused_launches = _track_fused_pad_launches(monkeypatch)

    assert (
        dynamic_mtp_utils.pad_decode_model_input_meta(
            input_ids=mismatched.input_ids,
            b_req_idx=mismatched.b_req_idx,
            b_mtp_index=mismatched.b_mtp_index,
            b_seq_len=mismatched.b_seq_len,
            b_position_delta=mismatched.b_position_delta,
            b_shared_seq_len=mismatched.b_shared_seq_len,
            b_shared_radix_node_id=mismatched.b_shared_radix_node_id,
            old_batch_size=8,
            new_batch_size=16,
            hold_req_id=hold_req_id,
        )
        is None
    )

    # Fallback runs F.pad without truncating other fields to mismatched input_ids length.
    padded = basemodel_mod.TpPartBaseModel._create_padded_decode_model_input(model, mismatched, 16)
    expected = _reference_padded_decode_model_input(mismatched, 16, hold_req_id)
    assert fused_launches[0] == 0
    _assert_model_input_equal(padded, expected)
    assert padded.input_ids.shape == (13,)
    assert padded.b_req_idx.shape == (16,)


def test_padded_decode_cuda_device_mismatch_fallback(monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    import copy
    from types import SimpleNamespace
    from lightllm.common.basemodel import basemodel as basemodel_mod

    hold_req_id = 55
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    base_input = _make_decode_model_input(batch_size=8, device="cuda:0")
    mixed = copy.copy(base_input)
    mixed.b_seq_len = mixed.b_seq_len.to("cuda:1")
    fused_launches = _track_fused_pad_launches(monkeypatch)

    assert (
        dynamic_mtp_utils.pad_decode_model_input_meta(
            input_ids=mixed.input_ids,
            b_req_idx=mixed.b_req_idx,
            b_mtp_index=mixed.b_mtp_index,
            b_seq_len=mixed.b_seq_len,
            b_position_delta=mixed.b_position_delta,
            b_shared_seq_len=mixed.b_shared_seq_len,
            b_shared_radix_node_id=mixed.b_shared_radix_node_id,
            old_batch_size=8,
            new_batch_size=16,
            hold_req_id=hold_req_id,
        )
        is None
    )
    # _create_padded_decode_model_input must not launch the fused kernel across devices.
    padded = basemodel_mod.TpPartBaseModel._create_padded_decode_model_input(model, mixed, 16)
    assert fused_launches[0] == 0
    assert padded.b_seq_len.device == torch.device("cuda:1")
    assert padded.input_ids.device == torch.device("cuda:0")


@pytest.mark.parametrize("offset", [0, 1])
def test_padded_decode_non_current_cuda_device_fuses_and_restores(offset: int, monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    from types import SimpleNamespace
    from lightllm.common.basemodel import basemodel as basemodel_mod

    old_batch = 31
    new_batch = 32
    hold_req_id = 4096
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    fused_launches = _track_fused_pad_launches(monkeypatch)

    with torch.cuda.device(0):
        model_input = _make_decode_model_input(
            batch_size=old_batch,
            device="cuda:1",
            radix_base=(1 << 44),
            offset=offset,
        )
        assert torch.cuda.current_device() == 0
        expected = _reference_padded_decode_model_input(model_input, new_batch, hold_req_id)
        actual = basemodel_mod.TpPartBaseModel._create_padded_decode_model_input(model, model_input, new_batch)
        assert torch.cuda.current_device() == 0
        assert fused_launches[0] == 1
        _assert_model_input_equal(actual, expected)
        assert actual.input_ids.device == torch.device("cuda:1")


def test_pad_decode_model_input_meta_cuda_graph_capture_replay():
    old_batch = 19
    new_batch = 32
    hold_req_id = 42
    model_input = _make_decode_model_input(batch_size=old_batch)
    in_ids = model_input.input_ids.clone()
    in_req = model_input.b_req_idx.clone()
    in_mtp = model_input.b_mtp_index.clone()
    in_seq = model_input.b_seq_len.clone()
    in_pos = model_input.b_position_delta.clone()
    in_sh_seq = model_input.b_shared_seq_len.clone()
    in_sh_node = model_input.b_shared_radix_node_id.clone()

    def run_pad():
        return dynamic_mtp_utils.pad_decode_model_input_meta(
            input_ids=in_ids,
            b_req_idx=in_req,
            b_mtp_index=in_mtp,
            b_seq_len=in_seq,
            b_position_delta=in_pos,
            b_shared_seq_len=in_sh_seq,
            b_shared_radix_node_id=in_sh_node,
            old_batch_size=old_batch,
            new_batch_size=new_batch,
            hold_req_id=hold_req_id,
        )

    # Warmup before capture so Triton compiles outside graph capture.
    _ = run_pad()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_pad()

    # Update inputs in place and replay.
    in_ids.add_(100)
    in_req.add_(7)
    in_mtp.copy_((in_mtp + 1) % 4)
    in_seq.add_(10)
    in_pos.sub_(5)
    in_sh_seq.add_(3)
    in_sh_node.add_(11)
    graph.replay()
    torch.cuda.synchronize()

    updated = ModelInput(
        batch_size=old_batch,
        total_token_num=old_batch * 64,
        max_q_seq_len=1,
        max_kv_seq_len=64,
        input_ids=in_ids,
        b_req_idx=in_req,
        b_mtp_index=in_mtp,
        b_seq_len=in_seq,
        b_position_delta=in_pos,
        b_shared_seq_len=in_sh_seq,
        b_shared_radix_node_id=in_sh_node,
        is_prefill=False,
        multimodal_params=[{"images": [], "audios": []} for _ in range(old_batch)],
    )
    expected = _reference_padded_decode_model_input(updated, new_batch, hold_req_id)
    for act_t, exp_t in zip(
        out,
        (
            expected.input_ids,
            expected.b_req_idx,
            expected.b_mtp_index,
            expected.b_seq_len,
            expected.b_position_delta,
            expected.b_shared_seq_len,
            expected.b_shared_radix_node_id,
        ),
    ):
        assert torch.equal(act_t, exp_t)


def test_pad_decode_model_input_meta_empty_zero_batch():
    empty_i64 = torch.empty((0,), dtype=torch.int64, device="cuda")
    empty_i32 = torch.empty((0,), dtype=torch.int32, device="cuda")
    out = dynamic_mtp_utils.pad_decode_model_input_meta(
        input_ids=empty_i64,
        b_req_idx=empty_i32,
        b_mtp_index=empty_i32,
        b_seq_len=empty_i32,
        b_position_delta=empty_i32,
        b_shared_seq_len=empty_i32,
        b_shared_radix_node_id=empty_i64,
        old_batch_size=0,
        new_batch_size=0,
        hold_req_id=88,
    )
    for t in out:
        assert t.shape == (0,)
        assert t.is_cuda


@pytest.mark.parametrize(
    argnames="req_dtype,hold_req_id",
    argvalues=[
        (torch.int32, 1 << 31),
        (torch.int32, -(1 << 31) - 1),
        (torch.int32, (1 << 33) + 17),
        (torch.int64, (1 << 53) + 1),
        (torch.int64, -(1 << 53) - 1),
        (torch.int64, (1 << 63) - 1),
    ],
)
def test_padded_decode_hold_req_id_out_of_range_fallback(req_dtype: torch.dtype, hold_req_id: int, monkeypatch):
    from types import SimpleNamespace
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    model_input = _make_decode_model_input(batch_size=8, req_dtype=req_dtype)
    fused_launches = _track_fused_pad_launches(monkeypatch)

    assert (
        dynamic_mtp_utils.pad_decode_model_input_meta(
            input_ids=model_input.input_ids,
            b_req_idx=model_input.b_req_idx,
            b_mtp_index=model_input.b_mtp_index,
            b_seq_len=model_input.b_seq_len,
            b_position_delta=model_input.b_position_delta,
            b_shared_seq_len=model_input.b_shared_seq_len,
            b_shared_radix_node_id=model_input.b_shared_radix_node_id,
            old_batch_size=8,
            new_batch_size=12,
            hold_req_id=hold_req_id,
        )
        is None
    )

    try:
        expected = _reference_padded_decode_model_input(model_input, 12, hold_req_id)
    except Exception as exp_exc:
        with pytest.raises(type(exp_exc)):
            TpPartBaseModel._create_padded_decode_model_input(model, model_input, 12)
    else:
        actual = TpPartBaseModel._create_padded_decode_model_input(model, model_input, 12)
        _assert_model_input_equal(actual, expected)
    assert fused_launches[0] == 0


def test_padded_decode_neg_view_fallback(monkeypatch):
    import copy
    from types import SimpleNamespace
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    hold_req_id = 64
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=hold_req_id))
    base_input = _make_decode_model_input(batch_size=12)
    fused_launches = _track_fused_pad_launches(monkeypatch)

    for key in (
        "input_ids",
        "b_req_idx",
        "b_mtp_index",
        "b_seq_len",
        "b_position_delta",
        "b_shared_seq_len",
        "b_shared_radix_node_id",
    ):
        neg_input = copy.copy(base_input)
        neg_tensor = torch._neg_view(getattr(neg_input, key))
        assert neg_tensor.is_neg()
        assert neg_tensor.is_contiguous()
        setattr(neg_input, key, neg_tensor)
        expected = _reference_padded_decode_model_input(neg_input, 16, hold_req_id)
        actual = TpPartBaseModel._create_padded_decode_model_input(model, neg_input, 16)
        _assert_model_input_equal(actual, expected)
    assert fused_launches[0] == 0


@pytest.mark.parametrize("new_batch_size", [1 << 31, (1 << 31) + 1])
def test_pad_decode_model_input_meta_rejects_oversized_new_batch(new_batch_size: int, monkeypatch):
    model_input = _make_decode_model_input(batch_size=8)
    fused_launches = _track_fused_pad_launches(monkeypatch)

    out = dynamic_mtp_utils.pad_decode_model_input_meta(
        input_ids=model_input.input_ids,
        b_req_idx=model_input.b_req_idx,
        b_mtp_index=model_input.b_mtp_index,
        b_seq_len=model_input.b_seq_len,
        b_position_delta=model_input.b_position_delta,
        b_shared_seq_len=model_input.b_shared_seq_len,
        b_shared_radix_node_id=model_input.b_shared_radix_node_id,
        old_batch_size=8,
        new_batch_size=new_batch_size,
        hold_req_id=88,
    )
    assert out is None
    assert fused_launches[0] == 0


def test_warmup_pad_decode_model_input_meta_caches_and_skips_non_cuda():
    from types import SimpleNamespace
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    kernel = dynamic_mtp_utils._pad_decode_model_input_meta_kernel

    def _cache_count() -> int:
        if hasattr(kernel, "device_caches"):
            total = 0
            for tup in kernel.device_caches.values():
                cache_dict = tup[0] if isinstance(tup, tuple) else tup
                if isinstance(cache_dict, dict):
                    total += len(cache_dict)
            return total
        return sum(len(entries) for entries in getattr(kernel, "cache", {}).values())

    if hasattr(kernel, "device_caches"):
        kernel.device_caches.clear()
    elif hasattr(kernel, "cache"):
        kernel.cache.clear()

    # Non-CUDA device skips silently without compiling.
    dynamic_mtp_utils.warmup_pad_decode_model_input_meta(device=torch.device("cpu"), hold_req_id=88)
    assert _cache_count() == 0

    # CUDA 1->2 warmup compiles the kernel before the first real expansion batch.
    dynamic_mtp_utils.warmup_pad_decode_model_input_meta(device=torch.device("cuda:0"), hold_req_id=88)
    torch.cuda.synchronize()
    warmed_variants = _cache_count()
    assert warmed_variants >= 1

    # Subsequent real 33->48 padding reuses the warmed binary without recompiling.
    model = SimpleNamespace(req_manager=SimpleNamespace(HOLD_REQUEST_ID=88))
    model_input = _make_decode_model_input(batch_size=33, device="cuda:0")
    expected = _reference_padded_decode_model_input(model_input, 48, 88)
    actual = TpPartBaseModel._create_padded_decode_model_input(model, model_input, 48)
    torch.cuda.synchronize()
    _assert_model_input_equal(actual, expected)
    assert _cache_count() == warmed_variants


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
