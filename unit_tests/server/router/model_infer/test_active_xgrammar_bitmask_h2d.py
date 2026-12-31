from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.post_process import apply_constraint_mask as acm_mod
from lightllm.common.basemodel.triton_kernel.post_process.apply_constraint_mask import apply_constraint_mask
from lightllm.server.router.model_infer.mode_backend import generic_post_process as gpp
from lightllm.server.router.model_infer.mode_backend.generic_post_process import _apply_active_constraint_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "active_indices, batch_req_ids, expect_compact",
    [
        ([], [0, 2, 3, 5, 7, 17], False),
        ([3], [0, 2, 3, 5, 7, 17], True),
        ([2, 17, 5], [0, 2, 3, 5, 7, 17], True),
        (list(range(12)), list(range(12)), False),
    ],
)
@pytest.mark.parametrize("padded_vocab", [0, 17])
def test_active_constraint_mask_matches_full_table(
    active_indices: list[int],
    batch_req_ids: list[int],
    expect_compact: bool,
    padded_vocab: int,
) -> None:
    device = torch.device("cuda")
    max_reqs = 20
    vocab_size = 1024
    logits_width = vocab_size + padded_vocab
    words = (vocab_size + 31) // 32

    req_to_bitmask = torch.zeros((max_reqs, 1, words), dtype=torch.int32, pin_memory=True)
    req_to_bitmask_enabled = torch.zeros((max_reqs,), dtype=torch.bool, pin_memory=True)
    for idx in active_indices:
        req_to_bitmask_enabled[idx] = True
        req_to_bitmask[idx, 0, :] = 0x55555555 ^ (idx * 17)

    mgr = SimpleNamespace(
        req_to_bitmask=req_to_bitmask,
        req_to_bitmask_enabled=req_to_bitmask_enabled,
        vocab_size=vocab_size,
    )
    reqs = [SimpleNamespace(req_idx=i) for i in batch_req_ids]
    b_req_idx = torch.tensor(batch_req_ids, dtype=torch.int32, device=device)

    logits_ref = torch.randn((len(reqs), logits_width), dtype=torch.float32, device=device)
    logits_act = logits_ref.clone()

    apply_constraint_mask(
        logits=logits_ref,
        b_req_idx=b_req_idx,
        req_to_bitmask=req_to_bitmask.cuda(),
        req_to_bitmask_enabled=req_to_bitmask_enabled.cuda(),
        vocab_size=vocab_size,
        b_mtp_index=None,
    )

    seen_rows: list[int] = []
    orig_apply = acm_mod.apply_constraint_mask

    def _spy_apply(
        logits: torch.Tensor,
        b_req_idx: torch.Tensor,
        req_to_bitmask: torch.Tensor,
        req_to_bitmask_enabled: torch.Tensor,
        vocab_size: int,
        b_mtp_index: torch.Tensor | None = None,
    ) -> None:
        seen_rows.append(req_to_bitmask.shape[0])
        orig_apply(
            logits=logits,
            b_req_idx=b_req_idx,
            req_to_bitmask=req_to_bitmask,
            req_to_bitmask_enabled=req_to_bitmask_enabled,
            vocab_size=vocab_size,
            b_mtp_index=b_mtp_index,
        )

    with patch.object(gpp, "apply_constraint_mask", _spy_apply):
        _apply_active_constraint_mask(
            logits=logits_act,
            reqs=reqs,
            b_req_idx=b_req_idx,
            sampling_params_manager=mgr,
            b_mtp_index=None,
        )

    torch.testing.assert_close(actual=logits_act, expected=logits_ref, equal_nan=True)
    if not active_indices:
        assert seen_rows == []
    elif expect_compact:
        assert seen_rows == [len(active_indices)]
    else:
        assert seen_rows == [max_reqs]


@pytest.mark.parametrize("active_indices", [[3], [3, 17]])
def test_active_constraint_mask_mtp_index_and_cuda_fallback(active_indices: list[int]) -> None:
    device = torch.device("cuda")
    max_reqs = 20
    width = 4
    vocab_size = 1024
    words = (vocab_size + 31) // 32
    batch_req_ids = [3, 3, 3, 5, 5, 17, 17, 17, 17]
    mtp_indices = [0, 1, 2, 0, 1, 0, 1, 2, 3]

    req_to_bitmask = torch.zeros((max_reqs, width, words), dtype=torch.int32, pin_memory=True)
    req_to_bitmask_enabled = torch.zeros((max_reqs,), dtype=torch.bool, pin_memory=True)
    for idx in active_indices:
        req_to_bitmask_enabled[idx] = True
        for step in range(width):
            req_to_bitmask[idx, step, :] = 0x33333333 ^ (idx * 31 + step * 7)

    mgr = SimpleNamespace(
        req_to_bitmask=req_to_bitmask,
        req_to_bitmask_enabled=req_to_bitmask_enabled,
        vocab_size=vocab_size,
    )
    reqs = [SimpleNamespace(req_idx=i) for i in batch_req_ids]
    b_req_idx = torch.tensor(batch_req_ids, dtype=torch.int32, device=device)
    b_mtp_index = torch.tensor(mtp_indices, dtype=torch.int32, device=device)

    logits_ref = torch.randn((len(reqs), vocab_size + 13), dtype=torch.float32, device=device)
    logits_act = logits_ref.clone()
    logits_cuda_mgr = logits_ref.clone()

    apply_constraint_mask(
        logits=logits_ref,
        b_req_idx=b_req_idx,
        req_to_bitmask=req_to_bitmask.cuda(),
        req_to_bitmask_enabled=req_to_bitmask_enabled.cuda(),
        vocab_size=vocab_size,
        b_mtp_index=b_mtp_index,
    )
    _apply_active_constraint_mask(
        logits=logits_act,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=mgr,
        b_mtp_index=b_mtp_index,
    )
    torch.testing.assert_close(actual=logits_act, expected=logits_ref, equal_nan=True)

    # CUDA-resident bitmask table must take full-table path without CPU indexing errors.
    cuda_mgr = SimpleNamespace(
        req_to_bitmask=req_to_bitmask.cuda(),
        req_to_bitmask_enabled=req_to_bitmask_enabled,
        vocab_size=vocab_size,
    )
    _apply_active_constraint_mask(
        logits=logits_cuda_mgr,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=cuda_mgr,
        b_mtp_index=b_mtp_index,
    )
    torch.testing.assert_close(actual=logits_cuda_mgr, expected=logits_ref, equal_nan=True)
