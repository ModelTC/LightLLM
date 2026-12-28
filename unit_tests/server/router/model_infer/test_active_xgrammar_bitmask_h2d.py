from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.post_process.apply_constraint_mask import apply_constraint_mask
from lightllm.server.router.model_infer.mode_backend.generic_post_process import _apply_active_constraint_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("active_indices", [[], [3], [2, 17, 5], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
def test_active_constraint_mask_matches_full_table(active_indices):
    device = torch.device("cuda")
    max_reqs = 20
    vocab_size = 1024
    words = (vocab_size + 31) // 32
    batch_req_ids = [0, 2, 3, 5, 7, 17] if max(active_indices, default=0) >= 10 else list(range(12))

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

    logits_ref = torch.randn((len(reqs), vocab_size), dtype=torch.float32, device=device)
    logits_act = logits_ref.clone()

    apply_constraint_mask(
        logits=logits_ref,
        b_req_idx=b_req_idx,
        req_to_bitmask=req_to_bitmask.cuda(),
        req_to_bitmask_enabled=req_to_bitmask_enabled.cuda(),
        vocab_size=vocab_size,
        b_mtp_index=None,
    )
    _apply_active_constraint_mask(
        logits=logits_act,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=mgr,
        b_mtp_index=None,
    )
    torch.testing.assert_close(logits_act, logits_ref, equal_nan=True)
