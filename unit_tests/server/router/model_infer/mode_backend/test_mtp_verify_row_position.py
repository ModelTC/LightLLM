import collections
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from unit_tests.server.grammar_helpers import make_mask_buffers, make_req, prepare_sampling_tensors
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty_gpu_cache import apply_penalty_gpu_cache
from lightllm.common.req_manager.req_sampling_params import ReqSamplingParamsManager
from lightllm.server.router.model_infer.mode_backend.generic_post_process import g_pin_mem_manager
from lightllm.server.router.model_infer.mtp_speculative import utils as mtp_utils
from lightllm.server.router.model_infer.mtp_speculative.proposers.base import SpecProposal

# The kernel test needs CUDA, or Triton's CPU interpreter (TRITON_INTERPRET=1) with CPU tensors.
KERNEL_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)


def test_mtp_verify_rows_use_their_own_output_position():
    # Three verify rows of one request after 3 committed tokens predict outputs #4, #5 and #6.
    req = make_req()
    req.cur_output_len = 3
    req.sampling_param.shm_param.min_new_tokens = 5
    req.sampling_param.shm_param.exponential_decay_length_penalty = SimpleNamespace(to_tuple=lambda: (2, 1.5))
    reqs = [req, req, req]

    tensors = prepare_sampling_tensors(reqs, make_mask_buffers([req], verify_width=3))

    b_length_penalty_param, b_mask_eos_reqs = tensors[4], tensors[5]
    # EOS is allowed from output #5 on; the length penalty grows by one per position past token 2.
    assert b_mask_eos_reqs.tolist() == [True, False, False]
    assert b_length_penalty_param.tolist() == [1, 2, 3]


def test_cpu_counter_counts_drafts_ahead_of_each_verify_row():
    manager = ReqSamplingParamsManager.__new__(ReqSamplingParamsManager)
    manager.penalty_counter_mode = "cpu_counter"
    # Column 0 is the last committed token, columns 1.. are the drafts fed to verify rows 1.. .
    manager.req_to_next_token_ids_cpu = torch.tensor([[7, 9, 7]], dtype=torch.int64)
    req = SimpleNamespace(req_idx=0, need_out_token_id_statistics=True, out_token_id_count=collections.Counter({7: 1}))

    def cpu_tensor(key, data, dtype):
        tensor = torch.tensor(data, dtype=dtype)
        return SimpleNamespace(cuda=lambda non_blocking: tensor)

    with patch.object(g_pin_mem_manager, "gen_from_list", side_effect=cpu_tensor):
        token_ids, token_counts, cumsum = manager.gen_cpu_out_token_counter_sampling_params(req_objs=[req, req, req])

    rows = [
        dict(zip(token_ids[cumsum[i] : cumsum[i + 1]].tolist(), token_counts[cumsum[i] : cumsum[i + 1]].tolist()))
        for i in range(3)
    ]
    assert rows == [{7: 1}, {7: 1, 9: 1}, {7: 2, 9: 1}]
    assert req.out_token_id_count == {7: 1}


@pytest.mark.skipif(KERNEL_DEVICE is None, reason="requires CUDA or TRITON_INTERPRET=1")
def test_gpu_counter_penalty_counts_drafts_ahead_of_each_verify_row():
    device = KERNEL_DEVICE
    vocab_size = 16
    manager = SimpleNamespace(
        vocab_size=vocab_size,
        req_to_presence_penalty=torch.tensor([0.0], device=device),
        req_to_frequency_penalty=torch.tensor([1.0], device=device),
        req_to_repetition_penalty=torch.tensor([1.0], device=device),
        req_to_exponential_decay_length_penalty=torch.tensor([1.0], device=device),
        req_to_out_token_id_counter=torch.zeros((1, vocab_size), dtype=torch.int32, device=device),
        req_to_next_token_ids=torch.tensor([[7, 9, 7]], dtype=torch.int64, device=device),
    )
    manager.req_to_out_token_id_counter[0, 7] = 1
    logits = torch.zeros((3, vocab_size), dtype=torch.float32, device=device)

    apply_penalty_gpu_cache(
        Logits=logits,
        b_req_idx=torch.zeros(3, dtype=torch.int32, device=device),
        b_length_penalty_param=torch.zeros(3, dtype=torch.int32, device=device),
        b_mask_eos_reqs=torch.zeros(3, dtype=torch.bool, device=device),
        eos_ids=torch.tensor([0], dtype=torch.int32, device=device),
        sampling_params_manager=manager,
        b_mtp_index=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
    )

    # The frequency penalty subtracts each token's count in the row's own history.
    assert (-logits[:, 7]).tolist() == [1.0, 1.0, 2.0]
    assert (-logits[:, 9]).tolist() == [0.0, 1.0, 1.0]


def test_cpu_counter_refreshes_cpu_draft_snapshot_after_scatter(monkeypatch):
    def fake_scatter(req_to_next_token_ids, **kwargs):
        req_to_next_token_ids[0] = torch.tensor([7, 9, 7], dtype=torch.int64)

    monkeypatch.setattr(mtp_utils, "mtp_scatter_next_token_ids", fake_scatter)
    manager = SimpleNamespace(
        penalty_counter_mode="cpu_counter",
        req_to_bitmask_enabled=None,
        req_to_next_token_ids=torch.zeros((1, 3), dtype=torch.int64),
        req_to_next_token_ids_cpu=torch.zeros((1, 3), dtype=torch.int64),
        req_to_next_token_scores=None,
    )
    backend = SimpleNamespace(model=SimpleNamespace(req_manager=SimpleNamespace(req_sampling_params_manager=manager)))

    mtp_utils.scatter_mtp_next_tokens(
        backend=backend,
        proposal=SpecProposal(token_ids=torch.tensor([[9, 7]], dtype=torch.int64)),
        target_next_token_ids=torch.tensor([7], dtype=torch.int64),
        b_req_mtp_start_loc=torch.tensor([0], dtype=torch.int32),
        b_req_idx=torch.tensor([0], dtype=torch.int32),
        mtp_accept_len=torch.ones(1, dtype=torch.int32),
    )

    # The CPU penalty counter reads the drafts of the next verify step from the CPU snapshot.
    assert manager.req_to_next_token_ids_cpu.tolist() == [[7, 9, 7]]
