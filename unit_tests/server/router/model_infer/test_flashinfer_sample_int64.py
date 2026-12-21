"""CPU regression test: flashinfer _top_p_top_k_sample must return int64 token IDs."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import generic_post_process as gpp


@pytest.mark.parametrize(
    "sampled_ids,probs",
    [
        ([0], [[0.2, 0.8]]),
        ([3], [[0.1, 0.2, 0.3, 0.4]]),
        ([0, 3], [[0.1, 0.7, 0.1, 0.1], [0.05, 0.05, 0.1, 0.8]]),
    ],
)
def test_flashinfer_top_p_top_k_sample_returns_int64_token_ids(monkeypatch, sampled_ids, probs):
    fake_sampling = ModuleType("flashinfer.sampling")
    fake_sampling.top_k_top_p_sampling_from_probs = lambda probs, top_k, top_p, **kwargs: torch.tensor(
        sampled_ids, dtype=torch.int32
    )
    fake_flashinfer = ModuleType("flashinfer")
    fake_flashinfer.sampling = fake_sampling
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.sampling", fake_sampling)
    monkeypatch.setattr(gpp, "get_env_start_args", lambda: SimpleNamespace(sampling_backend="flashinfer"))

    probs = torch.tensor(probs, dtype=torch.float32)
    token_ids, logprobs = gpp._top_p_top_k_sample(
        reqs=[],
        probs=probs,
        b_top_ps=torch.full((len(sampled_ids),), 0.9, dtype=torch.float32),
        b_top_ks=torch.full((len(sampled_ids),), 2, dtype=torch.int32),
        exist_req_use_random_seed=False,
    )

    assert token_ids.dtype == torch.int64
    assert token_ids.tolist() == sampled_ids
    selected = probs.gather(1, torch.tensor(sampled_ids).view(-1, 1)).view(-1)
    torch.testing.assert_close(logprobs, torch.log(selected))
