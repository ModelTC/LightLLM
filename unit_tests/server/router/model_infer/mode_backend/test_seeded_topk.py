from types import SimpleNamespace

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import generic_post_process as sampling


@pytest.mark.parametrize("limit", [1, 7, 20, 32, 64])
def test_seeded_verify_rows_preserve_dense_draws(monkeypatch, limit):
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("CUDA sampler")
    monkeypatch.setattr(sampling, "get_env_start_args", lambda: SimpleNamespace(sampling_backend="flashinfer"))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(173)
        probs = torch.randn(7, 32769, device="cuda").round().softmax(-1)
        gen = torch.Generator(device="cuda").manual_seed(41)
        reqs = [
            SimpleNamespace(
                generator=gen if i < 5 else None, sampling_param=SimpleNamespace(shm_param=SimpleNamespace(top_k=limit))
            )
            for i in range(probs.size(0))
        ]
        ps = torch.linspace(0.01, 1, probs.size(0), device="cuda")
        ks = torch.full((probs.size(0),), limit, device="cuda", dtype=torch.int32)
        global_before, local_before = torch.cuda.get_rng_state(), gen.get_state()
        full, order = sampling._top_p_top_k(probs, ps, ks)
        index = sampling._random_sample(full, reqs, True).view(-1, 1)
        expected = order.gather(1, index).view(-1), full.gather(1, index).log().view(-1)
        global_after, local_after = torch.cuda.get_rng_state(), gen.get_state()
        torch.cuda.set_rng_state(global_before)
        gen.set_state(local_before)
        ids, logs = sampling._top_p_top_k_sample(reqs, probs, ps, ks, True)
        torch.testing.assert_close(ids, expected[0], atol=0, rtol=0)
        torch.testing.assert_close(logs, expected[1], atol=0, rtol=0)
        assert torch.equal(torch.cuda.get_rng_state(), global_after)
        assert torch.equal(gen.get_state(), local_after)
