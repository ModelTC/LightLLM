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


@pytest.mark.parametrize("top_k", [2, 7, 20, 32])
def test_ranked_tiles_preserve_tie_order(top_k):
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("CUDA sampler")
    from lightllm.common.basemodel.triton_kernel.local_vocab_topk import local_vocab_ranked_topk

    # Include an incomplete tile, equal maxima across tiles, several winners
    # in one tile, signed zero, and rows with more tied NaNs than the limit.
    rows, vocab = 64, 100 * 1024 + 3
    data = torch.zeros(rows, vocab, device="cuda")
    data[0::4, ::1024] = 0.5
    data[0::4, -3:] = 0.75
    data[1::4, -1026:-990] = 0.5
    data[2::4, 1::1024] = float("nan")
    data[3::4, ::2] = -0.0
    values, ids = local_vocab_ranked_topk(data, top_k)
    ordered = data.sort(dim=-1, descending=True, stable=True)
    assert torch.equal(ids, ordered.indices[:, :top_k])
    assert torch.equal(values.view(torch.int32), ordered.values[:, :top_k].contiguous().view(torch.int32))
