"""Unit tests for opt-in LIGHTLLM_FUSED_GUMBEL_SAMPLE in generic_post_process.sample()."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import generic_post_process as gpp
from lightllm.utils.envs_utils import enable_env_vars

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_req(req_idx: int, temperature: float, seed: int | None = None) -> SimpleNamespace:
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cuda").manual_seed(seed)
    return SimpleNamespace(
        req_idx=req_idx,
        generator=gen,
        sampling_param=SimpleNamespace(
            shm_param=SimpleNamespace(
                temperature=temperature,
                top_p=1.0,
                top_k=-1,
                output_top_logprobs=-1,
            )
        ),
    )


def _make_fake_ctx(vocab_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        req_manager=SimpleNamespace(
            req_sampling_params_manager=SimpleNamespace(
                vocab_size=vocab_size,
                penalty_counter_mode="gpu_cache",
                req_to_bitmask=None,
                req_to_bitmask_enabled=None,
            )
        )
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temps", [[1.0, 1.0, 1.0, 1.0], [0.5, 0.8, 1.2, 2.0]])
def test_fused_gumbel_exact_logprobs_and_masked_rows(dtype: torch.dtype, temps: list[float]) -> None:
    device = torch.device("cuda")
    batch, vocab = len(temps), 4099
    torch.manual_seed(42)
    logits = torch.randn((batch, vocab), dtype=dtype, device=device)
    logits[1, : vocab - 5] = float("-inf")

    reqs = [_make_req(req_idx=i, temperature=t, seed=100 + i) for i, t in enumerate(temps)]
    b_temps = torch.tensor(temps, dtype=torch.float32, device=device)
    ids, lps = gpp._fused_categorical_sample_from_logits(
        logits=logits,
        reqs=reqs,
        b_temperatures=None if all(t == 1.0 for t in temps) else b_temps,
        exist_req_use_random_seed=True,
    )

    ref_log_probs = torch.log_softmax(logits.float() / b_temps[:, None], dim=-1)
    expected_lps = ref_log_probs.gather(1, ids[:, None]).squeeze(1)
    torch.testing.assert_close(actual=lps, expected=expected_lps, atol=1e-4, rtol=1e-4)
    # Row 1 only allows last 5 tokens.
    assert int(ids[1]) >= vocab - 5


def test_fused_gumbel_seeded_reproducibility_and_advancement() -> None:
    device = torch.device("cuda")
    logits = torch.randn((2, 2048), dtype=torch.float32, device=device)
    reqs1 = [_make_req(req_idx=0, temperature=1.0, seed=777), _make_req(req_idx=1, temperature=1.0, seed=777)]
    reqs2 = [_make_req(req_idx=0, temperature=1.0, seed=777), _make_req(req_idx=1, temperature=1.0, seed=777)]
    ids1, _ = gpp._fused_categorical_sample_from_logits(
        logits=logits, reqs=reqs1, b_temperatures=None, exist_req_use_random_seed=True
    )
    ids2, _ = gpp._fused_categorical_sample_from_logits(
        logits=logits, reqs=reqs2, b_temperatures=None, exist_req_use_random_seed=True
    )
    assert torch.equal(ids1, ids2)
    ids3, _ = gpp._fused_categorical_sample_from_logits(
        logits=logits, reqs=reqs1, b_temperatures=None, exist_req_use_random_seed=True
    )
    assert ids3.shape == (2,)


def test_fused_gumbel_all_neg_inf_shared_gen_and_int64_offset() -> None:
    device = torch.device("cuda")
    vocab = 1024

    # 1. All -inf row must stay in-bounds (token_id=0, logprob=-inf), never return INT32_MAX.
    logits_masked = torch.full((2, vocab), float("-inf"), dtype=torch.float32, device=device)
    logits_masked[1, 7] = 1.5
    reqs_masked = [_make_req(req_idx=0, temperature=1.0, seed=11), _make_req(req_idx=1, temperature=1.0, seed=12)]
    ids_m, lps_m = gpp._fused_categorical_sample_from_logits(
        logits=logits_masked, reqs=reqs_masked, b_temperatures=None, exist_req_use_random_seed=True
    )
    assert int(ids_m[0]) == 0
    assert float(lps_m[0]) == float("-inf")
    assert int(ids_m[1]) == 7
    torch.testing.assert_close(actual=lps_m[1], expected=torch.tensor(0.0, device=device), atol=1e-5, rtol=0)

    # 2. Shared generator across repeated reqs (MTP verify) uses disjoint RNG offsets per row.
    shared_req = _make_req(req_idx=0, temperature=1.0, seed=99)
    uniform_logits = torch.zeros((8, vocab), dtype=torch.float32, device=device)
    ids_shared, _ = gpp._fused_categorical_sample_from_logits(
        logits=uniform_logits, reqs=[shared_req] * 8, b_temperatures=None, exist_req_use_random_seed=True
    )
    assert len(set(ids_shared.tolist())) > 1

    # 3. Philox 64-bit offset above 2^32 must produce distinct streams from low-32-bit wrapped offset.
    req_lo = _make_req(req_idx=0, temperature=1.0, seed=2025)
    req_hi = _make_req(req_idx=1, temperature=1.0, seed=2025)
    req_lo.generator.set_state(torch.tensor([2025, 100], dtype=torch.int64).view(torch.uint8))
    req_hi.generator.set_state(torch.tensor([2025, (1 << 32) + 100], dtype=torch.int64).view(torch.uint8))
    ids_off, _ = gpp._fused_categorical_sample_from_logits(
        logits=torch.zeros((2, vocab), dtype=torch.float32, device=device),
        reqs=[req_lo, req_hi],
        b_temperatures=None,
        exist_req_use_random_seed=True,
    )
    assert int(ids_off[0]) != int(ids_off[1])

    # 4. Empty batch returns empty tensors cleanly.
    ids_empty, lps_empty = gpp._fused_categorical_sample_from_logits(
        logits=torch.empty((0, vocab), dtype=torch.float32, device=device),
        reqs=[],
        b_temperatures=None,
        exist_req_use_random_seed=False,
    )
    assert ids_empty.shape == (0,) and lps_empty.shape == (0,)


def test_fused_gumbel_dispatch_and_low_temperature_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 regression: temperature < 0.1 must fall back to avoid logit/temp -> +inf NaN; >= 0.1 dispatches."""
    device = torch.device("cuda")
    vocab = 1024

    def _run(temps: list[float], env_val: str | None) -> tuple[bool, torch.Tensor, torch.Tensor]:
        torch.manual_seed(17)
        logits = torch.randn((len(temps), vocab), dtype=torch.float32, device=device) * 100.0
        reqs = [_make_req(req_idx=i, temperature=t) for i, t in enumerate(temps)]
        b_temps = torch.tensor(temps, dtype=torch.float32, device=device)
        called = [False]
        orig = gpp._fused_categorical_sample_from_logits

        def _spy_fused(
            logits: torch.Tensor,
            reqs: list[SimpleNamespace],
            b_temperatures: torch.Tensor | None,
            exist_req_use_random_seed: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            called[0] = True
            return orig(
                logits=logits,
                reqs=reqs,
                b_temperatures=b_temperatures,
                exist_req_use_random_seed=exist_req_use_random_seed,
            )

        def _fake_post_tensors(
            reqs_arg: list[SimpleNamespace],
            sampling_params_manager: object,
            has_output: object = None,
        ) -> tuple[object, ...]:
            return (
                torch.arange(len(temps), dtype=torch.int32, device=device),
                b_temps,
                torch.ones((len(temps),), dtype=torch.float32, device=device),
                torch.full((len(temps),), vocab, dtype=torch.int32, device=device),
                torch.zeros((len(temps),), dtype=torch.int32, device=device),
                torch.zeros((len(temps),), dtype=torch.bool, device=device),
                torch.empty((0,), dtype=torch.int32, device=device),
                torch.zeros((len(temps) + 1,), dtype=torch.int32, device=device),
                False,
                False,
                True,
                True,
                False,
                False,
            )

        if env_val is None:
            monkeypatch.delenv("LIGHTLLM_FUSED_GUMBEL_SAMPLE", raising=False)
        else:
            monkeypatch.setenv("LIGHTLLM_FUSED_GUMBEL_SAMPLE", env_val)
        enable_env_vars.cache_clear()
        try:
            with (
                patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab)),
                patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
                patch.object(gpp, "apply_penalty_gpu_cache", lambda **kw: None),
                patch.object(gpp, "_fused_categorical_sample_from_logits", _spy_fused),
            ):
                ids, lps, _ = gpp.sample(logits=logits, reqs=reqs, eos_id=[2])
            return called[0], ids, lps
        finally:
            enable_env_vars.cache_clear()

    # Default OFF: never calls fused kernel.
    used_off, _, _ = _run([0.8, 1.0], env_val=None)
    assert used_off is False

    # Opt-in ON with normal temperatures: dispatches to fused Gumbel kernel.
    used_on, ids_on, lps_on = _run([0.8, 1.0], env_val="1")
    assert used_on is True
    assert ids_on.shape == (2,)
    assert bool(torch.isfinite(lps_on).all())

    # P1 regression: extreme low temperature (< 0.1) falls back cleanly without NaN.
    used_low, ids_low, lps_low = _run([1e-5, 0.8], env_val="1")
    assert used_low is False
    assert ids_low.shape == (2,)
    assert not bool(torch.isnan(lps_low).any())
