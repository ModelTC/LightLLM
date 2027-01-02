"""Unit tests for opt-in LIGHTLLM_FUSED_FLASHINFER_SOFTMAX in generic_post_process.sample()."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import generic_post_process as gpp
from lightllm.utils.envs_utils import enable_env_vars


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return torch.device("cuda", 0)


def _make_req(
    *,
    output_top_logprobs: int = -1,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_param=SimpleNamespace(
            shm_param=SimpleNamespace(
                output_top_logprobs=output_top_logprobs,
                temperature=temperature,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
                exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: (1, 1.0)),
            )
        ),
        generator=generator,
    )


def _make_fake_ctx(vocab_size: int = 32, *, with_bitmask: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        req_manager=SimpleNamespace(
            req_sampling_params_manager=SimpleNamespace(
                vocab_size=vocab_size,
                penalty_counter_mode="gpu_cache",
                req_to_bitmask=SimpleNamespace(cuda=lambda **kw: None, to=lambda **kw: None) if with_bitmask else None,
                req_to_bitmask_enabled=(
                    SimpleNamespace(cuda=lambda **kw: None, to=lambda **kw: None) if with_bitmask else None
                ),
            )
        )
    )


def _make_fake_pin_mgr(device: str = "cpu") -> SimpleNamespace:
    return SimpleNamespace(gen_from_list=lambda key, data, dtype: torch.tensor(data, dtype=dtype, device=device))


def _has_cuda_flashinfer() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from flashinfer.sampling import softmax  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture(autouse=True)
def _clear_enable_env_vars_cache() -> object:
    enable_env_vars.cache_clear()
    yield
    enable_env_vars.cache_clear()


def test_fused_flashinfer_softmax_env_via_enable_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", raising=False)
    enable_env_vars.cache_clear()
    assert enable_env_vars("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX") is False

    for falsy in ("0", "false", "False", "OFF", "no", "", "invalid"):
        monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", falsy)
        enable_env_vars.cache_clear()
        assert enable_env_vars("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX") is False

    for truthy in ("1", "true", "TRUE", "on", "ON"):
        monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", truthy)
        enable_env_vars.cache_clear()
        assert enable_env_vars("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX") is True


def test_sample_fused_flashinfer_softmax_dispatch_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    base_logits = torch.randn((4, 32), dtype=torch.float32)
    temps = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float32)
    top_ps = torch.full((4,), 0.95, dtype=torch.float32)
    top_ks = torch.full((4,), 16, dtype=torch.int32)

    def _run_case(
        *,
        env_val: str | None,
        dtype: torch.dtype = torch.float32,
        fake_cuda: bool = True,
        contiguous: bool = True,
        is_all_greedy: bool = False,
        has_output_constraints: bool = False,
        output_top_logprobs: int = -1,
        temperature: float = 1.0,
    ):
        raw = base_logits.to(dtype=dtype).clone()
        if not contiguous:
            raw = raw.t().contiguous().t()
        logits = raw.as_subclass(_FakeCudaTensor) if fake_cuda else raw
        reqs = [_make_req(output_top_logprobs=output_top_logprobs, temperature=temperature) for _ in range(4)]
        fused_calls = []
        captured_probs = []
        div_called = [False]
        orig_div = torch.Tensor.div_

        def _spy_div(self: torch.Tensor, other: object) -> torch.Tensor:
            div_called[0] = True
            return orig_div(self, other)

        def _fake_softmax(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
            fused_calls.append((tuple(logits.shape), tuple(temperature.shape)))
            return torch.softmax(logits / temperature.view(-1, 1), dim=-1)

        fake_sampling = ModuleType("flashinfer.sampling")
        fake_sampling.softmax = _fake_softmax
        fake_flashinfer = ModuleType("flashinfer")
        fake_flashinfer.sampling = fake_sampling

        def _fake_top_p_top_k(
            reqs_arg: list[SimpleNamespace],
            probs: torch.Tensor,
            ps: torch.Tensor,
            ks: torch.Tensor,
            use_seed: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            captured_probs.append(probs.clone())
            ids = probs.argmax(dim=-1).to(torch.int64)
            lp = probs.gather(1, ids.view(-1, 1)).log().view(-1)
            return ids, lp

        def _fake_post_tensors(*args: object, **kwargs: object) -> tuple[object, ...]:
            return (
                torch.arange(4, dtype=torch.int32),
                temps,
                top_ps,
                top_ks,
                torch.zeros((4,), dtype=torch.int32),
                torch.zeros((4,), dtype=torch.bool),
                torch.empty((0,), dtype=torch.int32),
                torch.zeros((5,), dtype=torch.int32),
                is_all_greedy,
                False,
                False,
                False,
                False,
                has_output_constraints,
            )

        if env_val is None:
            monkeypatch.delenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", raising=False)
        else:
            monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", env_val)
        enable_env_vars.cache_clear()
        monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
        monkeypatch.setitem(sys.modules, "flashinfer.sampling", fake_sampling)

        with (
            patch.object(gpp.get_runtime(), "target_device", return_value=torch.device("cpu")),
            patch.object(gpp, "g_infer_context", _make_fake_ctx(32, with_bitmask=has_output_constraints)),
            patch.object(gpp, "g_pin_mem_manager", _make_fake_pin_mgr("cpu")),
            patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
            patch.object(gpp, "apply_penalty_gpu_cache", lambda **kw: None),
            patch.object(gpp, "apply_constraint_mask", lambda **kw: None),
            patch.object(gpp, "local_vocab_greedy_logprob", lambda x: (x.argmax(dim=-1), x.max(dim=-1).values)),
            patch.object(gpp, "_capture_topk_logprobs", lambda **kw: (kw["next_token_logprobs"], [None] * 4)),
            patch.object(gpp, "_top_p_top_k_sample", _fake_top_p_top_k),
            patch.object(torch.Tensor, "div_", _spy_div),
            patch.object(gpp, "get_env_start_args", lambda: SimpleNamespace(sampling_backend="flashinfer")),
        ):
            ids, lps, _ = gpp.sample(logits=logits, reqs=reqs, eos_id=[2])
        return fused_calls, div_called[0], captured_probs, ids, lps, logits

    # Default OFF (unset) and explicit "0": run legacy logits.div_ + torch.softmax.
    fused_unset, div_unset, _, _, _, _ = _run_case(env_val=None)
    assert fused_unset == [] and div_unset is True

    fused_off, div_off, probs_off, ids_off, lps_off, _ = _run_case(env_val="0")
    assert fused_off == [] and div_off is True

    # Opt-in ON on clean CUDA FP32 contiguous non-greedy path: skips div_ and leaves logits untouched.
    fused_on, div_on, probs_on, ids_on, lps_on, logits_on = _run_case(env_val="1")
    assert fused_on == [((4, 32), (4,))]
    assert div_on is False
    assert torch.equal(logits_on.as_subclass(torch.Tensor), base_logits)
    torch.testing.assert_close(actual=probs_on[0], expected=probs_off[0], rtol=1e-6, atol=1e-6)
    assert torch.equal(ids_on, ids_off)
    torch.testing.assert_close(actual=lps_on, expected=lps_off, rtol=1e-6, atol=1e-6)

    # Guard fallbacks: topk_logprobs (0 and >0), greedy, output constraints, dtype, device, contiguity.
    for guard_kwargs in (
        {"output_top_logprobs": 0},
        {"output_top_logprobs": 5},
        {"is_all_greedy": True},
        {"has_output_constraints": True},
        {"dtype": torch.float64},
        {"fake_cuda": False},
        {"contiguous": False},
        {"temperature": 0.05},
        {"temperature": 1e-5},
    ):
        fused_g, div_g, _, _, _, _ = _run_case(env_val="1", **guard_kwargs)
        assert fused_g == [] and div_g is True, f"expected fallback for {guard_kwargs}"

    # Non-greedy BF16/FP16 logits promote to FP32 before use_fused_softmax and compose with fused softmax.
    for low_dtype in (torch.bfloat16, torch.float16):
        fused_lp, div_lp, _, _, _, _ = _run_case(env_val="1", dtype=low_dtype)
        assert fused_lp == [((4, 32), (4,))] and div_lp is False


@pytest.mark.skipif(not _has_cuda_flashinfer(), reason="Requires CUDA and flashinfer.sampling.softmax")
@pytest.mark.parametrize("batch_size,vocab_size", [(1, 17), (4, 32), (8, 4096), (16, 128256)])
def test_cuda_fused_flashinfer_softmax_matches_legacy_probs(
    monkeypatch: pytest.MonkeyPatch, batch_size: int, vocab_size: int
) -> None:
    torch.manual_seed(42 + batch_size)
    base_logits = torch.randn((batch_size, vocab_size), device="cuda", dtype=torch.float32) * 3.0
    if vocab_size >= 16:
        base_logits[:, 3] = float("-inf")
    temps = torch.linspace(0.25, 2.0, batch_size, device="cuda", dtype=torch.float32)

    captured = {}

    def _run(env_val: str):
        logits = base_logits.clone()
        reqs = [_make_req() for _ in range(batch_size)]

        def _fake_post_tensors(*args: object, **kwargs: object) -> tuple[object, ...]:
            return (
                torch.arange(batch_size, dtype=torch.int32, device="cuda"),
                temps,
                torch.ones((batch_size,), dtype=torch.float32, device="cuda"),
                torch.full((batch_size,), vocab_size, dtype=torch.int32, device="cuda"),
                torch.zeros((batch_size,), dtype=torch.int32, device="cuda"),
                torch.zeros((batch_size,), dtype=torch.bool, device="cuda"),
                None,
                None,
                False,
                False,
                True,
                True,
                False,
                False,
            )

        def _capture_sample(probs: torch.Tensor, reqs_arg: list[SimpleNamespace], use_seed: bool) -> torch.Tensor:
            captured[env_val] = probs.clone()
            return probs.argmax(dim=-1)

        monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", env_val)
        enable_env_vars.cache_clear()
        with (
            patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab_size)),
            patch.object(gpp, "g_pin_mem_manager", _make_fake_pin_mgr("cuda")),
            patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
            patch.object(gpp, "apply_penalty_gpu_cache", lambda **kw: None),
            patch.object(gpp, "_random_sample", _capture_sample),
        ):
            ids, lps, _ = gpp.sample(logits=logits, reqs=reqs, eos_id=[2])
        return logits, ids, lps

    _, ids_off, lps_off = _run("0")
    logits_on, ids_on, lps_on = _run("1")

    assert torch.equal(logits_on, base_logits)
    assert torch.isfinite(captured["1"]).all()
    if vocab_size >= 16:
        assert torch.all(captured["1"][:, 3] == 0.0)
    torch.testing.assert_close(
        actual=(captured["1"].sum(dim=-1) - 1.0).abs(),
        expected=torch.zeros(batch_size, device="cuda"),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(actual=captured["1"], expected=captured["0"], rtol=1e-4, atol=1e-5)
    assert ids_on.dtype == torch.int64
    assert torch.equal(ids_on, ids_off)
    torch.testing.assert_close(actual=lps_on, expected=lps_off, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _has_cuda_flashinfer(), reason="Requires CUDA and flashinfer.sampling.softmax")
@pytest.mark.parametrize("sampling_backend", ["triton", "flashinfer"])
@pytest.mark.parametrize("skip_filters", [True, False])
def test_cuda_fused_flashinfer_softmax_sampling_seed_and_int64(
    monkeypatch: pytest.MonkeyPatch, sampling_backend: str, skip_filters: bool
) -> None:
    torch.manual_seed(7)
    vocab_size = 256
    batch_size = 4
    base_logits = torch.randn((batch_size, vocab_size), device="cuda", dtype=torch.float32) * 2.0
    temps = torch.tensor([0.4, 0.8, 1.0, 1.7], device="cuda", dtype=torch.float32)
    top_ps = torch.full((batch_size,), 1.0 if skip_filters else 0.9, device="cuda", dtype=torch.float32)
    top_ks = torch.full((batch_size,), vocab_size if skip_filters else 32, device="cuda", dtype=torch.int32)

    def _run(env_val: str):
        logits = base_logits.clone()
        reqs = [_make_req(generator=torch.Generator(device="cuda").manual_seed(100 + i)) for i in range(batch_size)]
        div_called = [False]
        orig_div = torch.Tensor.div_

        def _spy_div(self: torch.Tensor, other: object) -> torch.Tensor:
            div_called[0] = True
            return orig_div(self, other)

        def _fake_post_tensors(*args: object, **kwargs: object) -> tuple[object, ...]:
            return (
                torch.arange(batch_size, dtype=torch.int32, device="cuda"),
                temps,
                top_ps,
                top_ks,
                torch.zeros((batch_size,), dtype=torch.int32, device="cuda"),
                torch.zeros((batch_size,), dtype=torch.bool, device="cuda"),
                None,
                None,
                False,
                False,
                skip_filters,
                skip_filters,
                True,
                False,
            )

        monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", env_val)
        enable_env_vars.cache_clear()
        with (
            patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab_size)),
            patch.object(gpp, "g_pin_mem_manager", _make_fake_pin_mgr("cuda")),
            patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
            patch.object(gpp, "apply_penalty_gpu_cache", lambda **kw: None),
            patch.object(torch.Tensor, "div_", _spy_div),
            patch.object(gpp, "get_env_start_args", lambda: SimpleNamespace(sampling_backend=sampling_backend)),
        ):
            ids, lps, topk = gpp.sample(logits=logits, reqs=reqs, eos_id=[2])
        return div_called[0], ids, lps, topk

    div_off, ids_off, lps_off, topk_off = _run("0")
    div_on, ids_on, lps_on, topk_on = _run("1")

    assert div_off is True and div_on is False
    assert ids_on.dtype == torch.int64
    assert lps_on.dtype == torch.float32
    assert torch.isfinite(lps_on).all()
    assert topk_on == [None] * batch_size and topk_off == [None] * batch_size
    if skip_filters or sampling_backend == "triton":
        assert torch.equal(ids_on, ids_off)
        torch.testing.assert_close(actual=lps_on, expected=lps_off, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _has_cuda_flashinfer(), reason="Requires CUDA and flashinfer.sampling.softmax")
@pytest.mark.parametrize(
    "case", ["bf16", "fp16", "fp64", "non_contiguous", "constraints", "greedy", "topk", "low_temp"]
)
def test_cuda_fused_flashinfer_softmax_fallbacks(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    vocab_size = 64
    batch_size = 2
    dtype = (
        torch.bfloat16
        if case == "bf16"
        else torch.float16
        if case == "fp16"
        else torch.float64
        if case == "fp64"
        else torch.float32
    )
    logits = torch.randn((batch_size, vocab_size), device="cuda", dtype=dtype)
    if case == "non_contiguous":
        logits = torch.randn((batch_size, vocab_size * 2), device="cuda", dtype=torch.float32)[:, ::2]
        assert not logits.is_contiguous()
    temps = (
        torch.tensor([1e-5, 1.0], device="cuda", dtype=torch.float32)
        if case == "low_temp"
        else torch.tensor([0.7, 1.3], device="cuda", dtype=torch.float32)
    )
    reqs = [
        _make_req(
            output_top_logprobs=5 if case == "topk" else -1,
            temperature=float(temps[i].item()),
        )
        for i in range(batch_size)
    ]
    div_called = [False]
    orig_div = torch.Tensor.div_

    def _spy_div(self: torch.Tensor, other: object) -> torch.Tensor:
        div_called[0] = True
        return orig_div(self, other)

    def _fake_post_tensors(*args: object, **kwargs: object) -> tuple[object, ...]:
        return (
            torch.arange(batch_size, dtype=torch.int32, device="cuda"),
            temps,
            torch.ones((batch_size,), dtype=torch.float32, device="cuda"),
            torch.full((batch_size,), vocab_size, dtype=torch.int32, device="cuda"),
            torch.zeros((batch_size,), dtype=torch.int32, device="cuda"),
            torch.zeros((batch_size,), dtype=torch.bool, device="cuda"),
            None,
            None,
            case == "greedy",
            False,
            True,
            True,
            False,
            case == "constraints",
        )

    monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", "1")
    enable_env_vars.cache_clear()
    with (
        patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab_size, with_bitmask=case == "constraints")),
        patch.object(gpp, "g_pin_mem_manager", _make_fake_pin_mgr("cuda")),
        patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
        patch.object(gpp, "apply_penalty_gpu_cache", lambda **kw: None),
        patch.object(gpp, "apply_constraint_mask", lambda **kw: None),
        patch.object(gpp, "local_vocab_greedy_logprob", lambda x: (x.argmax(dim=-1), x.max(dim=-1).values)),
        patch.object(gpp, "_capture_topk_logprobs", lambda **kw: (kw["next_token_logprobs"], [None] * batch_size)),
        patch.object(torch.Tensor, "div_", _spy_div),
    ):
        ids, lps, _ = gpp.sample(logits=logits, reqs=reqs, eos_id=[2])

    # Non-greedy BF16/FP16 promote to FP32 before use_fused_softmax and compose with FlashInfer softmax.
    assert div_called[0] is (case not in ("bf16", "fp16"))
    assert ids.dtype == torch.int64
    assert torch.isfinite(lps).all()


@pytest.mark.skipif(not _has_cuda_flashinfer(), reason="Requires CUDA and flashinfer.sampling.softmax")
@pytest.mark.parametrize("low_temp", [1e-5, 1e-4, 1e-3, 0.01, 0.05])
def test_cuda_low_temp_falls_back_and_avoids_positive_logprobs(
    monkeypatch: pytest.MonkeyPatch, low_temp: float
) -> None:
    vocab_size = 151936
    batch_size = 4
    logits = torch.full((batch_size, vocab_size), -1e4, device="cuda", dtype=torch.float32)
    vals = torch.linspace(20.0, 45.0, batch_size, device="cuda", dtype=torch.float32)
    logits[torch.arange(batch_size), 7] = vals
    temps = torch.full((batch_size,), low_temp, device="cuda", dtype=torch.float32)
    reqs = [_make_req(temperature=low_temp) for _ in range(batch_size)]
    div_called = [False]
    orig_div = torch.Tensor.div_

    def _spy_div(self: torch.Tensor, other: object) -> torch.Tensor:
        div_called[0] = True
        return orig_div(self, other)

    def _fake_post_tensors(*args: object, **kwargs: object) -> tuple[object, ...]:
        return (
            torch.arange(batch_size, dtype=torch.int32, device="cuda"),
            temps,
            torch.ones((batch_size,), dtype=torch.float32, device="cuda"),
            torch.full((batch_size,), vocab_size, dtype=torch.int32, device="cuda"),
            torch.zeros((batch_size,), dtype=torch.int32, device="cuda"),
            torch.zeros((batch_size,), dtype=torch.bool, device="cuda"),
            None,
            None,
            False,
            False,
            True,
            True,
            False,
            False,
        )

    monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", "1")
    enable_env_vars.cache_clear()
    with (
        patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab_size)),
        patch.object(gpp, "g_pin_mem_manager", _make_fake_pin_mgr("cuda")),
        patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
        patch.object(gpp, "apply_penalty_gpu_cache", lambda **kw: None),
        patch.object(torch.Tensor, "div_", _spy_div),
    ):
        ids, lps, _ = gpp.sample(logits=logits, reqs=reqs, eos_id=[2])

    assert div_called[0] is True
    assert ids.dtype == torch.int64
    assert torch.all(lps <= 0.0)
