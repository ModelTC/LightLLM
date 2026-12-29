"""Unit tests for opt-in LIGHTLLM_BF16_LOGITS direct BF16 lm_head and sampling compatibility."""

import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.basemodel.layer_weights.meta_weights.embedding_weight import LMHeadWeight
from lightllm.common.basemodel.triton_kernel.local_vocab_topk import local_vocab_greedy_logprob
from lightllm.models.gemma4.layer_infer.post_layer_infer import Gemma4PostLayerInfer
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from lightllm.server.router.model_infer.mode_backend import generic_post_process as gpp
from lightllm.utils.envs_utils import enable_env_vars, get_env_start_args

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _set_single_rank_env(monkeypatch: pytest.MonkeyPatch, enable_rl: bool = False) -> None:
    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps({"enable_rl": enable_rl}))
    get_env_start_args.cache_clear()


def _make_req(
    *,
    temperature: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    length_penalty: tuple[int, float] = (1, 1.0),
    output_top_logprobs: int = -1,
) -> SimpleNamespace:
    return SimpleNamespace(
        req_idx=0,
        generator=None,
        sampling_param=SimpleNamespace(
            shm_param=SimpleNamespace(
                temperature=temperature,
                top_p=1.0,
                top_k=1,
                output_top_logprobs=output_top_logprobs,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                repetition_penalty=repetition_penalty,
                exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: length_penalty),
            )
        ),
    )


def _make_fake_ctx(vocab_size: int, max_reqs: int = 8) -> SimpleNamespace:
    device = torch.device("cuda")
    return SimpleNamespace(
        req_manager=SimpleNamespace(
            req_sampling_params_manager=SimpleNamespace(
                vocab_size=vocab_size,
                penalty_counter_mode="gpu_counter",
                req_to_bitmask=None,
                req_to_bitmask_enabled=None,
                req_to_presence_penalty=torch.zeros((max_reqs,), dtype=torch.float32, device=device),
                req_to_frequency_penalty=torch.zeros((max_reqs,), dtype=torch.float32, device=device),
                req_to_repetition_penalty=torch.ones((max_reqs,), dtype=torch.float32, device=device),
                req_to_exponential_decay_length_penalty=torch.ones((max_reqs,), dtype=torch.float32, device=device),
                req_to_out_token_id_counter=torch.zeros((max_reqs, vocab_size), dtype=torch.int32, device=device),
            )
        )
    )


def _make_post_infer(monkeypatch: pytest.MonkeyPatch, enabled: bool, enable_rl: bool = False) -> LlamaPostLayerInfer:
    _set_single_rank_env(monkeypatch=monkeypatch, enable_rl=enable_rl)
    if enabled:
        monkeypatch.setenv("LIGHTLLM_BF16_LOGITS", "1")
    else:
        monkeypatch.delenv("LIGHTLLM_BF16_LOGITS", raising=False)
    enable_env_vars.cache_clear()
    infer = LlamaPostLayerInfer({"rms_norm_eps": 1e-6, "vocab_size": 256, "n_embed": 64})
    infer.tp_world_size_ = 1
    infer.alloc_tensor = lambda shape, dtype, **kw: torch.empty(shape, dtype=dtype, device="cuda")
    infer._norm = lambda input, infer_state, layer_weight: input
    return infer


def test_tp1_bf16_lm_head_parity_and_subclass_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    vocab_size, hidden_size, token_num = 256, 64, 8
    weight_tensor = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
    hidden = torch.randn((token_num, hidden_size), dtype=torch.bfloat16, device="cuda")

    lm_head = LMHeadWeight.__new__(LMHeadWeight)
    lm_head.vocab_size = vocab_size
    lm_head.weight = weight_tensor
    lm_head._forward = lambda input, out=None, alloc_func=torch.empty: torch.mm(weight_tensor, input)

    class _CustomLMHead(LMHeadWeight):
        pass

    custom_head = _CustomLMHead.__new__(_CustomLMHead)
    custom_head.vocab_size = vocab_size
    custom_head.weight = weight_tensor
    custom_head._forward = lambda input, out=None, alloc_func=torch.empty: torch.mm(weight_tensor, input)

    state = SimpleNamespace(is_draft_model=False, return_all_prompt_logics=False, dist_group=None)
    try:
        infer_off = _make_post_infer(monkeypatch=monkeypatch, enabled=False)
        infer_on = _make_post_infer(monkeypatch=monkeypatch, enabled=True)

        out_off = infer_off._lm_head_and_gather(
            hidden=hidden,
            token_num=token_num,
            layer_weight=SimpleNamespace(lm_head_weight_=lm_head),
            infer_state=state,
        )
        out_on = infer_on._lm_head_and_gather(
            hidden=hidden,
            token_num=token_num,
            layer_weight=SimpleNamespace(lm_head_weight_=lm_head),
            infer_state=state,
        )
        assert out_off.logits.dtype == torch.float32
        assert out_on.logits.dtype == torch.bfloat16
        assert out_on.logits.is_contiguous()
        torch.testing.assert_close(actual=out_on.logits.float(), expected=out_off.logits, atol=1e-2, rtol=1e-2)

        # Custom LMHeadWeight subclass (e.g. Qwen4MoeLMHeadWeight) must fall back to standard FP32 path.
        out_sub = infer_on._lm_head_and_gather(
            hidden=hidden,
            token_num=token_num,
            layer_weight=SimpleNamespace(lm_head_weight_=custom_head),
            infer_state=state,
        )
        assert out_sub.logits.dtype == torch.float32
    finally:
        enable_env_vars.cache_clear()
        get_env_start_args.cache_clear()


def test_enable_rl_disables_bf16_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 regression: --enable_rl relies on in-place FP32 logits mutation for _get_next_token_ranks."""
    try:
        infer_rl = _make_post_infer(monkeypatch=monkeypatch, enabled=True, enable_rl=True)
        assert infer_rl.enable_bf16_logits_ is False
    finally:
        enable_env_vars.cache_clear()
        get_env_start_args.cache_clear()


def test_gemma4_softcapping_disables_bf16_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 regression: Gemma4PostLayerInfer with positive final_logit_softcapping keeps FP32 logits."""
    _set_single_rank_env(monkeypatch=monkeypatch, enable_rl=False)
    monkeypatch.setenv("LIGHTLLM_BF16_LOGITS", "1")
    enable_env_vars.cache_clear()
    try:
        infer = Gemma4PostLayerInfer(
            {"rms_norm_eps": 1e-6, "vocab_size": 256, "n_embed": 64, "final_logit_softcapping": 30.0}
        )
        assert infer.enable_bf16_logits_ is False
    finally:
        enable_env_vars.cache_clear()
        get_env_start_args.cache_clear()


def test_local_vocab_greedy_logprob_supports_bfloat16_and_sample_p0() -> None:
    """P0 regression: BF16 logits on all-greedy batches must not crash local_vocab_greedy_logprob."""
    torch.manual_seed(13)
    device = torch.device("cuda")
    vocab = 4099
    logits_bf16 = torch.randn((4, vocab), dtype=torch.bfloat16, device=device)
    logits_bf16[2, 100:] = float("-inf")
    logits_fp32 = logits_bf16.float()

    ids_bf16, lps_bf16 = local_vocab_greedy_logprob(logits_bf16)
    ids_fp32, lps_fp32 = local_vocab_greedy_logprob(logits_fp32)
    assert torch.equal(ids_bf16, ids_fp32)
    torch.testing.assert_close(actual=lps_bf16, expected=lps_fp32, atol=1e-5, rtol=1e-5)

    # End-to-end sample() on all-greedy BF16 batch runs real apply_penalty_gpu_cache + local_vocab_greedy_logprob.
    reqs = [_make_req(temperature=1.0) for _ in range(4)]
    seen_dtypes: list[torch.dtype] = []
    orig_greedy = gpp.local_vocab_greedy_logprob

    def _spy_greedy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen_dtypes.append(x.dtype)
        return orig_greedy(x)

    def _fake_post_tensors(
        reqs_arg: list[SimpleNamespace],
        sampling_params_manager: object,
        has_output: object = None,
    ) -> tuple[object, ...]:
        return (
            torch.arange(4, dtype=torch.int32, device=device),
            torch.ones((4,), dtype=torch.float32, device=device),
            torch.ones((4,), dtype=torch.float32, device=device),
            torch.ones((4,), dtype=torch.int32, device=device),
            torch.zeros((4,), dtype=torch.int32, device=device),
            torch.zeros((4,), dtype=torch.bool, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((5,), dtype=torch.int32, device=device),
            True,
            False,
            False,
            True,
            False,
            False,
        )

    with (
        patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab)),
        patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
        patch.object(gpp, "local_vocab_greedy_logprob", _spy_greedy),
    ):
        ids, lps, _ = gpp.sample(logits=logits_bf16.clone(), reqs=reqs, eos_id=[2])
        ids_fp16, lps_fp16, _ = gpp.sample(logits=logits_fp32.half(), reqs=reqs, eos_id=[2])
    assert seen_dtypes == [torch.bfloat16, torch.float32]
    assert torch.equal(ids, ids_fp32)
    torch.testing.assert_close(actual=lps, expected=lps_fp32, atol=1e-5, rtol=1e-5)
    assert ids_fp16.shape == (4,) and bool(torch.isfinite(lps_fp16).all())


def test_bf16_logits_upcasts_before_active_penalty() -> None:
    """P1 regression: active penalties upcast BF16 logits to FP32 before apply_penalty runs."""
    device = torch.device("cuda")
    vocab = 128
    logits_bf16 = torch.full((2, vocab), 24.0, dtype=torch.bfloat16, device=device)
    reqs = [_make_req(presence_penalty=0.02), _make_req(presence_penalty=0.0)]
    penalty_dtypes: list[torch.dtype] = []

    def _spy_penalty(
        Logits: torch.Tensor,
        b_req_idx: torch.Tensor,
        b_length_penalty_param: torch.Tensor,
        b_mask_eos_reqs: torch.Tensor,
        eos_ids: torch.Tensor,
        sampling_params_manager: object,
    ) -> None:
        penalty_dtypes.append(Logits.dtype)

    def _fake_post_tensors(
        reqs_arg: list[SimpleNamespace],
        sampling_params_manager: object,
        has_output: object = None,
    ) -> tuple[object, ...]:
        return (
            torch.arange(2, dtype=torch.int32, device=device),
            torch.ones((2,), dtype=torch.float32, device=device),
            torch.ones((2,), dtype=torch.float32, device=device),
            torch.ones((2,), dtype=torch.int32, device=device),
            torch.zeros((2,), dtype=torch.int32, device=device),
            torch.zeros((2,), dtype=torch.bool, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((3,), dtype=torch.int32, device=device),
            True,
            False,
            False,
            True,
            False,
            False,
        )

    with (
        patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab)),
        patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
        patch.object(gpp, "apply_penalty_gpu_cache", _spy_penalty),
    ):
        gpp.sample(logits=logits_bf16, reqs=reqs, eos_id=[2])
    assert penalty_dtypes == [torch.float32]


def test_bf16_logits_composes_with_fused_flashinfer_softmax(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 regression: BF16 non-greedy logits promote to FP32 before use_fused_softmax and hit fused softmax."""

    torch.manual_seed(29)
    device = torch.device("cuda")
    vocab = 256
    logits_bf16 = torch.randn((4, vocab), dtype=torch.bfloat16, device=device)
    temps = torch.tensor([0.5, 0.8, 1.0, 1.5], dtype=torch.float32, device=device)
    reqs = [_make_req(temperature=float(t)) for t in temps.tolist()]
    fused_dtypes: list[torch.dtype] = []
    div_called = [False]
    orig_div = torch.Tensor.div_

    def _spy_div(self: torch.Tensor, other: object) -> torch.Tensor:
        div_called[0] = True
        return orig_div(self, other)

    def _fake_softmax(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        fused_dtypes.append(logits.dtype)
        return torch.softmax(logits / temperature.view(-1, 1), dim=-1)

    fake_sampling = ModuleType("flashinfer.sampling")
    fake_sampling.softmax = _fake_softmax
    fake_flashinfer = ModuleType("flashinfer")
    fake_flashinfer.sampling = fake_sampling

    def _fake_post_tensors(
        reqs_arg: list[SimpleNamespace],
        sampling_params_manager: object,
        has_output: object = None,
    ) -> tuple[object, ...]:
        return (
            torch.arange(4, dtype=torch.int32, device=device),
            temps,
            torch.ones((4,), dtype=torch.float32, device=device),
            torch.full((4,), vocab, dtype=torch.int32, device=device),
            torch.zeros((4,), dtype=torch.int32, device=device),
            torch.zeros((4,), dtype=torch.bool, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((5,), dtype=torch.int32, device=device),
            False,
            False,
            True,
            True,
            False,
            False,
        )

    monkeypatch.setenv("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX", "1")
    enable_env_vars.cache_clear()
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.sampling", fake_sampling)
    try:
        with (
            patch.object(gpp, "g_infer_context", _make_fake_ctx(vocab)),
            patch.object(gpp, "_get_post_sample_tensors", _fake_post_tensors),
            patch.object(gpp, "_random_sample", lambda probs, r, u: probs.argmax(dim=-1)),
            patch.object(torch.Tensor, "div_", _spy_div),
        ):
            ids, lps, _ = gpp.sample(logits=logits_bf16.clone(), reqs=reqs, eos_id=[2])
    finally:
        enable_env_vars.cache_clear()

    ref_log_probs = torch.log_softmax(logits_bf16.float() / temps[:, None], dim=-1)
    expected_ids = ref_log_probs.argmax(dim=-1)
    expected_lps = ref_log_probs.gather(1, expected_ids[:, None]).squeeze(1)
    assert fused_dtypes == [torch.float32]
    assert div_called[0] is False
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(actual=lps, expected=expected_lps, atol=1e-5, rtol=1e-5)
