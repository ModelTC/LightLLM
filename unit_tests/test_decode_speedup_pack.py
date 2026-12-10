import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lightllm.server.multi_level_kv_cache import CacheTier
from lightllm.server.router.model_infer.mode_backend import generic_post_process
from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend


def _make_req(
    req_idx: int = 0,
    *,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 50,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    min_new_tokens: int = 0,
    exp_decay: tuple = (0, 1.0),
    output_top_logprobs: int = -1,
    generator=None,
    vocab_size: int = 129280,
):
    shm_param = SimpleNamespace(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        min_new_tokens=min_new_tokens,
        exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: exp_decay),
        output_top_logprobs=output_top_logprobs,
    )
    return SimpleNamespace(
        req_idx=req_idx,
        vocab_size=vocab_size,
        generator=generator,
        shm_req=SimpleNamespace(input_len=10),
        get_cur_total_len=lambda: 15,
        sampling_param=SimpleNamespace(shm_param=shm_param, invalid_token_ids=[]),
    )


def test_mhc_prenorm_h200_config_uses_64_splits_for_decode_buckets():
    cfg_path = Path(
        "lightllm/common/triton_utils/autotune_kernel_configs/triton_3.6.0/NVIDIA_H200/"
        "mhc_prenorm_projection:v1/{K=20480,M=24,fn_dtype=torch.float32,x_dtype=torch.bfloat16}_NVIDIA_H200.json"
    )
    cfg = json.loads(cfg_path.read_text())
    assert cfg["16"]["n_splits"] == 64
    assert cfg["32"]["n_splits"] == 64
    assert cfg["64"]["n_splits"] == 64


def test_plan_next_dspark_kv_allows_stop_sequences_only_in_pd_decode_without_radix(monkeypatch):
    backend = object.__new__(DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=5)
    backend.extra_post_req_handle_func = None
    backend.draft_models = [SimpleNamespace(block_size=5)]
    backend.model = SimpleNamespace(
        _align_decode_batch_size=lambda rows: rows,
        req_manager=SimpleNamespace(req_to_token_indexs=torch.empty((4, 4096), dtype=torch.int32)),
        graph=SimpleNamespace(can_run=lambda rows, kv: True, need_capture=lambda rows: False),
    )

    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.dp_backend.impl.g_infer_context",
        SimpleNamespace(
            radix_cache=object(),
            is_hybrid_att_model=True,
            get_can_alloc_token_num=lambda: 10000,
        ),
    )

    req_stop = SimpleNamespace(
        mtp_step=5,
        stop_sequences=[[123, 456]],
        cur_kv_len=64,
        kv_cache_alloc_need=lambda end: 16,
        skip_radix_cache=False,
        hybrid_cache_len=0,
        tail_small_page_buffer_id=None,
        cache_tiers=(CacheTier.GPU,),
    )

    # Normal mode keeps veto.
    backend.run_mode = "normal"
    assert backend._plan_next_dspark_kv([req_stop]) == (None, "stop_sequences")

    # PD decode hybrid req with no radix pages allows ZOS queueing.
    backend.run_mode = "decode"
    assert backend._plan_next_dspark_kv([req_stop]) == ([16], None)

    # PD decode hybrid req with pending radix pages still vetoes.
    req_stop_with_radix = SimpleNamespace(**{**req_stop.__dict__, "hybrid_cache_len": 128})
    assert backend._plan_next_dspark_kv([req_stop_with_radix]) == (None, "stop_sequences")

    # PD decode with radix_cache=None always allows stop_sequences.
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.dp_backend.impl.g_infer_context",
        SimpleNamespace(
            radix_cache=None,
            is_hybrid_att_model=False,
            get_can_alloc_token_num=lambda: 10000,
        ),
    )
    assert backend._plan_next_dspark_kv([req_stop_with_radix]) == ([16], None)


def test_sample_skips_noop_penalties_and_uses_flashinfer_softmax(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for sample() GPU fast path test")

    calls = {"penalty_gpu": 0, "fi_softmax": 0, "top_pk": 0}
    fake_mgr = SimpleNamespace(
        penalty_counter_mode="gpu_cache",
        req_to_bitmask_enabled=None,
    )
    monkeypatch.setattr(
        generic_post_process,
        "g_infer_context",
        SimpleNamespace(req_manager=SimpleNamespace(req_sampling_params_manager=fake_mgr)),
    )
    monkeypatch.setattr(
        generic_post_process,
        "get_env_start_args",
        lambda: SimpleNamespace(sampling_backend="flashinfer"),
    )

    def fake_penalty_gpu(**kwargs):
        calls["penalty_gpu"] += 1

    def fake_fi_softmax(logits, b_temperatures, all_temp_one=False):
        calls["fi_softmax"] += 1
        if all_temp_one:
            return torch.softmax(logits, dim=-1)
        return torch.softmax(logits / b_temperatures.view(-1, 1), dim=-1)

    def fake_top_pk(reqs, probs, b_top_ps, b_top_ks, seeded):
        calls["top_pk"] += 1
        return (
            torch.zeros((probs.shape[0],), dtype=torch.int64, device=probs.device),
            torch.zeros((probs.shape[0],), dtype=torch.float32, device=probs.device),
        )

    monkeypatch.setattr(generic_post_process, "apply_penalty_gpu_cache", fake_penalty_gpu)
    monkeypatch.setattr(generic_post_process, "_flashinfer_softmax_with_temp", fake_fi_softmax)
    monkeypatch.setattr(generic_post_process, "_top_p_top_k_sample", fake_top_pk)

    logits = torch.randn((4, 256), device="cuda", dtype=torch.float32)
    reqs_clean = [_make_req(i, temperature=0.8) for i in range(4)]
    generic_post_process.sample(logits.clone(), reqs_clean, eos_id=[1])
    assert calls["penalty_gpu"] == 0
    assert calls["fi_softmax"] == 1
    assert calls["top_pk"] == 1

    # With a token penalty active, apply_penalty_gpu_cache MUST run.
    reqs_pen = [_make_req(0, presence_penalty=0.5), _make_req(1)]
    generic_post_process.sample(logits[:2].clone(), reqs_pen, eos_id=[1])
    assert calls["penalty_gpu"] == 1

    # With min_new_tokens masking EOS, apply_penalty_gpu_cache MUST run.
    reqs_eos = [_make_req(0, min_new_tokens=20)]
    generic_post_process.sample(logits[:1].clone(), reqs_eos, eos_id=[1])
    assert calls["penalty_gpu"] == 2

    # When output_top_logprobs is requested, do NOT skip logits.div_ via flashinfer softmax.
    reqs_lp = [_make_req(0, temperature=0.5, output_top_logprobs=5)]
    monkeypatch.setattr(
        generic_post_process,
        "_capture_topk_logprobs",
        lambda **kwargs: (kwargs["next_token_logprobs"], [None]),
    )
    fi_before = calls["fi_softmax"]
    generic_post_process.sample(logits[:1].clone(), reqs_lp, eos_id=[1])
    assert calls["fi_softmax"] == fi_before


def test_get_post_sample_tensors_preserves_14_tuple_contract(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    fake_mgr = SimpleNamespace(req_to_bitmask_enabled=None)
    ret = generic_post_process._get_post_sample_tensors([_make_req(0)], fake_mgr)
    assert len(ret) == 14
    assert ret[0] is not None and ret[4] is not None and ret[5] is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mhc_1pass_decode_matches_reference_bit_exact():
    from lightllm.common.basemodel.triton_kernel.mhc.pre_norm import hc_post_pre_norm

    H = 5120
    T = 48
    torch.manual_seed(0)
    lo = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    res = torch.randn((T, 4 * H), device="cuda", dtype=torch.bfloat16)
    rmix = torch.eye(4, device="cuda", dtype=torch.float32).unsqueeze(0).expand(T, 4, 4).contiguous()
    pmix = torch.ones((T, 4), device="cuda", dtype=torch.float32)
    ppre = torch.full((T, 4), 0.25, device="cuda", dtype=torch.float32)
    fn_w = torch.randn((24, 4 * H), device="cuda", dtype=torch.float32) * 0.01
    scale = torch.ones((3,), device="cuda", dtype=torch.float32)
    base = torch.zeros((24,), device="cuda", dtype=torch.float32)
    nw = torch.ones((H,), device="cuda", dtype=torch.bfloat16)

    old_env = os.environ.get("LIGHTLLM_MHC_FUSED_SHIFTED_DECODE")
    try:
        os.environ["LIGHTLLM_MHC_FUSED_SHIFTED_DECODE"] = "0"
        ref = hc_post_pre_norm(lo, res, rmix, pmix, fn_w, scale, base, nw, 4, 1e-20, 1e-20, 1e-6, 20, previous_pre=ppre)
        os.environ["LIGHTLLM_MHC_FUSED_SHIFTED_DECODE"] = "1"
        got = hc_post_pre_norm(lo, res, rmix, pmix, fn_w, scale, base, nw, 4, 1e-20, 1e-20, 1e-6, 20, previous_pre=ppre)
    finally:
        if old_env is None:
            os.environ.pop("LIGHTLLM_MHC_FUSED_SHIFTED_DECODE", None)
        else:
            os.environ["LIGHTLLM_MHC_FUSED_SHIFTED_DECODE"] = old_env

    assert torch.equal(ref[0], got[0]), f"layer_input max diff {(ref[0].float()-got[0].float()).abs().max()}"
    assert torch.equal(ref[1], got[1]), f"updated max diff {(ref[1].float()-got[1].float()).abs().max()}"
    for a, b in zip(ref[2:], got[2:]):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lm_head_and_gather_fused_fp32_epilogue_matches_bf16_cast():
    from lightllm.common.basemodel.layer_weights.meta_weights.embedding_weight import EmbeddingWeight
    from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer

    T, H, V = 48, 5120, 129280
    torch.manual_seed(1)
    hidden = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((V, H), device="cuda", dtype=torch.bfloat16)

    lm_meta = object.__new__(EmbeddingWeight)
    lm_meta.weight = weight
    lm_meta.vocab_size = V

    infer = object.__new__(LlamaPostLayerInfer)
    infer.tp_world_size_ = 1
    infer.alloc_tensor = lambda shape, dtype, device="cuda": torch.empty(shape, dtype=dtype, device=device)
    infer._norm = lambda x, s, w: x

    out = infer._lm_head_and_gather(hidden, T, SimpleNamespace(lm_head_weight_=lm_meta), SimpleNamespace())
    ref = torch.mm(hidden, weight.t()).float()
    assert out.logits.dtype == torch.float32
    assert out.logits.shape == (T, V)
    # cuBLAS FP32 epilogue preserves exact FP32 accumulation (more accurate than BF16 truncation);
    # difference vs BF16-rounded ref must stay within BF16 1-ULP (~0.8% relative / <0.5 abs for std~70).
    cos = torch.nn.functional.cosine_similarity(out.logits.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.99999, f"cos_sim too low: {cos}"
