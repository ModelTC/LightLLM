"""Unit tests for Decode hot-path optimizations:
1. Seeded-vs-unseeded split in FlashInfer _top_p_top_k_sample (generic_post_process.py)
2. SM90-aligned [T, V] lm_head layout in DeepseekV4DSparkPostLayerInfer
3. Opt-in LIGHTLLM_DSPARK_DRAFT_GRAPH_GROW_STEP_SIZE in TpPartBaseModel._init_cudagraph
"""

from types import SimpleNamespace
import pytest
import torch

import lightllm.server.router.model_infer.mode_backend.generic_post_process as gpp
from lightllm.common.basemodel.cuda_graph import CudaGraph
from lightllm.models.deepseek_v4_dspark.layer_infer.post_layer_infer import (
    DeepseekV4DSparkPostLayerInfer,
)


def _make_req(top_k: int = 129280, top_p: float = 0.95, seed: int | None = None):
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
    return SimpleNamespace(
        generator=gen,
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(top_k=top_k, top_p=top_p)),
    )


def test_flashinfer_mixed_seeded_unseeded_split_and_exact_rng_parity(monkeypatch):
    """Unseeded rows must stay on FlashInfer while seeded rows get bit-exact RNG parity."""
    monkeypatch.setattr(gpp, "get_env_start_args", lambda: SimpleNamespace(sampling_backend="flashinfer"))

    vocab = 64
    batch = 10
    torch.manual_seed(0)
    logits = torch.randn(batch, vocab, dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1)
    b_top_ps = torch.full((batch,), 0.9, dtype=torch.float32)
    b_top_ks = torch.full((batch,), vocab, dtype=torch.int32)

    # Only rows 2 and 7 are seeded (mirrors 1-2 seeded reqs among ~200 unseeded rows).
    seeded_rows = {2: 1234, 7: 5678}
    reqs = [_make_req(top_k=vocab, top_p=0.9, seed=seeded_rows.get(i)) for i in range(batch)]

    # Compute reference seeded results using legacy _top_p_top_k + _random_sample directly.
    ref_reqs = [_make_req(top_k=vocab, top_p=0.9, seed=seeded_rows[i]) for i in (2, 7)]
    ref_probs = probs[torch.tensor([2, 7])]
    ref_sort, ref_idx = gpp._top_p_top_k(ref_probs, b_top_ps[torch.tensor([2, 7])], b_top_ks[torch.tensor([2, 7])])
    ref_sample = gpp._random_sample(ref_sort, ref_reqs, True).view(-1, 1)
    ref_ids = torch.gather(ref_idx, dim=1, index=ref_sample).view(-1)
    ref_logprobs = torch.log(torch.gather(ref_sort, dim=1, index=ref_sample)).view(-1)

    flashinfer_calls = []
    sort_calls = []
    orig_top_p_top_k = gpp._top_p_top_k

    def spy_top_p_top_k(p, tp, tk):
        sort_calls.append(p.size(0))
        return orig_top_p_top_k(p, tp, tk)

    def mock_flashinfer(p, tp, tk):
        flashinfer_calls.append(p.size(0))
        ids = torch.argmax(p, dim=-1).to(torch.int64)
        lps = torch.log(torch.gather(p, 1, ids.view(-1, 1))).view(-1)
        return ids, lps

    monkeypatch.setattr(gpp, "_top_p_top_k", spy_top_p_top_k)
    monkeypatch.setattr(gpp, "_flashinfer_top_p_top_k_sample", mock_flashinfer)

    out_ids, out_lps = gpp._top_p_top_k_sample(reqs, probs, b_top_ps, b_top_ks, exist_req_use_random_seed=True)

    # FlashInfer got the 8 unseeded rows; _top_p_top_k only sorted the 2 seeded rows (NOT 10!).
    assert flashinfer_calls == [8]
    assert sort_calls == [2]

    # Seeded rows match bit-for-bit AND generator states match bit-for-bit.
    assert torch.equal(out_ids[torch.tensor([2, 7])], ref_ids)
    assert torch.equal(out_lps[torch.tensor([2, 7])], ref_logprobs)
    assert torch.equal(reqs[2].generator.get_state(), ref_reqs[0].generator.get_state())
    assert torch.equal(reqs[7].generator.get_state(), ref_reqs[1].generator.get_state())

    # Unseeded rows got our mock FlashInfer argmax results at their exact original positions.
    unseeded_pos = torch.tensor([0, 1, 3, 4, 5, 6, 8, 9])
    expected_unseeded_ids = torch.argmax(probs[unseeded_pos], dim=-1)
    assert torch.equal(out_ids[unseeded_pos], expected_unseeded_ids)


def test_flashinfer_all_seeded_and_all_unseeded(monkeypatch):
    monkeypatch.setattr(gpp, "get_env_start_args", lambda: SimpleNamespace(sampling_backend="flashinfer"))
    vocab = 32
    probs = torch.softmax(torch.randn(4, vocab), dim=-1)
    tp = torch.full((4,), 0.9)
    tk = torch.full((4,), vocab, dtype=torch.int32)

    # All unseeded -> FlashInfer only, zero _top_p_top_k calls
    fi_calls = []
    monkeypatch.setattr(
        gpp,
        "_flashinfer_top_p_top_k_sample",
        lambda p, a, b: (fi_calls.append(p.size(0)) or torch.zeros(p.size(0), dtype=torch.int64), torch.zeros(p.size(0))),
    )
    reqs_unseeded = [_make_req(vocab, 0.9, None) for _ in range(4)]
    gpp._top_p_top_k_sample(reqs_unseeded, probs, tp, tk, exist_req_use_random_seed=False)
    assert fi_calls == [4]

    # All seeded -> _top_p_top_k only, zero FlashInfer calls
    fi_calls.clear()
    reqs_seeded = [_make_req(vocab, 0.9, 100 + i) for i in range(4)]
    ids, lps = gpp._top_p_top_k_sample(reqs_seeded, probs, tp, tk, exist_req_use_random_seed=True)
    assert fi_calls == []
    assert ids.shape == (4,) and lps.shape == (4,)


def test_dspark_lm_head_tv_layout_parity_and_stride():
    """Verify [T, V] lm_head produces exact numerical parity and stride-1 coalesced vocab views."""
    block_size = 5
    num_reqs = 5
    token_num = num_reqs * block_size  # 25 (T % 8 == 1, tests non-8-aligned T)
    hidden = 64
    vocab = 128

    torch.manual_seed(42)
    normed = torch.randn(token_num, hidden, dtype=torch.float32)
    weight = torch.randn(vocab, hidden, dtype=torch.float32)

    # Legacy [V, T] computation
    legacy_logits = torch.mm(weight, normed.permute(1, 0).reshape(-1, token_num))

    # Capture what DeepseekV4DSparkPostLayerInfer.token_forward passes to _sample_markov
    captured = {}
    post = DeepseekV4DSparkPostLayerInfer.__new__(DeepseekV4DSparkPostLayerInfer)
    post.block_size_ = block_size
    post.alloc_tensor = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)
    post._mix_hc_streams = lambda x, lw: x
    post._slice_get_last_input = lambda x, st: (x, x.shape[0])
    post._norm = lambda x, st, lw: normed

    def spy_markov(local_logits, block_hidden, infer_state, anchor_token_ids, layer_weight):
        captured["local_logits"] = local_logits
        for step_idx in range(block_size):
            base = local_logits[:, step_idx::block_size].permute(1, 0)
            assert base.shape == (num_reqs, vocab)
            assert base.stride(1) == 1, f"Expected stride_v==1 for coalesced vocab reads, got {base.stride()}"
            legacy_base = legacy_logits[:, step_idx::block_size].permute(1, 0)
            assert torch.allclose(base, legacy_base, atol=1e-5, rtol=1e-5)
        return torch.zeros((num_reqs, block_size), dtype=torch.int64)

    post._sample_markov = spy_markov
    post.predict_confidence_logits = lambda *args, **kwargs: torch.zeros((num_reqs, block_size))

    collector = SimpleNamespace(add_mtp_outputs=lambda **kw: None)
    infer_state = SimpleNamespace(
        is_prefill=False,
        input_ids=torch.zeros((token_num,), dtype=torch.int64),
        hidden_collector=collector,
    )
    layer_weight = SimpleNamespace(lm_head_weight_=SimpleNamespace(weight=weight))

    out = post.token_forward(normed, infer_state, layer_weight)
    assert out.logits.shape == (token_num, 1)
    assert "local_logits" in captured
    assert torch.allclose(captured["local_logits"], legacy_logits, atol=1e-5, rtol=1e-5)


def test_dspark_draft_graph_grow_step_env(monkeypatch):
    """Verify LIGHTLLM_DSPARK_DRAFT_GRAPH_GROW_STEP_SIZE produces tighter, 8-aligned draft CG buckets."""
    monkeypatch.setattr(
        "lightllm.common.basemodel.cuda_graph.get_env_start_args",
        lambda: SimpleNamespace(enable_tpsp_mix_mode=False),
    )
    # Legacy: split=4*5=20, grow=16*5=80 -> [5,10,15,20,100,180,260,340,420,500,580,640]
    legacy = CudaGraph.gen_cuda_graph_batch_sizes(
        batch_step_size_before_split=5,
        split_batch_size=20,
        batch_step_size_after_split=16 * 5,
        max_batch_size=640,
        tp_world_size=1,
    )
    assert legacy == [5, 10, 15, 20, 100, 180, 260, 340, 420, 500, 580, 640]

    # Opt-in draft step=8 -> grow=8*5=40 -> 2x tighter padding & 2x more buckets
    tighter = CudaGraph.gen_cuda_graph_batch_sizes(
        batch_step_size_before_split=5,
        split_batch_size=20,
        batch_step_size_after_split=8 * 5,
        max_batch_size=640,
        tp_world_size=1,
    )
    assert tighter[:6] == [5, 10, 15, 20, 60, 100]
    assert tighter[-1] == 640
    assert len(tighter) == 20

    # Verify basemodel._init_cudagraph env parsing (valid + invalid)
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    recorded = {}

    class DummyGraph:
        def __init__(self, **kwargs):
            recorded.update(kwargs)

        def warmup(self, model):
            pass

    monkeypatch.setattr("lightllm.common.basemodel.basemodel.CudaGraph", DummyGraph)
    monkeypatch.setattr(
        "lightllm.common.basemodel.basemodel.get_env_start_args",
        lambda: SimpleNamespace(enable_decode_microbatch_overlap=False),
    )

    def _run_init(is_draft: bool, env_val: str | None):
        recorded.clear()
        if env_val is None:
            monkeypatch.delenv("LIGHTLLM_DSPARK_DRAFT_GRAPH_GROW_STEP_SIZE", raising=False)
        else:
            monkeypatch.setenv("LIGHTLLM_DSPARK_DRAFT_GRAPH_GROW_STEP_SIZE", env_val)
        m = TpPartBaseModel.__new__(TpPartBaseModel)
        m.is_mtp_draft_model = is_draft
        m.disable_cudagraph = False
        m.graph_max_batch_size = 640
        m.graph_max_len_in_batch = 1024
        m.max_seq_length = 1024
        m.tp_world_size_ = 1
        m.decode_autotune_kernel_type = None
        m.main_model = SimpleNamespace(graph=SimpleNamespace(mempool=None))
        m.args = SimpleNamespace(
            mtp_mode="dspark",
            max_req_total_len=2048,
            graph_split_batch_size=4,
            graph_grow_step_size=16,
            mtp_dynamic_verify=True,
            enable_decode_microbatch_overlap=False,
        )
        m.mtp_manager = SimpleNamespace(
            get_decode_tokens_per_request=lambda draft: 5 if draft else 6,
            get_decode_batch_alignment=lambda draft: 5 if draft else 1,
        )
        m._init_cudagraph()
        return recorded["batch_step_size_after_split"]

    assert _run_init(True, None) == 80
    assert _run_init(True, "8") == 40
    assert _run_init(False, "8") == 16  # target model untouched!
    with pytest.raises(ValueError):
        _run_init(True, "0")
