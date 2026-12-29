"""Unit tests for SM90 FlashInfer MegaMoE FP4 (MXFP4/NVFP4) stager, prep, and EP init (PR 5B)."""

import json
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import flashinfer_gin as fi_gin_mod
from lightllm.common.basemodel.triton_kernel.fused_moe.flashinfer_gin import (
    FlashInferGin,
    init_flashinfer_gin_for_ep,
    resolve_knob_cache_path,
    stage_fp4_megamoe_inputs,
)
from lightllm.common.quantization.flashinfer_fp4_moe import (
    FLASHINFER_SM90_MXFP4_MOE_METHOD,
    nvfp4_kperm_tensor,
)
from lightllm.common.quantization.quantize_method import WeightPack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_builtin_h100_ep8_mxfp4_knob_cache_json_exists_and_parses() -> None:
    p = resolve_knob_cache_path(fp4_mode="mxfp4")
    assert p is not None and p.name == "h100_ep8_mxfp4.json" and p.is_file()
    data = json.loads(p.read_text())
    assert isinstance(data, dict) and len(data) > 0
    assert resolve_knob_cache_path(fp4_mode="nvfp4") is None


@pytest.mark.parametrize(
    "hidden,kperm,n,capacity",
    [(5120, 0, 17, 64), (5120, 0, 0, 32), (256, 0, 11, 32), (256, 32, 9, 32), (256, 64, 13, 32)],
)
def test_stage_fp4_megamoe_inputs_matches_reference(hidden: int, kperm: int, n: int, capacity: int) -> None:
    device = torch.device("cuda")
    topk = 6
    gen = torch.Generator(device="cpu").manual_seed(100 + hidden + kperm + n)
    x = torch.randn((n, hidden), generator=gen, dtype=torch.bfloat16).to(device)
    ids = torch.randint(0, 384, (n, topk), generator=gen, dtype=torch.int32).to(device)
    wts = torch.rand((n, topk), generator=gen, dtype=torch.float32).to(device)

    buf = SimpleNamespace(
        x=torch.zeros((capacity, hidden), dtype=torch.float8_e4m3fn, device=device),
        x_sf=torch.zeros((capacity, 4), dtype=torch.float32, device=device),
        topk_idx=torch.full((capacity, topk), 77, dtype=torch.int64, device=device),
        topk_weights=torch.zeros((capacity, topk), dtype=torch.float32, device=device),
    )

    stage_fp4_megamoe_inputs(x=x, ids=ids, weights=wts, buf=buf, kperm=kperm)

    if n == 0:
        assert bool((buf.topk_idx == -1).all())
        return

    ref_q, ref_sf = _reference_stage_fp4(x)
    expected_q = (
        nvfp4_kperm_tensor(tensor=ref_q.view(torch.uint8), dim=-1, kperm=kperm).view(torch.float8_e4m3fn)
        if kperm != 0
        else ref_q
    )
    actual_q = buf.x[:n]
    exact_match_ratio = float((actual_q.view(torch.uint8) == expected_q.view(torch.uint8)).float().mean())
    assert exact_match_ratio >= 0.995
    torch.testing.assert_close(actual_q.float(), expected_q.float(), atol=1e-2, rtol=0.13)
    torch.testing.assert_close(buf.x_sf[:n], ref_sf, atol=1e-6, rtol=1e-6)
    assert torch.equal(buf.topk_idx[:n], ids.to(torch.int64))
    torch.testing.assert_close(buf.topk_weights[:n], wts, atol=0.0, rtol=0.0)
    assert bool((buf.topk_idx[n:] == -1).all())


def test_stage_fp4_megamoe_inputs_cuda_graph_replay() -> None:
    device = torch.device("cuda")
    n, capacity, hidden, topk = 32, 64, 5120, 6
    x = torch.randn((n, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.randint(0, 384, (n, topk), dtype=torch.int64, device=device)
    wts = torch.rand((n, topk), dtype=torch.float32, device=device)
    buf = SimpleNamespace(
        x=torch.zeros((capacity, hidden), dtype=torch.float8_e4m3fn, device=device),
        x_sf=torch.zeros((capacity, 4), dtype=torch.float32, device=device),
        topk_idx=torch.zeros((capacity, topk), dtype=torch.int64, device=device),
        topk_weights=torch.zeros((capacity, topk), dtype=torch.float32, device=device),
    )

    stage_fp4_megamoe_inputs(x=x, ids=ids, weights=wts, buf=buf)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        stage_fp4_megamoe_inputs(x=x, ids=ids, weights=wts, buf=buf)

    x_new = torch.randn((n, hidden), dtype=torch.bfloat16, device=device)
    x.copy_(x_new)
    buf.topk_idx.fill_(99)
    g.replay()
    torch.cuda.synchronize()

    eager_buf = SimpleNamespace(
        x=torch.zeros_like(buf.x),
        x_sf=torch.zeros_like(buf.x_sf),
        topk_idx=torch.full_like(buf.topk_idx, 99),
        topk_weights=torch.zeros_like(buf.topk_weights),
    )
    stage_fp4_megamoe_inputs(x=x_new, ids=ids, weights=wts, buf=eager_buf)
    assert torch.equal(buf.x.view(torch.uint8), eager_buf.x.view(torch.uint8))
    assert torch.equal(buf.x_sf, eager_buf.x_sf)
    assert torch.equal(buf.topk_idx, eager_buf.topk_idx)
    assert torch.equal(buf.topk_weights, eager_buf.topk_weights)


@pytest.mark.parametrize("fp4_mode", ["mxfp4", "nvfp4"])
def test_flashinfer_gin_fp4_prepare_in_place_shapes(fp4_mode: str) -> None:
    device = torch.device("cuda")
    gin = FlashInferGin.__new__(FlashInferGin)
    gin.fp4_mode = fp4_mode
    gin.local_experts = 1
    gin.nvfp4_kperm = 64 if fp4_mode == "nvfp4" else 0

    if fp4_mode == "mxfp4":
        w13 = WeightPack(
            weight=torch.randint(0, 256, (1, 4608, 2560), dtype=torch.uint8, device=device),
            weight_scale=torch.randint(118, 130, (1, 4608, 160), dtype=torch.uint8, device=device),
        )
        w2 = WeightPack(
            weight=torch.randint(0, 256, (1, 5120, 1152), dtype=torch.uint8, device=device),
            weight_scale=torch.randint(118, 130, (1, 5120, 72), dtype=torch.uint8, device=device),
        )
    else:
        w13 = WeightPack(
            weight=torch.randint(0, 256, (1, 4608, 2560), dtype=torch.uint8, device=device),
            weight_scale=torch.randint(1, 100, (1, 4608, 320), dtype=torch.uint8, device=device),
            global_scale=torch.tensor([0.25], dtype=torch.float32, device=device),
        )
        w2 = WeightPack(
            weight=torch.randint(0, 256, (1, 5120, 1152), dtype=torch.uint8, device=device),
            weight_scale=torch.randint(1, 100, (1, 5120, 144), dtype=torch.uint8, device=device),
            global_scale=torch.tensor([0.5], dtype=torch.float32, device=device),
        )

    gin.prepare(w13=w13, w2=w2)
    assert hasattr(w13, "_fi_gin_weights")
    (fc1_w, fc1_s, _, fc1_g), (fc2_w, fc2_s, _, fc2_g) = w13._fi_gin_weights
    if fp4_mode == "mxfp4":
        assert fc1_w.shape == (1, 2560, 4608) and fc1_s.shape == (1, 72, 40, 16, 16)
        assert fc2_w.shape == (1, 1152, 5120) and fc2_s.shape == (1, 80, 18, 16, 16)
        assert fc1_g.shape == (1,) and fc2_g.shape == (1,)
    else:
        assert fc1_w.shape == (1, 2560, 4608) and fc1_s.shape == (1, 72, 40, 32, 16)
        assert fc2_w.shape == (1, 1152, 5120) and fc2_s.shape == (1, 80, 18, 32, 16)
        torch.testing.assert_close(fc1_g, torch.tensor([2.0], device=device))
        torch.testing.assert_close(fc2_g, torch.tensor([4.0], device=device))


def test_init_flashinfer_gin_fp4_normal_mode_uses_max_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 regression: single-node FP4 normal mode uses max(prefill, decode) capacity and creates draft GIN."""
    created = []
    monkeypatch.setattr(fi_gin_mod, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(fi_gin_mod, "get_flashinfer_gin_fp4_mode", lambda: "mxfp4")
    monkeypatch.setattr(fi_gin_mod, "get_redundancy_expert_num", lambda: 0)
    monkeypatch.setattr(fi_gin_mod, "get_deepep_num_max_dispatch_tokens_per_rank", lambda: 768)
    monkeypatch.setattr(fi_gin_mod, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", lambda: 256)
    monkeypatch.setattr(
        fi_gin_mod,
        "FlashInferGin",
        lambda capacity, role, fp4_mode=None: created.append((capacity, role, fp4_mode)) or role,
    )

    gm = SimpleNamespace(
        ep_buffer="old",
        ep_mega_moe_buffer="old",
        fi_gin=None,
        fi_gin_draft=None,
        _set_num_sms_for_deep_gemm=lambda n: None,
    )
    args = SimpleNamespace(nnodes=1, tp=8, dp=8, run_mode="normal", mtp_mode="dspark")
    exclusive = init_flashinfer_gin_for_ep(
        group_manager=gm,
        args=args,
        global_world_size=8,
        n_routed_experts=384,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        expert_quant_method_names={FLASHINFER_SM90_MXFP4_MOE_METHOD},
    )
    assert exclusive is True
    assert created == [(768, "normal", "mxfp4"), (768, "draft", "mxfp4")]


def _reference_stage_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_f32 = x.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448.0).clamp_min(1.0e-30)
    q = (x_f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    sf = scale.expand(-1, 4).contiguous()
    return q, sf
