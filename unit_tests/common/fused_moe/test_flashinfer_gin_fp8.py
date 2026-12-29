"""Unit tests for SM90 FlashInfer CuTeDSL MegaMoE FP8-B128 + NCCL GIN (PR 5A)."""

import json
import sys
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import flashinfer_gin as fi_gin_mod
from lightllm.common.basemodel.triton_kernel.fused_moe.flashinfer_gin import (
    FlashInferGin,
    _import_sm90_cutedsl_megamoe,
    init_flashinfer_gin_for_ep,
    resolve_knob_cache_path,
    select_gin_capacity,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    fused_experts,
    prepare_ep_moe_weights,
)
from lightllm.common.quantization.quantize_method import WeightPack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_builtin_h100_ep16_knob_cache_json_exists_and_parses() -> None:
    p = resolve_knob_cache_path(fp4_mode=None)
    assert p is not None and p.name == "h100_ep16_b128.json" and p.is_file()
    data = json.loads(p.read_text())
    assert isinstance(data, dict) and len(data) > 0


def test_select_gin_capacity_uses_max_for_normal_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 regression: normal mode must use max(prefill, decode) capacity instead of prefill-only."""
    monkeypatch.setattr(fi_gin_mod, "get_deepep_num_max_dispatch_tokens_per_rank", lambda: 1024)
    monkeypatch.setattr(fi_gin_mod, "get_deepep_num_max_dispatch_tokens_per_rank_decode", lambda: 512)
    monkeypatch.setattr(fi_gin_mod, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", lambda: 256)
    assert select_gin_capacity(run_mode="decode") == 512
    assert select_gin_capacity(run_mode="prefill") == 256
    assert select_gin_capacity(run_mode="normal") == 1024


def test_flashinfer_gin_fp8_prepare_in_place_shapes() -> None:
    device = torch.device("cuda")
    gin = FlashInferGin.__new__(FlashInferGin)
    gin.local_experts = 1
    w13 = WeightPack(
        weight=torch.randn((1, 4608, 5120), dtype=torch.float32, device=device).to(torch.float8_e4m3fn),
        weight_scale=torch.rand((1, 36, 40), dtype=torch.float32, device=device) + 0.1,
    )
    w2 = WeightPack(
        weight=torch.randn((1, 5120, 2304), dtype=torch.float32, device=device).to(torch.float8_e4m3fn),
        weight_scale=torch.rand((1, 40, 18), dtype=torch.float32, device=device) + 0.1,
    )

    gin.prepare(w13=w13, w2=w2)
    assert hasattr(w13, "_fi_gin_weights")
    (fc1_w, fc1_s, _, _), (fc2_w, fc2_s, _, _) = w13._fi_gin_weights
    assert fc1_w.shape == (1, 5120, 4608) and fc1_s.shape == (1, 36, 40)
    assert fc2_w.shape == (1, 2304, 5120) and fc2_s.shape == (1, 40, 18)


def test_flashinfer_gin_fp8_run_handles_non_contiguous_input() -> None:
    """P1 regression: non-contiguous input views must be made contiguous before per-token FP8 quant."""
    device = torch.device("cuda")
    n, cap, hidden, topk = 4, 8, 5120, 6
    gin = FlashInferGin.__new__(FlashInferGin)
    gin.rank = 0
    gin.world_size = 16
    gin.role = "decode"
    gin.capacity = cap
    gin.topk = topk
    gin.launched = True
    launched_tokens = []
    gin.launch = lambda out, w1, w2, buf, num_tokens, sync: launched_tokens.append(num_tokens)
    gin.buf = SimpleNamespace(
        x=torch.empty((cap, hidden), dtype=torch.float8_e4m3fn, device=device),
        x_sf=torch.empty((cap, hidden // 128), dtype=torch.float32, device=device),
        topk_idx=torch.zeros((cap, topk), dtype=torch.int64, device=device),
        topk_weights=torch.zeros((cap, topk), dtype=torch.float32, device=device),
    )

    # Non-contiguous slice along batch stride.
    x_full = torch.randn((n * 2, hidden), dtype=torch.bfloat16, device=device)
    x_noncontig = x_full[::2]
    assert not x_noncontig.is_contiguous()
    ids = torch.zeros((n, topk), dtype=torch.int64, device=device)
    wts = torch.ones((n, topk), dtype=torch.float32, device=device)
    w13 = SimpleNamespace(_fi_gin_weights=("w1", "w2"))

    out = gin.run(x=x_noncontig, w13=w13, ids=ids, weights=wts, limit=10.0, alloc=torch.empty)
    assert out.shape == (n, hidden)
    assert launched_tokens == [n]
    assert bool((gin.buf.topk_idx[n:] == -1).all())


def test_prepare_and_fused_experts_dispatch_and_exclusive_draft_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests main/draft dispatch and P1 explicit error when exclusive GIN lacks a draft instance."""
    import lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.entry as ep_entry

    calls = []

    class _FakeGin:
        def __init__(self, name: str, local_experts: int, world_size: int = 16) -> None:
            self.name = name
            self.local_experts = local_experts
            self.world_size = world_size

        def prepare(self, w13: Any, w2: Any) -> None:
            calls.append(("prepare", self.name, w13.weight.shape[0]))

        def run(
            self,
            x: torch.Tensor,
            w13: Any,
            ids: torch.Tensor,
            weights: torch.Tensor,
            limit: Optional[float],
            alloc: Callable,
        ) -> torch.Tensor:
            calls.append(("run", self.name, x.shape[0], limit))
            return torch.ones_like(x) * (2.0 if self.name == "main" else 3.0)

    main_gin = _FakeGin(name="main", local_experts=24, world_size=16)
    draft_gin = _FakeGin(name="draft", local_experts=8, world_size=16)
    monkeypatch.setattr(ep_entry.dist_group_manager, "fi_gin", main_gin, raising=False)
    monkeypatch.setattr(ep_entry.dist_group_manager, "fi_gin_draft", draft_gin, raising=False)
    monkeypatch.setattr(ep_entry.dist_group_manager, "ep_buffer", None, raising=False)

    qmethod = SimpleNamespace(method_name="fp8w8a8-b128-deepgemm")
    w13_main = SimpleNamespace(weight=torch.empty((24, 2, 2)))
    w13_draft = SimpleNamespace(weight=torch.empty((8, 2, 2)))
    w2_dummy = SimpleNamespace(weight=torch.empty((24, 2, 2)))

    prepare_ep_moe_weights(w13=w13_main, w2=w2_dummy, quant_method=qmethod)
    prepare_ep_moe_weights(w13=w13_draft, w2=w2_dummy, quant_method=qmethod)
    assert calls == [("prepare", "main", 24), ("prepare", "draft", 8)]

    x = torch.ones((4, 16), dtype=torch.bfloat16)
    out = fused_experts(
        hidden_states=x,
        w13=w13_main,
        w2=w2_dummy,
        topk_weights=torch.ones((4, 6)),
        topk_idx=torch.zeros((4, 6), dtype=torch.int64),
        num_experts=384,
        quant_method=qmethod,
        is_prefill=False,
        alpha=1.0,
        limit=10.0,
        shared_expert_func=lambda h: h * 5.0,
    )
    torch.testing.assert_close(out, torch.full_like(x, 7.0))

    # P1 regression: exclusive GIN (ep_buffer=None, fi_gin_draft=None) raises explicit RuntimeError on draft mismatch.
    monkeypatch.setattr(ep_entry.dist_group_manager, "fi_gin_draft", None, raising=False)
    prepare_ep_moe_weights(w13=w13_draft, w2=w2_dummy, quant_method=qmethod)
    with pytest.raises(RuntimeError, match="FI_GIN exclusive mode has no draft instance"):
        fused_experts(
            hidden_states=x,
            w13=w13_draft,
            w2=w2_dummy,
            topk_weights=torch.ones((4, 3)),
            topk_idx=torch.zeros((4, 3), dtype=torch.int64),
            num_experts=128,
            quant_method=qmethod,
            is_prefill=False,
            alpha=1.0,
            limit=10.0,
        )


def test_init_flashinfer_gin_for_ep_exclusive_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    created = []
    monkeypatch.setattr(fi_gin_mod, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(fi_gin_mod, "get_redundancy_expert_num", lambda: 0)
    monkeypatch.setattr(fi_gin_mod, "select_gin_capacity", lambda run_mode: 256)
    monkeypatch.setattr(fi_gin_mod, "FlashInferGin", lambda capacity, role: created.append((capacity, role)) or role)

    gm = SimpleNamespace(
        ep_buffer="old",
        ep_mega_moe_buffer="old",
        fi_gin=None,
        fi_gin_draft=None,
        _set_num_sms_for_deep_gemm=lambda n: None,
    )
    args = SimpleNamespace(nnodes=2, tp=16, dp=16, run_mode="decode", mtp_mode="dspark")
    exclusive = init_flashinfer_gin_for_ep(
        group_manager=gm,
        args=args,
        global_world_size=16,
        n_routed_experts=384,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        expert_quant_method_names={"fp8w8a8-b128-deepgemm"},
    )
    assert exclusive is True
    assert gm.ep_buffer is None and gm.fi_gin == "decode" and gm.fi_gin_draft == "draft"
    assert created == [(256, "decode"), (256, "draft")]

    # Wrong world size fails fast with clear RuntimeError.
    with pytest.raises(RuntimeError, match="FI_GIN requires SM90 2x8 EP16"):
        init_flashinfer_gin_for_ep(
            group_manager=gm,
            args=SimpleNamespace(nnodes=1, tp=8, dp=8, run_mode="decode", mtp_mode="dspark"),
            global_world_size=8,
            n_routed_experts=384,
            num_experts_per_tok=6,
            hidden_size=5120,
            moe_intermediate_size=2304,
            expert_quant_method_names={"fp8w8a8-b128-deepgemm"},
        )


def test_missing_flashinfer_sm90_package_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep.shims.sm90.cutedsl_megamoe", None)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep.shims.sm90", None)
    with pytest.raises(RuntimeError, match="LIGHTLLM_FLASHINFER_MOE_TREE"):
        _import_sm90_cutedsl_megamoe()


def test_flashinfer_gin_fp8_prepare_preserves_dequant_values_and_interleave() -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    gin = FlashInferGin.__new__(FlashInferGin)
    gin.local_experts = 1
    orig_w13 = (torch.randn((1, 4608, 5120), dtype=torch.float32, device=device) * 4.0).to(torch.float8_e4m3fn)
    orig_s13 = torch.rand((1, 36, 40), dtype=torch.float32, device=device) + 0.5
    # Reference dequantized gate (2304, 5120) and up (2304, 5120), interleaved 8 gate / 8 up.
    ref = orig_w13[0].view(2, 18, 128, 40, 128).float() * orig_s13[0].view(2, 18, 1, 40, 1)
    ref_interleaved = ref.view(2, 18, 16, 8, 40, 128).permute(1, 2, 0, 3, 4, 5).reshape(4608, 5120)

    w13 = WeightPack(weight=orig_w13.clone(), weight_scale=orig_s13.clone())
    w2 = WeightPack(
        weight=torch.zeros((1, 5120, 2304), dtype=torch.float8_e4m3fn, device=device),
        weight_scale=torch.ones((1, 40, 18), dtype=torch.float32, device=device),
    )
    gin.prepare(w13=w13, w2=w2)
    (fc1_w, fc1_s, _, _), _ = w13._fi_gin_weights
    actual_w = fc1_w[0].transpose(0, 1)
    actual_dequant = actual_w.view(36, 128, 40, 128).float() * fc1_s[0].view(36, 1, 40, 1)
    # Pair-rescaling quantizes the smaller-scale leg onto the paired scale (FP8 E4M3 relative error <= ~12%).
    max_err = (actual_dequant.reshape(4608, 5120) - ref_interleaved).abs().max().item()
    assert max_err < 1.5
    cos = torch.nn.functional.cosine_similarity(actual_dequant.reshape(-1), ref_interleaved.reshape(-1), dim=0).item()
    assert cos > 0.999


def test_flashinfer_gin_fp8_run_idle_rank_zero_tokens() -> None:
    device = torch.device("cuda")
    cap, hidden, topk = 8, 5120, 6
    gin = FlashInferGin.__new__(FlashInferGin)
    gin.rank = 0
    gin.world_size = 16
    gin.role = "decode"
    gin.capacity = cap
    gin.topk = topk
    gin.launched = True
    launched = []
    gin.launch = lambda out, w1, w2, buf, num_tokens, sync: launched.append((out, num_tokens, sync))
    gin.buf = SimpleNamespace(
        x=torch.empty((cap, hidden), dtype=torch.float8_e4m3fn, device=device),
        x_sf=torch.empty((cap, hidden // 128), dtype=torch.float32, device=device),
        topk_idx=torch.zeros((cap, topk), dtype=torch.int64, device=device),
        topk_weights=torch.zeros((cap, topk), dtype=torch.float32, device=device),
    )
    x = torch.empty((0, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.empty((0, topk), dtype=torch.int64, device=device)
    wts = torch.empty((0, topk), dtype=torch.float32, device=device)
    w13 = SimpleNamespace(_fi_gin_weights=("w1", "w2"))

    out = gin.run(x=x, w13=w13, ids=ids, weights=wts, limit=10.0, alloc=torch.empty)
    assert out.shape == (0, hidden)
    assert launched == [(None, cap, False)]
    assert bool((gin.buf.topk_idx == -1).all())


def test_flashinfer_gin_env_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils.envs_utils import get_flashinfer_gin_symm_arena_mb, get_flashinfer_moe_tree

    monkeypatch.delenv("LIGHTLLM_FLASHINFER_MOE_TREE", raising=False)
    monkeypatch.delenv("LIGHTLLM_FI_GIN_SYMM_ARENA_MB", raising=False)
    assert get_flashinfer_moe_tree() is None
    assert get_flashinfer_gin_symm_arena_mb() is None

    monkeypatch.setenv("LIGHTLLM_FLASHINFER_MOE_TREE", "  /opt/fi_moe  ")
    monkeypatch.setenv("LIGHTLLM_FI_GIN_SYMM_ARENA_MB", "512")
    assert get_flashinfer_moe_tree() == "/opt/fi_moe"
    assert get_flashinfer_gin_symm_arena_mb() == 512

    monkeypatch.setenv("LIGHTLLM_FI_GIN_SYMM_ARENA_MB", "0")
    with pytest.raises(ValueError, match="LIGHTLLM_FI_GIN_SYMM_ARENA_MB must be > 0"):
        get_flashinfer_gin_symm_arena_mb()

    monkeypatch.setenv("LIGHTLLM_FI_GIN_SYMM_ARENA_MB", "bad")
    with pytest.raises(ValueError, match="LIGHTLLM_FI_GIN_SYMM_ARENA_MB must be a positive integer"):
        get_flashinfer_gin_symm_arena_mb()
