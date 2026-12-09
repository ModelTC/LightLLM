"""CPU-runnable regression tests for kernel/MoE review fixes:

1. w8a8_block_fp8_matmul row-padded output support (DeepSeek V4.1 _project_q regression).
2. GLM5Next EP+EPLB logical->physical expert mapping & explicit experts_with_topk contract
   (without double-mapping DeepSeek V4/V4.1 or breaking TP paths).
3. Humming prefill chunked scale stride repacking when all_tokens > 32768.
"""

from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    EPLBState,
    ExpertParallelState,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe import (
    fused_moe_weight as fused_moe_weight_module,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import (
    FusedMoeWeight,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl.deepgemm_impl import (
    FuseMoeDeepGEMM,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl.triton_impl import (
    FuseMoeTriton,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    deepgemm as grouped_deepgemm_module,
)
from lightllm.common.basemodel.triton_kernel.quantization import (
    fp8w8a8_block_gemm_kernel as fp8_gemm_module,
)
from lightllm.common.quantization.humming import HummingExpertGemm
from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import (
    Glm5NextTransformerLayerInfer,
)


# ---------------------------------------------------------------------------
# Bug #1: FP8 block GEMM row-padded output assertion regression
# ---------------------------------------------------------------------------


def _make_fp8_gemm_inputs(M: int, N: int, K: int, block_k: int, block_n: int):
    A = torch.zeros((M, K), dtype=torch.float8_e4m3fn)
    B = torch.zeros((K, N), dtype=torch.float8_e4m3fn)
    Ascale = torch.ones((M, (K + block_k - 1) // block_k), dtype=torch.float32)
    Bscale = torch.ones(((K + block_k - 1) // block_k, (N + block_n - 1) // block_n), dtype=torch.float32)
    return A, B, Ascale, Bscale


@pytest.mark.parametrize("block_size", [[128, 128], [32, 32]])
def test_w8a8_block_fp8_matmul_accepts_row_padded_output_and_passes_strides(monkeypatch, block_size):
    """DeepSeek V4.1 _project_q() passes q[:, :tp_heads, :].flatten(1) with row stride padded_heads * head_dim."""
    captured = {}

    class FakeKernel:
        def __getitem__(self, grid):
            captured["grid"] = grid

            def launch(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs

            return launch

    monkeypatch.setattr(fp8_gemm_module, "_block_scaled_block_gemm", FakeKernel())

    T, local_heads, padded_heads, head_dim = 4, 16, 64, 128
    M = T
    N = local_heads * head_dim
    K = 512
    A, B, Ascale, Bscale = _make_fp8_gemm_inputs(M, N, K, block_size[0], block_size[1])

    q_padded = torch.empty((T, padded_heads, head_dim), dtype=torch.bfloat16)
    C = q_padded[:, :local_heads, :].flatten(1)
    assert C.shape == (M, N)
    assert not C.is_contiguous()
    assert C.stride() == (padded_heads * head_dim, 1)

    out = fp8_gemm_module.w8a8_block_fp8_matmul.fn(
        A, B, Ascale, Bscale, C, block_size, dtype=torch.bfloat16
    )

    assert out is C
    # args order: A, B, C, Ascale, Bscale, M, N, K, block_n, block_k,
    #             A.s0, A.s1, B.s0, B.s1, C.s0, C.s1, Ascale.s0, Ascale.s1, Bscale.s0, Bscale.s1
    assert captured["args"][14] == padded_heads * head_dim
    assert captured["args"][15] == 1
    assert captured["kwargs"]["BLOCK_K"] <= block_size[0]


def test_w8a8_block_fp8_matmul_accepts_contiguous_output(monkeypatch):
    captured = {}

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured["args"] = args

            return launch

    monkeypatch.setattr(fp8_gemm_module, "_block_scaled_block_gemm", FakeKernel())

    M, N, K = 3, 256, 256
    A, B, Ascale, Bscale = _make_fp8_gemm_inputs(M, N, K, 128, 128)
    C = torch.empty((M, N), dtype=torch.bfloat16)

    out = fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, C, [128, 128], dtype=torch.bfloat16)
    assert out is C
    assert captured["args"][14] == N
    assert captured["args"][15] == 1


@pytest.mark.parametrize(
    "make_bad_c",
    [
        # Column-major / transposed
        lambda M, N: torch.empty((N, M), dtype=torch.bfloat16).T,
        # Non-unit column stride
        lambda M, N: torch.empty((M, 2 * N), dtype=torch.bfloat16)[:, ::2],
        # Overlapping rows (stride(0) < N)
        lambda M, N: torch.as_strided(torch.empty((M * N,), dtype=torch.bfloat16), (M, N), (N // 2, 1)),
        # Broadcasted rows (stride(0) == 0)
        lambda M, N: torch.empty((1, N), dtype=torch.bfloat16).expand(M, N),
        # Wrong shape even when contiguous
        lambda M, N: torch.empty((M, N + 1), dtype=torch.bfloat16),
        lambda M, N: torch.empty((M + 1, N), dtype=torch.bfloat16),
        # Wrong rank (1D)
        lambda M, N: torch.empty((M * N,), dtype=torch.bfloat16),
    ],
)
def test_w8a8_block_fp8_matmul_rejects_invalid_output_layouts(monkeypatch, make_bad_c):
    monkeypatch.setattr(
        fp8_gemm_module,
        "_block_scaled_block_gemm",
        pytest.fail,
    )
    M, N, K = 4, 128, 128
    A, B, Ascale, Bscale = _make_fp8_gemm_inputs(M, N, K, 128, 128)
    bad_c = make_bad_c(M, N)

    with pytest.raises(AssertionError):
        fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, bad_c, [128, 128], dtype=torch.bfloat16)


def test_w8a8_block_fp8_matmul_rejects_non_contiguous_a():
    M, N, K = 4, 128, 128
    A = torch.zeros((K, M), dtype=torch.float8_e4m3fn).T
    B = torch.zeros((K, N), dtype=torch.float8_e4m3fn)
    Ascale = torch.ones((M, 1), dtype=torch.float32)
    Bscale = torch.ones((1, 1), dtype=torch.float32)
    C = torch.empty((M, N), dtype=torch.bfloat16)

    with pytest.raises(AssertionError):
        fp8_gemm_module.w8a8_block_fp8_matmul.fn(A, B, Ascale, Bscale, C, [128, 128], dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# Bug #2: GLM5Next EP+EPLB mapping + explicit experts_with_topk contract
# ---------------------------------------------------------------------------


def _make_non_identity_eplb_state(*, recording: bool = True, enable_decode: bool = False):
    """4 logical experts across 2 ranks with 1 redundant expert per rank (6 physical slots).

    Non-identity physical placement:
      Rank 0 slots: [0: logical 0, 1: logical 1, 2: redundant logical 2]
      Rank 1 slots: [3: logical 2, 4: logical 3, 5: redundant logical 0]
    logical_to_physical_map:
      logical 0 -> [0, 5] (2 replicas)
      logical 1 -> [1, -1] (1 replica)
      logical 2 -> [2, 3] (2 replicas)
      logical 3 -> [4, -1] (1 replica)
    Note logical 3 -> physical 4 (strictly non-identity even with 1 replica),
    and logical 2 -> physical 2 or 3 (strictly non-identity for rank-1 primary slot 3).
    """
    l2p = torch.tensor(
        [
            [0, 5],
            [1, -1],
            [2, 3],
            [4, -1],
        ],
        dtype=torch.int32,
    )
    rep_cnt = torch.tensor([2, 1, 2, 1], dtype=torch.int32)
    eplb = EPLBState(
        num_redundant_experts_per_rank=1,
        initial_redundant_expert_ids_by_rank=torch.tensor([[2], [0]], dtype=torch.int64),
        logical_to_physical_map=l2p,
        logical_replica_count=rep_cnt,
        route_counter=torch.zeros((4, 4), dtype=torch.int64),
        recording=recording,
        enable_decode=enable_decode,
    )
    ep_state = ExpertParallelState(num_logical_experts=4, world_size=2, eplb=eplb)
    return ep_state, eplb


def _cpu_reference_grouped_topk_eplb(
    gating_output,
    correction_bias,
    topk,
    renormalize,
    num_expert_group,
    topk_group,
    scoring_func,
    logical_to_physical_map,
    logical_replica_count,
    expert_counter,
    sample_index,
    record_load,
    use_grouped_topk,
    return_logical_ids=False,
    group_score_used_topk_num=2,
):
    scores = torch.sigmoid(gating_output.float()) if (use_grouped_topk and scoring_func == "sigmoid") else torch.softmax(gating_output.float(), dim=-1)
    choice_scores = scores + correction_bias.float() if (use_grouped_topk and correction_bias is not None) else scores
    _, logical_ids = torch.topk(choice_scores, k=topk, dim=-1)
    weights = scores.gather(1, logical_ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    if record_load:
        flat = logical_ids.reshape(-1)
        expert_counter[sample_index].scatter_add_(0, flat, torch.ones_like(flat, dtype=expert_counter.dtype))
    num_tokens = logical_ids.shape[0]
    if num_tokens == 1:
        replica_idx = torch.zeros_like(logical_ids)
    else:
        token_idx = torch.arange(num_tokens, dtype=torch.int64)[:, None]
        counts = logical_replica_count[logical_ids].to(torch.int64)
        hashed = (((token_idx * 2654435769) & 0xFFFFFFFF) + ((logical_ids * 2246822519) & 0xFFFFFFFF)) & 0xFFFFFFFF
        replica_idx = torch.remainder(hashed, counts)
    physical_ids = logical_to_physical_map[logical_ids, replica_idx].to(torch.long)
    return weights.to(torch.float32), physical_ids, (logical_ids.to(torch.long) if return_logical_ids else None)


def _cpu_reference_select_experts(
    hidden_states,
    router_logits,
    correction_bias,
    top_k,
    use_grouped_topk,
    renormalize,
    topk_group=None,
    num_expert_group=None,
    scoring_func="softmax",
):
    scores = torch.sigmoid(router_logits.float()) if (use_grouped_topk and scoring_func == "sigmoid") else torch.softmax(router_logits.float(), dim=-1)
    choice_scores = scores + correction_bias.float() if (use_grouped_topk and correction_bias is not None) else scores
    _, logical_ids = torch.topk(choice_scores, k=top_k, dim=-1)
    weights = scores.gather(1, logical_ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(torch.float32), logical_ids.to(torch.long)


def _make_glm5_layer_and_weight(
    *,
    enable_ep_moe: bool,
    ep_state: ExpertParallelState | None = None,
    routed_scaling_factor: float = 2.0,
    num_fused_shared_experts: int = 0,
):
    layer = Glm5NextTransformerLayerInfer.__new__(Glm5NextTransformerLayerInfer)
    layer.layer_num_ = 3
    layer.embed_dim_ = 8
    layer.is_moe = True
    layer.enable_ep_moe = enable_ep_moe
    layer.n_shared_experts = 1
    layer.num_experts_per_tok = 2
    layer.norm_topk_prob = True
    layer.n_group = 1
    layer.topk_group = 1
    layer.swiglu_limit = 10.0
    layer._tpsp_allgather = lambda input, infer_state: input
    layer._tpsp_reduce = lambda input, infer_state: input

    weight = FusedMoeWeight.__new__(FusedMoeWeight)
    weight.layer_num_ = 3
    weight.enable_ep_moe = enable_ep_moe
    weight.n_routed_experts = 4
    weight.num_fused_shared_experts = num_fused_shared_experts
    weight.routed_scaling_factor = routed_scaling_factor
    weight.scoring_func = "sigmoid"
    weight.e_score_correction_bias = torch.tensor([0.0, 0.1, 0.2, 0.5], dtype=torch.float32)
    weight.per_expert_scale = None
    weight.w13 = SimpleNamespace(weight=torch.zeros((1,)), weight_scale=None)
    weight.w2 = SimpleNamespace(weight=torch.zeros((1,)), weight_scale=None)
    weight.expert_parallel_state = ep_state
    if enable_ep_moe:
        weight.fuse_moe_impl = FuseMoeDeepGEMM(
            n_routed_experts=4,
            num_fused_shared_experts=0,
            routed_scaling_factor=routed_scaling_factor,
            quant_method=SimpleNamespace(method_name="none"),
            expert_parallel_state=ep_state,
            layer_index=3,
        )
    else:
        weight.fuse_moe_impl = FuseMoeTriton(
            n_routed_experts=4,
            num_fused_shared_experts=num_fused_shared_experts,
            routed_scaling_factor=routed_scaling_factor,
            quant_method=SimpleNamespace(method_name="none"),
            layer_index=3,
        )

    # Gate biases rows 0 & 1 toward logical experts {3, 2} and row 2 toward {2, 0},
    # exercising non-identity physical slots (logical 3 -> 4, logical 2 -> {2, 3}, logical 0 -> {0, 5}).
    gate_logits = torch.tensor(
        [
            [0.0, 0.1, 2.0, 3.0],
            [0.0, 0.1, 2.5, 3.5],
            [3.0, -2.0, 4.0, -3.0],
        ],
        dtype=torch.float32,
    )
    layer_weight = SimpleNamespace(
        experts=weight,
        num_fused_shared_experts=num_fused_shared_experts,
        moe_gate=SimpleNamespace(
            data_type_=torch.float32,
            mm=lambda x: gate_logits[: x.shape[0]],
        ),
    )
    return layer, layer_weight, gate_logits


@pytest.mark.parametrize(
    ("is_prefill", "enable_decode", "recording", "expect_eplb_mapping", "expect_load_recorded"),
    [
        (True, False, True, True, True),
        (False, True, False, True, False),
        (False, False, True, False, False),
    ],
)
def test_glm5_next_ep_eplb_maps_logical_to_physical_records_load_and_captures_logical(
    monkeypatch,
    is_prefill,
    enable_decode,
    recording,
    expect_eplb_mapping,
    expect_load_recorded,
):
    from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_topk as grouped_topk_mod
    from lightllm.common.basemodel.triton_kernel.fused_moe import topk_select as topk_select_mod

    monkeypatch.setattr(grouped_topk_mod, "triton_grouped_topk_eplb", _cpu_reference_grouped_topk_eplb)
    monkeypatch.setattr(topk_select_mod, "select_experts", _cpu_reference_select_experts)

    ep_state, eplb = _make_non_identity_eplb_state(recording=recording, enable_decode=enable_decode)
    layer, layer_weight, gate_logits = _make_glm5_layer_and_weight(
        enable_ep_moe=True,
        ep_state=ep_state,
        routed_scaling_factor=2.5,
    )

    captured_ids = []
    monkeypatch.setattr(
        fused_moe_weight_module,
        "get_moe_capture_callback",
        lambda infer_state, layer_num: lambda ids: captured_ids.append(ids.clone()),
    )
    monkeypatch.setattr(layer, "_ffn_tp", lambda x, state, lw: torch.ones_like(x))

    fused_seen = {}

    def fake_fused_experts(**kwargs):
        fused_seen.update(kwargs)
        return kwargs["input_tensor"] + kwargs["shared_expert_func"]()

    monkeypatch.setattr(layer_weight.experts.fuse_moe_impl, "_fused_experts", fake_fused_experts)

    x = torch.zeros((3, 8), dtype=torch.float32)
    out = layer._ffn(x, SimpleNamespace(is_prefill=is_prefill), layer_weight)
    assert torch.equal(out, torch.ones_like(x))

    # Expected logical top-k: rows 0 & 1 select [3, 2]; row 2 selects [2, 0].
    expected_logical = torch.tensor([[3, 2], [3, 2], [2, 0]], dtype=torch.long)
    assert len(captured_ids) == 1
    assert torch.equal(captured_ids[0], expected_logical)

    # Routed scaling factor must be preserved
    assert torch.allclose(fused_seen["topk_weights"].sum(dim=-1), torch.full((3,), 2.5))

    if expect_eplb_mapping:
        # Recompute expected physical mapping without mutating the load counter.
        saved_recording = eplb.recording
        eplb.recording = False
        expected_phys = layer_weight.experts.fuse_moe_impl._map_logical_to_physical_topk_ids(
            expected_logical,
            is_prefill=is_prefill,
        )
        eplb.recording = saved_recording
        assert torch.equal(fused_seen["topk_ids"], expected_phys)
        # Logical expert 3 MUST appear as physical ID 4 (non-identity!)
        assert (fused_seen["topk_ids"] == 4).sum().item() == 2
        assert (fused_seen["topk_ids"] != expected_logical).any()
    else:
        assert torch.equal(fused_seen["topk_ids"], expected_logical)

    if expect_load_recorded:
        assert eplb.recorded_sample_count == 1
        assert torch.equal(eplb.route_counter[0], torch.tensor([1, 0, 3, 2], dtype=torch.int64))
    else:
        assert eplb.recorded_sample_count == 0
        assert int(eplb.route_counter.sum().item()) == 0


def test_glm5_next_tp_path_preserves_capture_and_fused_shared_expert(monkeypatch):
    from lightllm.common.basemodel.triton_kernel.fused_moe import topk_select as topk_select_mod

    monkeypatch.setattr(topk_select_mod, "select_experts", _cpu_reference_select_experts)

    layer, layer_weight, _ = _make_glm5_layer_and_weight(
        enable_ep_moe=False,
        ep_state=None,
        routed_scaling_factor=1.5,
        num_fused_shared_experts=1,
    )

    # CPU stand-in for append_fused_shared_experts (Triton kernel requires CUDA)
    def fake_prepare(topk_weights, topk_ids, is_prefill, shared_expert_gate=None):
        shared_w = torch.ones((topk_weights.shape[0], 1), dtype=topk_weights.dtype)
        shared_id = torch.full((topk_ids.shape[0], 1), 4, dtype=topk_ids.dtype)
        return torch.cat([topk_weights, shared_w], dim=-1), torch.cat([topk_ids, shared_id], dim=-1)

    monkeypatch.setattr(layer_weight.experts.fuse_moe_impl, "_prepare_expert_execution", fake_prepare)

    captured_ids = []
    monkeypatch.setattr(
        fused_moe_weight_module,
        "get_moe_capture_callback",
        lambda infer_state, layer_num: lambda ids: captured_ids.append(ids.clone()),
    )

    fused_seen = {}
    monkeypatch.setattr(
        layer_weight.experts.fuse_moe_impl,
        "_fused_experts",
        lambda **kwargs: fused_seen.update(kwargs) or kwargs["input_tensor"],
    )

    x = torch.zeros((3, 8), dtype=torch.float32)
    layer._ffn(x, SimpleNamespace(is_prefill=True), layer_weight)

    expected_logical = torch.tensor([[3, 2], [3, 2], [2, 0]], dtype=torch.long)
    assert len(captured_ids) == 1
    assert torch.equal(captured_ids[0], expected_logical)
    assert torch.equal(fused_seen["topk_ids"], torch.tensor([[3, 2, 4], [3, 2, 4], [2, 0, 4]], dtype=torch.long))
    assert torch.allclose(fused_seen["topk_weights"][:, :2].sum(dim=-1), torch.full((3,), 1.5))
    assert torch.allclose(fused_seen["topk_weights"][:, 2], torch.ones((3,)))


@pytest.mark.parametrize("with_capture", [True, False])
def test_experts_with_topk_does_not_double_map_deepseek_physical_ids(monkeypatch, with_capture):
    """DeepSeek V4/V4.1 passes already-mapped physical IDs (which can be >= num_logical_experts)."""
    ep_state, eplb = _make_non_identity_eplb_state(recording=True, enable_decode=True)
    _, layer_weight, _ = _make_glm5_layer_and_weight(enable_ep_moe=True, ep_state=ep_state)
    weight = layer_weight.experts

    captured = []
    monkeypatch.setattr(
        fused_moe_weight_module,
        "get_moe_capture_callback",
        lambda *args: (lambda ids: captured.append(ids.clone())) if with_capture else None,
    )

    fused_seen = {}
    monkeypatch.setattr(
        weight.fuse_moe_impl,
        "_fused_experts",
        lambda **kwargs: fused_seen.update(kwargs) or kwargs["input_tensor"],
    )

    # Physical IDs include 4 and 5 (>= num_logical_experts=4); double-mapping would corrupt or OOB-index!
    physical_ids = torch.tensor([[4, 5], [5, 2]], dtype=torch.long)
    logical_ids = torch.tensor([[3, 0], [0, 2]], dtype=torch.long) if with_capture else None
    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)

    weight.experts_with_topk(
        input_tensor=torch.zeros((2, 8)),
        topk_weights=topk_weights,
        topk_ids=physical_ids,
        is_prefill=True,
        logical_topk_ids=logical_ids,
    )

    assert torch.equal(fused_seen["topk_ids"], physical_ids)
    assert eplb.recorded_sample_count == 0
    assert int(eplb.route_counter.sum().item()) == 0
    if with_capture:
        assert len(captured) == 1
        assert torch.equal(captured[0], logical_ids)
    else:
        assert captured == []


def test_experts_with_topk_explicit_unmapped_logical_ids_maps_without_mutating_input(monkeypatch):
    """Callers passing topk_ids_are_physical=False get EPLB mapping + load recording without mutating logical IDs."""
    ep_state, eplb = _make_non_identity_eplb_state(recording=True, enable_decode=False)
    _, layer_weight, _ = _make_glm5_layer_and_weight(enable_ep_moe=True, ep_state=ep_state)
    weight = layer_weight.experts

    captured = []
    monkeypatch.setattr(
        fused_moe_weight_module,
        "get_moe_capture_callback",
        lambda *args: lambda ids: captured.append(ids),
    )

    fused_seen = {}
    monkeypatch.setattr(
        weight.fuse_moe_impl,
        "_fused_experts",
        lambda **kwargs: fused_seen.update(kwargs) or kwargs["input_tensor"],
    )

    logical_ids = torch.tensor([[3, 0], [3, 2]], dtype=torch.long)
    logical_snapshot = logical_ids.clone()
    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)

    weight.experts_with_topk(
        input_tensor=torch.zeros((2, 8)),
        topk_weights=topk_weights,
        topk_ids=logical_ids,
        is_prefill=True,
        topk_ids_are_physical=False,
    )

    # Caller's logical tensor and captured reference must remain unmutated.
    assert torch.equal(logical_ids, logical_snapshot)
    assert len(captured) == 1
    assert captured[0] is logical_ids
    assert torch.equal(captured[0], logical_snapshot)

    # Physical IDs must map logical 3 -> 4, logical 0 -> {0, 5}, logical 2 -> {2, 3}.
    phys = fused_seen["topk_ids"]
    assert phys.data_ptr() != logical_ids.data_ptr()
    assert phys[0, 0].item() == 4
    assert phys[1, 0].item() == 4
    assert phys[0, 1].item() in (0, 5)
    assert phys[1, 1].item() in (2, 3)

    # Load counter must record logical expert hits: expert 3 x2, expert 0 x1, expert 2 x1.
    assert eplb.recorded_sample_count == 1
    assert torch.equal(eplb.route_counter[0], torch.tensor([1, 0, 1, 2], dtype=torch.int64))

    # Decode with enable_decode=False must stay on primary logical IDs and not record load.
    fused_seen.clear()
    weight.experts_with_topk(
        input_tensor=torch.zeros((2, 8)),
        topk_weights=topk_weights,
        topk_ids=logical_ids,
        is_prefill=False,
        topk_ids_are_physical=False,
    )
    assert torch.equal(fused_seen["topk_ids"], logical_snapshot)
    assert eplb.recorded_sample_count == 1


# ---------------------------------------------------------------------------
# Bug #3: Humming prefill chunked scale stride repacking (all_tokens > 32768)
# ---------------------------------------------------------------------------


def _make_fake_humming_gemm(recorded_calls):
    """Build a real HummingExpertGemm instance (exercising __call__'s stride assert & as_strided)."""
    gemm = HummingExpertGemm.__new__(HummingExpertGemm)
    gemm.locks = torch.zeros(1, dtype=torch.int32)

    def fake_forward(inputs, scales, output, offsets, valid_rows, locks, tuning_config=None):
        recorded_calls.append(
            {
                "input_shape": tuple(inputs.shape),
                "scales_shape": tuple(scales.shape),
                "scales_stride": tuple(scales.stride()),
                "scales_clone": scales.clone(),
                "output_shape": tuple(output.shape),
                "valid_rows": valid_rows,
            }
        )
        output.zero_()

    gemm._forward = fake_forward
    return gemm


def _patch_chunked_moe_cpu_helpers(monkeypatch):
    monkeypatch.setattr(grouped_deepgemm_module, "ep_zero_padding", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        grouped_deepgemm_module,
        "ep_aligned_expert_offsets",
        lambda expert_ends, alignment, chunk_rows, chunk_start=0: torch.tensor([0, chunk_rows], dtype=torch.int32),
    )

    def cpu_silu_and_mul_quant_fp8(input, group_size, dtype, limit=None, alpha=None, use_ue8m0_scales=True, **kwargs):
        m, two_n = input.shape
        n = two_n // 2
        aligned_m = ((m + 3) // 4) * 4
        quant = torch.zeros((m, n), dtype=dtype, device=input.device)
        scale_storage = torch.ones((n // group_size, aligned_m), dtype=torch.float32, device=input.device)
        return quant, scale_storage[:, :m].T

    monkeypatch.setattr(grouped_deepgemm_module, "silu_and_mul_quant_fp8", cpu_silu_and_mul_quant_fp8)
    monkeypatch.setattr(grouped_deepgemm_module, "silu_and_mul_fwd", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        grouped_deepgemm_module,
        "per_token_group_quant_fp8",
        lambda x, group_size, dtype, **kwargs: (
            torch.zeros(x.shape, dtype=dtype, device=x.device),
            torch.ones((x.shape[1] // group_size, ((x.shape[0] + 3) // 4) * 4), dtype=torch.float32, device=x.device)[
                :, : x.shape[0]
            ].T,
        ),
    )
    monkeypatch.setattr(grouped_deepgemm_module, "ep_gather_chunk", lambda *args, **kwargs: None)
    monkeypatch.setattr(grouped_deepgemm_module, "ep_compact_metadata", lambda *args, **kwargs: None)
    monkeypatch.setattr(grouped_deepgemm_module, "ep_build_m_indices", lambda *args, **kwargs: None)
    monkeypatch.setattr(grouped_deepgemm_module, "is_sm90_gpu", lambda: False)
    monkeypatch.setattr(grouped_deepgemm_module, "is_sm100_gpu", lambda: False)
    monkeypatch.setattr(grouped_deepgemm_module, "is_hopper", lambda: False)


@pytest.mark.parametrize("all_tokens", [32768 + 128, 32768 + 32, 256])
def test_chunked_expanded_moe_forward_humming_repacks_chunk_sf_and_passes_humming_precondition(
    monkeypatch, all_tokens
):
    """When all_tokens > 32768, Humming chunked prefill must repack chunk_sf to stride (1, align(chunk_rows, 4))."""
    _patch_chunked_moe_cpu_helpers(monkeypatch)

    hidden_size, intermediate_size, block_size_k = 64, 64, 32
    alignment = 32
    num_scale_cols = hidden_size // block_size_k

    # Column-major TMA-aligned activation scales matching DeepEP layout: shape (all_tokens, num_scale_cols),
    # stride (1, all_tokens).
    sf_storage = torch.arange(num_scale_cols * all_tokens, dtype=torch.float32).reshape(num_scale_cols, all_tokens)
    recv_x = (
        torch.zeros((all_tokens, hidden_size), dtype=torch.float8_e4m3fn),
        sf_storage.T,
    )
    assert recv_x[1].stride() == (1, all_tokens)

    gemm1_calls, gemm2_calls = [], []
    humming_gemms = (_make_fake_humming_gemm(gemm1_calls), _make_fake_humming_gemm(gemm2_calls))

    w1 = torch.zeros((1, intermediate_size * 2, hidden_size), dtype=torch.float8_e4m3fn)
    w1_scale = torch.zeros((1, intermediate_size * 2, num_scale_cols), dtype=torch.uint8)
    w2 = torch.zeros((1, hidden_size, intermediate_size), dtype=torch.float8_e4m3fn)
    w2_scale = torch.zeros((1, hidden_size, intermediate_size // block_size_k), dtype=torch.uint8)
    expert_ends = torch.tensor([all_tokens], dtype=torch.int32)

    out = grouped_deepgemm_module.chunked_expanded_moe_forward(
        num_recv_tokens_per_expert_list=[all_tokens],
        num_unaligned_recv_tokens_per_expert=torch.tensor([all_tokens], dtype=torch.int32),
        recv_x=recv_x,
        recv_topk_weights=torch.ones((all_tokens,), dtype=torch.float32),
        recv_src_metadata=torch.zeros((4, 4), dtype=torch.int32),
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        block_size_k=block_size_k,
        hidden_dtype=torch.bfloat16,
        expert_ends=expert_ends,
        humming_gemms=humming_gemms,
        expert_alignment=alignment,
    )

    assert out.shape == (4, hidden_size)
    expected_chunks = [32768, all_tokens - 32768] if all_tokens > 32768 else [all_tokens]
    assert [c["valid_rows"] for c in gemm1_calls] == expected_chunks
    assert [c["valid_rows"] for c in gemm2_calls] == expected_chunks

    offset = 0
    for chunk_rows, g1, g2 in zip(expected_chunks, gemm1_calls, gemm2_calls):
        m_pad = ((chunk_rows + 3) // 4) * 4
        # HummingExpertGemm.__call__ transposes scales via as_strided((num_scale_cols, m_pad), (m_pad, 1))
        assert g1["scales_shape"] == (num_scale_cols, m_pad)
        assert g1["scales_stride"] == (m_pad, 1)
        assert torch.equal(g1["scales_clone"][:, :chunk_rows], sf_storage[:, offset : offset + chunk_rows])
        assert g2["scales_shape"] == (intermediate_size // block_size_k, m_pad)
        assert g2["scales_stride"] == (m_pad, 1)
        offset += chunk_rows


def test_chunked_expanded_moe_forward_preserves_b128_mxfp8_and_triton1x32_scale_repack(monkeypatch):
    """Verify B128 & MXFP8 still repack chunk_sf while 1x32 Triton keeps original sliced stride."""
    _patch_chunked_moe_cpu_helpers(monkeypatch)
    all_tokens = 32768 + 128

    # 1) 1x32 Triton: should NOT repack (accepts arbitrary x_scale stride)
    triton_strides = []
    monkeypatch.setattr(
        grouped_deepgemm_module,
        "expanded_grouped_fp8_gemm",
        lambda activations, weights, out, chunk_ends, alignment: triton_strides.append(activations[1].stride()),
    )
    sf_32 = torch.ones((2, all_tokens), dtype=torch.float32).T
    grouped_deepgemm_module.chunked_expanded_moe_forward(
        num_recv_tokens_per_expert_list=[all_tokens],
        num_unaligned_recv_tokens_per_expert=torch.tensor([all_tokens], dtype=torch.int32),
        recv_x=(torch.zeros((all_tokens, 64), dtype=torch.float8_e4m3fn), sf_32),
        recv_topk_weights=torch.ones((all_tokens,), dtype=torch.float32),
        recv_src_metadata=torch.zeros((2, 4), dtype=torch.int32),
        w1=torch.zeros((1, 128, 64), dtype=torch.float8_e4m3fn),
        w1_scale=torch.zeros((1, 128, 2), dtype=torch.float32),
        w2=torch.zeros((1, 64, 64), dtype=torch.float8_e4m3fn),
        w2_scale=torch.zeros((1, 64, 2), dtype=torch.float32),
        block_size_k=32,
        hidden_dtype=torch.bfloat16,
        expert_ends=torch.tensor([all_tokens], dtype=torch.int32),
        expert_alignment=32,
    )
    # Two chunks, GEMM1 calls are index 0 and 2 (GEMM2 calls are 1 and 3)
    assert triton_strides[0] == (1, all_tokens)
    assert triton_strides[2] == (1, all_tokens)

    # 2) SM100 MXFP8 (group32 + int32 weight scale): MUST repack GEMM1 chunk_sf
    mxfp8_strides = []
    monkeypatch.setattr(
        grouped_deepgemm_module,
        "deepgemm_grouped_fp8_fp4_nt_contiguous",
        lambda x_tuple, w_tuple, out, chunk_ends, use_psum_layout=True: mxfp8_strides.append(x_tuple[1].stride()),
    )
    grouped_deepgemm_module.chunked_expanded_moe_forward(
        num_recv_tokens_per_expert_list=[all_tokens],
        num_unaligned_recv_tokens_per_expert=torch.tensor([all_tokens], dtype=torch.int32),
        recv_x=(torch.zeros((all_tokens, 64), dtype=torch.float8_e4m3fn), sf_32),
        recv_topk_weights=torch.ones((all_tokens,), dtype=torch.float32),
        recv_src_metadata=torch.zeros((2, 4), dtype=torch.int32),
        w1=torch.zeros((1, 128, 64), dtype=torch.float8_e4m3fn),
        w1_scale=torch.zeros((1, 128, 1), dtype=torch.int32),
        w2=torch.zeros((1, 64, 64), dtype=torch.float8_e4m3fn),
        w2_scale=torch.zeros((1, 64, 1), dtype=torch.int32),
        block_size_k=32,
        hidden_dtype=torch.bfloat16,
        expert_ends=torch.tensor([all_tokens], dtype=torch.int32),
        expert_alignment=128,
    )
    assert mxfp8_strides[0] == (1, 32768)
    assert mxfp8_strides[2] == (1, 128)

    # 3) FP8 B128 (block_size_k=128): MUST repack GEMM1 chunk_sf
    b128_strides = []
    monkeypatch.setattr(
        grouped_deepgemm_module,
        "deepgemm_grouped_fp8_nt_contiguous",
        lambda x_tuple, w_tuple, out, layout, **kwargs: b128_strides.append(x_tuple[1].stride()),
    )
    sf_128 = torch.ones((1, all_tokens), dtype=torch.float32).T
    grouped_deepgemm_module.chunked_expanded_moe_forward(
        num_recv_tokens_per_expert_list=[all_tokens],
        num_unaligned_recv_tokens_per_expert=torch.tensor([all_tokens], dtype=torch.int32),
        recv_x=(torch.zeros((all_tokens, 128), dtype=torch.float8_e4m3fn), sf_128),
        recv_topk_weights=torch.ones((all_tokens,), dtype=torch.float32),
        recv_src_metadata=torch.zeros((2, 4), dtype=torch.int32),
        w1=torch.zeros((1, 256, 128), dtype=torch.float8_e4m3fn),
        w1_scale=torch.zeros((1, 2, 1), dtype=torch.float32),
        w2=torch.zeros((1, 128, 128), dtype=torch.float8_e4m3fn),
        w2_scale=torch.zeros((1, 1, 1), dtype=torch.float32),
        block_size_k=128,
        hidden_dtype=torch.bfloat16,
        expert_alignment=128,
    )
    assert b128_strides[0] == (1, 32768)
    assert b128_strides[2] == (1, 128)
