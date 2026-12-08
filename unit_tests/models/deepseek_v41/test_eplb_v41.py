"""CPU-runnable unit tests for DeepSeek-V4.1 Prefill EPLB integration."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.eplb_placement import (
    build_initial_redundant_expert_ids,
    build_logical_to_physical_maps_for_layers,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    EPLBState,
    ExpertParallelState,
)
from lightllm.common.eplb_utils import extract_eplb_expert_tensors
from lightllm.common.quantization.humming import HummingFP8MoEQuantizationMethod
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.common.quantization.w8a8 import _pow2_tile_b128_
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer as dsv4_infer_module
from lightllm.models.deepseek_v4.triton_kernel import moe_topk as moe_topk_module
from lightllm.server import api_start
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.router.model_infer.mode_backend import eplb_manager as manager_module
from lightllm.server.router.model_infer.mode_backend.eplb_transfer import (
    align_target_placement,
    build_transfer_plan,
)


def _make_eplb_state(num_logical_experts=256, world_size=8, redundant=2, counter_rows=8):
    initial = build_initial_redundant_expert_ids(num_logical_experts, world_size, redundant)
    return EPLBState(
        num_redundant_experts_per_rank=redundant,
        initial_redundant_expert_ids_by_rank=initial,
        logical_to_physical_map=torch.zeros((num_logical_experts, world_size), dtype=torch.int32),
        logical_replica_count=torch.ones((num_logical_experts,), dtype=torch.int32),
        route_counter=torch.zeros((counter_rows, num_logical_experts), dtype=torch.int64),
        recording=True,
    )


@pytest.mark.parametrize("is_hash", [False, True])
@pytest.mark.parametrize("has_vision", [False, True])
@pytest.mark.parametrize("capture_enabled", [False, True])
def test_dsv4_select_experts_dispatches_to_eplb_topk_on_prefill(
    monkeypatch, is_hash, has_vision, capture_enabled
):
    seen = {}

    def fake_eplb_topk(**kwargs):
        seen.update(kwargs)
        m, k = kwargs["logits"].shape[0], kwargs["topk"]
        return (
            torch.ones((m, k), dtype=torch.float32),
            torch.full((m, k), 7, dtype=torch.long),
            torch.full((m, k), 3, dtype=torch.long) if kwargs["return_logical_ids"] else None,
        )

    monkeypatch.setattr(moe_topk_module, "deepseek_v4_eplb_topk", fake_eplb_topk)

    layer = dsv4_infer_module.DeepseekV4TransformerLayerInfer.__new__(
        dsv4_infer_module.DeepseekV4TransformerLayerInfer
    )
    layer.layer_num_ = 0
    layer.embed_dim_ = 4
    layer.is_hash = is_hash
    layer.has_vision = has_vision
    layer.vocab_size = 128
    layer.num_experts_per_tok = 6
    layer.routed_scaling_factor = 1.5
    layer.swiglu_limit = 7.0
    layer.enable_ep_moe = True
    layer.moe_shared_stream = None
    layer.alloc_tensor = torch.empty
    layer._tpsp_allgather = lambda input, infer_state: input
    layer._ffn_tp = lambda input, infer_state, layer_weight: torch.zeros_like(input)

    eplb = _make_eplb_state()
    ep_state = ExpertParallelState(num_logical_experts=256, world_size=8, eplb=eplb)
    routed_calls = []

    def fake_experts_with_topk(**kwargs):
        routed_calls.append(kwargs)
        return torch.zeros_like(kwargs["input_tensor"])

    layer_weight = SimpleNamespace(
        n_routed_experts=256,
        gate_weight_=SimpleNamespace(mm=lambda x, out: out.zero_()),
        gate_tid2eid_=SimpleNamespace(weight=torch.zeros((128, 6), dtype=torch.int64)),
        gate_bias_=SimpleNamespace(weight=torch.zeros((256,), dtype=torch.float32)),
        gate_bias_vl_=SimpleNamespace(weight=torch.ones((256,), dtype=torch.float32)),
        experts=SimpleNamespace(
            expert_parallel_state=ep_state,
            fuse_moe_impl=SimpleNamespace(supports_decode_shared_expert_overlap=False),
            experts_with_topk=fake_experts_with_topk,
        ),
    )
    valid_rows = torch.tensor([True, False, True], dtype=torch.bool)
    infer_state = SimpleNamespace(
        is_prefill=True,
        input_ids=torch.tensor([1, 200, 3], dtype=torch.int32),
        dsv4_moe_valid_rows=valid_rows,
    )
    capture_cb = Mock() if capture_enabled else None
    monkeypatch.setattr(dsv4_infer_module, "get_moe_capture_callback", lambda *_args: capture_cb)

    layer._ffn(torch.zeros((3, 4), dtype=torch.float32), infer_state, layer_weight)

    assert seen["topk"] == 6
    assert seen["routed_scaling_factor"] == 1.5
    assert seen["sample_index"] == 0
    assert eplb.recorded_sample_count == 1
    assert seen["record_load"] is True
    assert seen["return_logical_ids"] is capture_enabled
    assert seen["valid_rows"] is valid_rows
    if is_hash:
        assert seen["bias"] is None
        assert seen["hash_indices_table"] is layer_weight.gate_tid2eid_.weight
    else:
        assert seen["bias"] is layer_weight.gate_bias_.weight
        assert seen["hash_indices_table"] is None
    if has_vision:
        assert seen["bias_vl"] is layer_weight.gate_bias_vl_.weight
        assert seen["image_token_start"] == 128
        assert seen["input_tokens"] is not None
    else:
        assert seen["bias_vl"] is None
        assert seen["image_token_start"] == 0

    assert len(routed_calls) == 1
    assert torch.all(routed_calls[0]["topk_ids"] == 7)
    if capture_enabled:
        assert torch.all(routed_calls[0]["logical_topk_ids"] == 3)
    else:
        assert routed_calls[0]["logical_topk_ids"] is None


def test_dsv4_select_experts_uses_logical_route_on_decode(monkeypatch):
    called = []
    monkeypatch.setattr(
        dsv4_infer_module,
        "topk_softplus_sqrt",
        lambda **kwargs: called.append(kwargs),
    )
    monkeypatch.setattr(
        moe_topk_module,
        "deepseek_v4_eplb_topk",
        lambda **kwargs: pytest.fail("EPLB top-k must not run during decode"),
    )

    layer = dsv4_infer_module.DeepseekV4TransformerLayerInfer.__new__(
        dsv4_infer_module.DeepseekV4TransformerLayerInfer
    )
    layer.is_hash = False
    layer.has_vision = True
    layer.vocab_size = 128
    layer.num_experts_per_tok = 6
    layer.routed_scaling_factor = 1.0
    layer.enable_ep_moe = True
    layer.alloc_tensor = torch.empty

    eplb = _make_eplb_state()
    layer_weight = SimpleNamespace(
        n_routed_experts=256,
        gate_weight_=SimpleNamespace(mm=lambda x, out: out.zero_()),
        gate_bias_=SimpleNamespace(weight=torch.zeros((256,), dtype=torch.float32)),
        experts=SimpleNamespace(
            expert_parallel_state=ExpertParallelState(num_logical_experts=256, world_size=8, eplb=eplb)
        ),
    )
    valid_rows = torch.tensor([True, False], dtype=torch.bool)
    infer_state = SimpleNamespace(is_prefill=False, dsv4_moe_valid_rows=valid_rows)

    weights, indices, logical = layer._select_experts(
        torch.zeros((2, 4), dtype=torch.float32), infer_state, layer_weight, return_logical_ids=True
    )
    assert len(called) == 1
    assert called[0]["valid_rows"] is valid_rows
    assert called[0]["bias_vl"] is None
    assert logical is indices
    assert eplb.recorded_sample_count == 0


@pytest.mark.parametrize("redundant", [2, 4])
def test_pow2_tile_b128_extract_eplb_tensors_with_redundant_experts(redundant):
    num_primary = 32
    local_experts = num_primary + redundant
    hidden, inter = 256, 128

    w13 = WeightPack(
        weight=(torch.randn(local_experts, 2 * inter, hidden)).to(torch.float8_e4m3fn),
        weight_scale=torch.full((local_experts, 2 * inter, hidden // 32), 127, dtype=torch.uint8),
    )
    w2 = WeightPack(
        weight=(torch.randn(local_experts, hidden, inter)).to(torch.float8_e4m3fn),
        weight_scale=torch.full((local_experts, hidden, inter // 32), 127, dtype=torch.uint8),
    )
    w13.weight_scale = _pow2_tile_b128_(w13.weight, w13.weight_scale)
    w2.weight_scale = _pow2_tile_b128_(w2.weight, w2.weight_scale)

    extracted = extract_eplb_expert_tensors(SimpleNamespace(w13=w13, w2=w2))
    assert [name for name, _ in extracted] == [
        "w13.weight",
        "w13.weight_scale",
        "w2.weight",
        "w2.weight_scale",
    ]
    assert all(tensor.shape[0] == local_experts and tensor.is_contiguous() for _, tensor in extracted)
    assert tuple(w13.weight_scale.shape) == (local_experts, 2 * inter // 128, hidden // 128)
    assert tuple(w2.weight_scale.shape) == (local_experts, hidden // 128, inter // 128)


def test_humming_finalize_rejects_eplb(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    method = HummingFP8MoEQuantizationMethod()
    moe_weight = SimpleNamespace(
        expert_parallel_state=ExpertParallelState(
            num_logical_experts=256, world_size=8, eplb=_make_eplb_state()
        )
    )
    with pytest.raises(ValueError, match="Humming repacked experts do not support --enable_prefill_eplb"):
        method.finalize_moe_weight(moe_weight)


@pytest.mark.parametrize(
    "backend,run_mode,prefill_b128_env,should_pass",
    [
        ("deepep_v2", "prefill", None, True),
        ("deepep_v2", "normal", None, True),
        ("deepep_v2_humming", "prefill", None, False),
        ("deepep_v2_humming", "normal", None, False),
        ("deepep_v2_humming", "prefill", "1", True),
        ("deepep_v2_humming", "normal", "1", True),
        ("deepep_v2_humming", "decode", "1", False),
    ],
)
def test_api_start_eplb_backend_gating(monkeypatch, backend, run_mode, prefill_b128_env, should_pass):
    if prefill_b128_env is None:
        monkeypatch.delenv("LIGHTLLM_PREFILL_MOE_B128", raising=False)
    else:
        monkeypatch.setenv("LIGHTLLM_PREFILL_MOE_B128", prefill_b128_env)

    args = StartArgs(
        model_dir="test-model",
        run_mode=run_mode,
        enable_ep_moe=True,
        ep_moe_backend=backend,
        enable_prefill_eplb=True,
        eplb_num_redundant_experts_per_rank=4,
        eos_id=0,
        data_type="bfloat16",
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
    )
    monkeypatch.setattr(api_start, "_set_envs_and_config", lambda a: None)
    monkeypatch.setattr(api_start, "auto_set_max_req_total_len", lambda a: None)
    monkeypatch.setattr(api_start, "auto_set_fused_shared_experts", lambda a: None)
    monkeypatch.setattr(api_start, "set_unique_server_name", lambda a: None)
    monkeypatch.setattr(api_start, "auto_set_ep_moe_backend", lambda a: None)
    monkeypatch.setattr(api_start, "auto_set_page_size", lambda a: None)
    monkeypatch.setattr(api_start, "auto_set_cpu_cache_token_page_size", lambda *a: None)
    monkeypatch.setattr(api_start, "is_hybrid_att_model", lambda model_dir: False)
    monkeypatch.setattr(api_start, "get_default_disable_chunked_mm_input", lambda model_dir: False)
    monkeypatch.setattr(api_start, "auto_set_response_parsers", lambda a: None)
    monkeypatch.setattr(api_start, "auto_configure_allreduce_flags_from_args", lambda a: None)
    monkeypatch.setattr(api_start, "validate_ports", lambda ports: None)
    monkeypatch.setattr(api_start, "set_env_start_args", lambda a: None)
    monkeypatch.setattr(api_start, "get_shm_port_args", lambda create=False: None)
    monkeypatch.setattr(api_start, "send_and_receive_node_ip", lambda a: None)
    monkeypatch.setattr(api_start, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(api_start, "is_sm100_gpu", lambda: False)
    monkeypatch.setattr(api_start.process_manager, "setup_exit_controller", lambda: None)
    monkeypatch.setattr(
        api_start.process_manager,
        "start_submodule_processes",
        lambda *a, **kw: (object(), None),
    )
    monkeypatch.setattr(api_start.process_manager, "register_process_tree", lambda process: None)

    if should_pass:
        api_start._launch_subprocesses(args)
    else:
        with pytest.raises(AssertionError, match="Humming expert repacking requires immutable weights"):
            api_start._launch_subprocesses(args)


def test_eplb_manager_yoco_partial_layer_sufficiency_and_transfer_plan():
    """In V4.1 YOCO, encoder layers have heavy load while decoder layers have tiny/zero load."""
    num_layers, num_ranks, num_experts, redundant = 4, 4, 16, 2
    init_layer = build_initial_redundant_expert_ids(num_experts, num_ranks, redundant)
    current = init_layer.unsqueeze(0).expand(num_layers, -1, -1).clone()

    manager = manager_module.EPLBManager.__new__(manager_module.EPLBManager)
    manager.global_rank = 0
    manager.world_size = num_ranks
    manager.node_world_size = num_ranks
    manager.num_logical_experts = num_experts
    manager.num_redundant_experts_per_rank = redundant
    manager.current_placement = current
    manager.placement_stickiness = 0.0
    manager.rebalance_gain_threshold = 0.05

    # Layers 0, 1 (encoder): heavily skewed onto rank 0's primary experts [0..3], well above minimum (16 * 100 = 1600).
    # Layers 2, 3 (decoder): tiny/zero load (< 1600).
    global_load = torch.zeros((4, num_layers, 1, num_experts), dtype=torch.int64)
    global_load[:, 0:2, 0, :] = 100
    global_load[:, 0:2, 0, 0] = 4000
    global_load[:, 0:2, 0, 1] = 3500
    global_load[:, 2, 0, :] = 10  # total 640 < 1600
    global_load[:, 3, 0, :] = 0  # skipped decoder layer

    # Skip broadcast in single-process test by temporarily setting world_size check via monkeypatch-free rank-0 call.
    manager.evaluation_group = None
    orig_broadcast = manager_module.dist.broadcast_object_list
    manager_module.dist.broadcast_object_list = lambda obj_list, src, group: None
    try:
        result = manager._plan_and_broadcast(global_load)
    finally:
        manager_module.dist.broadcast_object_list = orig_broadcast

    assert result["kind"] == "planned"
    assert result["improved"].tolist() == [True, True, False, False]
    # Under-sampled decoder layers must stay untouched.
    torch.testing.assert_close(result["placement"][2], current[2])
    torch.testing.assert_close(result["placement"][3], current[3])
    # Encoder layers improved and canonicalized; verify transfer plan & routing maps are valid.
    for layer_idx in (0, 1):
        aligned = align_target_placement(current[layer_idx], result["placement"][layer_idx])
        torch.testing.assert_close(aligned, result["placement"][layer_idx])
        plan = build_transfer_plan(current[layer_idx], result["placement"][layer_idx], num_experts, num_ranks, num_ranks)
        assert len(plan) > 0
        for step in plan:
            assert 0 <= step.dst_slot < redundant
            assert 0 <= step.src_rank < num_ranks
            assert 0 <= step.dst_rank < num_ranks
    maps, counts = build_logical_to_physical_maps_for_layers(
        result["placement"][:2], num_experts, source_rank=0, node_world_size=num_ranks
    )
    assert maps.shape == (2, num_experts, num_ranks)
    assert counts.shape == (2, num_experts)
    assert torch.all(counts >= 1)


def test_eplb_manager_all_layers_insufficient_still_returns_insufficient():
    num_layers, num_ranks, num_experts, redundant = 2, 4, 16, 1
    manager = manager_module.EPLBManager.__new__(manager_module.EPLBManager)
    manager.global_rank = 0
    manager.world_size = 1
    manager.node_world_size = 1
    manager.num_logical_experts = num_experts
    manager.num_redundant_experts_per_rank = redundant
    manager.current_placement = torch.zeros((num_layers, 1, redundant), dtype=torch.int64)
    manager.placement_stickiness = 0.0
    manager.rebalance_gain_threshold = 0.05

    global_load = torch.ones((2, num_layers, 1, num_experts), dtype=torch.int64)
    result = manager._plan_and_broadcast(global_load)
    assert result["kind"] == "insufficient"
    assert result["minimum_layer_samples"] == 32
    assert result["minimum"] == num_experts * manager_module.EPLB_MIN_AVG_TOKENS_PER_EXPERT


def test_eplb_manager_aligns_skipped_yoco_decoder_layer_samples(monkeypatch):
    """When YOCO skips decoder layers on intermediate chunks, step() pads them with zero-load rows."""
    enc_state = _make_eplb_state(num_logical_experts=16, world_size=4, redundant=1, counter_rows=4)
    dec_state = _make_eplb_state(num_logical_experts=16, world_size=4, redundant=1, counter_rows=4)

    manager = manager_module.EPLBManager.__new__(manager_module.EPLBManager)
    manager._eplb_states = [enc_state, dec_state]
    manager.in_flight = False
    manager.evaluation_in_flight = False
    manager.prefill_steps = 0
    manager.step_interval = 4
    manager.sampling_interval = 4
    manager._continuous_collection_start_step = None
    manager._continuous_collection_end_step = 4
    manager._steady_collection_end_step = None
    manager.evaluation_group = object()
    started = []
    manager._start_evaluation = lambda: started.append(manager.prefill_steps)

    # Pre-fill decoder counter with stale values to verify wrap-around zeroing works if ever wrapped.
    # Steps 0, 1, 2: intermediate chunks (only encoder runs; decoder skipped).
    for step_idx in range(3):
        idx = enc_state.next_sample_index()
        enc_state.route_counter[idx].fill_(10 + step_idx)
        manager.step()
        assert enc_state.recorded_sample_count == step_idx + 1
        assert dec_state.recorded_sample_count == step_idx + 1
        assert dec_state.route_counter[idx].sum().item() == 0

    # Step 3: final chunk (both encoder and decoder run).
    enc_idx = enc_state.next_sample_index()
    dec_idx = dec_state.next_sample_index()
    assert enc_idx == dec_idx == 3
    enc_state.route_counter[enc_idx].fill_(20)
    dec_state.route_counter[dec_idx].fill_(5)
    manager.step()
    assert started == [4]

    monkeypatch.setattr(manager_module.dist, "all_reduce", lambda tensor, op, group: None)
    collected = manager._collect_local_samples()
    assert collected.shape == (4, 2, 16)
    assert collected[:, 0, 0].tolist() == [10, 11, 12, 20]
    assert collected[:, 1, 0].tolist() == [0, 0, 0, 5]


@pytest.mark.parametrize("num_experts,redundant", [(256, 2), (256, 4), (384, 2), (384, 4)])
def test_fused_moe_weight_partition_and_hf_keys_with_redundant_experts(monkeypatch, num_experts, redundant):
    from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import FusedMoeWeight
    from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe import fused_moe_weight as fmw_module

    args = SimpleNamespace(
        enable_ep_moe=True,
        enable_prefill_eplb=True,
        eplb_num_redundant_experts_per_rank=redundant,
        ep_moe_backend="deepep_v2",
    )
    monkeypatch.setattr(fmw_module, "get_env_start_args", lambda: args)
    monkeypatch.setattr(fmw_module, "get_global_rank", lambda: 3)
    monkeypatch.setattr(fmw_module, "get_global_world_size", lambda: 8)
    monkeypatch.setattr(fmw_module, "get_node_world_size", lambda: 8)
    monkeypatch.setattr(fmw_module, "get_prefill_eplb_step_interval", lambda: 10)
    monkeypatch.setattr(fmw_module, "get_row_slice_mixin", lambda *a, **kw: None)
    monkeypatch.setattr(fmw_module, "get_col_slice_mixin", lambda *a, **kw: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: self)
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}),
    )

    weight = FusedMoeWeight.__new__(FusedMoeWeight)
    weight.layer_num_ = 0
    weight.global_rank_ = 3
    weight.global_world_size = 8
    weight.enable_ep_moe = True
    weight.n_routed_experts = num_experts
    weight.num_fused_shared_experts = 0
    weight.moe_intermediate_size = 3584
    weight.quant_method = SimpleNamespace(method_name="fp8w8a8-b128-deepgemm")

    weight._init_expert_parallel_state()
    weight._init_weight_partition()

    primary = num_experts // 8
    assert weight.expert_parallel_state.num_primary_experts_per_rank == primary
    assert weight.expert_parallel_state.num_total_physical_experts == num_experts + 8 * redundant
    assert weight.local_n_routed_experts == primary + redundant
    assert len(weight.expert_idx_to_local_idx) == primary
    assert len(weight._initial_redundant_expert_idx_to_local_idx) == redundant
    hf_ids = weight.get_hf_expert_ids()
    assert len(hf_ids) == primary + redundant
    assert set(range(3 * primary, 4 * primary)).issubset(hf_ids)
    assert set(range(4 * primary, 4 * primary + redundant)).issubset(hf_ids)
    assert weight.expert_parallel_state.eplb.route_counter.shape == (20, num_experts)


def test_dsv4_memory_manager_forwards_memory_reservations(monkeypatch):
    from lightllm.common.attention_state.manager import AttentionStateManager

    seen = {}
    manager = AttentionStateManager.__new__(AttentionStateManager)
    manager._state_registration_finished = True
    manager.get_full_attention_states = lambda: [object()]
    manager.get_full_att_token_bytes = lambda: 1024
    manager.allocate_storage = lambda **kwargs: seen.update(kwargs)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (1024 * 1024, 1024 * 1024))
    monkeypatch.setattr("lightllm.common.attention_state.manager.get_current_device_id", lambda: 0)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    args = SimpleNamespace(run_mode="normal", page_size=16, linear_att_hash_page_size=16, linear_att_page_block_num=1, linear_att_cache_size=0)
    manager.initialize_storage(args, token_capacity=None, mem_fraction=1.0, extra_reserved_bytes=256 * 1024)
    # (1 MiB - 256 KiB) = 768 KiB; 1 page = 16 * 1024 = 16 KiB -> 48 pages - 1 HOLD = 47 pages = 752 tokens.
    assert seen["token_capacity"] == 47 * 16

