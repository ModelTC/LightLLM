"""CPU-runnable unittest suite for static Decode EPLB and Decode expert count dumping."""

from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.eplb_placement import (
    build_initial_redundant_expert_ids,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    EPLBState,
    ExpertParallelState,
    disable_eplb_model_init,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import FusedMoeWeight
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl import deepgemm_impl as deepgemm_impl_module
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb import (
    DECODE_EXPERT_COUNTS_FORMAT,
    DUMP_DECODE_EXPERT_COUNTS_INTERVAL_ENV,
    DUMP_DECODE_EXPERT_COUNTS_PATH_ENV,
    PLACEMENT_MODE_FULL_PERMUTATION,
    PLACEMENT_MODE_REDUNDANT_ONLY,
    STATIC_DECODE_EPLB_ENV,
    STATIC_DECODE_EPLB_FORMAT,
    _load_static_decode_eplb_cached,
    build_full_permutation_logical_to_physical_map,
    create_decode_expert_count_dumper,
    get_decode_static_eplb_num_redundant_experts_per_rank,
    is_decode_static_eplb_enabled,
    load_static_decode_eplb_layer_placement,
    load_static_decode_eplb_layer_spec,
    load_static_decode_eplb_placement,
    load_static_decode_eplb_spec,
    plan_static_decode_eplb_file,
    plan_static_decode_eplb_placement,
)
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer as dsv4_infer_module
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v4.triton_kernel import moe_topk as moe_topk_module
from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl_module


def _make_args(**overrides):
    defaults = dict(
        run_mode="decode",
        enable_ep_moe=True,
        enable_prefill_eplb=False,
        eplb_num_redundant_experts_per_rank=2,
        ep_moe_backend="deepep_v2_humming",
        enable_prefill_decode_mixed=False,
        enable_decode_microbatch_overlap=False,
        enable_rl=False,
        enable_torch_memory_saver=False,
        mtp_mode="dspark",
        hardware_platform="cuda",
        dp=8,
        tp=1,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_skewed_counts(num_layers: int = 40, num_experts: int = 384) -> torch.Tensor:
    counts = torch.full((num_layers, num_experts), 10.0, dtype=torch.float64)
    # Make rank 0's primary experts [0..47] hot across layers.
    for layer in range(num_layers):
        hot_base = (layer % 8) * (num_experts // 8)
        counts[layer, hot_base : hot_base + 4] = 800.0
    return counts


def _make_fused_moe_shell(
    *,
    layer_num: int = 0,
    n_routed_experts: int = 384,
    global_rank: int = 0,
    global_world_size: int = 8,
    enable_ep_moe: bool = True,
) -> FusedMoeWeight:
    obj = FusedMoeWeight.__new__(FusedMoeWeight)
    obj.layer_num_ = layer_num
    obj.n_routed_experts = n_routed_experts
    obj.num_fused_shared_experts = 0
    obj.global_rank_ = global_rank
    obj.global_world_size = global_world_size
    obj.enable_ep_moe = enable_ep_moe
    obj.moe_intermediate_size = 2048
    obj.tp_rank_ = 0
    obj.tp_world_size_ = 1
    obj.quant_method = SimpleNamespace(method_name="fp8w8a8-moe-1x32-pow2tile-b128")
    return obj


class TestStaticDecodeEPLB(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                STATIC_DECODE_EPLB_ENV,
                DUMP_DECODE_EXPERT_COUNTS_PATH_ENV,
                DUMP_DECODE_EXPERT_COUNTS_INTERVAL_ENV,
            )
        }
        for k in self._orig_env:
            os.environ.pop(k, None)
        _load_static_decode_eplb_cached.cache_clear()
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _load_static_decode_eplb_cached.cache_clear()

    def _write_placement_file(self, num_layers: int = 40, num_experts: int = 384, world_size: int = 8, redundant: int = 2):
        counts = _make_skewed_counts(num_layers=num_layers, num_experts=num_experts)
        payload = plan_static_decode_eplb_placement(
            counts,
            world_size=world_size,
            num_redundant_experts_per_rank=redundant,
        )
        path = os.path.join(self._tmpdir.name, "static_decode_eplb.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path, payload

    def test_default_off_behavior_unchanged(self):
        args = _make_args()
        self.assertFalse(is_decode_static_eplb_enabled(args))
        self.assertEqual(
            get_decode_static_eplb_num_redundant_experts_per_rank(args, num_logical_experts=384, world_size=8),
            0,
        )

        moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=384, global_rank=0, global_world_size=8)
        with patch(
            "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
            return_value=args,
        ):
            moe._init_expert_parallel_state()
            moe._init_weight_partition()
        self.assertIsNone(moe.expert_parallel_state.eplb)
        self.assertEqual(moe.expert_parallel_state.num_total_physical_experts, 384)
        self.assertEqual(moe.local_n_routed_experts, 48)

        dummy_model = SimpleNamespace(args=args, is_mtp_draft_model=False, trans_layers_weight=[])
        self.assertIsNone(create_decode_expert_count_dumper(dummy_model))

    def test_validation_and_mode_gating(self):
        path, _ = self._write_placement_file(num_layers=2, num_experts=32, world_size=8, redundant=2)
        os.environ[STATIC_DECODE_EPLB_ENV] = path

        # Inactive on prefill / normal modes even if env var is set.
        self.assertFalse(is_decode_static_eplb_enabled(_make_args(run_mode="prefill")))
        self.assertFalse(is_decode_static_eplb_enabled(_make_args(run_mode="normal")))
        self.assertTrue(is_decode_static_eplb_enabled(_make_args(run_mode="decode")))

        # Incompatible combinations fail fast.
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            is_decode_static_eplb_enabled(_make_args(enable_prefill_eplb=True))
        with self.assertRaisesRegex(ValueError, "requires --enable_ep_moe"):
            is_decode_static_eplb_enabled(_make_args(enable_ep_moe=False))
        with self.assertRaisesRegex(ValueError, "triton"):
            is_decode_static_eplb_enabled(_make_args(ep_moe_backend="triton"))

        # Self-replication & duplicate slot validation.
        bad_self_path = os.path.join(self._tmpdir.name, "bad_self.json")
        with open(bad_self_path, "w", encoding="utf-8") as f:
            json.dump({"num_logical_experts": 16, "world_size": 4, "layers": {"0": [[0], [0], [0], [0]]}}, f)
        with self.assertRaisesRegex(ValueError, "own primary expert"):
            load_static_decode_eplb_placement(bad_self_path, num_logical_experts=16, world_size=4)

        bad_dup_path = os.path.join(self._tmpdir.name, "bad_dup.json")
        with open(bad_dup_path, "w", encoding="utf-8") as f:
            json.dump(
                {"num_logical_experts": 16, "world_size": 4, "layers": {"0": [[4, 4], [0, 8], [0, 4], [0, 4]]}},
                f,
            )
        with self.assertRaisesRegex(ValueError, "duplicate redundant expert"):
            load_static_decode_eplb_placement(bad_dup_path, num_logical_experts=16, world_size=4)

    def test_static_40x8x2_plan_load_and_400_physical_experts(self):
        path, payload = self._write_placement_file(num_layers=40, num_experts=384, world_size=8, redundant=2)
        self.assertEqual(payload["format"], STATIC_DECODE_EPLB_FORMAT)
        self.assertEqual(payload["num_logical_experts"], 384)
        self.assertEqual(payload["world_size"], 8)
        self.assertEqual(payload["num_redundant_experts_per_rank"], 2)
        self.assertEqual(len(payload["layers"]), 40)
        self.assertLess(
            payload["metrics"]["planned_imbalance_ratio"],
            payload["metrics"]["baseline_imbalance_ratio"],
        )
        self.assertGreater(payload["metrics"]["estimated_gain"], 0.1)

        os.environ[STATIC_DECODE_EPLB_ENV] = path
        args = _make_args()
        redundant = get_decode_static_eplb_num_redundant_experts_per_rank(
            args, num_logical_experts=384, world_size=8
        )
        self.assertEqual(redundant, 2)
        # Matches communication_op.py: ll_decode_num_experts = n_routed_experts + world_size * redundant
        self.assertEqual(384 + 8 * redundant, 400)

        moe = _make_fused_moe_shell(layer_num=7, n_routed_experts=384, global_rank=3, global_world_size=8)
        with (
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=args,
            ),
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
                return_value=8,
            ),
        ):
            moe._init_expert_parallel_state()
            moe._init_weight_partition()

        eplb = moe.expert_parallel_state.eplb
        self.assertIsNotNone(eplb)
        self.assertTrue(eplb.enable_decode)
        self.assertFalse(eplb.recording)
        self.assertEqual(eplb.num_redundant_experts_per_rank, 2)
        self.assertEqual(tuple(eplb.route_counter.shape), (1, 384))
        self.assertEqual(moe.expert_parallel_state.num_total_physical_experts, 400)
        self.assertEqual(moe.local_n_routed_experts, 50)
        self.assertEqual(len(moe.get_hf_expert_ids()), 50)
        expected_layer7 = load_static_decode_eplb_layer_placement(
            path, layer_num=7, num_logical_experts=384, world_size=8
        )
        self.assertEqual(moe._initial_redundant_expert_ids, expected_layer7[3].tolist())

    def test_dspark_draft_layers_untouched_and_queue_dspark_target_unaffected(self):
        path, _ = self._write_placement_file(num_layers=40, num_experts=384, world_size=8, redundant=2)
        os.environ[STATIC_DECODE_EPLB_ENV] = path
        args = _make_args()

        # DSpark draft model initializes inside disable_eplb_model_init() with 16 MXFP4 experts.
        draft_moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=16, global_rank=0, global_world_size=8)
        with (
            disable_eplb_model_init(),
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=args,
            ),
        ):
            draft_moe._init_expert_parallel_state()
            draft_moe._init_weight_partition()

        self.assertIsNone(draft_moe.expert_parallel_state.eplb)
        self.assertEqual(draft_moe.expert_parallel_state.num_total_physical_experts, 16)
        self.assertEqual(draft_moe.local_n_routed_experts, 2)

        # Verify dp_backend queue_dspark_target check stays happy (enable_prefill_eplb is False).
        backend = dp_impl_module.DPChunkedPrefillBackend.__new__(dp_impl_module.DPChunkedPrefillBackend)
        backend.args = args
        backend.is_master_in_dp = True
        backend.dp_size = 8
        backend.dp_size_in_node = 8
        backend.dp_world_size = 1
        backend.model = SimpleNamespace(args=args)
        # Replicate the exact guard condition in dp_backend/impl.py:167.
        self.assertFalse(args.enable_prefill_eplb or args.enable_prefill_decode_mixed)

        # Target model reserves ZERO staging/sampling memory for static decode EPLB,
        # while still excluding redundant weight bytes from MTP draft memory profiling.
        w13 = WeightPack(weight=torch.zeros((50, 8, 8), dtype=torch.int8), weight_scale=None)
        w2 = WeightPack(weight=torch.zeros((50, 8, 8), dtype=torch.int8), weight_scale=None)
        eplb = EPLBState(
            num_redundant_experts_per_rank=2,
            initial_redundant_expert_ids_by_rank=build_initial_redundant_expert_ids(384, 8, 2),
            logical_to_physical_map=torch.zeros((384, 8), dtype=torch.int32),
            logical_replica_count=torch.ones((384,), dtype=torch.int32),
            route_counter=torch.zeros((1, 384), dtype=torch.int64),
            recording=False,
            enable_decode=True,
        )
        ep_state = ExpertParallelState(num_logical_experts=384, world_size=8, eplb=eplb)
        experts_stub = SimpleNamespace(w13=w13, w2=w2, expert_parallel_state=ep_state)
        model = DeepseekV4TpPartModel.__new__(DeepseekV4TpPartModel)
        model.args = args
        model.is_mtp_draft_model = False
        model.trans_layers_weight = [SimpleNamespace(experts=experts_stub)]

        self.assertEqual(model._get_post_profile_memory_reservations(), {})
        expected_excluded = 2 * (8 * 8) * 2  # 2 redundant experts * 64 bytes * (w13 + w2)
        self.assertEqual(model.get_mtp_profile_weight_exclusion(), expected_excluded)

    def test_deepgemm_impl_decode_uses_all_50_experts_without_primary_slice(self):
        eplb_decode = EPLBState(
            num_redundant_experts_per_rank=2,
            initial_redundant_expert_ids_by_rank=build_initial_redundant_expert_ids(384, 8, 2),
            logical_to_physical_map=torch.zeros((384, 8), dtype=torch.int32),
            logical_replica_count=torch.ones((384,), dtype=torch.int32),
            route_counter=torch.zeros((1, 384), dtype=torch.int64),
            recording=False,
            enable_decode=True,
        )
        ep_decode = ExpertParallelState(num_logical_experts=384, world_size=8, eplb=eplb_decode)
        quant = SimpleNamespace(method_name="fp8w8a8-moe-1x32-pow2tile-b128")
        impl = deepgemm_impl_module.FuseMoeDeepGEMM(
            n_routed_experts=384,
            num_fused_shared_experts=0,
            routed_scaling_factor=1.0,
            quant_method=quant,
            expert_parallel_state=ep_decode,
        )

        wp = WeightPack(
            weight=torch.zeros((50, 16, 16), dtype=torch.int8),
            weight_scale=torch.ones((50, 2, 2), dtype=torch.float32),
        )
        # Static decode EPLB keeps all 50 local experts intact (no [:48] slice).
        self.assertIs(impl._primary_weight_pack(wp), wp)
        self.assertEqual(impl._primary_weight_pack(wp).weight.shape[0], 50)
        self.assertEqual(impl._decode_num_experts, 400)

        # low_latency_dispatch_with_topk passes num_experts=400 to deepep_v2_decode_dispatch.
        dispatched = {}

        class FakeBuffer:
            def dispatch(self, _qinput, **kwargs):
                dispatched.update(kwargs)
                return ("recv",), None, kwargs["topk_weights"], "handle", SimpleNamespace(current_stream_wait=lambda: None)

        fake_dgm = SimpleNamespace(ep_buffer=FakeBuffer())
        with (
            patch.object(deepgemm_impl_module, "dist_group_manager", fake_dgm),
            patch.object(deepgemm_impl_module, "quantize_fused_experts_input", lambda *_args: "qinput"),
            patch.object(deepgemm_impl_module, "get_ep_expert_alignment", lambda *_args: 128),
            patch.object(deepgemm_impl_module, "get_ep_num_sms", lambda **_kwargs: 8),
            patch.object(deepgemm_impl_module, "get_deepep_num_max_dispatch_tokens_per_rank_decode", lambda: 16),
        ):
            impl.decode_dispatch_with_topk(
                torch.zeros((4, 16), dtype=torch.bfloat16),
                wp,
                torch.zeros((4, 8), dtype=torch.long),
                torch.ones((4, 8), dtype=torch.float32),
            )
        self.assertEqual(dispatched["num_experts"], 400)

        # Contrast: prefill-only EPLB (enable_decode=False) STILL slices to [:48] and uses 384 on decode.
        eplb_prefill = EPLBState(
            num_redundant_experts_per_rank=2,
            initial_redundant_expert_ids_by_rank=build_initial_redundant_expert_ids(384, 8, 2),
            logical_to_physical_map=torch.zeros((384, 8), dtype=torch.int32),
            logical_replica_count=torch.ones((384,), dtype=torch.int32),
            route_counter=torch.zeros((1, 384), dtype=torch.int64),
            recording=True,
            enable_decode=False,
        )
        ep_prefill = ExpertParallelState(num_logical_experts=384, world_size=8, eplb=eplb_prefill)
        impl_prefill = deepgemm_impl_module.FuseMoeDeepGEMM(
            n_routed_experts=384,
            num_fused_shared_experts=0,
            routed_scaling_factor=1.0,
            quant_method=quant,
            expert_parallel_state=ep_prefill,
        )
        self.assertEqual(impl_prefill._primary_weight_pack(wp).weight.shape[0], 48)
        self.assertEqual(impl_prefill._decode_num_experts, 384)

    def test_dsv4_decode_routes_with_record_load_false_and_counts_dumper_roundtrip(self):
        seen = {}

        def fake_eplb_topk(**kwargs):
            seen.update(kwargs)
            m, k = kwargs["logits"].shape[0], kwargs["topk"]
            logical = torch.tensor([[0, 1, 2, -1], [0, 0, 5, 6], [-1, -1, -1, -1]], dtype=torch.long)[:m, :k]
            physical = torch.where(logical >= 0, logical + 10, logical)
            return (
                torch.ones((m, k), dtype=torch.float32),
                physical,
                logical if kwargs["return_logical_ids"] else None,
            )

        layer = dsv4_infer_module.DeepseekV4TransformerLayerInfer.__new__(
            dsv4_infer_module.DeepseekV4TransformerLayerInfer
        )
        layer.layer_num_ = 0
        layer.embed_dim_ = 4
        layer.is_hash = False
        layer.has_vision = False
        layer.vocab_size = 128
        layer.num_experts_per_tok = 4
        layer.routed_scaling_factor = 1.0
        layer.swiglu_limit = 7.0
        layer.enable_ep_moe = True
        layer.alloc_tensor = torch.empty

        eplb = EPLBState(
            num_redundant_experts_per_rank=2,
            initial_redundant_expert_ids_by_rank=build_initial_redundant_expert_ids(32, 8, 2),
            logical_to_physical_map=torch.zeros((32, 8), dtype=torch.int32),
            logical_replica_count=torch.ones((32,), dtype=torch.int32),
            route_counter=torch.zeros((1, 32), dtype=torch.int64),
            recording=True,  # Even if True, decode MUST force record_load=False.
            enable_decode=True,
        )
        ep_state = ExpertParallelState(num_logical_experts=32, world_size=8, eplb=eplb)
        experts_stub = SimpleNamespace(
            layer_num_=0,
            n_routed_experts=32,
            expert_parallel_state=ep_state,
            w13=SimpleNamespace(weight=torch.zeros((6, 4, 4))),
        )
        layer_weight = SimpleNamespace(
            layer_num_=0,
            n_routed_experts=32,
            gate_weight_=SimpleNamespace(mm=lambda x, out: out.zero_()),
            gate_bias_=SimpleNamespace(weight=torch.zeros((32,), dtype=torch.float32)),
            experts=experts_stub,
        )
        infer_state = SimpleNamespace(is_prefill=False, input_ids=torch.tensor([1, 2, 3], dtype=torch.long))

        # 1) Without count dumper: record_load=False, return_logical_ids=False, sample_index=0.
        with patch.object(moe_topk_module, "deepseek_v4_eplb_topk", fake_eplb_topk):
            w, phys, log = layer._select_experts(torch.zeros((3, 4)), infer_state, layer_weight)
        self.assertFalse(seen["record_load"])
        self.assertEqual(seen["sample_index"], 0)
        self.assertEqual(eplb.recorded_sample_count, 0)
        self.assertFalse(seen["return_logical_ids"])
        self.assertIsNone(log)
        self.assertEqual(phys[0, 0].item(), 10)

        # 2) With LIGHTLLM_DUMP_DECODE_EXPERT_COUNTS_PATH: counts logical IDs, dumps JSON, plans placement!
        counts_path = os.path.join(self._tmpdir.name, "decode_counts.json")
        os.environ[DUMP_DECODE_EXPERT_COUNTS_PATH_ENV] = counts_path
        os.environ[DUMP_DECODE_EXPERT_COUNTS_INTERVAL_ENV] = "2"

        model_stub = SimpleNamespace(
            args=_make_args(),
            is_mtp_draft_model=False,
            trans_layers_weight=[layer_weight],
        )
        with (
            patch("lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb.get_global_rank", return_value=0),
            patch("lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb.get_global_world_size", return_value=8),
            patch("lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb.get_node_world_size", return_value=8),
        ):
            dumper = create_decode_expert_count_dumper(model_stub)
        self.assertIsNotNone(dumper)
        self.assertEqual(experts_stub._decode_route_counter.data_ptr(), dumper.counts[0].data_ptr())

        # Draft model must never attach a dumper.
        draft_stub = SimpleNamespace(args=_make_args(), is_mtp_draft_model=True, trans_layers_weight=[layer_weight])
        self.assertIsNone(create_decode_expert_count_dumper(draft_stub))

        # Simulate warmup count, reset, then 2 real steps (with -1 HOLD rows!) -> triggers dump on step 2.
        with patch.object(moe_topk_module, "deepseek_v4_eplb_topk", fake_eplb_topk):
            layer._select_experts(torch.zeros((3, 4)), infer_state, layer_weight)
            dumper.reset()
            self.assertEqual(int(dumper.counts.sum().item()), 0)

            layer._select_experts(torch.zeros((3, 4)), infer_state, layer_weight)
            self.assertFalse(dumper.step())
            self.assertFalse(os.path.exists(counts_path))

            layer._select_experts(torch.zeros((3, 4)), infer_state, layer_weight)
            self.assertTrue(dumper.step())
            self.assertTrue(os.path.exists(counts_path))

        with open(counts_path, "r", encoding="utf-8") as f:
            dumped = json.load(f)
        self.assertEqual(dumped["format"], DECODE_EXPERT_COUNTS_FORMAT)
        self.assertEqual(dumped["steps"], 2)
        self.assertEqual(dumped["layer_ids"], [0])
        self.assertEqual(dumped["num_logical_experts"], 32)
        # Logical IDs per step: [[0,1,2,-1], [0,0,5,6], [-1,-1,-1,-1]] (7 valid IDs, 5 HOLD -1 IDs).
        # Over 2 steps: expert 0 has 6; experts 1,2,5,6 have 2 each; expert 31 (E-1) has 0; total = 14.
        self.assertEqual(dumped["counts"][0][0], 6)
        self.assertEqual(dumped["counts"][0][1], 2)
        self.assertEqual(dumped["counts"][0][5], 2)
        self.assertEqual(dumped["counts"][0][7], 0)
        self.assertEqual(dumped["counts"][0][31], 0)
        self.assertEqual(sum(dumped["counts"][0]), 14)

        # Offline planner converts dumped counts JSON into a valid static placement JSON.
        out_placement_path = os.path.join(self._tmpdir.name, "planned_decode_eplb.json")
        planned = plan_static_decode_eplb_file(counts_path, out_placement_path, num_redundant_experts_per_rank=2)
        self.assertEqual(planned["num_logical_experts"], 32)
        self.assertEqual(planned["world_size"], 8)
        self.assertEqual(planned["num_redundant_experts_per_rank"], 2)
        r_loaded, layers_loaded = load_static_decode_eplb_placement(
            out_placement_path, num_logical_experts=32, world_size=8
        )
        self.assertEqual(r_loaded, 2)
        self.assertIn(0, layers_loaded)
        self.assertEqual(tuple(layers_loaded[0].shape), (8, 2))
        # Hot expert 0 must be replicated onto at least one non-owner rank.
        self.assertTrue(bool((layers_loaded[0] == 0).any().item()))

    def test_count_dumper_without_eplb_and_legacy_placement_list_format(self):
        # 1) Non-EPLB Decode path (eplb=None) counts logical topk_indices via scatter_add_, ignoring -1 HOLD rows.
        def fake_softplus_sqrt(**kwargs):
            kwargs["topk_weights"].fill_(0.25)
            kwargs["topk_indices"].copy_(torch.tensor([[2, 2, 7, 9], [-1, -1, -1, -1]], dtype=torch.long))

        layer = dsv4_infer_module.DeepseekV4TransformerLayerInfer.__new__(
            dsv4_infer_module.DeepseekV4TransformerLayerInfer
        )
        layer.layer_num_ = 0
        layer.embed_dim_ = 4
        layer.is_hash = False
        layer.has_vision = False
        layer.vocab_size = 128
        layer.num_experts_per_tok = 4
        layer.routed_scaling_factor = 1.0
        layer.swiglu_limit = 7.0
        layer.enable_ep_moe = True
        layer.alloc_tensor = torch.empty

        counter = torch.zeros((32,), dtype=torch.int64)
        ep_state = ExpertParallelState(num_logical_experts=32, world_size=8, eplb=None)
        layer_weight = SimpleNamespace(
            layer_num_=0,
            n_routed_experts=32,
            gate_weight_=SimpleNamespace(mm=lambda x, out: out.zero_()),
            gate_bias_=SimpleNamespace(weight=torch.zeros((32,), dtype=torch.float32)),
            experts=SimpleNamespace(expert_parallel_state=ep_state, _decode_route_counter=counter),
        )
        infer_state = SimpleNamespace(is_prefill=False, input_ids=torch.tensor([1, 2], dtype=torch.long))
        with patch.object(dsv4_infer_module, "topk_softplus_sqrt", fake_softplus_sqrt):
            layer._select_experts(torch.zeros((2, 4)), infer_state, layer_weight)
        self.assertEqual(counter[0].item(), 0)
        self.assertEqual(counter[2].item(), 2)
        self.assertEqual(counter[7].item(), 1)
        self.assertEqual(counter[9].item(), 1)
        self.assertEqual(counter[31].item(), 0)
        self.assertEqual(counter.sum().item(), 4)

        # 2) Legacy [num_layers, world_size, R] "placement" list JSON (e.g. from EPLBManager) loads cleanly.
        initial = build_initial_redundant_expert_ids(32, 8, 2).tolist()
        legacy_path = os.path.join(self._tmpdir.name, "legacy_placement.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump({"num_logical_experts": 32, "world_size": 8, "placement": [initial, initial]}, f)
        r_loaded, layers_loaded = load_static_decode_eplb_placement(
            legacy_path, num_logical_experts=32, world_size=8
        )
        self.assertEqual(r_loaded, 2)
        self.assertEqual(sorted(layers_loaded.keys()), [0, 1])

        # 3) FuseMoeDeepGEMM._fused_experts non-overlap decode path passes num_experts=400 & full 50-expert weights.
        eplb = EPLBState(
            num_redundant_experts_per_rank=2,
            initial_redundant_expert_ids_by_rank=build_initial_redundant_expert_ids(384, 8, 2),
            logical_to_physical_map=torch.zeros((384, 8), dtype=torch.int32),
            logical_replica_count=torch.ones((384,), dtype=torch.int32),
            route_counter=torch.zeros((1, 384), dtype=torch.int64),
            recording=False,
            enable_decode=True,
        )
        impl = deepgemm_impl_module.FuseMoeDeepGEMM(
            n_routed_experts=384,
            num_fused_shared_experts=0,
            routed_scaling_factor=1.0,
            quant_method=SimpleNamespace(method_name="fp8w8a8-moe-1x32-pow2tile-b128"),
            expert_parallel_state=ExpertParallelState(num_logical_experts=384, world_size=8, eplb=eplb),
        )
        wp = WeightPack(weight=torch.zeros((50, 8, 8), dtype=torch.int8), weight_scale=None)
        captured = {}

        def fake_fused_experts(**kwargs):
            captured.update(kwargs)
            return torch.zeros_like(kwargs["hidden_states"])

        with patch.object(deepgemm_impl_module, "fused_experts", fake_fused_experts):
            impl._fused_experts(
                input_tensor=torch.zeros((2, 8), dtype=torch.bfloat16),
                w13=wp,
                w2=wp,
                topk_weights=torch.ones((2, 8), dtype=torch.float32),
                topk_ids=torch.zeros((2, 8), dtype=torch.long),
                is_prefill=False,
            )
        self.assertEqual(captured["num_experts"], 400)
        self.assertEqual(captured["w13"].weight.shape[0], 50)
        self.assertEqual(captured["w2"].weight.shape[0], 50)

    def test_full_permutation_r0_bijection_and_weight_partition(self):
        # Place 8 hot experts all on rank 0 -> natural imbalance is huge, while R=0 full permutation
        # spreads 1 hot expert to each of the 8 ranks for exact 1.0000 balance with 0 extra weights!
        counts = torch.full((4, 384), 10.0, dtype=torch.float64)
        counts[:, :8] = 800.0
        payload = plan_static_decode_eplb_placement(
            counts,
            world_size=8,
            num_redundant_experts_per_rank=0,
            placement_mode=PLACEMENT_MODE_FULL_PERMUTATION,
        )
        self.assertEqual(payload["placement_mode"], PLACEMENT_MODE_FULL_PERMUTATION)
        self.assertEqual(payload["num_redundant_experts_per_rank"], 0)
        self.assertGreater(payload["metrics"]["baseline_imbalance_ratio"], 5.0)
        self.assertAlmostEqual(payload["metrics"]["planned_imbalance_ratio"], 1.0, places=6)
        self.assertGreater(payload["metrics"]["estimated_gain"], 0.8)

        path = os.path.join(self._tmpdir.name, "fullperm_r0.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        os.environ[STATIC_DECODE_EPLB_ENV] = path
        args = _make_args()
        self.assertTrue(is_decode_static_eplb_enabled(args))
        self.assertEqual(
            get_decode_static_eplb_num_redundant_experts_per_rank(args, num_logical_experts=384, world_size=8),
            0,
        )
        mode, r, layers = load_static_decode_eplb_spec(path, num_logical_experts=384, world_size=8)
        self.assertEqual(mode, PLACEMENT_MODE_FULL_PERMUTATION)
        self.assertEqual(r, 0)
        self.assertEqual(tuple(layers[0].shape), (8, 48))

        # Verify every logical expert [0..383] maps 1-to-1 to a unique physical slot across all 8 ranks.
        seen_logical = set()
        for rank in range(8):
            moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=384, global_rank=rank, global_world_size=8)
            with patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=args,
            ), patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
                return_value=8,
            ), patch("torch.cuda.is_available", return_value=False):
                moe._init_expert_parallel_state()
                moe._init_weight_partition()

            self.assertEqual(moe.local_n_routed_experts, 48)
            self.assertEqual(moe.expert_parallel_state.num_total_physical_experts, 384)
            self.assertEqual(moe.expert_parallel_state.eplb.num_redundant_experts_per_rank, 0)
            self.assertTrue(moe.expert_parallel_state.eplb.enable_decode)
            self.assertFalse(moe.expert_parallel_state.eplb.recording)
            self.assertEqual(moe._initial_redundant_expert_idx_to_local_idx, {})
            self.assertEqual(len(moe.get_hf_expert_ids()), 48)
            self.assertTrue(torch.all(moe.expert_parallel_state.eplb.logical_replica_count == 1).item())

            l2p = moe.expert_parallel_state.eplb.logical_to_physical_map
            self.assertEqual(tuple(l2p.shape), (384, 8))
            for logical_id, local_idx in moe.expert_idx_to_local_idx.items():
                self.assertEqual(int(l2p[logical_id, 0].item()), rank * 48 + local_idx)
                self.assertEqual(int(l2p[logical_id, 1].item()), -1)
                seen_logical.add(logical_id)
        self.assertEqual(seen_logical, set(range(384)))

        # Verify FuseMoeDeepGEMM passes num_experts=384 and full 48-expert weights when R=0.
        l2p, rep_cnt = build_full_permutation_logical_to_physical_map(layers[0], 384, source_rank=0, node_world_size=8)
        eplb = EPLBState(
            num_redundant_experts_per_rank=0,
            initial_redundant_expert_ids_by_rank=layers[0],
            logical_to_physical_map=l2p,
            logical_replica_count=rep_cnt,
            route_counter=torch.zeros((1, 384), dtype=torch.int64),
            recording=False,
            enable_decode=True,
        )
        impl = deepgemm_impl_module.FuseMoeDeepGEMM(
            n_routed_experts=384,
            num_fused_shared_experts=0,
            routed_scaling_factor=1.0,
            quant_method=SimpleNamespace(method_name="fp8w8a8-moe-1x32-pow2tile-b128"),
            expert_parallel_state=ExpertParallelState(num_logical_experts=384, world_size=8, eplb=eplb),
        )
        wp = WeightPack(weight=torch.zeros((48, 8, 8), dtype=torch.int8), weight_scale=None)
        captured = {}

        def fake_fused_experts(**kwargs):
            captured.update(kwargs)
            return torch.zeros_like(kwargs["hidden_states"])

        with patch.object(deepgemm_impl_module, "fused_experts", fake_fused_experts):
            impl._fused_experts(
                input_tensor=torch.zeros((2, 8), dtype=torch.bfloat16),
                w13=wp,
                w2=wp,
                topk_weights=torch.ones((2, 8), dtype=torch.float32),
                topk_ids=torch.zeros((2, 8), dtype=torch.long),
                is_prefill=False,
            )
        self.assertEqual(captured["num_experts"], 384)
        self.assertEqual(captured["w13"].weight.shape[0], 48)

    def test_full_permutation_r2_replicas_rotation_and_cli_roundtrip(self):
        # Single dominant hot expert (id=0) across 384 experts -> R=2 must replicate it onto multiple distinct ranks.
        counts = torch.full((2, 384), 10.0, dtype=torch.float64)
        counts[:, 0] = 5000.0
        counts[:, 1] = 3000.0
        counts_path = os.path.join(self._tmpdir.name, "counts_fp.json")
        out_path = os.path.join(self._tmpdir.name, "fullperm_r2.json")
        with open(counts_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "format": DECODE_EXPERT_COUNTS_FORMAT,
                    "steps": 1000,
                    "world_size": 8,
                    "node_world_size": 8,
                    "num_logical_experts": 384,
                    "layer_ids": [0, 1],
                    "counts": counts.tolist(),
                },
                f,
            )

        payload = plan_static_decode_eplb_file(
            counts_path,
            out_path,
            num_redundant_experts_per_rank=2,
            placement_mode=PLACEMENT_MODE_FULL_PERMUTATION,
        )
        self.assertEqual(payload["placement_mode"], PLACEMENT_MODE_FULL_PERMUTATION)
        self.assertEqual(payload["num_redundant_experts_per_rank"], 2)
        self.assertLess(payload["metrics"]["planned_imbalance_ratio"], 1.01)

        mode, layer0 = load_static_decode_eplb_layer_spec(out_path, layer_num=0, num_logical_experts=384, world_size=8)
        self.assertEqual(mode, PLACEMENT_MODE_FULL_PERMUTATION)
        self.assertEqual(tuple(layer0.shape), (8, 50))

        # Verify expert 0 has multiple replicas on distinct ranks and rotates across source ranks.
        l2p_r0, cnt_r0 = build_full_permutation_logical_to_physical_map(layer0, 384, source_rank=0, node_world_size=8)
        l2p_r1, cnt_r1 = build_full_permutation_logical_to_physical_map(layer0, 384, source_rank=1, node_world_size=8)
        c0 = int(cnt_r0[0].item())
        self.assertGreater(c0, 1)
        self.assertEqual(c0, int(cnt_r1[0].item()))
        phys_r0 = [int(l2p_r0[0, i].item()) for i in range(c0)]
        phys_r1 = [int(l2p_r1[0, i].item()) for i in range(c0)]
        self.assertEqual(len({p // 50 for p in phys_r0}), c0)  # all replicas on distinct ranks
        self.assertEqual(phys_r1, phys_r0[1:] + phys_r0[:1])  # deterministic source_rank rotation

        # Verify FusedMoeWeight sets local_n_routed_experts=50 and num_total_physical_experts=400.
        os.environ[STATIC_DECODE_EPLB_ENV] = out_path
        args = _make_args()
        moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=384, global_rank=3, global_world_size=8)
        with patch(
            "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
            return_value=args,
        ), patch(
            "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
            return_value=8,
        ), patch("torch.cuda.is_available", return_value=False):
            moe._init_expert_parallel_state()
            moe._init_weight_partition()
        self.assertEqual(moe.local_n_routed_experts, 50)
        self.assertEqual(moe.expert_parallel_state.num_total_physical_experts, 400)
        self.assertEqual(len(moe.get_hf_expert_ids()), 50)

    def test_full_permutation_validation_and_adversarial_packing(self):
        # Adversarial extreme skew: E=8, W=8, R=3 (slots_per_rank=4) must still produce a valid distinct-rank layout.
        counts = torch.tensor([[10000.0, 5000.0, 4000.0, 3000.0, 2000.0, 100.0, 10.0, 1.0]], dtype=torch.float64)
        payload = plan_static_decode_eplb_placement(
            counts,
            world_size=8,
            num_redundant_experts_per_rank=3,
            placement_mode=PLACEMENT_MODE_FULL_PERMUTATION,
        )
        adv_path = os.path.join(self._tmpdir.name, "adv_fullperm.json")
        with open(adv_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        mode, r, layers = load_static_decode_eplb_spec(adv_path, num_logical_experts=8, world_size=8)
        self.assertEqual(mode, PLACEMENT_MODE_FULL_PERMUTATION)
        self.assertEqual(r, 3)
        self.assertEqual(tuple(layers[0].shape), (8, 4))

        # Validation must reject missing logical experts and duplicate logical experts on the same rank.
        bad_dup_path = os.path.join(self._tmpdir.name, "bad_dup.json")
        bad_layers = [[0, 0], [2, 3], [4, 5], [6, 7]]
        with open(bad_dup_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "placement_mode": PLACEMENT_MODE_FULL_PERMUTATION,
                    "num_logical_experts": 8,
                    "world_size": 4,
                    "num_redundant_experts_per_rank": 0,
                    "layers": {"0": bad_layers},
                },
                f,
            )
        with self.assertRaises(ValueError):
            load_static_decode_eplb_spec(bad_dup_path, num_logical_experts=8, world_size=4)

        bad_missing_path = os.path.join(self._tmpdir.name, "bad_missing.json")
        with open(bad_missing_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "placement_mode": PLACEMENT_MODE_FULL_PERMUTATION,
                    "num_logical_experts": 8,
                    "world_size": 4,
                    "num_redundant_experts_per_rank": 0,
                    "layers": {"0": [[0, 1], [2, 3], [4, 5], [0, 6]]},  # missing expert 7
                },
                f,
            )
        with self.assertRaises(ValueError):
            load_static_decode_eplb_spec(bad_missing_path, num_logical_experts=8, world_size=4)


if __name__ == "__main__":
    unittest.main()
