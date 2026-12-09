import json
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    deepgemm as dg_mod,
    fused_experts_impl,
    prefill_decode_sync as sync_mod,
)
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer as layer_module
from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer


class TestAdaptiveDecodeMoEAlignment(unittest.TestCase):
    def test_use_deepgemm_mk_alignment_restores_on_exit_and_exception(self):
        state = {"align": 128, "history": []}
        fake_dg = SimpleNamespace(
            get_mk_alignment_for_contiguous_layout=lambda: state["align"],
            set_mk_alignment_for_contiguous_layout=lambda a: (
                state.__setitem__("align", a),
                state["history"].append(a),
            ),
        )
        with patch.object(dg_mod, "HAS_DEEPGEMM", True), patch.object(dg_mod, "deep_gemm", fake_dg):
            with dg_mod.use_deepgemm_mk_alignment(64):
                self.assertEqual(state["align"], 64)
            self.assertEqual(state["align"], 128)
            self.assertEqual(state["history"], [64, 128])

            state["history"].clear()
            with dg_mod.use_deepgemm_mk_alignment(128):
                self.assertEqual(state["align"], 128)
            self.assertEqual(state["history"], [])

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with dg_mod.use_deepgemm_mk_alignment(64):
                    self.assertEqual(state["align"], 64)
                    raise RuntimeError("boom")
            self.assertEqual(state["align"], 128)
            self.assertEqual(state["history"], [64, 128])

    def test_resolve_decode_b128_expert_alignment_policy(self):
        fake_dg = SimpleNamespace(
            get_mk_alignment_for_contiguous_layout=lambda: 128,
            set_mk_alignment_for_contiguous_layout=lambda a: None,
        )
        fp32_scale = torch.ones((2, 4), dtype=torch.float32)
        int32_scale = torch.ones((2, 4), dtype=torch.int32)

        with patch.object(sync_mod, "HAS_DEEPGEMM", True), patch.object(
            sync_mod, "deep_gemm", fake_dg
        ), patch.object(sync_mod, "is_sm90_gpu", return_value=True), patch.object(
            sync_mod.Autotuner, "is_kernel_autotune_warmup", return_value=False
        ):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LIGHTLLM_DECODE_ADAPTIVE_MOE_ALIGNMENT", None)
                for exp_m in (1, 16, 32, 48, 56):
                    self.assertEqual(
                        sync_mod._resolve_decode_b128_expert_alignment(
                            default_alignment=128,
                            expected_m=exp_m,
                            block_size_k=128,
                            w1_scale=fp32_scale,
                            humming_gemms=None,
                            run_config=None,
                        ),
                        64,
                    )
                for exp_m in (57, 64, 96, 128):
                    self.assertEqual(
                        sync_mod._resolve_decode_b128_expert_alignment(
                            default_alignment=128,
                            expected_m=exp_m,
                            block_size_k=128,
                            w1_scale=fp32_scale,
                            humming_gemms=None,
                            run_config=None,
                        ),
                        128,
                    )
                # Guards: explicit run_config, humming, B32, MXFP8 int32 scales, non-128 default
                self.assertEqual(
                    sync_mod._resolve_decode_b128_expert_alignment(
                        default_alignment=128,
                        expected_m=32,
                        block_size_k=128,
                        w1_scale=fp32_scale,
                        humming_gemms=None,
                        run_config={"expert_alignment": 128},
                    ),
                    128,
                )
                self.assertEqual(
                    sync_mod._resolve_decode_b128_expert_alignment(
                        default_alignment=128,
                        expected_m=32,
                        block_size_k=128,
                        w1_scale=fp32_scale,
                        humming_gemms=("g0", "g1"),
                        run_config=None,
                    ),
                    128,
                )
                self.assertEqual(
                    sync_mod._resolve_decode_b128_expert_alignment(
                        default_alignment=128,
                        expected_m=32,
                        block_size_k=32,
                        w1_scale=fp32_scale,
                        humming_gemms=None,
                        run_config=None,
                    ),
                    128,
                )
                self.assertEqual(
                    sync_mod._resolve_decode_b128_expert_alignment(
                        default_alignment=128,
                        expected_m=32,
                        block_size_k=128,
                        w1_scale=int32_scale,
                        humming_gemms=None,
                        run_config=None,
                    ),
                    128,
                )

            # Env kill-switch and validation
            with patch.dict(os.environ, {"LIGHTLLM_DECODE_ADAPTIVE_MOE_ALIGNMENT": "0"}):
                self.assertEqual(
                    sync_mod._resolve_decode_b128_expert_alignment(
                        default_alignment=128,
                        expected_m=32,
                        block_size_k=128,
                        w1_scale=fp32_scale,
                        humming_gemms=None,
                        run_config=None,
                    ),
                    128,
                )
            with patch.dict(os.environ, {"LIGHTLLM_DECODE_ADAPTIVE_MOE_ALIGNMENT": "invalid"}):
                with self.assertRaises(ValueError):
                    sync_mod._decode_adaptive_moe_alignment_enabled()

        # Non-SM90 guard
        with patch.object(sync_mod, "HAS_DEEPGEMM", True), patch.object(
            sync_mod, "deep_gemm", fake_dg
        ), patch.object(sync_mod, "is_sm90_gpu", return_value=False):
            self.assertEqual(
                sync_mod._resolve_decode_b128_expert_alignment(
                    default_alignment=128,
                    expected_m=32,
                    block_size_k=128,
                    w1_scale=fp32_scale,
                    humming_gemms=None,
                    run_config=None,
                ),
                128,
            )


class TestSplitSharedExpertDecodeOverlap(unittest.TestCase):
    def test_fused_experts_decode_split_shared_event_ordering_and_sms(self):
        events = []
        sms_state = {"sms": 132}
        observed_sms = {}
        observed_dispatch_align = []

        hidden = torch.ones((4, 16), dtype=torch.bfloat16)
        topk_weights = torch.ones((4, 2), dtype=torch.float32)
        topk_idx = torch.zeros((4, 2), dtype=torch.int64)
        w1 = torch.ones((2, 32, 16), dtype=torch.float8_e4m3fn)
        w2 = torch.ones((2, 16, 16), dtype=torch.float8_e4m3fn)
        w1_scale = torch.ones((2, 1, 1), dtype=torch.float32)
        w2_scale = torch.ones((2, 1, 1), dtype=torch.float32)

        fake_dg = SimpleNamespace(
            get_num_sms=lambda: sms_state["sms"],
            set_num_sms=lambda n: sms_state.__setitem__("sms", n),
            get_mk_alignment_for_contiguous_layout=lambda: 128,
            set_mk_alignment_for_contiguous_layout=lambda a: None,
        )

        class _Event:
            def __init__(self, tag):
                self.tag = tag

            def current_stream_wait(self):
                events.append(self.tag)

        def dispatch(*args, **kwargs):
            events.append("dispatch_async" if kwargs["async_with_compute_stream"] else "dispatch_sync")
            observed_dispatch_align.append(kwargs["expert_alignment"])
            observed_sms["dispatch_num_sms"] = kwargs["num_sms"]
            handle = SimpleNamespace(
                psum_num_recv_tokens_per_expert=torch.tensor([4, 4], dtype=torch.int32),
                expert_alignment=kwargs["expert_alignment"],
                recv_src_metadata=torch.zeros((4, 4), dtype=torch.int32),
                psum_num_recv_tokens_per_scaleup_rank=torch.tensor([4], dtype=torch.int32),
            )
            return (hidden, hidden), None, topk_weights, handle, _Event("dispatch_wait")

        def gemm(**kwargs):
            events.append("gemm")
            observed_sms["in_gemm"] = sms_state["sms"]
            observed_sms["gemm_alignment"] = kwargs["expert_alignment"]
            return hidden

        def reduce(**kwargs):
            events.append("reduce")
            return hidden, kwargs["recv_src_metadata"]

        def combine(*args, **kwargs):
            events.append("combine_async")
            observed_sms["combine_num_sms"] = kwargs["num_sms"]
            return torch.full((4, 16), 3.0, dtype=torch.bfloat16), None, _Event("combine_wait")

        def shared_dispatch():
            events.append("shared_dispatch")
            observed_sms["in_shared_dispatch"] = sms_state["sms"]
            return torch.full((4, 16), 2.0, dtype=torch.bfloat16)

        def shared_combine(mid):
            events.append("shared_combine")
            observed_sms["in_shared_combine"] = sms_state["sms"]
            return mid * 2.0

        fake_args = SimpleNamespace(
            enable_prefill_microbatch_overlap=False,
            enable_decode_microbatch_overlap=False,
        )
        fake_deep_ep = SimpleNamespace(
            ElasticBuffer=SimpleNamespace(capture=staticmethod(lambda: events.append("capture") or "ev"))
        )

        with patch.dict("sys.modules", {"deep_ep": fake_deep_ep}), patch.object(
            dg_mod, "HAS_DEEPGEMM", True
        ), patch.object(dg_mod, "deep_gemm", fake_dg), patch.object(
            sync_mod, "HAS_DEEPGEMM", True
        ), patch.object(sync_mod, "deep_gemm", fake_dg), patch.object(
            sync_mod, "is_sm90_gpu", return_value=True
        ), patch.object(sync_mod.Autotuner, "is_kernel_autotune_warmup", return_value=False), patch.object(
            sync_mod, "get_env_start_args", return_value=fake_args
        ), patch.object(
            sync_mod, "per_token_group_quant_fp8", return_value=(hidden, hidden)
        ), patch.object(
            sync_mod, "get_mk_alignment_for_contiguous_layout", return_value=128
        ), patch.object(
            sync_mod, "get_deepep_num_max_dispatch_tokens_per_rank_decode", return_value=16
        ), patch.object(
            sync_mod, "get_ep_num_sms", return_value=48
        ), patch.object(
            sync_mod.dist_group_manager, "ep_combine_num_sms", 48, create=True
        ), patch.object(
            sync_mod, "decode_masked_group_gemm", side_effect=gemm
        ), patch.object(
            sync_mod, "ep_reduce_decode_output", side_effect=reduce
        ), patch.object(
            torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=132)
        ):
            out = fused_experts_impl(
                hidden,
                w1,
                w2,
                topk_weights,
                topk_idx,
                num_experts=16,
                buffer=SimpleNamespace(num_ranks=8, dispatch=dispatch, combine=combine),
                is_prefill=False,
                use_fp8_w8a8=True,
                use_fp8_all2all=True,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                shared_expert_func=lambda: self.fail("legacy shared_expert_func must not run when split active"),
                shared_expert_dispatch_func=shared_dispatch,
                shared_expert_combine_func=shared_combine,
            )

        self.assertEqual(
            events,
            [
                "capture",
                "dispatch_async",
                "shared_dispatch",
                "dispatch_wait",
                "gemm",
                "reduce",
                "capture",
                "combine_async",
                "shared_combine",
                "combine_wait",
            ],
        )
        self.assertEqual(observed_dispatch_align, [64])
        self.assertEqual(observed_sms["gemm_alignment"], 64)
        self.assertEqual(observed_sms["dispatch_num_sms"], 48)
        self.assertEqual(observed_sms["combine_num_sms"], 48)
        self.assertEqual(observed_sms["in_shared_dispatch"], 84)
        self.assertEqual(observed_sms["in_gemm"], 132)
        self.assertEqual(observed_sms["in_shared_combine"], 84)
        self.assertEqual(sms_state["sms"], 132)
        self.assertTrue(torch.equal(out, torch.full((4, 16), 7.0, dtype=torch.bfloat16)))

        # Verify kill-switch falls back to legacy serial dispatch + combined shared_expert_func
        events.clear()
        with patch.dict(os.environ, {"LIGHTLLM_DECODE_SPLIT_SHARED_EXPERT": "0"}), patch.dict(
            "sys.modules", {"deep_ep": fake_deep_ep}
        ), patch.object(dg_mod, "HAS_DEEPGEMM", True), patch.object(
            dg_mod, "deep_gemm", fake_dg
        ), patch.object(sync_mod, "HAS_DEEPGEMM", True), patch.object(
            sync_mod, "deep_gemm", fake_dg
        ), patch.object(sync_mod, "is_sm90_gpu", return_value=True), patch.object(
            sync_mod.Autotuner, "is_kernel_autotune_warmup", return_value=False
        ), patch.object(
            sync_mod, "get_env_start_args", return_value=fake_args
        ), patch.object(
            sync_mod, "per_token_group_quant_fp8", return_value=(hidden, hidden)
        ), patch.object(
            sync_mod, "get_mk_alignment_for_contiguous_layout", return_value=128
        ), patch.object(
            sync_mod, "get_deepep_num_max_dispatch_tokens_per_rank_decode", return_value=16
        ), patch.object(
            sync_mod, "get_ep_num_sms", return_value=48
        ), patch.object(
            sync_mod, "decode_masked_group_gemm", side_effect=gemm
        ), patch.object(
            sync_mod, "ep_reduce_decode_output", side_effect=reduce
        ), patch.object(
            torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=132)
        ):
            out_legacy = fused_experts_impl(
                hidden,
                w1,
                w2,
                topk_weights,
                topk_idx,
                num_experts=16,
                buffer=SimpleNamespace(num_ranks=8, dispatch=dispatch, combine=combine),
                is_prefill=False,
                use_fp8_w8a8=True,
                use_fp8_all2all=True,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                shared_expert_func=lambda: events.append("shared_legacy")
                or torch.full((4, 16), 4.0, dtype=torch.bfloat16),
                shared_expert_dispatch_func=shared_dispatch,
                shared_expert_combine_func=shared_combine,
            )
        self.assertEqual(
            events,
            ["dispatch_sync", "gemm", "reduce", "capture", "combine_async", "shared_legacy", "combine_wait"],
        )
        self.assertTrue(torch.equal(out_legacy, torch.full((4, 16), 7.0, dtype=torch.bfloat16)))

    def test_ffn_ep_passes_split_callbacks_only_for_decode(self):
        layer = DeepseekV4TransformerLayerInfer.__new__(DeepseekV4TransformerLayerInfer)
        layer.embed_dim_ = 4
        layer.layer_num_ = 0
        layer.enable_ep_moe = True
        layer.swiglu_limit = 10.0

        seen = []

        def fake_experts_with_topk(**kwargs):
            seen.append(kwargs)
            return torch.zeros((2, 4))

        lw = SimpleNamespace(
            experts=SimpleNamespace(quant_method=None, experts_with_topk=fake_experts_with_topk),
            gate_up_proj=SimpleNamespace(mm=lambda x: x),
            down_proj=SimpleNamespace(quant_method=None, mm=lambda x, out=None: x),
        )
        with patch.object(layer_module, "use_sm100_mega_moe", return_value=False):
            layer._ffn_ep(
                torch.ones((2, 4)),
                SimpleNamespace(is_prefill=False),
                lw,
                torch.ones((2, 2)),
                torch.zeros((2, 2), dtype=torch.int64),
            )
            layer._ffn_ep(
                torch.ones((2, 4)),
                SimpleNamespace(is_prefill=True),
                lw,
                torch.ones((2, 2)),
                torch.zeros((2, 2), dtype=torch.int64),
            )

        self.assertIn("shared_expert_dispatch_func", seen[0])
        self.assertIn("shared_expert_combine_func", seen[0])
        self.assertIn("shared_expert_func", seen[0])
        self.assertNotIn("shared_expert_dispatch_func", seen[1])
        self.assertNotIn("shared_expert_combine_func", seen[1])
        self.assertIn("shared_expert_func", seen[1])

    def test_split_shared_exception_joins_dispatch_stream_and_preserves_contract(self):
        events = []
        hidden = torch.ones((4, 16), dtype=torch.bfloat16)
        topk_weights = torch.ones((4, 2), dtype=torch.float32)
        topk_idx = torch.zeros((4, 2), dtype=torch.int64)
        w1 = torch.ones((2, 32, 16), dtype=torch.float8_e4m3fn)
        w2 = torch.ones((2, 16, 16), dtype=torch.float8_e4m3fn)
        w1_scale = torch.ones((2, 1, 1), dtype=torch.float32)
        w2_scale = torch.ones((2, 1, 1), dtype=torch.float32)

        class _Event:
            def __init__(self, tag):
                self.tag = tag

            def current_stream_wait(self):
                events.append(self.tag)

        def dispatch(*args, **kwargs):
            events.append("dispatch")
            handle = SimpleNamespace(
                psum_num_recv_tokens_per_expert=torch.tensor([4, 4], dtype=torch.int32),
                expert_alignment=kwargs["expert_alignment"],
                recv_src_metadata=torch.zeros((4, 4), dtype=torch.int32),
                psum_num_recv_tokens_per_scaleup_rank=torch.tensor([4], dtype=torch.int32),
            )
            return (hidden, hidden), None, topk_weights, handle, _Event("dispatch_wait")

        def combine(*args, **kwargs):
            return torch.full((4, 16), 3.0, dtype=torch.bfloat16), None, _Event("combine_wait")

        fake_args = SimpleNamespace(
            enable_prefill_microbatch_overlap=False,
            enable_decode_microbatch_overlap=False,
        )
        fake_deep_ep = SimpleNamespace(ElasticBuffer=SimpleNamespace(capture=staticmethod(lambda: "ev")))

        # F4: incomplete split callback pair must be rejected
        with self.assertRaises(ValueError):
            fused_experts_impl(
                hidden,
                w1,
                w2,
                topk_weights,
                topk_idx,
                num_experts=16,
                buffer=SimpleNamespace(num_ranks=8, dispatch=dispatch, combine=combine),
                is_prefill=False,
                use_fp8_w8a8=True,
                use_fp8_all2all=True,
                shared_expert_dispatch_func=lambda: hidden,
            )

        # F2: exception inside shared_expert_dispatch_func must still join dispatch_event
        def boom():
            events.append("boom")
            raise RuntimeError("prep_failed")

        with patch.dict("sys.modules", {"deep_ep": fake_deep_ep}), patch.object(
            sync_mod, "is_sm90_gpu", return_value=False
        ), patch.object(sync_mod, "get_env_start_args", return_value=fake_args), patch.object(
            sync_mod, "per_token_group_quant_fp8", return_value=(hidden, hidden)
        ), patch.object(
            sync_mod, "get_mk_alignment_for_contiguous_layout", return_value=128
        ), patch.object(
            sync_mod, "get_deepep_num_max_dispatch_tokens_per_rank_decode", return_value=16
        ), patch.object(
            sync_mod, "get_ep_num_sms", return_value=48
        ), patch.object(
            sync_mod, "use_overlap_deepgemm_sms", return_value=nullcontext()
        ):
            with self.assertRaisesRegex(RuntimeError, "prep_failed"):
                fused_experts_impl(
                    hidden,
                    w1,
                    w2,
                    topk_weights,
                    topk_idx,
                    num_experts=16,
                    buffer=SimpleNamespace(num_ranks=8, dispatch=dispatch, combine=combine),
                    is_prefill=False,
                    use_fp8_w8a8=True,
                    use_fp8_all2all=True,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    shared_expert_dispatch_func=boom,
                    shared_expert_combine_func=lambda mid: mid,
                )
        self.assertEqual(events, ["dispatch", "boom", "dispatch_wait"])

        # F4: split-pair-only caller gets identical output with flag on, off, and microbatch overlap on
        results = []
        for split_env, mbo in [("1", False), ("0", False), ("1", True)]:
            args_case = SimpleNamespace(
                enable_prefill_microbatch_overlap=False,
                enable_decode_microbatch_overlap=mbo,
            )
            with patch.dict(os.environ, {"LIGHTLLM_DECODE_SPLIT_SHARED_EXPERT": split_env}), patch.dict(
                "sys.modules", {"deep_ep": fake_deep_ep}
            ), patch.object(sync_mod, "is_sm90_gpu", return_value=False), patch.object(
                sync_mod, "get_env_start_args", return_value=args_case
            ), patch.object(
                sync_mod, "per_token_group_quant_fp8", return_value=(hidden, hidden)
            ), patch.object(
                sync_mod, "get_mk_alignment_for_contiguous_layout", return_value=128
            ), patch.object(
                sync_mod, "get_deepep_num_max_dispatch_tokens_per_rank_decode", return_value=16
            ), patch.object(
                sync_mod, "get_ep_num_sms", return_value=48
            ), patch.object(
                sync_mod, "use_overlap_deepgemm_sms", return_value=nullcontext()
            ), patch.object(
                sync_mod, "use_full_deepgemm_sms", return_value=nullcontext()
            ), patch.object(
                sync_mod, "decode_masked_group_gemm", return_value=hidden
            ), patch.object(
                sync_mod, "ep_reduce_decode_output", side_effect=lambda **kw: (hidden, kw["recv_src_metadata"])
            ):
                results.append(
                    fused_experts_impl(
                        hidden,
                        w1,
                        w2,
                        topk_weights,
                        topk_idx,
                        num_experts=16,
                        buffer=SimpleNamespace(num_ranks=8, dispatch=dispatch, combine=combine),
                        is_prefill=False,
                        use_fp8_w8a8=True,
                        use_fp8_all2all=True,
                        w1_scale=w1_scale,
                        w2_scale=w2_scale,
                        shared_expert_dispatch_func=lambda: torch.full((4, 16), 2.0, dtype=torch.bfloat16),
                        shared_expert_combine_func=lambda mid: mid * 2.0,
                    )
                )
        for out_case in results:
            self.assertTrue(torch.equal(out_case, torch.full((4, 16), 7.0, dtype=torch.bfloat16)))

    def test_experts_with_topk_preserves_positional_logical_topk_ids(self):
        from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import FusedMoeWeight

        seen = {}
        weight = FusedMoeWeight.__new__(FusedMoeWeight)
        weight.layer_num_ = 0
        weight.w13 = "w13"
        weight.w2 = "w2"
        weight.fuse_moe_impl = SimpleNamespace(
            _prepare_expert_execution=lambda topk_weights, topk_ids, is_prefill: (topk_weights, topk_ids),
            _fused_experts=lambda **kw: seen.update(kw) or kw["input_tensor"],
        )
        captured = []
        logical_ids = torch.tensor([[1, 2]], dtype=torch.int64)
        phys_ids = torch.tensor([[3, 4]], dtype=torch.int64)
        with patch(
            "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_moe_capture_callback",
            return_value=lambda ids: captured.append(ids),
        ):
            # Positional call matching original 10-argument signature (logical_topk_ids is 10th arg)
            weight.experts_with_topk(
                torch.ones((1, 4)),
                torch.ones((1, 2)),
                phys_ids,
                False,
                None,
                1.0,
                10.0,
                False,
                None,
                logical_ids,
            )
        self.assertEqual(len(captured), 1)
        self.assertTrue(torch.equal(captured[0], logical_ids))
        self.assertNotIn("shared_expert_dispatch_func", seen)


class TestH200MhcDecodeAutotuneConfigs(unittest.TestCase):
    def test_h200_mhc_decode_configs_valid(self):
        base = "lightllm/common/triton_utils/autotune_kernel_configs/triton_3.6.0/NVIDIA_H200"
        proj_path = os.path.join(
            base,
            "mhc_prenorm_projection:v1/{K=20480,M=24,fn_dtype=torch.float32,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
        )
        with open(proj_path) as f:
            proj = json.load(f)
        self.assertEqual(proj["64"]["n_splits"], 64)
        self.assertEqual(proj["128"]["n_splits"], 64)
        self.assertEqual(proj["192"]["n_splits"], 32)
        self.assertEqual(proj["256"]["n_splits"], 32)
        self.assertEqual(proj["320"]["n_splits"], 16)
        self.assertEqual(proj["384"]["n_splits"], 16)
        self.assertEqual(proj["512"]["n_splits"], 16)

        norm64_path = os.path.join(
            base,
            "mhc_pre_norm:v1/{hidden=5120,n_splits=64,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
        )
        self.assertTrue(os.path.isfile(norm64_path))
        with open(norm64_path) as f:
            norm64 = json.load(f)
        self.assertEqual(norm64["64"], {"num_warps": 8, "unroll_sinkhorn": False})
        self.assertEqual(norm64["128"], {"num_warps": 8, "unroll_sinkhorn": False})

        norm16_path = os.path.join(
            base,
            "mhc_pre_norm:v1/{hidden=5120,n_splits=16,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
        )
        with open(norm16_path) as f:
            norm16 = json.load(f)
        self.assertEqual(norm16["320"], {"num_warps": 4, "unroll_sinkhorn": False})


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestDecodeKernelRooflineCUDA(unittest.TestCase):
    def test_fast_moe_topk_eplb_parity_across_warp_boundary(self):
        from lightllm.models.deepseek_v4.triton_kernel.moe_topk import deepseek_v4_eplb_topk
        from lightllm.models.deepseek_v4.triton_kernel.topk_softplus_sqrt import topk_softplus_sqrt

        torch.manual_seed(123)
        device = "cuda"
        for backend in ("triton", "cuda"):
            with patch.dict(os.environ, {"LIGHTLLM_DSV4_EPLB_TOPK_BACKEND": backend}):
                for num_experts, topk in [(256, 8), (384, 6), (512, 6)]:
                    for tokens in (1, 16, 256, 512, 513, 1024):
                        for map_slots in (1, 4):
                            logits = torch.randn((tokens, num_experts), device=device, dtype=torch.float32)
                            bias = torch.randn((num_experts,), device=device, dtype=torch.float32)
                            logits[0].fill_(0.25)
                            bias[:8].fill_(0.5)
                            if tokens > 2:
                                logits[2, 3] = float("nan")
                            l2p = torch.arange(num_experts * map_slots, device=device, dtype=torch.int32).view(
                                num_experts, map_slots
                            )
                            rc = torch.tensor(
                                [(e % map_slots) + 1 for e in range(num_experts)], device=device, dtype=torch.int32
                            )
                            counter = torch.zeros((1, num_experts), device=device, dtype=torch.int64)
                            w, pids, lids = deepseek_v4_eplb_topk(
                                logits=logits,
                                bias=bias,
                                input_tokens=None,
                                hash_indices_table=None,
                                topk=topk,
                                routed_scaling_factor=2.5,
                                logical_to_physical_map=l2p,
                                logical_replica_count=rc,
                                expert_counter=counter,
                                sample_index=0,
                                record_load=True,
                                return_logical_ids=True,
                            )
                            ref_w = torch.empty_like(w)
                            ref_ids = torch.empty_like(lids)
                            topk_softplus_sqrt(
                                topk_weights=ref_w,
                                topk_indices=ref_ids,
                                logits=logits,
                                routed_scaling_factor=2.5,
                                correction_bias=bias,
                            )
                            torch.testing.assert_close(w, ref_w, rtol=2e-5, atol=1e-6)
                            self.assertTrue(torch.equal(lids, ref_ids))
                            if tokens == 1 or map_slots == 1:
                                rep = torch.zeros_like(ref_ids)
                            else:
                                t_idx = torch.arange(tokens, device=device, dtype=torch.int64).view(-1, 1)
                                t_hash = (t_idx * 2654435769) & 0xFFFFFFFF
                                e_hash = (ref_ids * 2246822519) & 0xFFFFFFFF
                                rep = ((t_hash + e_hash) & 0xFFFFFFFF) % rc[ref_ids].to(torch.int64)
                            exp_pids = l2p[ref_ids, rep].to(torch.long)
                            self.assertTrue(torch.equal(pids, exp_pids))

    def test_moe_topk_eplb_nan_and_neg_inf_bias_safety(self):
        from lightllm.models.deepseek_v4.triton_kernel.moe_topk import deepseek_v4_eplb_topk

        device = "cuda"
        num_experts, topk, tokens = 384, 6, 4
        logits = torch.zeros((tokens, num_experts), device=device, dtype=torch.float32)
        # Fewer than topk finite biases: only 2 finite, rest NaN or -inf
        bias = torch.full((num_experts,), float("nan"), device=device, dtype=torch.float32)
        bias[5] = 2.0
        bias[10] = 1.0
        bias[15:25] = float("-inf")
        l2p = torch.arange(num_experts, device=device, dtype=torch.int32).view(num_experts, 1)
        rc = torch.ones((num_experts,), device=device, dtype=torch.int32)

        for backend in ("triton", "cuda"):
            counter = torch.zeros((2, num_experts), device=device, dtype=torch.int64)
            with patch.dict(os.environ, {"LIGHTLLM_DSV4_EPLB_TOPK_BACKEND": backend}):
                w, pids, lids = deepseek_v4_eplb_topk(
                    logits=logits,
                    bias=bias,
                    input_tokens=None,
                    hash_indices_table=None,
                    topk=topk,
                    routed_scaling_factor=1.0,
                    logical_to_physical_map=l2p,
                    logical_replica_count=rc,
                    expert_counter=counter,
                    sample_index=0,
                    record_load=True,
                    return_logical_ids=True,
                )
            torch.cuda.synchronize()
            # Finite winners first (5, 10), then lowest distinct non-selected IDs (0, 1, 2, 3)
            expected = torch.tensor([5, 10, 0, 1, 2, 3], device=device, dtype=torch.long).unsqueeze(0).expand(tokens, -1)
            self.assertTrue(torch.equal(lids, expected), f"{backend} lids={lids[0].tolist()}")
            self.assertTrue(torch.equal(pids, expected), f"{backend} pids={pids[0].tolist()}")
            self.assertEqual(counter[0].sum().item(), tokens * topk)
            self.assertEqual(counter[1].sum().item(), 0)
            self.assertTrue(torch.isfinite(w).all())

    def test_moe_topk_eplb_contract_validation_and_sample_index_one(self):
        from lightllm.models.deepseek_v4.triton_kernel.moe_topk import deepseek_v4_eplb_topk

        device = "cuda"
        num_experts, topk, tokens = 256, 6, 8
        logits = torch.randn((tokens, num_experts), device=device, dtype=torch.float32)
        bias = torch.randn((num_experts,), device=device, dtype=torch.float32)
        l2p = torch.arange(num_experts, device=device, dtype=torch.int32).view(num_experts, 1)
        rc = torch.ones((num_experts,), device=device, dtype=torch.int32)
        counter = torch.zeros((3, num_experts), device=device, dtype=torch.int64)

        for backend in ("triton", "cuda"):
            with patch.dict(os.environ, {"LIGHTLLM_DSV4_EPLB_TOPK_BACKEND": backend}):
                # sample_index=1 must work cleanly (Triton 3.6 specializes scalar 1)
                counter.zero_()
                _, _, lids = deepseek_v4_eplb_topk(
                    logits=logits,
                    bias=bias,
                    input_tokens=None,
                    hash_indices_table=None,
                    topk=topk,
                    routed_scaling_factor=1.5,
                    logical_to_physical_map=l2p,
                    logical_replica_count=rc,
                    expert_counter=counter,
                    sample_index=1,
                    record_load=True,
                    return_logical_ids=True,
                )
                torch.cuda.synchronize()
                self.assertEqual(counter[0].sum().item(), 0)
                self.assertEqual(counter[1].sum().item(), tokens * topk)
                self.assertEqual(counter[2].sum().item(), 0)
                expected_row = torch.zeros((num_experts,), device=device, dtype=torch.int64)
                expected_row.scatter_add_(0, lids.reshape(-1), torch.ones((tokens * topk,), device=device, dtype=torch.int64))
                self.assertTrue(torch.equal(counter[1], expected_row))

                # Dense routing with bias=None must be rejected
                with self.assertRaisesRegex(RuntimeError, "bias is required"):
                    deepseek_v4_eplb_topk(
                        logits=logits,
                        bias=None,
                        input_tokens=None,
                        hash_indices_table=None,
                        topk=topk,
                        routed_scaling_factor=1.0,
                        logical_to_physical_map=l2p,
                        logical_replica_count=rc,
                        expert_counter=counter,
                        sample_index=0,
                        record_load=False,
                    )

                # Short expert_counter must be rejected
                short_counter = torch.zeros((2, num_experts - 1), device=device, dtype=torch.int64)
                with self.assertRaisesRegex(RuntimeError, "counter must be"):
                    deepseek_v4_eplb_topk(
                        logits=logits,
                        bias=bias,
                        input_tokens=None,
                        hash_indices_table=None,
                        topk=topk,
                        routed_scaling_factor=1.0,
                        logical_to_physical_map=l2p,
                        logical_replica_count=rc,
                        expert_counter=short_counter,
                        sample_index=0,
                        record_load=True,
                    )

    def test_h200_mhc_decode_configs_numerical_parity(self):
        import lightllm.common.basemodel.triton_kernel.mhc.pre_norm as pn

        if not dg_mod.is_sm90_gpu():
            self.skipTest("Requires SM90 H200 GPU")
        torch.manual_seed(42)
        device = "cuda"
        H, S = 5120, 4
        fn = torch.randn((S * S + 2 * S, S * H), device=device, dtype=torch.float32) * 0.02
        scale = torch.randn((S * S + 2 * S,), device=device, dtype=torch.float32) * 0.1
        base = torch.randn((S * S + 2 * S,), device=device, dtype=torch.float32) * 0.1
        norm_w = torch.randn((H,), device=device, dtype=torch.bfloat16)

        for M in (64, 128, 192, 256, 384, 512):
            x = torch.randn((M, S * H), device=device, dtype=torch.bfloat16)
            prev_pre = torch.softmax(torch.randn((M, S), device=device, dtype=torch.float32), dim=-1)
            opt_out = pn.shifted_hc_pre_norm(x, fn, scale, base, norm_w, S, 1e-6, 1e-6, 1e-6, 20, previous_pre=prev_pre)

            old_proj = pn._hc_prenorm_projection
            pn._hc_prenorm_projection = lambda x_, fn_, run_config=None: old_proj(x_, fn_, run_config={"n_splits": 8})
            try:
                ref_out = pn.shifted_hc_pre_norm(
                    x, fn, scale, base, norm_w, S, 1e-6, 1e-6, 1e-6, 20, previous_pre=prev_pre
                )
            finally:
                pn._hc_prenorm_projection = old_proj

            torch.testing.assert_close(opt_out[0], ref_out[0], rtol=1e-2, atol=2e-2)
            for idx in (1, 2, 3):
                self.assertLessEqual((opt_out[idx] - ref_out[idx]).abs().max().item(), 1e-5)

    def test_decode_masked_group_gemm_align64_bit_exact_with_align128(self):
        if not dg_mod.HAS_DEEPGEMM or not dg_mod.is_sm90_gpu():
            self.skipTest("Requires SM90 GPU with DeepGEMM")

        torch.manual_seed(7)
        device = "cuda"
        E, H, I = 48, 5120, 2304
        counts = torch.randint(8, 48, (E,), device=device, dtype=torch.int32)
        w1 = (torch.randn((E, 2 * I, H), device=device, dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn)
        w1_s = torch.ones((E, 2 * I // 128, H // 128), device=device, dtype=torch.float32)
        w2 = (torch.randn((E, H, I), device=device, dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn)
        w2_s = torch.ones((E, H // 128, I // 128), device=device, dtype=torch.float32)

        def _pack(align):
            starts, ends = [], []
            cur = 0
            for c in counts.tolist():
                starts.append(cur)
                ends.append(cur + c)
                cur += ((c + align - 1) // align) * align
            total = cur
            x = torch.zeros((total, H), device=device, dtype=torch.float8_e4m3fn)
            sf_buf = torch.ones((H // 128, ((total + 3) // 4) * 4), device=device, dtype=torch.float32)
            sf = sf_buf[:, :total].T
            return x, sf, torch.tensor(ends, device=device, dtype=torch.int32), starts, ends

        x64, sf64, psum64, s64, e64 = _pack(64)
        x128, sf128, psum128, s128, e128 = _pack(128)
        for e in range(E):
            c = counts[e].item()
            tok = (torch.randn((c, H), device=device, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
            x64[s64[e] : e64[e]].copy_(tok)
            x128[s128[e] : e128[e]].copy_(tok)

        out64 = dg_mod.decode_masked_group_gemm(
            recv_x=(x64, sf64),
            expert_token_psum=psum64,
            expert_alignment=64,
            dtype=torch.bfloat16,
            w1=w1,
            w1_scale=w1_s,
            w2=w2,
            w2_scale=w2_s,
            expected_m=32,
            alpha=1.0,
            limit=10.0,
            clamp_up_add_one=False,
            block_size_k=128,
            use_ue8m0_scales=True,
        )
        self.assertEqual(dg_mod.get_mk_alignment_for_contiguous_layout(), 128)
        out128 = dg_mod.decode_masked_group_gemm(
            recv_x=(x128, sf128),
            expert_token_psum=psum128,
            expert_alignment=128,
            dtype=torch.bfloat16,
            w1=w1,
            w1_scale=w1_s,
            w2=w2,
            w2_scale=w2_s,
            expected_m=32,
            alpha=1.0,
            limit=10.0,
            clamp_up_add_one=False,
            block_size_k=128,
            use_ue8m0_scales=True,
        )
        for e in range(E):
            self.assertTrue(
                torch.equal(out64[s64[e] : e64[e]], out128[s128[e] : e128[e]]),
                f"Expert {e} output differed between align=64 and align=128",
            )


if __name__ == "__main__":
    unittest.main()
