import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.distributed import communication_op
from lightllm.distributed.communication_op import (
    DistributeGroupManager,
    _resolve_deepep_prefill_num_sms,
    _should_prefer_deepep_overlap,
)


class TestDeepEPPrefillSMs(unittest.TestCase):
    def test_prefer_overlap_disabled_only_for_non_overlap_prefill(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_DEEPEP_PREFILL_PREFER_OVERLAP", None)
            self.assertFalse(
                _should_prefer_deepep_overlap(
                    SimpleNamespace(run_mode="prefill", enable_prefill_microbatch_overlap=False)
                )
            )
            self.assertTrue(
                _should_prefer_deepep_overlap(
                    SimpleNamespace(run_mode="prefill", enable_prefill_microbatch_overlap=True)
                )
            )
            self.assertTrue(
                _should_prefer_deepep_overlap(
                    SimpleNamespace(run_mode="decode", enable_prefill_microbatch_overlap=False)
                )
            )
            self.assertTrue(
                _should_prefer_deepep_overlap(
                    SimpleNamespace(run_mode="normal", enable_prefill_microbatch_overlap=False)
                )
            )

    def test_prefer_overlap_escape_hatch(self):
        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_PREFILL_PREFER_OVERLAP": "1"}):
            self.assertTrue(
                _should_prefer_deepep_overlap(
                    SimpleNamespace(run_mode="prefill", enable_prefill_microbatch_overlap=False)
                )
            )

    def test_resolve_prefill_num_sms_default_and_overrides(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_DEEPEP_PREFILL_NUM_SMS", None)
            # Non-overlap prefill allows up to full even device_sms (e.g. 64 from ElasticBuffer or 132).
            self.assertEqual(_resolve_deepep_prefill_num_sms(64, 132, True), 64)
            self.assertEqual(_resolve_deepep_prefill_num_sms(132, 132, True), 132)
            # Zero (skipped reservation, e.g. mega_moe/triton) stays zero even with env override.
            self.assertEqual(_resolve_deepep_prefill_num_sms(0, 132, True), 0)
            # Overlap/decode/normal preserves device_sms - 2 headroom cap.
            self.assertEqual(_resolve_deepep_prefill_num_sms(132, 132, False), 130)
            self.assertEqual(_resolve_deepep_prefill_num_sms(14, 132, False), 14)

        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_PREFILL_NUM_SMS": "128"}):
            self.assertEqual(_resolve_deepep_prefill_num_sms(64, 132, True), 128)
            self.assertEqual(_resolve_deepep_prefill_num_sms(0, 132, True), 0)
            # Ignored outside non-overlap prefill.
            self.assertEqual(_resolve_deepep_prefill_num_sms(14, 132, False), 14)

        # Odd and oversized values round down to even within device_sms.
        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_PREFILL_NUM_SMS": "97"}):
            self.assertEqual(_resolve_deepep_prefill_num_sms(64, 132, True), 96)
        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_PREFILL_NUM_SMS": "256"}):
            self.assertEqual(_resolve_deepep_prefill_num_sms(64, 132, True), 132)
        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_PREFILL_NUM_SMS": "0"}):
            with self.assertRaises(ValueError):
                _resolve_deepep_prefill_num_sms(64, 132, True)

    def test_set_num_sms_for_deep_gemm_keeps_full_deep_gemm_sms_in_non_overlap_prefill(self):
        mgr = DistributeGroupManager()
        recorded_deep_gemm_sms = []

        fake_deep_gemm = SimpleNamespace(set_num_sms=lambda n: recorded_deep_gemm_sms.append(n))

        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_PREFILL_NUM_SMS": "128"}), patch.object(
            communication_op, "get_device_sm_count", return_value=132
        ), patch.dict(
            "sys.modules", {"deep_gemm": fake_deep_gemm, "deep_gemm.jit_kernels": None, "deep_gemm.jit_kernels.utils": None}
        ):
            mgr._set_num_sms_for_deep_gemm(14)
            non_overlap = _resolve_deepep_prefill_num_sms(78, 132, non_overlap_prefill=True, decode_v2=False)
            mgr.set_ep_num_sms_for_non_overlap(non_overlap)

        self.assertEqual(mgr.ep_num_sms, 14)
        self.assertEqual(mgr.ep_non_overlap_num_sms, 128)
        self.assertEqual(recorded_deep_gemm_sms, [118])

    def test_fused_experts_impl_prefill_forwards_ep_num_sms(self):
        import torch
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
            prefill_decode_sync as mod,
        )

        dispatch_calls = []
        combine_calls = []

        class _FakeBuffer:
            def dispatch(self, *args, **kwargs):
                dispatch_calls.append(kwargs)
                recv_x = (torch.empty((0, 128), dtype=torch.float8_e4m3fn), torch.empty((0, 1), dtype=torch.float32))
                handle = SimpleNamespace(
                    num_recv_tokens_per_expert_list=[0],
                    num_unaligned_recv_tokens_per_expert=torch.zeros(1, dtype=torch.int32),
                    recv_src_metadata=torch.zeros((0, 3), dtype=torch.int32),
                    psum_num_recv_tokens_per_expert=None,
                )
                return recv_x, None, torch.empty((0,), dtype=torch.float32), handle, None

            def combine(self, gather_out, handle, **kwargs):
                combine_calls.append(kwargs)
                return gather_out, None, None

        x = torch.zeros((2, 128), dtype=torch.bfloat16)
        w1 = torch.zeros((1, 256, 128), dtype=torch.float8_e4m3fn)
        w2 = torch.zeros((1, 128, 128), dtype=torch.float8_e4m3fn)
        topk_w = torch.ones((2, 1), dtype=torch.float32)
        topk_idx = torch.zeros((2, 1), dtype=torch.int64)
        fake_args = SimpleNamespace(enable_prefill_microbatch_overlap=False, enable_decode_microbatch_overlap=False)

        with patch.object(mod, "get_ep_num_sms", return_value=96), patch.object(
            mod, "get_env_start_args", return_value=fake_args
        ), patch.object(mod, "get_env_use_ue8m0_scales", return_value=False), patch.object(
            mod, "get_mk_alignment_for_contiguous_layout", return_value=128
        ), patch.object(
            mod,
            "per_token_group_quant_fp8",
            return_value=(torch.empty((2, 128), dtype=torch.float8_e4m3fn), torch.empty((2, 1), dtype=torch.float32)),
        ), patch.object(
            mod, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", return_value=8192
        ), patch.object(
            mod, "chunked_expanded_moe_forward", return_value=torch.zeros((2, 128), dtype=torch.bfloat16)
        ):
            mod.fused_experts_impl(
                hidden_states=x,
                w1=w1,
                w2=w2,
                topk_weights=topk_w,
                topk_idx=topk_idx,
                num_experts=8,
                buffer=_FakeBuffer(),
                is_prefill=True,
                use_fp8_w8a8=True,
                use_fp8_all2all=True,
            )

        self.assertEqual(len(dispatch_calls), 1)
        self.assertEqual(dispatch_calls[0]["num_sms"], 96)
        self.assertEqual(len(combine_calls), 1)
        self.assertEqual(combine_calls[0]["num_sms"], 96)

    def test_decode_v2_deepep_sms_opt_in_and_defaults(self):
        decode_args = SimpleNamespace(run_mode="decode", enable_prefill_microbatch_overlap=False)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_DEEPEP_DECODE_PREFER_OVERLAP", None)
            os.environ.pop("LIGHTLLM_DEEPEP_DECODE_NUM_SMS", None)
            # Strictly opt-in: default decode stays prefer_overlap=True and 14 SMs.
            self.assertTrue(_should_prefer_deepep_overlap(decode_args, ep_decode_use_v2=True))
            self.assertEqual(_resolve_deepep_prefill_num_sms(14, 132, False, decode_v2=True), 14)

        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_DECODE_PREFER_OVERLAP": "0"}, clear=False):
            os.environ.pop("LIGHTLLM_DEEPEP_DECODE_NUM_SMS", None)
            self.assertFalse(_should_prefer_deepep_overlap(decode_args, ep_decode_use_v2=True))
            # Non-v2 decode ignores the decode v2 knob.
            self.assertTrue(_should_prefer_deepep_overlap(decode_args, ep_decode_use_v2=False))
            self.assertEqual(_resolve_deepep_prefill_num_sms(64, 132, False, decode_v2=True), 64)
            self.assertEqual(_resolve_deepep_prefill_num_sms(132, 132, False, decode_v2=True), 132)

        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_DECODE_NUM_SMS": "65"}, clear=False):
            self.assertEqual(_resolve_deepep_prefill_num_sms(14, 132, False, decode_v2=True), 64)
            # Skipped reservation (0) remains 0.
            self.assertEqual(_resolve_deepep_prefill_num_sms(0, 132, False, decode_v2=True), 0)
            # Prefill ignores decode override.
            self.assertEqual(_resolve_deepep_prefill_num_sms(64, 132, True, decode_v2=False), 64)

        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_DECODE_NUM_SMS": "0"}):
            with self.assertRaises(ValueError):
                _resolve_deepep_prefill_num_sms(14, 132, False, decode_v2=True)
        with patch.dict(os.environ, {"LIGHTLLM_DEEPEP_DECODE_PREFER_OVERLAP": "maybe"}):
            with self.assertRaises(ValueError):
                _should_prefer_deepep_overlap(decode_args, ep_decode_use_v2=True)

    def test_set_num_sms_for_deep_gemm_decode_v2_opt_in_keeps_full_deep_gemm_sms(self):
        mgr = DistributeGroupManager()

        with patch.dict(
            os.environ,
            {"LIGHTLLM_DEEPEP_DECODE_PREFER_OVERLAP": "0", "LIGHTLLM_DEEPEP_DECODE_NUM_SMS": "64"},
        ), patch.object(communication_op, "get_device_sm_count", return_value=132):
            non_overlap = _resolve_deepep_prefill_num_sms(78, 132, non_overlap_prefill=False, decode_v2=True)
            mgr.set_ep_num_sms_for_non_overlap(non_overlap)

        self.assertEqual(mgr.ep_non_overlap_num_sms, 64)


if __name__ == "__main__":
    unittest.main()
