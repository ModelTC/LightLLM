"""Unit tests for SenseNova-Decision-4B protocol, weights, post-layer, and vision preprocessing."""

import base64
from io import BytesIO
import unittest

import numpy as np
from PIL import Image
import torch

from lightllm.models.sensenova_decision.layer_infer.post_layer_infer import (
    DECISION_OUTPUT_WIDTH,
    DEFAULT_BBOX_MARKER_IDS,
    SenseNovaDecisionPostLayerInfer,
    TASK_TAG_BBOX,
    TASK_TAG_DECISION,
    TASK_TAG_INDEX,
)
from lightllm.models.sensenova_decision.layer_weights.pre_and_post_layer_weight import (
    _MLPHeadTensors,
    normalize_decision_weight_keys,
)
from lightllm.models.sensenova_decision.protocol import (
    ASSISTANT_THINK_PREFIX,
    BBOX_MARKERS,
    READOUT_MARKER,
    build_decision_labels,
    format_question_answer,
    prepare_questions,
)
from lightllm.models.sensenova_decision.stateless_state import StatelessFullAttentionState
from lightllm.models.sensenova_decision.vision import (
    GPUVisionEmbedCache,
    preprocess_image_bytes_cpu,
)


def _make_png_b64(width=64, height=64, mode="RGB", color=(128, 64, 32)) -> str:
    img = Image.new(mode, (width, height), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestSenseNovaDecisionProtocol(unittest.TestCase):
    def setUp(self):
        self.labels = build_decision_labels(tokenizer=None, model_cfg={}, num_classes=255)

    def test_native_multiquestion_prompt_and_formatting(self):
        payload = {
            "state": "A box contains three red apples and no bananas.",
            "questions": {
                "choose": {
                    "type": "choice",
                    "instructions": "What fruit is in the box?",
                    "criteria": {"apple": "apples", "banana": "bananas", "orange": "oranges"},
                },
                "verify": {
                    "type": "noul",
                    "instructions": "Does the box contain bananas?",
                    "criteria": {"false": "No", "true": "Yes"},
                },
                "rate": {
                    "type": "score",
                    "instructions": "How strong is the evidence?",
                    "criteria": ["No evidence", "Unclear evidence", "Clear evidence"],
                },
            },
        }
        pqs = prepare_questions(payload, labels=self.labels)
        self.assertEqual([pq.qid for pq in pqs], ["choose", "verify", "rate"])
        for pq in pqs:
            self.assertTrue(pq.prompt.endswith(ASSISTANT_THINK_PREFIX + READOUT_MARKER))

        # Format choice
        row = [0.0] * 256
        row[0], row[1], row[2] = 5.0, 0.0, 0.0
        ans_choice = format_question_answer(pqs[0], row)
        self.assertEqual(ans_choice["type"], "choice")
        self.assertEqual(ans_choice["choice"], "apple")
        self.assertGreater(ans_choice["confidence"], 0.95)

        # Format noul (criteria keys order is ["false", "true"])
        row_noul = [0.0] * 256
        row_noul[0], row_noul[1] = 4.0, -4.0
        ans_noul = format_question_answer(pqs[1], row_noul)
        self.assertEqual(ans_noul["type"], "noul")
        self.assertLess(ans_noul["noul"], 0.01)

        # Format score
        row_score = [0.0] * 256
        row_score[0], row_score[1], row_score[2] = -5.0, -5.0, 5.0
        ans_score = format_question_answer(pqs[2], row_score)
        self.assertEqual(ans_score["type"], "score")
        self.assertAlmostEqual(ans_score["score"], 2.0, places=2)
        self.assertEqual(ans_score["legend"]["2"], "Clear evidence")

    def test_jev_1_14_assets_and_box_roundtrip(self):
        b64 = _make_png_b64(64, 64)
        jev_payload = {
            "assets": {"img_0": {"type": "image", "format": "png", "data_base64": b64}},
            "state": "Look at <asset:img_0> carefully.",
            "questions": {
                "loc": {"type": "box", "instructions": "find the apple"},
            },
        }
        pqs = prepare_questions(jev_payload, labels=self.labels)
        self.assertEqual(len(pqs), 1)
        pq = pqs[0]
        self.assertEqual(pq.kind, "bbox")
        self.assertEqual(pq.original_type, "box")
        self.assertEqual(len(pq.images), 1)
        self.assertTrue(pq.images[0].startswith("data:image/png;base64,"))
        self.assertTrue(pq.prompt.endswith(ASSISTANT_THINK_PREFIX + "\n".join(BBOX_MARKERS)))

        row = [0.0] * 256
        row[0:5] = [0.1, 0.2, 0.8, 0.9, 0.87]
        row[TASK_TAG_INDEX] = TASK_TAG_BBOX
        ans = format_question_answer(pq, row, force_jev_official=False)
        self.assertEqual(ans["type"], "box")
        self.assertEqual(ans["box"], {"left": 0.1, "top": 0.2, "right": 0.8, "bottom": 0.9})
        self.assertAlmostEqual(ans["confidence"], 0.87, places=5)
        self.assertEqual(ans["confidence_type"], "predicted_iou")


class TestSenseNovaDecisionWeightsAndPostLayer(unittest.TestCase):
    def setUp(self):
        import os

        os.environ.setdefault("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
        os.environ.setdefault("LIGHTLLM_DP_WORLD_SIZE", "1")
        os.environ.setdefault("LIGHTLLM_CURRENT_GLOBAL_RANK", "0")
        os.environ.setdefault("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
        os.environ.setdefault("LIGHTLLM_CURRENT_RANK_IN_NODE", "0")
        os.environ.setdefault("LIGHTLLM_NODE_WORLD_SIZE", "1")

    def test_normalize_weight_keys(self):
        weights = {
            "model.model.language_model.embed_tokens.weight": 1,
            "model.model.language_model.layers.0.linear_attn.A_log": 2,
            "model.lm_head.weight": 3,
            "model.bbox_head.in_proj.weight": 4,
            "model.bbox_confidence_head.out_proj.bias": 5,
        }
        normalize_decision_weight_keys(weights)
        self.assertIn("model.embed_tokens.weight", weights)
        self.assertIn("model.layers.0.linear_attn.A_log", weights)
        self.assertIn("lm_head.weight", weights)
        self.assertIn("bbox_head.in_proj.weight", weights)
        self.assertIn("bbox_confidence_head.out_proj.bias", weights)

    def test_mixed_decision_and_bbox_post_layer(self):
        hidden_dim = 16
        num_classes = 8

        class _FakeNorm:
            def __call__(self, input, eps, alloc_func=None):
                return input

        class _FakeLayerWeight:
            def __init__(self):
                self.final_norm_weight_ = _FakeNorm()
                self.decision_lm_head_weight_ = torch.randn(num_classes, hidden_dim)
                self.bbox_enabled_ = True
                self.bbox_confidence_enabled_ = True
                self.bbox_head_ = _MLPHeadTensors(
                    norm_weight=torch.ones(hidden_dim),
                    norm_bias=torch.zeros(hidden_dim),
                    in_proj_weight=torch.randn(8, hidden_dim),
                    in_proj_bias=torch.zeros(8),
                    out_proj_weight=torch.randn(1, 8),
                    out_proj_bias=torch.zeros(1),
                )
                self.bbox_confidence_head_ = _MLPHeadTensors(
                    norm_weight=torch.ones(hidden_dim),
                    norm_bias=torch.zeros(hidden_dim),
                    in_proj_weight=torch.randn(8, 4 * hidden_dim),
                    in_proj_bias=torch.zeros(8),
                    out_proj_weight=torch.randn(1, 8),
                    out_proj_bias=torch.zeros(1),
                )

        class _FakeInferState:
            def __init__(self, input_ids, seq_lens):
                self.is_prefill = True
                self.batch_size = len(seq_lens)
                self.input_ids = torch.tensor(input_ids, dtype=torch.long)
                self.b_seq_len = torch.tensor(seq_lens, dtype=torch.int32)
                self.b_ready_cache_len = torch.zeros(len(seq_lens), dtype=torch.int32)

        # Seq 0: decision (len 5), Seq 1: bbox with newline separators (len 10), Seq 2: decision (len 4)
        nl = 198
        x1, y1, x2, y2 = DEFAULT_BBOX_MARKER_IDS
        seq0 = [10, 11, 12, 13, 248061]
        seq1 = [20, 21, 22, x1, nl, y1, nl, x2, nl, y2]
        seq2 = [30, 31, 32, 248061]
        infer_state = _FakeInferState(seq0 + seq1 + seq2, [len(seq0), len(seq1), len(seq2)])
        hidden = torch.randn(len(seq0) + len(seq1) + len(seq2), hidden_dim)

        post = SenseNovaDecisionPostLayerInfer({"rms_norm_eps": 1e-6, "vocab_size": 248320, "n_embed": hidden_dim})
        lw = _FakeLayerWeight()
        out = post.token_forward(hidden, infer_state, lw).logits

        self.assertEqual(tuple(out.shape), (3, DECISION_OUTPUT_WIDTH))
        self.assertEqual(float(out[0, TASK_TAG_INDEX]), TASK_TAG_DECISION)
        self.assertEqual(float(out[1, TASK_TAG_INDEX]), TASK_TAG_BBOX)
        self.assertEqual(float(out[2, TASK_TAG_INDEX]), TASK_TAG_DECISION)

        # Verify bbox coordinates are canonicalized (x1<=x2, y1<=y2) and in [0, 1]
        bx1, by1, bx2, by2, conf = out[1, 0:5].tolist()
        self.assertLessEqual(bx1, bx2)
        self.assertLessEqual(by1, by2)
        for v in (bx1, by1, bx2, by2, conf):
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_stateless_state_and_vision_preprocess(self):
        st = StatelessFullAttentionState((3, 7, 11))
        self.assertEqual(st.get_token_bytes(), 0)
        st.allocate_storage(262144)
        self.assertEqual(st.token_capacity, 262144)

        raw = base64.b64decode(_make_png_b64(320, 240, mode="RGBA", color=(255, 0, 0, 128)))
        patches, grid_thw, grid_thwd, token_num, md5 = preprocess_image_bytes_cpu(raw)
        self.assertEqual(patches.dtype, np.float16)
        self.assertEqual(patches.shape[0], grid_thw[0] * grid_thw[1] * grid_thw[2])
        self.assertEqual(patches.shape[1], 3 * 2 * 16 * 16)
        self.assertEqual(token_num, (grid_thw[1] // 2) * (grid_thw[2] // 2))
        self.assertEqual(len(md5), 32)

        cache = GPUVisionEmbedCache(max_bytes=1024)
        t1 = torch.zeros(128, dtype=torch.float32)  # 512B
        t2 = torch.ones(128, dtype=torch.float32)   # 512B
        t3 = torch.full((128,), 2.0, dtype=torch.float32)  # 512B -> evicts t1
        cache.put("a", t1)
        cache.put("b", t2)
        self.assertIsNotNone(cache.get("a"))  # touch a -> b becomes LRU
        cache.put("c", t3)
        self.assertIsNone(cache.get("b"))
        self.assertIsNotNone(cache.get("a"))
        self.assertIsNotNone(cache.get("c"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel verification")
    def test_fused_triton_ops_cuda(self):
        from lightllm.models.sensenova_decision.triton_kernel import (
            fused_add_rmsnorm_fwd,
            fused_causal_conv1d_split_qk_l2norm_v,
            rmsnorm_single_pass_fwd,
        )

        lens = [1, 3, 4, 5, 198, 256]
        T = sum(lens)
        cu = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(len(lens))], device="cuda", dtype=torch.int32)
        buf = torch.randn(T, 12352, device="cuda", dtype=torch.bfloat16)
        mixed_qkv = buf[:, :8192]
        w = torch.randn(8192, 4, device="cuda", dtype=torch.bfloat16) * 0.5
        q_f, k_f, v_f = fused_causal_conv1d_split_qk_l2norm_v(mixed_qkv, w, None, cu, 16, 32, 128, "silu")
        self.assertEqual(tuple(q_f.shape), (1, T, 16, 128))
        self.assertEqual(tuple(k_f.shape), (1, T, 16, 128))
        self.assertEqual(tuple(v_f.shape), (1, T, 32, 128))
        self.assertTrue(torch.isfinite(q_f).all().item())
        self.assertTrue(torch.isfinite(k_f).all().item())
        self.assertTrue(torch.isfinite(v_f).all().item())

        # Reference depthwise causal conv1d + silu + l2norm in PyTorch fp32
        x_fp32 = mixed_qkv.float()
        w_fp32 = w.float()
        y_ref = torch.zeros_like(x_fp32)
        offset = 0
        for L in lens:
            xs = x_fp32[offset : offset + L]  # [L, 8192]
            acc = xs * w_fp32[:, 3]
            if L > 1:
                acc[1:] += xs[:-1] * w_fp32[:, 2]
            if L > 2:
                acc[2:] += xs[:-2] * w_fp32[:, 1]
            if L > 3:
                acc[3:] += xs[:-3] * w_fp32[:, 0]
            y_ref[offset : offset + L] = torch.nn.functional.silu(acc)
            offset += L
        q_r = y_ref[:, :2048].view(1, T, 16, 128)
        q_r = (q_r * torch.rsqrt((q_r * q_r).sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()
        k_r = y_ref[:, 2048:4096].view(1, T, 16, 128)
        k_r = (k_r * torch.rsqrt((k_r * k_r).sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()
        v_r = y_ref[:, 4096:].view(1, T, 32, 128).bfloat16()
        self.assertLess((q_f - q_r).abs().max().item(), 0.02)
        self.assertLess((k_f - k_r).abs().max().item(), 0.02)
        self.assertLess((v_f - v_r).abs().max().item(), 0.05)

        # Fused add + rmsnorm & single-pass rmsnorm
        d = torch.randn(T, 2560, device="cuda", dtype=torch.bfloat16)
        r = torch.randn(T, 2560, device="cuda", dtype=torch.bfloat16)
        nw = torch.randn(2560, device="cuda", dtype=torch.bfloat16)
        r_ref = r + d
        y_norm_ref = (r_ref.float() * torch.rsqrt(r_ref.float().pow(2).mean(-1, keepdim=True) + 1e-6) * nw.float()).bfloat16()
        d2, r2 = d.clone(), r.clone()
        y_fused = fused_add_rmsnorm_fwd(d2, r2, nw, 1e-6, out=d2)
        y_single = rmsnorm_single_pass_fwd(r_ref, nw, 1e-6)
        self.assertEqual((r2 - r_ref).abs().max().item(), 0.0)
        self.assertLess((y_fused - y_norm_ref).abs().max().item(), 0.05)
        self.assertLess((y_single - y_norm_ref).abs().max().item(), 0.05)

    def test_prefill_cudagraph_meta_layout_and_override(self):
        import numpy as np
        from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.index import (
            override_chunk_meta,
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )
        from lightllm.models.sensenova_decision.prefill_cudagraph import (
            compute_bucket_layout,
            fill_graph_varlen_meta_numpy,
            parse_prefill_graph_buckets,
        )

        self.assertEqual(parse_prefill_graph_buckets("512, 256, 1024, 256"), (256, 512, 1024))

        for bucket_tokens in (256, 512, 1024, 2048, 4096):
            max_batch, nt_fixed = compute_bucket_layout(bucket_tokens)
            # Worst-case fragmented batch: max_batch - 1 sequences totaling bucket_tokens
            # with many non-aligned lengths (65, 1, 1, ...) maximizes sum(ceil(L_i / 64)).
            b_real = max_batch - 1
            lens = [1] * b_real
            lens[0] += bucket_tokens - b_real
            cu = np.zeros((max_batch + 1,), dtype=np.int32)
            ci = np.zeros((nt_fixed, 2), dtype=np.int32)
            co = np.zeros((max_batch + 1,), dtype=np.int32)

            real_nt = fill_graph_varlen_meta_numpy(lens, max_batch, nt_fixed, cu, ci, co)
            self.assertLess(real_nt, nt_fixed)
            self.assertEqual(int(cu[0]), 0)
            self.assertEqual(int(cu[b_real]), bucket_tokens)
            self.assertEqual(int(cu[max_batch]), bucket_tokens)
            # Dummy slot must be empty and its chunk_offset strictly < nt_fixed.
            self.assertEqual(int(cu[max_batch] - cu[max_batch - 1]), 0)
            self.assertEqual(int(co[max_batch - 1]), real_nt)
            self.assertLess(int(co[max_batch - 1]), nt_fixed)
            self.assertTrue(np.all(ci[real_nt:, 0] == max_batch - 1))
            self.assertTrue(np.all(ci[real_nt:, 1] == 0))

        # Verify thread-local override_chunk_meta intercepts matching (cu, chunk_size) and restores cleanly.
        cu_t = torch.tensor([0, 100, 100], dtype=torch.int32)
        ci_t = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.int32)
        co_t = torch.tensor([0, 2, 2], dtype=torch.int32)
        with override_chunk_meta(cu_t, ci_t, co_t, chunk_size=64):
            self.assertIs(prepare_chunk_indices(cu_t, 64), ci_t)
            self.assertIs(prepare_chunk_offsets(cu_t, 64), co_t)
            # Different chunk_size must fall back to regular computation.
            ci_16 = prepare_chunk_indices(cu_t, 16)
            self.assertIsNot(ci_16, ci_t)
            self.assertEqual(ci_16.shape[0], 7)
        # After context exit, override is cleared.
        self.assertIsNot(prepare_chunk_indices(cu_t, 64), ci_t)

    def test_build_decision_cpu_meta_matches_gpu_classifier(self):
        from lightllm.models.sensenova_decision.layer_infer.post_layer_infer import (
            DEFAULT_BBOX_MARKER_IDS,
            SenseNovaDecisionPostLayerInfer,
            build_decision_cpu_meta,
        )

        m = DEFAULT_BBOX_MARKER_IDS
        seq0 = [10, 20, 30, 40]  # decision
        seq1 = [10, 20, m[0], 198, m[1], 198, m[2], 198, m[3]]  # bbox
        seq2 = [10, m[0], m[3]]  # too short for bbox -> decision
        input_ids = torch.tensor(seq0 + seq1 + seq2, dtype=torch.int64)
        seq_lens = [len(seq0), len(seq1), len(seq2)]
        start_locs = [0, len(seq0), len(seq0) + len(seq1)]

        meta = build_decision_cpu_meta(
            input_ids_cpu=input_ids,
            seq_lens=seq_lens,
            start_locs=start_locs,
            bbox_enabled=True,
            bbox_marker_ids=m,
        )
        post = SenseNovaDecisionPostLayerInfer(
            {"decision_bbox_marker_ids": list(m), "rms_norm_eps": 1e-6, "vocab_size": 256, "n_embed": 2560}
        )
        ends = torch.cumsum(torch.tensor(seq_lens, dtype=torch.long), dim=0)
        d_rows, d_idx, b_rows, b_idx = post._classify_batch_tasks(
            input_ids=input_ids,
            ends=ends,
            seq_lens=torch.tensor(seq_lens, dtype=torch.long),
            bbox_enabled=True,
        )
        self.assertEqual(meta.decision_rows, d_rows)
        self.assertEqual(meta.decision_token_indices, d_idx)
        self.assertEqual(meta.bbox_rows, b_rows)
        self.assertEqual(meta.bbox_token_indices, b_idx)
        self.assertEqual(meta.decision_rows, [0, 2])
        self.assertEqual(meta.bbox_rows, [1])
        self.assertEqual(meta.bbox_token_indices, [4 + 2, 4 + 4, 4 + 6, 4 + 8])


if __name__ == "__main__":
    unittest.main()
