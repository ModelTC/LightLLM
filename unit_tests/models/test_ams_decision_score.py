"""Unit tests & golden MsgPack fixtures for AMS <-> LightLLM Decision (Jev 1.14) v1 protocol."""

import unittest
import uuid

import numpy as np

from lightllm.models.sensenova_decision.ams_protocol import (
    CONTENT_TYPE_MSGPACK,
    DecisionErrorCode,
    DecisionProtocolError,
    MAX_BODY_BYTES,
    PROTOCOL_VERSION_V1,
    decode_msgpack,
    encode_msgpack,
    format_ams_branch_output,
    pack_tensor_pack_v1_lz4,
    pack_u32_le,
    parse_and_validate_score_request,
    restore_prepared_tensors_numpy,
)

IMAGE_PAD_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653


class TestAMSDecisionProtocolV1(unittest.TestCase):
    def _make_text_shared_prefix_request(self, *, return_raw_logits: bool = True) -> dict:
        return {
            "version": PROTOCOL_VERSION_V1,
            "request_id": str(uuid.uuid4()),
            "media": [],
            "execution_mode": {
                "mode": "shared_prefix",
                "prefix_ids_le": pack_u32_le([10, 20, 30, 40]),
                "prefix_media": [],
                "prefix_fingerprints": [111111111, 222222222],
            },
            "branches": [
                {
                    "branch_id": 0,
                    "token_ids_le": pack_u32_le([50, 60]),
                    "media": [],
                    "readout": {"type": "classification_head", "num_classes": 3},
                },
                {
                    "branch_id": 1,
                    "token_ids_le": pack_u32_le([70, 80, 90]),
                    "media": [],
                    "readout": {"type": "multi_way_readout", "num_ways": 5},
                },
                {
                    "branch_id": 2,
                    "token_ids_le": pack_u32_le([100]),
                    "media": [],
                    "readout": {"type": "scalar_head"},
                },
            ],
            "return_raw_logits": return_raw_logits,
        }

    def test_golden_text_shared_prefix_and_raw_logits(self):
        req_dict = self._make_text_shared_prefix_request(return_raw_logits=True)
        body = encode_msgpack(req_dict)

        parsed = parse_and_validate_score_request(
            body,
            CONTENT_TYPE_MSGPACK,
            max_seq_len=262144,
            image_pad_token_id=IMAGE_PAD_ID,
            max_decision_classes=255,
            bbox_enabled=True,
        )
        self.assertEqual(parsed.request_id, req_dict["request_id"])
        self.assertEqual(parsed.execution_mode, "shared_prefix")
        self.assertEqual(parsed.prefix_fingerprints, [111111111, 222222222])
        self.assertTrue(parsed.return_raw_logits)
        self.assertEqual(len(parsed.branches), 3)
        self.assertEqual(parsed.branches[0].full_token_ids.tolist(), [10, 20, 30, 40, 50, 60])
        self.assertEqual(parsed.branches[1].full_token_ids.tolist(), [10, 20, 30, 40, 70, 80, 90])

        # Verify output formatting + raw_logits_le f32 bin roundtrip
        raw_scores = [0.25, 1.5, -0.75, 2.0, 0.1] + [0.0] * 251
        out0 = format_ams_branch_output(parsed.branches[0], raw_scores, return_raw_logits=True)
        self.assertEqual(out0["branch_id"], 0)
        self.assertEqual(out0["output"]["type"], "scores")
        self.assertEqual(out0["output"]["values"], [0.25, 1.5, -0.75])
        decoded_logits = np.frombuffer(out0["raw_logits_le"], dtype="<f4").tolist()
        self.assertEqual(decoded_logits, [0.25, 1.5, -0.75])

        # Verify scalar_head returns length 1
        out2 = format_ams_branch_output(parsed.branches[2], raw_scores, return_raw_logits=False)
        self.assertEqual(out2["output"]["values"], [0.25])
        self.assertNotIn("raw_logits_le", out2)

    def test_golden_prepared_media_lz4_and_box_invariants(self):
        # Build realistic tensor-pack-v1 (bf16 pixel_values + inline i64 [1, 3] image_grid_thw)
        grid_thw = np.array([[1, 4, 4]], dtype=np.int64)  # merged 2x2 -> 4 image_pad tokens
        # 16 patches x 1536 dims in bf16 (stored as uint16 bit pattern)
        pix_bf16_u16 = np.arange(16 * 1536, dtype=np.uint16).reshape(16, 1536)
        lz4_bytes, decoded_bytes, descs = pack_tensor_pack_v1_lz4(
            {
                "pixel_values": (pix_bf16_u16, "bf16"),
                "image_grid_thw": (grid_thw, "i64"),
            }
        )

        # Prefix has: [1, VISION_START, IMAGE_PAD x 4, VISION_END, 2]
        prefix_ids = [1, VISION_START_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, VISION_END_ID, 2]
        req_dict = {
            "version": 1,
            "request_id": str(uuid.uuid4()),
            "media": [
                {
                    "kind": "prepared_read_grant",
                    "media_key": "fg_media_abc123",
                    "url": "http://127.0.0.1:9999/media/fg_media_abc123.lz4",
                    "encoded_bytes": len(lz4_bytes),
                    "decoded_bytes": decoded_bytes,
                    "tensors": descs,
                }
            ],
            "execution_mode": {
                "mode": "shared_prefix",
                "prefix_ids_le": pack_u32_le(prefix_ids),
                "prefix_media": [
                    {
                        "occurrence_id": 0,
                        "media_idx": 0,
                        "expanded_range": [1, 7],
                        "feature_segments": [
                            {"token_start": 2, "length": 4, "encoder_item": 0, "feature_start": 0}
                        ],
                    }
                ],
                "prefix_fingerprints": [987654321],
            },
            "branches": [
                {
                    "branch_id": 7,
                    "token_ids_le": pack_u32_le([99, 100]),
                    "media": [],
                    "readout": {"type": "box"},
                }
            ],
            "return_raw_logits": False,
        }

        body = encode_msgpack(req_dict)
        parsed = parse_and_validate_score_request(
            body,
            CONTENT_TYPE_MSGPACK,
            max_seq_len=262144,
            image_pad_token_id=IMAGE_PAD_ID,
            max_decision_classes=255,
            bbox_enabled=True,
        )
        self.assertEqual(parsed.media[0].inline_grid_thw, (1, 4, 4))
        self.assertEqual(parsed.branches[0].media_bindings[0].feature_segments[0].token_start, 2)

        # Verify LZ4 decompression & exact bit-for-bit BF16 restoration
        restored = restore_prepared_tensors_numpy(parsed.media[0], lz4_bytes, parsed.request_id)
        restored_pix, pix_dtype = restored["pixel_values"]
        restored_grid, grid_dtype = restored["image_grid_thw"]
        self.assertEqual(pix_dtype, "bf16")
        self.assertEqual(grid_dtype, "i64")
        np.testing.assert_array_equal(restored_pix, pix_bf16_u16)
        np.testing.assert_array_equal(restored_grid, grid_thw)

        # Verify box output preserves confidence=None when model doesn't provide confidence (negative sentinel)
        box_no_conf = format_ams_branch_output(parsed.branches[0], [0.1, 0.2, 0.5, 0.8, -1.0])
        self.assertEqual(box_no_conf["output"]["type"], "box")
        self.assertIn("confidence", box_no_conf["output"])
        self.assertIsNone(box_no_conf["output"]["confidence"])
        self.assertAlmostEqual(box_no_conf["output"]["left"], 0.1, places=5)
        self.assertAlmostEqual(box_no_conf["output"]["top"], 0.2, places=5)
        self.assertAlmostEqual(box_no_conf["output"]["right"], 0.5, places=5)
        self.assertAlmostEqual(box_no_conf["output"]["bottom"], 0.8, places=5)

        # Verify MsgPack roundtrip preserves null confidence explicitly
        wire = decode_msgpack(encode_msgpack(box_no_conf))
        self.assertIn("confidence", wire["output"])
        self.assertIsNone(wire["output"]["confidence"])

    def test_error_codes_and_fail_closed_validation(self):
        valid_body = encode_msgpack(self._make_text_shared_prefix_request())

        # 1. Wrong Content-Type -> 415 invalid_request
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(valid_body, "application/json", max_seq_len=1024, image_pad_token_id=IMAGE_PAD_ID)
        self.assertEqual(ctx.exception.status_code, 415)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.INVALID_REQUEST)

        # 2. Body > 16 MiB -> 413 invalid_request
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(
                b"\x00" * (MAX_BODY_BYTES + 1), CONTENT_TYPE_MSGPACK, max_seq_len=1024, image_pad_token_id=IMAGE_PAD_ID
            )
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.INVALID_REQUEST)

        # 3. Unknown version -> 400 unsupported_version (fail-closed)
        bad_ver = encode_msgpack({"version": 2, "request_id": "req-v2"})
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(bad_ver, CONTENT_TYPE_MSGPACK, max_seq_len=1024, image_pad_token_id=IMAGE_PAD_ID)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.UNSUPPORTED_VERSION)
        self.assertEqual(ctx.exception.request_id, "req-v2")

        # 4. Bad u32 bin length (not multiple of 4) -> 400 invalid_request
        bad_bin = self._make_text_shared_prefix_request()
        bad_bin["branches"][0]["token_ids_le"] = b"\x01\x02\x03"
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(
                encode_msgpack(bad_bin), CONTENT_TYPE_MSGPACK, max_seq_len=1024, image_pad_token_id=IMAGE_PAD_ID
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.INVALID_REQUEST)

        # 5. Context limit exceeded -> 400 context_limit_exceeded
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(valid_body, CONTENT_TYPE_MSGPACK, max_seq_len=5, image_pad_token_id=IMAGE_PAD_ID)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.CONTEXT_LIMIT_EXCEEDED)

        # 6. Unsupported readout (box on NLI checkpoint) -> 400 unsupported_readout
        box_req = {
            "version": 1,
            "request_id": "req-box",
            "media": [],
            "execution_mode": {"mode": "independent"},
            "branches": [
                {
                    "branch_id": 0,
                    "token_ids_le": pack_u32_le([1, 2, 3]),
                    "media": [],
                    "readout": {"type": "box"},
                }
            ],
        }
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(
                encode_msgpack(box_req),
                CONTENT_TYPE_MSGPACK,
                max_seq_len=1024,
                image_pad_token_id=IMAGE_PAD_ID,
                bbox_enabled=False,
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.UNSUPPORTED_READOUT)

        # 7. feature_segments pointing to non-image_pad token -> 400 invalid_request
        grid_thw = np.array([[1, 2, 2]], dtype=np.int64)
        pix = np.zeros((4, 1536), dtype=np.uint16)
        lz4_b, dec_b, descs = pack_tensor_pack_v1_lz4({"pixel_values": (pix, "bf16"), "image_grid_thw": (grid_thw, "i64")})
        bad_seg = {
            "version": 1,
            "request_id": "req-badseg",
            "media": [
                {
                    "kind": "prepared_read_grant",
                    "media_key": "mk1",
                    "url": "http://localhost/mk1.lz4",
                    "encoded_bytes": len(lz4_b),
                    "decoded_bytes": dec_b,
                    "tensors": descs,
                }
            ],
            "execution_mode": {"mode": "independent"},
            "branches": [
                {
                    "branch_id": 0,
                    "token_ids_le": pack_u32_le([1, 2, 3, 4]),  # NOT image_pad_token_id!
                    "media": [
                        {
                            "occurrence_id": 0,
                            "media_idx": 0,
                            "expanded_range": [0, 3],
                            "feature_segments": [{"token_start": 1, "length": 1, "encoder_item": 0, "feature_start": 0}],
                        }
                    ],
                    "readout": {"type": "scalar_head"},
                }
            ],
        }
        with self.assertRaises(DecisionProtocolError) as ctx:
            parse_and_validate_score_request(
                encode_msgpack(bad_seg), CONTENT_TYPE_MSGPACK, max_seq_len=1024, image_pad_token_id=IMAGE_PAD_ID
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.INVALID_REQUEST)

        # 8. Corrupted LZ4 / concatenated frame -> 500 media_corrupted
        parsed_valid_media = parse_and_validate_score_request(
            encode_msgpack(
                {
                    "version": 1,
                    "request_id": "req-corrupt",
                    "media": [
                        {
                            "kind": "prepared_read_grant",
                            "media_key": "mk2",
                            "url": "http://localhost/mk2.lz4",
                            "encoded_bytes": len(lz4_b),
                            "decoded_bytes": dec_b,
                            "tensors": descs,
                        }
                    ],
                    "execution_mode": {"mode": "independent"},
                    "branches": [
                        {
                            "branch_id": 0,
                            "token_ids_le": pack_u32_le([IMAGE_PAD_ID]),
                            "media": [
                                {
                                    "occurrence_id": 0,
                                    "media_idx": 0,
                                    "expanded_range": [0, 1],
                                    "feature_segments": [
                                        {"token_start": 0, "length": 1, "encoder_item": 0, "feature_start": 0}
                                    ],
                                }
                            ],
                            "readout": {"type": "scalar_head"},
                        }
                    ],
                }
            ),
            CONTENT_TYPE_MSGPACK,
            max_seq_len=1024,
            image_pad_token_id=IMAGE_PAD_ID,
        )
        with self.assertRaises(DecisionProtocolError) as ctx:
            restore_prepared_tensors_numpy(parsed_valid_media.media[0], b"\x00" * len(lz4_b), "req-corrupt")
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.code, DecisionErrorCode.MEDIA_CORRUPTED)


if __name__ == "__main__":
    unittest.main()
