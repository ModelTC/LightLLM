"""CPU-runnable unittest for DeepseekV41InferStateInfo GraphMode handling (#1763)."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.models.deepseek_v4 import infer_struct as dsv4_infer_struct
from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo


def _make_fake_model():
    return SimpleNamespace(
        args=SimpleNamespace(enable_ep_moe=True),
        config={"compress_ratios": [0]},
        layers_infer=[SimpleNamespace(layer_num_=0, compress_ratio=0)],
        att_state_manager=None,
        att_state_role="main",
        _cos_cached_sliding=torch.ones((16, 4)),
        _sin_cached_sliding=torch.zeros((16, 4)),
        _cos_cached_compress=torch.ones((16, 4)),
        _sin_cached_compress=torch.zeros((16, 4)),
        dsv4_workspace=object(),
        engram_hasher=SimpleNamespace(compute_embedding_row_ids=lambda _state: None),
        graph=None,
    )


def _run_extra_state(graph_mode: GraphMode):
    state = DeepseekV41InferStateInfo()
    state.is_prefill = False
    state.graph_mode = graph_mode
    state.batch_size = 3
    state.max_kv_seq_len = 8
    state.b_req_idx = torch.tensor([1, 99, 2], dtype=torch.int32)
    state.b_seq_len = torch.tensor([4, 1, 6], dtype=torch.int32)
    state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=99)
    state.mtp_draft_input_hiddens = None

    model = _make_fake_model()

    def _fake_base_init(self, _model):
        self.position_ids = self.b_seq_len - 1

    with (
        patch.object(dsv4_infer_struct.InferStateInfo, "init_some_extra_state", _fake_base_init),
        patch.object(
            dsv4_infer_struct,
            "gather_rope_tables",
            side_effect=lambda pos, tables: tuple(t[pos] for t in tables),
        ),
        patch.object(DeepseekV41InferStateInfo, "_init_swa_metadata", return_value=None),
    ):
        state.init_some_extra_state(model)
    return state


class TestDeepseekV41InferStateGraphMode(unittest.TestCase):
    def test_decode_moe_valid_rows_respects_graph_mode(self):
        # Under CAPTURE, HOLD requests retain valid=True for representative GEMM tuning/capture.
        st_cap = _run_extra_state(GraphMode.CAPTURE)
        self.assertEqual(st_cap.dsv4_moe_valid_rows.tolist(), [True, True, True])

        # Under EAGER and REPLAY, HOLD_REQUEST_ID (99) is masked out.
        st_eager = _run_extra_state(GraphMode.EAGER)
        self.assertEqual(st_eager.dsv4_moe_valid_rows.tolist(), [True, False, True])

        st_replay = _run_extra_state(GraphMode.REPLAY)
        self.assertEqual(st_replay.dsv4_moe_valid_rows.tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
