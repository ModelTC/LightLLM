"""CPU-runnable unittest suite for PD Prefill CPU-GPU overlap safety fences."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl_module
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
    prefill_impl_for_dp as prefill_dp_module,
)


def _make_pd_prefill_node(support_overlap: bool = True):
    node = prefill_dp_module.PDDPChunkedForPrefillNode.__new__(prefill_dp_module.PDDPChunkedForPrefillNode)
    node.support_overlap = support_overlap
    node.is_pd_prefill_mode = True
    node.is_master_in_dp = True
    node.args = SimpleNamespace(
        pd_kv_page_size=8192,
        page_size=256,
        enable_dp_prompt_cache_fetch=True,
        enable_cpu_cache=False,
    )
    node.dp_rank_in_node = 0
    node.node_nccl_group = object()
    return node


class TestPDPrefillOverlap(unittest.TestCase):
    def setUp(self):
        self._orig = os.environ.get(prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV)
        os.environ.pop(prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV, None)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        if self._orig is None:
            os.environ.pop(prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV, None)
        else:
            os.environ[prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV] = self._orig

    def test_default_off_and_env_parsing(self):
        self.assertFalse(prefill_dp_module._is_prefill_overlap_enabled())
        os.environ[prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV] = "1"
        self.assertTrue(prefill_dp_module._is_prefill_overlap_enabled())
        os.environ[prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV] = "0"
        self.assertFalse(prefill_dp_module._is_prefill_overlap_enabled())
        os.environ[prefill_dp_module.PREFILL_ENABLE_OVERLAP_ENV] = "maybe"
        with self.assertRaises(ValueError):
            prefill_dp_module._is_prefill_overlap_enabled()

    def test_init_reqs_cross_dp_kv_trans_fences_peer_overlap_streams(self):
        order = []
        fake_overlap_stream = SimpleNamespace(synchronize=lambda: order.append("overlap_sync"))
        fake_current_stream = SimpleNamespace(
            wait_stream=lambda stream: order.append(("wait_overlap", stream is fake_overlap_stream))
        )

        # 1) Local empty + global vote == 0 under overlap=True: waits overlap before add_reqs,
        #    but skips GPU index upload, overlap_sync, NCCL barrier, and kv_trans completely!
        node = _make_pd_prefill_node(support_overlap=True)
        node.node_gloo_group = "node_gloo_group"
        node.node_nccl_group = "node_nccl_group"
        node._copy_req_token_indexes_to_gpu = lambda reqs: order.append("copy_idx_gpu")
        node.dp_kv_shared_module = SimpleNamespace(
            fill_reqs_info=lambda reqs: None,
            build_shared_kv_trans_tasks=lambda reqs, req_dp_ranks: [],
            kv_trans=lambda trans_tasks: order.append("kv_trans"),
        )
        fake_ctx = SimpleNamespace(
            get_overlap_stream=lambda: fake_overlap_stream,
            add_reqs=lambda reqs, init_prefix_cache=True: (order.append("add_reqs"), [])[1],
            _filter=lambda finished_request_ids, modify_shm_finish_state=False: None,
        )

        def _vote_zero(tensor, op=None, group=None):
            order.append(("gloo_vote", group))
            tensor[0] = 0

        def _vote_one(tensor, op=None, group=None):
            order.append(("gloo_vote", group))
            tensor[0] = 1

        with (
            patch.object(dp_impl_module, "g_infer_context", fake_ctx),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=fake_current_stream),
            patch("torch.distributed.all_reduce", side_effect=_vote_zero),
            patch("torch.distributed.barrier", side_effect=lambda **kw: order.append(("barrier", kw.get("group")))),
        ):
            node._init_reqs([(1, None, None, 0)])
        self.assertEqual(order, [("wait_overlap", True), "add_reqs", ("gloo_vote", "node_gloo_group")])

        # 2) Source-only rank (local empty, global vote == 1) under overlap=True: MUST publish
        #    GPU indexes, sync overlap_stream, enter NCCL barrier, and call kv_trans([]).
        order.clear()
        with (
            patch.object(dp_impl_module, "g_infer_context", fake_ctx),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=fake_current_stream),
            patch("torch.distributed.all_reduce", side_effect=_vote_one),
            patch("torch.distributed.barrier", side_effect=lambda **kw: order.append(("barrier", kw.get("group")))),
        ):
            node._init_reqs([(1, None, None, 0)])
        self.assertEqual(
            order,
            [
                ("wait_overlap", True),
                "add_reqs",
                ("gloo_vote", "node_gloo_group"),
                "copy_idx_gpu",
                "overlap_sync",
                ("barrier", "node_nccl_group"),
                "kv_trans",
            ],
        )

        # 3) Non-empty local transfer_tasks + global vote == 1 under overlap=True.
        order.clear()
        node.dp_kv_shared_module = SimpleNamespace(
            fill_reqs_info=lambda reqs: None,
            build_shared_kv_trans_tasks=lambda reqs, req_dp_ranks: [object()],
            kv_trans=lambda trans_tasks: order.append("kv_trans"),
        )
        with (
            patch.object(dp_impl_module, "g_infer_context", fake_ctx),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=fake_current_stream),
            patch("torch.distributed.all_reduce", side_effect=_vote_one),
            patch("torch.distributed.barrier", side_effect=lambda **kw: order.append(("barrier", kw.get("group")))),
        ):
            node._init_reqs([(1, None, None, 0)])
        self.assertEqual(
            order,
            [
                ("wait_overlap", True),
                "add_reqs",
                ("gloo_vote", "node_gloo_group"),
                "copy_idx_gpu",
                "overlap_sync",
                ("barrier", "node_nccl_group"),
                "kv_trans",
            ],
        )

        # 4) Overlap=False + global vote == 1: no wait_overlap / overlap_sync, still publishes GPU idx + barrier + kv_trans.
        order.clear()
        node.support_overlap = False
        with (
            patch.object(dp_impl_module, "g_infer_context", fake_ctx),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=fake_current_stream),
            patch("torch.distributed.all_reduce", side_effect=_vote_one),
            patch("torch.distributed.barrier", side_effect=lambda **kw: order.append(("barrier", kw.get("group")))),
        ):
            node._init_reqs([(1, None, None, 0)])
        self.assertEqual(
            order,
            ["add_reqs", ("gloo_vote", "node_gloo_group"), "copy_idx_gpu", ("barrier", "node_nccl_group"), "kv_trans"],
        )

    def test_eplb_poll_fence(self):
        order = []
        fake_overlap_stream = SimpleNamespace(synchronize=lambda: order.append("overlap_sync"))
        fake_ctx = SimpleNamespace(get_overlap_stream=lambda: fake_overlap_stream)

        # Idle EPLB: no overlap_sync.
        node = _make_pd_prefill_node(support_overlap=True)
        node.model = SimpleNamespace(
            eplb_manager=SimpleNamespace(
                in_flight=False,
                evaluation_in_flight=False,
                poll=lambda: order.append("poll"),
            )
        )
        with patch.object(dp_impl_module, "g_infer_context", fake_ctx):
            node._poll_eplb_manager()
        self.assertEqual(order, ["poll"])

        # In-flight EPLB under overlap=True: overlap_sync strictly before poll!
        order.clear()
        node.model.eplb_manager.in_flight = True
        with patch.object(dp_impl_module, "g_infer_context", fake_ctx):
            node._poll_eplb_manager()
        self.assertEqual(order, ["overlap_sync", "poll"])

        # Overlap=False: no extra overlap_sync.
        order.clear()
        node.support_overlap = False
        with patch.object(dp_impl_module, "g_infer_context", fake_ctx):
            node._poll_eplb_manager()
        self.assertEqual(order, ["poll"])


if __name__ == "__main__":
    unittest.main()
