"""Regression test for P0-1: DP cross-rank kv_trans overlap barrier must be unconditional."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl


@pytest.mark.parametrize("transfer_tasks", [[], [object()]])
def test_init_reqs_fences_overlap_stream_and_barrier_unconditionally(monkeypatch, transfer_tasks):
    events = []
    fake_stream = SimpleNamespace(synchronize=lambda: events.append("overlap_sync"))
    fake_current_stream = SimpleNamespace(
        wait_stream=lambda stream: events.append(("wait_stream", stream is fake_stream))
    )

    def fake_add_reqs(reqs, init_prefix_cache=True):
        events.append(("add_reqs", init_prefix_cache))
        return [SimpleNamespace(req_id=r[0]) for r in reqs]

    fake_ctx = SimpleNamespace(
        add_reqs=fake_add_reqs,
        get_overlap_stream=lambda: fake_stream,
        _filter=lambda finished_request_ids, modify_shm_finish_state=False: events.append(
            ("filter", finished_request_ids, modify_shm_finish_state)
        ),
    )
    monkeypatch.setattr(dp_impl, "g_infer_context", fake_ctx)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake_current_stream)
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda group=None: events.append(("barrier", group)),
    )

    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=False)
    backend.dp_rank_in_node = 0
    backend.support_overlap = True
    backend.node_nccl_group = "node_nccl_group"
    backend.prefill_timelog = None
    backend.dp_kv_shared_module = SimpleNamespace(
        fill_reqs_info=lambda reqs: events.append("fill_reqs_info"),
        build_shared_kv_trans_tasks=lambda reqs, req_dp_ranks: transfer_tasks,
        kv_trans=lambda trans_tasks: events.append(("kv_trans", len(trans_tasks))),
    )

    req_ids = backend._init_reqs([(101, None, None, 0), (102, None, None, 1)])
    assert req_ids == [101]
    assert events == [
        ("wait_stream", True),
        ("add_reqs", True),
        "fill_reqs_info",
        "overlap_sync",
        ("barrier", "node_nccl_group"),
        ("kv_trans", len(transfer_tasks)),
        ("filter", [102], False),
    ]
