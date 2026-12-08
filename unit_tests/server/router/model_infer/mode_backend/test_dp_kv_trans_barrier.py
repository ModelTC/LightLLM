"""Regression tests for node-wide Gloo kv_trans vote & overlap_stream fencing."""

from types import SimpleNamespace

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl


@pytest.mark.parametrize(
    "transfer_tasks,global_has_transfer,support_overlap",
    [
        ([], False, True),
        ([], True, True),
        ([object()], True, True),
        ([], False, False),
        ([object()], True, False),
    ],
)
def test_init_reqs_gloo_vote_fences_overlap_only_when_any_rank_transfers(
    monkeypatch, transfer_tasks, global_has_transfer, support_overlap
):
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

    def fake_all_reduce(tensor, op=None, group=None):
        events.append(("gloo_vote", int(tensor.item()), group))
        tensor[0] = 1 if global_has_transfer else 0

    monkeypatch.setattr(dp_impl, "g_infer_context", fake_ctx)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake_current_stream)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda group=None: events.append(("barrier", group)),
    )

    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=False)
    backend.dp_rank_in_node = 0
    backend.support_overlap = support_overlap
    backend.node_gloo_group = "node_gloo_group"
    backend.node_nccl_group = "node_nccl_group"
    backend.prefill_timelog = None
    backend._copy_req_token_indexes_to_gpu = lambda reqs: events.append(("copy_idx_gpu", len(reqs)))
    backend.dp_kv_shared_module = SimpleNamespace(
        fill_reqs_info=lambda reqs: events.append("fill_reqs_info"),
        build_shared_kv_trans_tasks=lambda reqs, req_dp_ranks: transfer_tasks,
        kv_trans=lambda trans_tasks: events.append(("kv_trans", len(trans_tasks))),
    )

    req_ids = backend._init_reqs([(101, None, None, 0), (102, None, None, 1)])
    assert req_ids == [101]

    expected = []
    if support_overlap:
        expected.append(("wait_stream", True))
    expected.extend(
        [
            ("add_reqs", True),
            "fill_reqs_info",
            ("gloo_vote", 1 if transfer_tasks else 0, "node_gloo_group"),
        ]
    )
    if global_has_transfer:
        expected.append(("copy_idx_gpu", 2))
        if support_overlap:
            expected.append("overlap_sync")
        expected.append(("barrier", "node_nccl_group"))
        expected.append(("kv_trans", len(transfer_tasks)))
    expected.append(("filter", [102], False))
    assert events == expected
