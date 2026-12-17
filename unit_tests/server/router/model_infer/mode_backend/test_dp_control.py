from types import SimpleNamespace
import threading

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import base_backend as base_backend_module
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.dp_backend.control_state import DPControlState, RunWay


@pytest.mark.parametrize("remote_veto", [False, True])
def test_dp_req_presence_uses_one_cpu_collective(monkeypatch, remote_veto):
    control_group = object()
    backend = ModeBackend.__new__(ModeBackend)
    backend.dp_control_tensor = torch.zeros(4, dtype=torch.int32, device="cpu")
    backend.shutdown_requested = threading.Event()
    calls = []

    def all_reduce(tensor, op, group, async_op):
        calls.append((tensor.tolist(), tensor.device.type, op, group, async_op))
        tensor[1] = 1
        tensor[3] = remote_veto

    monkeypatch.setattr(base_backend_module.dist_group_manager, "dp_control_group", control_group)
    monkeypatch.setattr(base_backend_module, "all_reduce", all_reduce)

    result = backend._dp_all_reduce_req_presence(prefill_reqs=[object()], decode_reqs=[], allow_early_target=True)

    assert result == (True, True, not remote_veto)
    assert calls == [
        ([1, 0, 0, 0], "cpu", torch.distributed.ReduceOp.MAX, control_group, False),
    ]


def test_new_request_readiness_uses_cpu_control_group(monkeypatch):
    control_group = object()
    backend = ModeBackend.__new__(ModeBackend)
    backend.is_master_in_node = True
    backend.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda: True)
    backend.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")
    backend.node_gloo_group = control_group
    backend.node_world_size = 8
    backend.args = SimpleNamespace(node_rank=0)
    backend.is_pd_mode = False
    calls = []

    def broadcast(tensor, src, group, async_op):
        calls.append((tensor.tolist(), tensor.device.type, src, group, async_op))

    backend._read_reqs_buffer_and_init_reqs = lambda: calls.append("read")
    monkeypatch.setattr(base_backend_module, "broadcast", broadcast)

    backend._try_read_new_reqs_normal()

    assert calls == [
        ([1], "cpu", 0, control_group, False),
        "read",
    ]


def test_aggressive_dp_control_prefers_prefill():
    state = DPControlState.__new__(DPControlState)
    state.is_aggressive_schedule = True
    state.step_count = 0

    assert state.select_run_way(has_prefill=True, has_decode=True) is RunWay.PREFILL
    assert state.select_run_way(has_prefill=False, has_decode=True) is RunWay.DECODE
    assert state.select_run_way(has_prefill=False, has_decode=False) is RunWay.PASS
    assert state.step_count == 3


def test_normal_dp_control_preserves_decode_budget():
    state = DPControlState.__new__(DPControlState)
    state.is_aggressive_schedule = False
    state.decode_max_step = 1
    state.left_decode_num = 1
    state.step_count = 0

    assert state.select_run_way(has_prefill=True, has_decode=True) is RunWay.DECODE
    assert state.select_run_way(has_prefill=True, has_decode=True) is RunWay.PREFILL
    assert state.left_decode_num == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_queue_accepts_v41_hybrid_request_manager():
    from lightllm.common.req_manager.deepseek4 import DeepseekV4ReqManager
    from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
    from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.graph = object()
    model.req_manager = DeepseekV4ReqManager.__new__(DeepseekV4ReqManager)
    backend = DPChunkedPrefillBackend.__new__(DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(
        mtp_mode="dspark",
        mtp_dynamic_verify=False,
        enable_prefill_eplb=False,
        enable_prefill_decode_mixed=False,
    )
    backend.is_hybrid_att_model = True
    backend.model = model
    backend.eos_id = [2]
    backend._enable_dspark_target_queue()
    assert backend.queue_dspark_target
    assert backend.dspark_eos_ids.tolist() == [2]


def test_control_defers_release_of_queued_request(monkeypatch):
    backend = ModeBackend.__new__(ModeBackend)
    backend.args = SimpleNamespace(enable_cpu_cache=False, enable_prefill_decode_mixed=False)
    backend.support_overlap = True
    backend._timer_merge_radix_tree = lambda: None
    backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda requests, **_: requests)
    requests = [
        SimpleNamespace(
            req_idx=i, filter_mark=True, cpu_cache_task_status=SimpleNamespace(is_not_started=lambda: False)
        )
        for i in (17, 24)
    ]
    backend._filter_not_ready_reqs = lambda ids: [req for req in requests if req.req_idx in ids]
    freed = []

    def release(finished_reqs):
        freed.extend(req.req_idx for req in finished_reqs)

    context = base_backend_module.g_infer_context
    monkeypatch.setattr(context, "get_can_alloc_token_num", lambda: 0)
    monkeypatch.setattr(context, "filter_reqs", release)
    monkeypatch.setattr(context, "cache_placement_controller", SimpleNamespace(set_req_cache_way=lambda _: None))
    monkeypatch.setattr(context, "pause_reqs", lambda *_args, **_kwargs: None)
    backend.is_master_in_dp = True

    assert backend._get_classed_reqs(req_ids=[17, 24], leased_req_indices=frozenset({17})) == ([], [], 0)
    assert freed == [24]
    assert backend._get_classed_reqs(req_ids=[17]) == ([], [], 0)
    assert freed == [24, 17]


@pytest.mark.parametrize(
    "veto",
    [
        None,
        "constrained",
        "post_handle",
        "verify_width",
        "stop_sequences",
        "sequence_capacity",
        "graph_limits",
        "graph_not_captured",
        "kv_capacity",
    ],
)
def test_dspark_kv_plan_reports_local_veto(monkeypatch, veto):
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl

    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3)
    backend.extra_post_req_handle_func = object() if veto == "post_handle" else None
    backend.draft_models = [SimpleNamespace(block_size=3)]
    backend.model = SimpleNamespace(
        graph=SimpleNamespace(
            can_run=lambda rows, seq_len: veto != "graph_limits",
            need_capture=lambda rows: veto == "graph_not_captured",
        ),
        _align_decode_batch_size=lambda rows: rows,
        req_manager=SimpleNamespace(req_to_token_indexs=SimpleNamespace(shape=(96, 256))),
    )
    req = SimpleNamespace(
        mtp_step=1 if veto == "verify_width" else 3,
        output_constraint=object() if veto == "constrained" else None,
        stop_sequences=[[42]] if veto == "stop_sequences" else [],
        cur_kv_len=250 if veto == "sequence_capacity" else 128,
        _kv_cache_alloc_need=lambda kv_end: kv_end - 128,
    )
    monkeypatch.setattr(impl.g_infer_context, "get_can_alloc_token_num", lambda: 0 if veto == "kv_capacity" else 64)
    assert backend._plan_next_dspark_kv([req]) == (([11], None) if veto in (None, "constrained") else (None, veto))


def test_continuous_decode_handoff_admits_and_drains(monkeypatch):
    import logging
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl
    from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventManager

    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend.model = SimpleNamespace(eplb_manager=None)
    backend.logger = logging.getLogger(__name__)
    backend.overlap_event_manager = OverlapEventManager()
    backend.inference_stopped = threading.Event()
    backend.classed_req_no_decode = backend.classed_req_strict_prefill = False
    backend.queue_dspark_target = backend.support_overlap = True
    backend.queue_dynamic_dspark_target = False
    backend.queued_dspark_target = None
    backend.decode_timelog = SimpleNamespace(
        start_control=lambda: None, mark_control=lambda: None, dspark_queue_decisions={}
    )
    backend.dp_control_tensor = [False, False, False, False]
    backend.control_state_machine = DPControlState.__new__(DPControlState)
    backend.control_state_machine.is_aggressive_schedule = True
    backend.control_state_machine.step_count = 0
    requests = [SimpleNamespace(req_idx=index) for index in range(2)]
    rosters = [[requests[0]], requests, [requests[1]], [requests[1]], []]
    leases, output, published, failures = [], [], [], []
    backend._try_read_new_reqs = lambda: None
    backend._plan_next_dspark_kv = lambda reqs: ([0] * len(reqs), None)
    backend._compact_queued_dspark_target = lambda queued: [
        req for req in queued.requests if req.req_idx != 0 or len(output) < 2
    ]

    def classify(leased_req_indices, **_kwargs):
        assert len(published) == len(output)
        leases.append(leased_req_indices)
        return [], rosters[len(leases) - 1], 0

    def presence(prefill_reqs, decode_reqs, allow_early_target, verify_rows=0):
        backend.dp_control_tensor[2] = len(leases) >= 4
        return bool(prefill_reqs), bool(decode_reqs), allow_early_target

    def decode(event_pack, decode_reqs, queued_target=None, next_reqs=None):
        backend.queued_dspark_target = None if next_reqs is None else SimpleNamespace(requests=next_reqs)
        output.append((tuple(req.req_idx for req in decode_reqs), queued_target is not None))
        event_pack.notify_forward_and_wait_post_handle()
        published.append(output[-1])
        event_pack.notify_pre_post_handle()

    def worker():
        try:
            backend.infer_loop()
        except BaseException as error:
            failures.append(error)

    backend._get_classed_reqs = classify
    backend._dp_all_reduce_req_presence = presence
    backend.decode_mtp = decode
    monkeypatch.setattr(impl, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(impl.torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(impl.torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(impl.g_infer_context, "get_overlap_stream", lambda: SimpleNamespace(wait_stream=lambda _: None))

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join(timeout=4)
    assert not any(thread.is_alive() for thread in workers), failures
    assert not failures
    assert output == [((0,), False), ((0,), True), ((1,), True), ((1,), True)]
    assert leases == [frozenset(), {0}, {0, 1}, {1}, frozenset()]
    assert backend.queued_dspark_target is None
    assert backend.decode_timelog.dspark_queue_decisions == {"queued": 3, "shutdown": 1}


@pytest.mark.parametrize(
    "local,origin,peer,extra,cold,expected",
    [
        (80, 144, 120, 8, False, 88),
        (80, 84, 120, 8, False, 84),
        (80, 144, 82, 8, False, 82),
        (80, 144, 120, 0, False, 80),
        (80, 144, 80, 8, False, 80),
        (80, 144, 120, 8, True, 80),
        (0, 0, 120, 8, False, 0),
    ],
)
def test_queued_peer_slack_is_bounded(local, origin, peer, extra, cold, expected):
    from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend
    from lightllm.server.router.model_infer.mtp_speculative.planner.base import SpecDecodePlan

    graph = SimpleNamespace(max_batch_size=768, need_capture=lambda n: cold)
    backend = SimpleNamespace(
        model=SimpleNamespace(graph=graph, _align_decode_batch_size=lambda n: n),
        dp_control_tensor=[0, peer, 0, 0],
        dspark_peer_extra_rows=extra,
    )
    old = SpecDecodePlan(origin, local, 5, 5)
    new = DPChunkedPrefillBackend._fill_peer_capacity(backend, old)
    assert old.dynamic_batch_size == local
    assert new == SpecDecodePlan(origin, expected, 5, 5)


def test_decode_presence_also_reports_peer_max(monkeypatch):
    backend = ModeBackend.__new__(ModeBackend)
    backend.dp_control_tensor = torch.zeros(4, dtype=torch.int32)
    backend.shutdown_requested = threading.Event()

    def reduce(tensor, op, group, async_op):
        assert op == torch.distributed.ReduceOp.MAX
        assert tensor.tolist() == [0, 64, 0, 0]
        tensor[1] = 112

    monkeypatch.setattr(base_backend_module, "all_reduce", reduce)
    monkeypatch.setattr(base_backend_module.dist_group_manager, "dp_control_group", object())
    assert backend._dp_all_reduce_req_presence([], [object()], True, verify_rows=64) == (False, True, True)
    assert backend.dp_control_tensor[1] == 112


@pytest.mark.parametrize(
    "n,local,peer,sent,expected",
    [
        (25, 119, 120, 120, 120),
        (25, 105, 120, 112, 120),
        (25, 98, 120, 104, 120),
        (25, 90, 120, 90, 120),
        (18, 105, 120, 112, 108),
        (25, 90, 200, 90, 128),
        (0, 0, 120, 0, 0),
    ],
)
def test_graph_max_fill_queued(monkeypatch, n, local, peer, sent, expected):
    from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner

    group = object()
    graph = SimpleNamespace(infer_cost_ms_by_batch_size={i: float(i) for i in [90, 96, 104, 112, 120, 128]})
    draft = SimpleNamespace(block_size=5, graph=None, get_mtp_kv_commit_infer_costs=lambda: {})
    backend = SimpleNamespace(
        model=SimpleNamespace(graph=graph), draft_models=[draft], max_draft_step=5, dp_control_group=group
    )
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL", "1")
    calls = []

    def reduce(tensor, op, group):
        assert group is backend.dp_control_group
        assert op == torch.distributed.ReduceOp.MAX
        calls.append(tensor.item())
        tensor[0] = peer

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    planner = DSparkPlanner(backend)
    planner._pending_verify_batch_sizes.append(local)
    result = planner.plan_next_queued(n, current_has_proposal=True)
    assert calls == [sent]
    assert result.dynamic_batch_size == expected
    assert result.origin_batch_size == n * 6
    assert planner._pending_verify_batch_sizes[-1] == local
