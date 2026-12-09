"""Regression tests for Bug #4: PD queued task dropping peer_write_quiesced ACK and leaking Decode staging pages.

Covers:
1. End-to-end P+D reproduction: staging pages exhausted, P aborts/times out with peer_write_quiesced=True while
   task is queued in Decode request_page_task_queue -> zero READY sent, zero page leak, zero quarantine leak.
2. Live request_page_loop thread blocked on page_index_queue.get() receiving quiesced error notifies before
   a page frees up -> cancelled tasks fail immediately and healthy follow-up tasks reuse the freed page.
3. Local Decode _abort(request_id) on multi-chunk requests split across waiting_dict (pre-REQUEST),
   _queued_page_tasks (post-REQUEST/pre-READY), and waiting_dict (post-READY) -> exact per-chunk handling.
4. Post-pop/pre-lock race and concurrent send_write_ready_task_to_prefill_node races (NIXL quiesced,
   NIXL unquiesced fail-closed quarantine, NCCL PROC handle quarantine).
5. Queued task timeout in _check_tasks_time_out() while staging pages are exhausted.
6. NCCL two-sided matched transport safety (coordinated peer reset, no spurious start_recv).
7. Strict quarantine safety preserved under default LIGHTLLM_PD_QUARANTINE_REQUIRE_ACK=1.
8. Multi-threaded concurrency stress test verifying exact-once task termination and zero page/ref leaks.
"""

from __future__ import annotations

import pickle
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from lightllm.server.pd_io_struct import PDChunckedTransTask
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import (
    decode_trans_process as decode_trans_mod,
)
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import (
    prefill_trans_process as prefill_trans_mod,
)


def _make_pd_task(
    req_id: int,
    start: int = 0,
    end: int = 4,
    *,
    time_out_secs: int = 180,
    transfer_time_out_secs: int = 66,
    prefill_agent_name: str = "prefill_0",
    decode_agent_name: str = "decode_0",
) -> PDChunckedTransTask:
    return PDChunckedTransTask(
        request_id=req_id,
        start_kv_index=start,
        end_kv_index=end,
        time_out_secs=time_out_secs,
        pd_master_node_id=1,
        prefill_dp_index=0,
        decode_dp_index=0,
        src_device_id=0,
        dst_device_id=0,
        mem_indexes=np.arange(end - start, dtype=np.int32),
        prefill_agent_name=prefill_agent_name,
        prefill_agent_metadata=b"pmeta",
        prefill_num_pages=4,
        prefill_page_reg_desc=pickle.dumps({"memory": b"pmem", "pd_page_kind_payload_bytes": {"kv": 64}}),
        decode_agent_name=decode_agent_name,
        decode_agent_metadata=b"dmeta",
        decode_num_pages=4,
        decode_page_reg_desc=pickle.dumps({"memory": b"dmem", "pd_page_kind_payload_bytes": {"kv": 64}}),
        first_gen_token_id=None,
        first_gen_token_logprob=None,
        transfer_time_out_secs=transfer_time_out_secs,
    )


class _TrackingDecodeTransporter:
    def __init__(self, *, requires_matched_send: bool = False):
        self.requires_matched_send = requires_matched_send
        self.lock = threading.Lock()
        self.active_inbound_refs: set[str] = set()
        self.ready_sent: list[tuple[str, int]] = []
        self.error_sent_to_prefill: list[tuple[str, str]] = []
        self.removed_peers: list[str] = []
        self.released_handles: list[object] = []
        self.send_ready_hook = None

    def acquire_inbound_write_ref(self, task_key: str) -> None:
        with self.lock:
            self.active_inbound_refs.add(task_key)

    def release_inbound_write_ref(self, task_key: str) -> None:
        with self.lock:
            self.active_inbound_refs.discard(task_key)

    def send_write_ready_task_to_prefill_node(self, trans_task: PDChunckedTransTask) -> None:
        hook = self.send_ready_hook
        if hook is not None:
            hook(trans_task)
        with self.lock:
            self.ready_sent.append((trans_task.get_key(), trans_task.dst_page_index))

    def send_error_info_to_prefill_node(self, trans_task: PDChunckedTransTask) -> None:
        with self.lock:
            self.error_sent_to_prefill.append((trans_task.get_key(), trans_task.error_info))

    def remove_remote_agent(self, peer_name: str) -> bool:
        with self.lock:
            self.removed_peers.append(peer_name)
        return True

    def fence_remote_agent(self, peer_name: str) -> bool:
        return self.remove_remote_agent(peer_name)

    def release_xfer_handle(self, handle) -> None:
        with self.lock:
            self.released_handles.append(handle)


def _make_decode_module(num_pages: int = 2, *, requires_matched_send: bool = False):
    mod = decode_trans_mod._DecodeTransModule.__new__(decode_trans_mod._DecodeTransModule)
    mod.device_id = 0
    mod.args = SimpleNamespace(pd_node_id=2, pd_detail_log=False)
    mod._poll_active_sleep_sec = 0.0002
    mod._timeout_check_interval_sec = 0.5
    mod._page_quarantine_cooldown_sec = 96.0
    mod._quarantine_require_ack = True  # Default fail-closed LIGHTLLM_PD_QUARANTINE_REQUIRE_ACK=1
    mod._quarantine_lock = threading.Lock()
    mod._quarantined_pages = {}
    mod._quarantined_keys = {}
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod._queued_page_tasks = {}
    mod.request_page_task_queue = queue.Queue()
    mod.ready_page_task_queue = queue.Queue()
    mod.success_queue = queue.Queue()
    mod.failed_queue = queue.Queue()
    mod.task_out_queue = queue.Queue()
    mod.page_index_queue = queue.Queue()
    for i in range(num_pages):
        mod.page_index_queue.put(i)
    mod.transporter = _TrackingDecodeTransporter(requires_matched_send=requires_matched_send)
    return mod


def _make_prefill_module(*, requires_matched_send: bool = False):
    p_mod = prefill_trans_mod._PrefillTransModule.__new__(prefill_trans_mod._PrefillTransModule)
    p_mod.device_id = 0
    p_mod.args = SimpleNamespace(pd_node_id=1, pd_detail_log=False)
    p_mod.waiting_dict_lock = threading.Lock()
    p_mod.waiting_dict = {}
    p_mod._aborted_request_ids = {}
    p_mod._active_req_task_counts = {}
    p_mod.write_peer_kv_queue = queue.Queue()
    p_mod.failed_queue = queue.Queue()
    p_mod.task_out_queue = queue.Queue()
    p_mod.page_index_queue = queue.Queue()
    p_sent_to_decode: list[PDChunckedTransTask] = []
    p_removed_peers: list[str] = []

    def _send_req(t):
        c = t.copy_for_notify()
        c.write_stage = "request"
        p_sent_to_decode.append(c)

    def _send_err(trans_task):
        c = trans_task.copy_for_notify()
        c.write_stage = "error"
        p_sent_to_decode.append(c)

    p_mod.transporter = SimpleNamespace(
        requires_matched_send=requires_matched_send,
        send_write_request_task_to_decode_node=_send_req,
        send_error_info_to_decode_node=_send_err,
        remove_remote_agent=lambda peer_name: p_removed_peers.append(peer_name),
        release_xfer_handle=lambda _h: None,
    )
    return p_mod, p_sent_to_decode, p_removed_peers


def _register_decode_tasks(d_mod, *tasks: PDChunckedTransTask):
    mark = decode_trans_mod._SharedTimeOutMark()
    with d_mod.waiting_dict_lock:
        for t in tasks:
            t.shared_time_out_mark = mark
            d_mod.waiting_dict[t.get_key()] = t


def _drain_queue(q: queue.Queue) -> list:
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


# ============================================================================
# 1. Exact Bug #4 End-to-End Prefill + Decode Reproduction (NIXL)
# ============================================================================


def test_queued_task_receives_prefill_quiesced_error_no_ready_no_page_leak():
    """Exact repro of Bug #4:
    1. Decode staging pages are exhausted.
    2. Prefill sends WRITE REQUEST -> Decode moves task from waiting_dict to request_page_task_queue.
    3. Prefill times out waiting for READY -> confirms no RDMA write submitted -> sends error with
       peer_write_quiesced=True.
    4. Decode cancels the queued task cleanly without dropping the quiescence ACK.
    5. When a page frees up later, Decode returns it immediately, does NOT send stale READY (which
       would hit Prefill's unmatched-READY path and permanently quarantine the page under
       LIGHTLLM_PD_QUARANTINE_REQUIRE_ACK=1), and does NOT double-fail the task.
    """
    p_mod, p_sent, _ = _make_prefill_module(requires_matched_send=False)
    d_mod = _make_decode_module(num_pages=1, requires_matched_send=False)

    # Exhaust Decode's single staging page (simulating another in-flight transfer).
    held_page = d_mod.page_index_queue.get_nowait()
    assert d_mod.page_index_queue.empty()

    # Register task on both Prefill and Decode.
    p_task = _make_pd_task(req_id=101, start=0, end=8, time_out_secs=1, transfer_time_out_secs=1)
    p_task.src_page_index = 0
    d_task = _make_pd_task(req_id=101, start=0, end=8, prefill_agent_name=None)
    _register_decode_tasks(d_mod, d_task)

    # Step 1: Prefill sends WRITE REQUEST; Decode queues it waiting for a staging page.
    p_mod._dispatch_ready_transfer_task(p_task)
    assert len(p_sent) == 1 and p_sent[0].write_stage == "request"
    d_mod._handle_peer_notify(p_sent.pop(0))

    assert d_task.get_key() not in d_mod.waiting_dict
    assert d_task.get_key() in d_mod._queued_page_tasks
    assert d_mod.request_page_task_queue.qsize() == 1

    # Step 2: While Decode staging pages are still exhausted, Prefill times out waiting for READY.
    p_task.create_time = time.time() - 10.0
    p_mod._check_tasks_time_out()
    failed_on_p = p_mod.failed_queue.get_nowait()
    p_mod._process_fail_task(failed_on_p)
    assert p_mod.page_index_queue.get_nowait() == 0  # Prefill recycled its source page.
    assert len(p_sent) == 1
    p_err_notify = p_sent.pop(0)
    assert p_err_notify.error_info is not None
    assert p_err_notify.peer_write_quiesced is True

    # Step 3: Decode processes Prefill's quiesced error notify while task is still queued.
    d_mod._handle_peer_notify(p_err_notify)
    assert d_task.get_key() not in d_mod._queued_page_tasks
    assert d_task.get_key() not in d_mod.waiting_dict
    failed_on_d = _drain_queue(d_mod.failed_queue)
    assert len(failed_on_d) == 1
    assert failed_on_d[0] is d_task
    assert failed_on_d[0].peer_write_quiesced is True
    assert failed_on_d[0].dst_page_index is None

    # Step 4: Later the staging page frees up and request_page_loop processes the dequeued stale task.
    d_mod.page_index_queue.put(held_page)
    dequeued_task = d_mod.request_page_task_queue.get_nowait()
    freed_page = d_mod.page_index_queue.get_nowait()
    assert dequeued_task is d_task

    sent = d_mod._process_request_page_task(dst_page_index=freed_page, trans_task=dequeued_task)
    assert sent is False

    # Verify zero READY sent, zero page leak, zero quarantine, zero inbound write ref leak, zero double-fail!
    assert d_mod.transporter.ready_sent == []
    assert d_mod.transporter.active_inbound_refs == set()
    assert d_mod._quarantined_pages == {}
    assert d_mod._quarantined_keys == {}
    assert d_mod.waiting_dict == {}
    assert d_mod.failed_queue.empty()
    assert d_mod.page_index_queue.get_nowait() == held_page
    assert d_mod.page_index_queue.empty()


# ============================================================================
# 2. Live request_page_loop Thread Blocked on page_index_queue.get()
# ============================================================================


def test_live_request_page_loop_blocked_on_exhausted_pages_skips_cancelled_and_serves_next(monkeypatch):
    """Real request_page_loop thread dequeues task1, blocks on page_index_queue.get(), while task2 sits
    in request_page_task_queue. Both receive P's quiesced error notify before any page frees up.
    Once a page frees up, both cancelled tasks are skipped with zero READY/leak and healthy task3 succeeds.
    """
    monkeypatch.setattr(decode_trans_mod.torch.cuda, "set_device", lambda _d: None)
    d_mod = _make_decode_module(num_pages=1, requires_matched_send=False)

    # Intercept page_index_queue.get() so we know deterministically when request_page_loop is blocked on it.
    blocked_on_page = threading.Event()
    orig_page_get = d_mod.page_index_queue.get

    def _instrumented_page_get(*args, **kwargs):
        if d_mod.page_index_queue.empty():
            blocked_on_page.set()
        return orig_page_get(*args, **kwargs)

    d_mod.page_index_queue.get = _instrumented_page_get

    # Exhaust the only staging page.
    held_page = d_mod.page_index_queue.get_nowait()

    t1 = _make_pd_task(req_id=201, start=0, end=4, prefill_agent_name=None)
    t2 = _make_pd_task(req_id=202, start=0, end=4, prefill_agent_name=None)
    t3 = _make_pd_task(req_id=203, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, t1)
    _register_decode_tasks(d_mod, t2)
    _register_decode_tasks(d_mod, t3)

    t3_ready_event = threading.Event()
    d_mod.transporter.send_ready_hook = lambda task: t3_ready_event.set() if task.request_id == 203 else None

    worker = threading.Thread(target=d_mod.request_page_loop, daemon=True)
    worker.start()

    # Deliver WRITE REQUEST for t1 and t2 -> worker pops t1 and blocks on page_index_queue.get().
    for rid in (201, 202):
        req_notify = _make_pd_task(req_id=rid, start=0, end=4)
        req_notify.write_stage = "request"
        d_mod._handle_peer_notify(req_notify)

    assert blocked_on_page.wait(timeout=3.0), "request_page_loop did not reach page_index_queue.get()"

    # While request_page_loop is blocked holding t1 (waiting for a page) and t2 is queued behind it,
    # Prefill sends quiesced error notifies for BOTH 201 and 202!
    for rid in (201, 202):
        err_notify = _make_pd_task(req_id=rid, start=0, end=4)
        err_notify.error_info = "prefill timeout before READY"
        err_notify.peer_write_quiesced = True
        d_mod._handle_peer_notify(err_notify)

    # Both tasks fail immediately (before any staging page frees up)!
    failed = [d_mod.failed_queue.get(timeout=2.0), d_mod.failed_queue.get(timeout=2.0)]
    assert {t.request_id for t in failed} == {201, 202}
    assert d_mod._queued_page_tasks == {}

    # Now enqueue healthy task t3 and free the staging page.
    req3 = _make_pd_task(req_id=203, start=0, end=4)
    req3.write_stage = "request"
    d_mod._handle_peer_notify(req3)
    d_mod.page_index_queue.put(held_page)

    assert t3_ready_event.wait(timeout=3.0), "healthy task 203 did not receive freed page and send READY"

    # Wait briefly to make sure no spurious work happens.
    time.sleep(0.02)
    assert d_mod.transporter.ready_sent == [(t3.get_key(), held_page)]
    assert d_mod.transporter.active_inbound_refs == {t3.get_key()}
    assert d_mod._quarantined_pages == {}
    assert d_mod._quarantined_keys == {}
    assert d_mod.failed_queue.empty()
    assert list(d_mod.waiting_dict.keys()) == [t3.get_key()]


# ============================================================================
# 3. Local D _abort(request_id) with Multi-Chunk Request Split Across Stages
# ============================================================================


def test_local_abort_multi_chunk_request_across_waiting_queued_and_active_ready():
    """Multi-chunk request_id=300 has:
      - chunk 0: already allocated dst_page_index=0 and sent READY (in waiting_dict)
      - chunk 1: received WRITE REQUEST, queued in _queued_page_tasks + request_page_task_queue
      - chunk 2: received WRITE REQUEST, queued in _queued_page_tasks + request_page_task_queue
      - chunk 3: still in waiting_dict waiting for WRITE REQUEST (dst_page_index=None)
    Unrelated request_id=301 is also queued in _queued_page_tasks.
    Local _abort(300) must cancel chunks 1, 2, 3 immediately, keep chunk 0 and req 301 intact,
    and recycle pages cleanly without sending READY for chunks 1 or 2.
    """
    d_mod = _make_decode_module(num_pages=4, requires_matched_send=False)

    c0 = _make_pd_task(req_id=300, start=0, end=4, prefill_agent_name=None)
    c1 = _make_pd_task(req_id=300, start=4, end=8, prefill_agent_name=None)
    c2 = _make_pd_task(req_id=300, start=8, end=12, prefill_agent_name=None)
    c3 = _make_pd_task(req_id=300, start=12, end=16, prefill_agent_name=None)
    other = _make_pd_task(req_id=301, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, c0, c1, c2, c3)
    _register_decode_tasks(d_mod, other)

    # Receive WRITE REQUEST for c0, c1, c2, and other (c3 stays in waiting_dict pre-REQUEST).
    for rid, s, e in [(300, 0, 4), (300, 4, 8), (300, 8, 12), (301, 0, 4)]:
        req = _make_pd_task(req_id=rid, start=s, end=e)
        req.write_stage = "request"
        d_mod._handle_peer_notify(req)

    # Advance ONLY c0 to READY with page 0.
    t_c0 = d_mod.request_page_task_queue.get_nowait()
    p0 = d_mod.page_index_queue.get_nowait()
    assert t_c0 is c0
    assert d_mod._process_request_page_task(dst_page_index=p0, trans_task=t_c0) is True
    assert d_mod.transporter.ready_sent == [(c0.get_key(), p0)]

    # Local PDAbortReq arrives for request_id=300!
    d_mod._abort(request_id=300, error_info="local PDAbortReq")

    failed = _drain_queue(d_mod.failed_queue)
    assert {t.get_key() for t in failed} == {c1.get_key(), c2.get_key(), c3.get_key()}
    assert all(t.error_info == "local PDAbortReq" for t in failed)
    # c0 remains active in waiting_dict; other (301) remains queued in _queued_page_tasks.
    assert list(d_mod.waiting_dict.keys()) == [c0.get_key()]
    assert list(d_mod._queued_page_tasks.keys()) == [other.get_key()]

    # Now drain remaining items from request_page_task_queue: c1, c2 (cancelled), other (live).
    for expected_task, expect_sent in [(c1, False), (c2, False), (other, True)]:
        item = d_mod.request_page_task_queue.get_nowait()
        assert item is expected_task
        page = d_mod.page_index_queue.get_nowait()
        assert d_mod._process_request_page_task(dst_page_index=page, trans_task=item) is expect_sent

    # Only c0 and other sent READY; pages for c1 and c2 were returned immediately!
    assert [k for k, _ in d_mod.transporter.ready_sent] == [c0.get_key(), other.get_key()]
    assert d_mod.transporter.active_inbound_refs == {c0.get_key(), other.get_key()}
    assert d_mod.failed_queue.empty()
    assert d_mod._quarantined_pages == {}
    # 4 total pages - 2 active (c0, other) = 2 free pages in page_index_queue.
    assert d_mod.page_index_queue.qsize() == 2

    # Completing c0 via DONE works cleanly.
    done_c0 = _make_pd_task(req_id=300, start=0, end=4)
    done_c0.write_stage = "done"
    d_mod._handle_peer_notify(done_c0)
    assert d_mod.ready_page_task_queue.get_nowait() is c0


# ============================================================================
# 4. Post-Pop / Pre-Lock & Concurrent send_write_ready Races
# ============================================================================


def test_post_pop_pre_lock_cancellation_recycles_page_atomically():
    """Simulate request_page_loop having popped BOTH task and dst_page_index right before
    P's quiesced error notify arrives; _process_request_page_task must recycle dst_page_index
    under waiting_dict_lock without acquiring inbound write ref or sending READY.
    """
    d_mod = _make_decode_module(num_pages=2, requires_matched_send=False)
    task = _make_pd_task(req_id=401, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, task)

    req = _make_pd_task(req_id=401, start=0, end=4)
    req.write_stage = "request"
    d_mod._handle_peer_notify(req)

    # request_page_loop already popped task AND acquired page 0 before acquiring waiting_dict_lock.
    popped_task = d_mod.request_page_task_queue.get_nowait()
    acquired_page = d_mod.page_index_queue.get_nowait()

    # Before _process_request_page_task acquires waiting_dict_lock, P's quiesced error notify arrives!
    err = _make_pd_task(req_id=401, start=0, end=4)
    err.error_info = "prefill aborted"
    err.peer_write_quiesced = True
    d_mod._handle_peer_notify(err)

    assert d_mod.failed_queue.qsize() == 1
    assert d_mod.failed_queue.get_nowait() is task

    # Now _process_request_page_task runs with acquired_page -> must recycle immediately!
    assert d_mod._process_request_page_task(dst_page_index=acquired_page, trans_task=popped_task) is False
    assert d_mod.transporter.ready_sent == []
    assert d_mod.transporter.active_inbound_refs == set()
    assert d_mod._quarantined_pages == {}
    assert d_mod.failed_queue.empty()
    assert sorted(_drain_queue(d_mod.page_index_queue)) == [0, 1]


def test_peer_quiesced_error_arriving_during_send_ready_preserves_dst_page_and_recycles_cleanly():
    """If P's peer_write_quiesced=True error notify arrives WHILE send_write_ready_task_to_prefill_node
    is executing (followed even by an unmatched-READY peer_write_quiesced=False error notify):
    1. trans_task.dst_page_index is NOT mutated to None underneath send_write_ready_task_to_prefill_node.
    2. The earlier peer_write_quiesced=True is NOT clobbered by the later peer_write_quiesced=False.
    3. Once send_write_ready_task_to_prefill_node returns, the page and inbound write ref are recycled
       cleanly and the task is enqueued into failed_queue exactly once.
    """
    d_mod = _make_decode_module(num_pages=2, requires_matched_send=False)
    task = _make_pd_task(req_id=402, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, task)

    req = _make_pd_task(req_id=402, start=0, end=4)
    req.write_stage = "request"
    d_mod._handle_peer_notify(req)

    seen_dst_pages_inside_send = []

    def _racing_send_ready(trans_task: PDChunckedTransTask):
        # First, P's pre-READY timeout error arrives with peer_write_quiesced=True.
        err_quiesced = _make_pd_task(req_id=402, start=0, end=4)
        err_quiesced.error_info = "prefill timeout before READY"
        err_quiesced.peer_write_quiesced = True
        d_mod._handle_peer_notify(err_quiesced)

        # Even if an unmatched-READY notify arrives immediately with peer_write_quiesced=False:
        err_unmatched = _make_pd_task(req_id=402, start=0, end=4)
        err_unmatched.error_info = "can not find pending WRITE request for ready notify"
        err_unmatched.peer_write_quiesced = False
        d_mod._handle_peer_notify(err_unmatched)

        # dst_page_index must still be intact during send_write_ready_task_to_prefill_node!
        seen_dst_pages_inside_send.append(trans_task.dst_page_index)
        assert trans_task.error_info is None

    d_mod.transporter.send_ready_hook = _racing_send_ready

    popped_task = d_mod.request_page_task_queue.get_nowait()
    page = d_mod.page_index_queue.get_nowait()
    assert d_mod._process_request_page_task(dst_page_index=page, trans_task=popped_task) is False

    assert seen_dst_pages_inside_send == [page]
    assert d_mod.waiting_dict == {}
    assert d_mod._quarantined_pages == {}
    assert d_mod._quarantined_keys == {}
    assert d_mod.transporter.active_inbound_refs == set()
    assert sorted(_drain_queue(d_mod.page_index_queue)) == [0, 1]
    failed = _drain_queue(d_mod.failed_queue)
    assert len(failed) == 1 and failed[0] is task
    assert failed[0].peer_write_quiesced is True


def test_unquiesced_error_during_send_ready_quarantines_page_fail_closed():
    """Verify quarantine safety is NOT weakened: if only an unquiesced error (peer_write_quiesced=False)
    arrives during send_write_ready_task_to_prefill_node, Decode keeps dst_page_index quarantined under
    default _quarantine_require_ack=True until an explicit DONE or peer_write_quiesced=True ACK arrives.
    """
    d_mod = _make_decode_module(num_pages=2, requires_matched_send=False)
    task = _make_pd_task(req_id=403, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, task)

    req = _make_pd_task(req_id=403, start=0, end=4)
    req.write_stage = "request"
    d_mod._handle_peer_notify(req)

    def _racing_unquiesced_error(_trans_task: PDChunckedTransTask):
        err = _make_pd_task(req_id=403, start=0, end=4)
        err.error_info = "rdma xfer still PROC"
        err.peer_write_quiesced = False
        d_mod._handle_peer_notify(err)

    d_mod.transporter.send_ready_hook = _racing_unquiesced_error

    popped_task = d_mod.request_page_task_queue.get_nowait()
    page = d_mod.page_index_queue.get_nowait()
    assert d_mod._process_request_page_task(dst_page_index=page, trans_task=popped_task) is False

    # Page MUST be quarantined and inbound write ref MUST remain held!
    assert page in d_mod._quarantined_pages
    assert task.get_key() in d_mod._quarantined_keys
    assert task.get_key() in d_mod.transporter.active_inbound_refs
    assert d_mod._drain_quarantined_pages(time.monotonic() + 1000.0) == []
    assert d_mod.page_index_queue.qsize() == 1  # Only the other page is free.

    # Once explicit peer_write_quiesced=True ACK arrives later, page and ref release cleanly.
    ack = _make_pd_task(req_id=403, start=0, end=4)
    ack.error_info = "xfer quiesced"
    ack.peer_write_quiesced = True
    d_mod._handle_peer_notify(ack)
    assert d_mod._quarantined_pages == {}
    assert d_mod.transporter.active_inbound_refs == set()
    assert sorted(_drain_queue(d_mod.page_index_queue)) == [0, 1]


def test_nccl_proc_recv_handle_during_send_ready_stays_quarantined_even_with_quiesced_error():
    """For NCCL two-sided transport, if send_write_ready_task_to_prefill_node already posted start_recv
    (creating a PROC local xfer_handle), a concurrent peer_write_quiesced=True error must STILL keep
    dst_page_index quarantined until the local NCCL recv handle stops running.
    """
    class _FakeNcclRecvHandle:
        def __init__(self):
            self.status = "PROC"

        def check_status(self):
            return self.status

    d_mod = _make_decode_module(num_pages=2, requires_matched_send=True)
    task = _make_pd_task(req_id=404, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, task)

    req = _make_pd_task(req_id=404, start=0, end=4)
    req.write_stage = "request"
    d_mod._handle_peer_notify(req)

    handle = _FakeNcclRecvHandle()

    def _nccl_send_ready(trans_task: PDChunckedTransTask):
        trans_task.xfer_handle = handle
        err = _make_pd_task(req_id=404, start=0, end=4)
        err.error_info = "prefill aborted"
        err.peer_write_quiesced = True
        d_mod._handle_peer_notify(err)

    d_mod.transporter.send_ready_hook = _nccl_send_ready

    popped_task = d_mod.request_page_task_queue.get_nowait()
    page = d_mod.page_index_queue.get_nowait()
    assert d_mod._process_request_page_task(dst_page_index=page, trans_task=popped_task) is False

    # Local NCCL recv is still PROC -> page MUST stay quarantined even though peer_write_quiesced=True!
    assert page in d_mod._quarantined_pages
    assert d_mod._drain_quarantined_pages() == []
    assert d_mod.page_index_queue.qsize() == 1

    # Once local NCCL recv transitions out of PROC, drain releases handle and recycles page.
    handle.status = "ERR"
    assert d_mod._drain_quarantined_pages() == [page]
    assert d_mod.transporter.released_handles == [handle]
    assert sorted(_drain_queue(d_mod.page_index_queue)) == [0, 1]


# ============================================================================
# 5. Queued Task Timeout in _check_tasks_time_out()
# ============================================================================


def test_queued_task_times_out_cleanly_while_pages_exhausted(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(decode_trans_mod.time, "time", lambda: now[0])

    d_mod = _make_decode_module(num_pages=1, requires_matched_send=True)
    held_page = d_mod.page_index_queue.get_nowait()

    task = _make_pd_task(req_id=501, start=0, end=4, time_out_secs=10, prefill_agent_name=None)
    _register_decode_tasks(d_mod, task)

    req = _make_pd_task(req_id=501, start=0, end=4)
    req.write_stage = "request"
    d_mod._handle_peer_notify(req)
    assert task.get_key() in d_mod._queued_page_tasks

    # Advance time past time_out_secs while task is still waiting for a staging page.
    now[0] = 115.0
    d_mod._check_tasks_time_out()

    assert d_mod._queued_page_tasks == {}
    assert d_mod.transporter.removed_peers == []  # READY was never sent -> no unnecessary NCCL reset.
    failed = _drain_queue(d_mod.failed_queue)
    assert len(failed) == 1 and failed[0] is task
    assert failed[0].error_info == "time out in accept_peer_task_loop"

    # Later when a page frees up, _process_request_page_task returns it immediately.
    d_mod.page_index_queue.put(held_page)
    dequeued = d_mod.request_page_task_queue.get_nowait()
    page = d_mod.page_index_queue.get_nowait()
    assert d_mod._process_request_page_task(dst_page_index=page, trans_task=dequeued) is False
    assert d_mod.transporter.ready_sent == []
    assert d_mod.failed_queue.empty()
    assert d_mod.page_index_queue.get_nowait() == held_page


# ============================================================================
# 6. NCCL Two-Sided Matched Transport Safety on Queued Cancellation
# ============================================================================


def test_nccl_queued_task_cancellation_resets_peer_and_avoids_spurious_recv():
    """On NCCL two-sided transport:
    1. Prefill sends WRITE REQUEST, then aborts -> Prefill resets peer comm and sends quiesced error.
    2. Decode receives error while task is queued -> Decode cancels task, resets peer comm to stay
       synchronized with Prefill, and never calls send_write_ready_task_to_prefill_node (no spurious recv).
    3. A subsequent request on the same peer succeeds cleanly with the freed staging page.
    """
    p_mod, p_sent, p_removed = _make_prefill_module(requires_matched_send=True)
    d_mod = _make_decode_module(num_pages=1, requires_matched_send=True)
    held_page = d_mod.page_index_queue.get_nowait()

    p_task = _make_pd_task(req_id=601, start=0, end=4)
    p_task.src_page_index = 0
    d_task = _make_pd_task(req_id=601, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, d_task)

    # P sends REQUEST -> D queues it.
    p_mod._dispatch_ready_transfer_task(p_task)
    d_mod._handle_peer_notify(p_sent.pop(0))
    assert d_task.get_key() in d_mod._queued_page_tasks

    # P aborts req 601 -> P resets peer comm and sends quiesced error notify to D.
    p_mod._abort(request_id=601)
    assert p_removed == ["decode_0"]
    p_mod._process_fail_task(p_mod.failed_queue.get_nowait())
    err_notify = p_sent.pop(0)
    assert err_notify.peer_write_quiesced is True

    # D receives error notify -> cancels queued task and resets peer comm on D too!
    d_mod._handle_peer_notify(err_notify)
    assert d_mod.transporter.removed_peers == ["prefill_0"]
    assert d_mod.failed_queue.get_nowait() is d_task

    # Free page and process stale queued task -> skipped, zero start_recv / READY!
    d_mod.page_index_queue.put(held_page)
    stale = d_mod.request_page_task_queue.get_nowait()
    page = d_mod.page_index_queue.get_nowait()
    assert d_mod._process_request_page_task(dst_page_index=page, trans_task=stale) is False
    assert d_mod.transporter.ready_sent == []
    assert d_mod.page_index_queue.qsize() == 1

    # Next request 602 on the same peer uses the recovered staging page cleanly.
    d_task2 = _make_pd_task(req_id=602, start=0, end=4, prefill_agent_name=None)
    _register_decode_tasks(d_mod, d_task2)
    req2 = _make_pd_task(req_id=602, start=0, end=4)
    req2.write_stage = "request"
    d_mod._handle_peer_notify(req2)
    t2 = d_mod.request_page_task_queue.get_nowait()
    p2 = d_mod.page_index_queue.get_nowait()
    assert d_mod._process_request_page_task(dst_page_index=p2, trans_task=t2) is True
    assert d_mod.transporter.ready_sent == [(d_task2.get_key(), held_page)]


# ============================================================================
# 7. Multi-Threaded Concurrency Stress Test
# ============================================================================


def test_concurrent_request_page_loop_with_quiesced_errors_aborts_and_done_zero_leaks(monkeypatch):
    """Stress-test real request_page_loop thread under severe staging-page contention (2 pages,
    120 multi-chunk tasks) with concurrent WRITE REQUEST, peer_write_quiesced=True errors,
    local _abort calls, and DONE completions. Verify:
      - Zero leaked staging pages (both pages returned to page_index_queue).
      - Zero leaked inbound write refs.
      - Zero stuck quarantined pages under strict _quarantine_require_ack=True.
      - Every task reaches exactly one terminal state (either completed or failed once).
    """
    monkeypatch.setattr(decode_trans_mod.torch.cuda, "set_device", lambda _d: None)
    num_pages = 2
    d_mod = _make_decode_module(num_pages=num_pages, requires_matched_send=False)

    num_reqs = 60
    chunks_per_req = 2
    all_tasks: dict[str, PDChunckedTransTask] = {}
    for rid in range(1000, 1000 + num_reqs):
        chunks = [
            _make_pd_task(req_id=rid, start=c * 4, end=(c + 1) * 4, prefill_agent_name=None)
            for c in range(chunks_per_req)
        ]
        _register_decode_tasks(d_mod, *chunks)
        for ch in chunks:
            all_tasks[ch.get_key()] = ch

    # Track P-side state to respond realistically to READY notifications:
    # - Requests with rid % 3 == 0: P aborts them with peer_write_quiesced=True (possibly racing with READY).
    # - Requests with rid % 3 == 1: D locally aborts them via _abort(rid).
    # - Requests with rid % 3 == 2: Normal completion (P replies DONE upon READY).
    p_lock = threading.Lock()
    p_cancelled_rids: set[int] = set()
    pending_peer_notifs: queue.Queue[PDChunckedTransTask] = queue.Queue()

    def _on_ready_sent(trans_task: PDChunckedTransTask):
        # Simulate tiny network latency to widen race windows.
        if trans_task.request_id % 5 == 0:
            time.sleep(0.0005)
        with p_lock:
            is_cancelled = trans_task.request_id in p_cancelled_rids
        if is_cancelled:
            # P already deleted task and sent peer_write_quiesced=True earlier; unmatched READY returns False.
            err = _make_pd_task(
                req_id=trans_task.request_id,
                start=trans_task.start_kv_index,
                end=trans_task.end_kv_index,
            )
            err.error_info = "can not find pending WRITE request for ready notify"
            err.peer_write_quiesced = False
            pending_peer_notifs.put(err)
        else:
            done = _make_pd_task(
                req_id=trans_task.request_id,
                start=trans_task.start_kv_index,
                end=trans_task.end_kv_index,
            )
            done.write_stage = "done"
            pending_peer_notifs.put(done)

    d_mod.transporter.send_ready_hook = _on_ready_sent

    stop_event = threading.Event()
    completed_keys: list[str] = []
    failed_keys: list[str] = []
    errors: list[BaseException] = []

    def _peer_notify_driver():
        try:
            while not stop_event.is_set() or not pending_peer_notifs.empty():
                try:
                    notif = pending_peer_notifs.get(timeout=0.01)
                except queue.Empty:
                    continue
                d_mod._handle_peer_notify(notif)
        except BaseException as e:
            errors.append(e)

    def _success_consumer():
        try:
            while not stop_event.is_set() or not d_mod.ready_page_task_queue.empty():
                try:
                    t = d_mod.ready_page_task_queue.get(timeout=0.01)
                except queue.Empty:
                    continue
                if t.dst_page_index is not None:
                    d_mod._release_inbound_write_ref(t.get_key())
                    d_mod.page_index_queue.put(t.dst_page_index)
                    t.dst_page_index = None
                completed_keys.append(t.get_key())
        except BaseException as e:
            errors.append(e)

    def _fail_consumer():
        try:
            while not stop_event.is_set() or not d_mod.failed_queue.empty():
                try:
                    t = d_mod.failed_queue.get(timeout=0.01)
                except queue.Empty:
                    continue
                d_mod._quarantine_or_recycle_page(t)
                failed_keys.append(t.get_key())
        except BaseException as e:
            errors.append(e)

    req_page_thread = threading.Thread(target=d_mod.request_page_loop, daemon=True)
    peer_thread = threading.Thread(target=_peer_notify_driver, daemon=True)
    succ_thread = threading.Thread(target=_success_consumer, daemon=True)
    fail_thread = threading.Thread(target=_fail_consumer, daemon=True)
    for th in (req_page_thread, peer_thread, succ_thread, fail_thread):
        th.start()

    # Drive WRITE REQUESTs, P-side quiesced aborts, and D-side local aborts concurrently.
    for rid in range(1000, 1000 + num_reqs):
        for c in range(chunks_per_req):
            req = _make_pd_task(req_id=rid, start=c * 4, end=(c + 1) * 4)
            req.write_stage = "request"
            pending_peer_notifs.put(req)

        if rid % 3 == 0:
            with p_lock:
                p_cancelled_rids.add(rid)
            for c in range(chunks_per_req):
                err = _make_pd_task(req_id=rid, start=c * 4, end=(c + 1) * 4)
                err.error_info = "prefill timeout before READY"
                err.peer_write_quiesced = True
                pending_peer_notifs.put(err)
        elif rid % 3 == 1:
            d_mod._abort(request_id=rid, error_info="local abort")

    # Wait until every task reaches a terminal state.
    deadline = time.monotonic() + 10.0
    total_tasks = len(all_tasks)
    while time.monotonic() < deadline:
        if len(completed_keys) + len(failed_keys) >= total_tasks and pending_peer_notifs.empty():
            if d_mod.waiting_dict == {} and d_mod._queued_page_tasks == {} and d_mod.page_index_queue.qsize() == num_pages:
                break
        time.sleep(0.01)

    stop_event.set()
    for th in (peer_thread, succ_thread, fail_thread):
        th.join(timeout=3.0)

    assert errors == [], f"background thread errors: {errors}"
    assert len(completed_keys) + len(failed_keys) == total_tasks
    # Every single task terminated in EXACTLY ONE terminal state (zero missing, zero duplicates)!
    assert set(completed_keys).isdisjoint(set(failed_keys))
    assert len(set(completed_keys)) == len(completed_keys)
    assert len(set(failed_keys)) == len(failed_keys)
    assert set(completed_keys) | set(failed_keys) == set(all_tasks.keys())

    # Zero staging page leak, zero quarantine leak, zero inbound write ref leak!
    assert d_mod.waiting_dict == {}
    assert d_mod._queued_page_tasks == {}
    assert d_mod._quarantined_pages == {}
    assert d_mod._quarantined_keys == {}
    assert d_mod.transporter.active_inbound_refs == set()
    assert sorted(_drain_queue(d_mod.page_index_queue)) == list(range(num_pages))
