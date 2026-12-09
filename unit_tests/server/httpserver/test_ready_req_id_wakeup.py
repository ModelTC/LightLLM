import asyncio
from array import array
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import zmq
import zmq.asyncio

from lightllm.server.core.objs import FinishStatus
from lightllm.server.detokenization.manager import DeTokenizationManager
from lightllm.server.httpserver.manager import HttpServerManager, ReqStatus
from lightllm.server.pd_io_struct import NodeRole


class _SimpleQueue:
    def __init__(self, cap=16):
        self._q = deque()
        self._cap = cap

    def push(self, *item):
        self._q.append(item)

    def peek(self):
        return self._q[0]

    def pop_no_ret(self):
        self._q.popleft()

    def is_empty(self):
        return len(self._q) == 0

    def is_full(self):
        return len(self._q) >= self._cap


def _make_fake_req(req_id, group_req_id, stop_seq_size=0):
    q = _SimpleQueue()
    arr = np.arange(32, dtype=np.int64)
    logprobs = np.zeros(32, dtype=[("logprob", np.float32), ("rank", np.int32)])
    return SimpleNamespace(
        request_id=req_id,
        group_req_id=group_req_id,
        out_tokens_queue=q,
        shm_prompt_ids=SimpleNamespace(arr=arr),
        shm_logprobs=SimpleNamespace(arr=logprobs),
        cumlogprob=0.0,
        prompt_cache_len=0,
        cpu_prompt_cache_len=0,
        disk_prompt_cache_len=0,
        mtp_accepted_token_num=0,
        mtp_verify_token_num=0,
        mtp_verify_step_num=0,
        reward_score=0.0,
        finish_token_index=-1,
        finish_status=FinishStatus(FinishStatus.NO_FINISH),
        sample_params=SimpleNamespace(
            stop_sequences=SimpleNamespace(size=stop_seq_size),
            output_top_logprobs=0,
        ),
        get_output_logprobs_metadata=lambda _idx, _tok: {},
    )


def test_detokenization_publishes_ready_group_req_ids_and_stop_seq_followups():
    mgr = object.__new__(DeTokenizationManager)
    sent = []
    mgr.pub_to_httpserver = SimpleNamespace(send_pyobj=lambda obj, protocol=None: sent.append(obj))
    mgr.all_special_ids = set()
    mgr.tokenizer = None
    mgr.eos_id = []
    mgr.remove_finished_reqs = lambda: None

    def _make_dreq(req_id, gid, tokens, stop_size=0):
        req = _make_fake_req(req_id, gid, stop_seq_size=stop_size)
        remaining = list(tokens)
        return SimpleNamespace(
            request_id=req_id,
            req=req,
            output_ids=[],
            need_detoken=lambda: len(remaining) > 0,
            out_queue_is_full=lambda: req.out_tokens_queue.is_full(),
            get_next_token_id_and_index=lambda: (remaining.pop(0), 1),
        )

    # Group 100 has n=2 siblings (1 and 3 tokens, with stop_seqs); Group 200 has 2 tokens (no stop_seqs);
    # Group 300 has 0 new tokens (idle).
    mgr.req_id_to_out = {
        100: _make_dreq(100, 100, [10], stop_size=1),
        101: _make_dreq(101, 100, [11, 12, 13], stop_size=1),
        200: _make_dreq(200, 200, [20, 21], stop_size=0),
        300: _make_dreq(300, 300, [], stop_size=0),
    }

    with patch("lightllm.server.detokenization.manager.decode_token", side_effect=lambda _t, _r, tid, _e: f"t{tid}"):
        mgr.gen_token_out()

    # Message 1: deduplicated ready group IDs {100, 200} (never idle 300!).
    # Messages 2 & 3: follow-ups ONLY for stop-sequence group 100 (max sibling decoded_count = 3).
    assert len(sent) == 3
    assert set(sent[0]) == {100, 200}
    assert sent[1] == (100,)
    assert sent[2] == (100,)


def test_http_handle_loop_ready_id_isolation_deadline_and_stop_pacing():
    async def run():
        ctx = zmq.asyncio.Context(1)
        pub = ctx.socket(zmq.PUB)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        sub_a = ctx.socket(zmq.SUB)
        sub_a.connect(f"tcp://127.0.0.1:{port}")
        sub_a.setsockopt(zmq.SUBSCRIBE, b"")
        sub_b = ctx.socket(zmq.SUB)
        sub_b.connect(f"tcp://127.0.0.1:{port}")
        sub_b.setsockopt(zmq.SUBSCRIBE, b"")
        await asyncio.sleep(0.05)

        def _make_http_mgr(sock, req_ids, full_scan_interval=10.0):
            m = object.__new__(HttpServerManager)
            m.args = SimpleNamespace(use_reward_model=False, enable_return_routed_experts=False)
            m.tokenizer = None
            m.zmq_recv_socket = sock
            m.is_multinode_tp_slave = False
            m.pd_mode = NodeRole.NORMAL
            m._ready_id_full_scan_interval = full_scan_interval
            m.req_id_to_out_inf = {}
            for gid, stop_sz in req_ids:
                r = _make_fake_req(gid, gid, stop_seq_size=stop_sz)
                m.req_id_to_out_inf[gid] = ReqStatus(gid, None, [r], 0.0)
            m.recycle_resource_loop = lambda: asyncio.sleep(3600)
            return m

        # Worker A owns 100 normal reqs (1000..1099) + 1 stop-seq req (1999).
        # Worker B owns req 2000 with short full_scan_interval=0.08s to verify deadline recovery.
        mgr_a = _make_http_mgr(sub_a, [(gid, 0) for gid in range(1000, 1100)] + [(1999, 1)], full_scan_interval=10.0)
        mgr_b = _make_http_mgr(sub_b, [(2000, 0)], full_scan_interval=0.08)

        drained_calls_a = []
        orig_drain_a = mgr_a._drain_group_req_tokens

        async def spy_drain_a(gid):
            drained_calls_a.append(gid)
            return await orig_drain_a(gid)

        mgr_a._drain_group_req_tokens = spy_drain_a

        task_a = asyncio.create_task(mgr_a.handle_loop())
        task_b = asyncio.create_task(mgr_b.handle_loop())
        await asyncio.sleep(0.01)

        try:
            # 1) Ready-ID fast path: only req 1042 gets a token -> Worker A scans ONLY 1042 (not 101 reqs!).
            req_1042 = mgr_a.req_id_to_out_inf[1042].group_req_objs.shm_req_objs[0]
            req_1042.out_tokens_queue.push("hello", 1, False, 1)
            await pub.send_pyobj((1042,))
            await asyncio.wait_for(mgr_a.req_id_to_out_inf[1042].event.wait(), timeout=1.0)
            assert drained_calls_a == [1042]
            assert mgr_a.req_id_to_out_inf[1042].out_token_info_list[0][1] == "hello"

            # 2) Stop-sequence pacing: 3 tokens queued for 1999 delivered in a single wakeup.
            # Consumer coroutine observes each token one event-loop turn at a time!
            req_1999 = mgr_a.req_id_to_out_inf[1999].group_req_objs.shm_req_objs[0]
            st_1999 = mgr_a.req_id_to_out_inf[1999]
            req_1999.out_tokens_queue.push("A", 1, False, 1)
            req_1999.out_tokens_queue.push("B", 2, False, 2)
            req_1999.out_tokens_queue.push("C", 3, False, 3)

            observed_batches = []

            async def consumer_1999():
                while len([x for b in observed_batches for x in b]) < 3:
                    await st_1999.event.wait()
                    async with st_1999.lock:
                        batch = [item[1] for item in st_1999.out_token_info_list]
                        st_1999.out_token_info_list.clear()
                        st_1999.event.clear()
                    if batch:
                        observed_batches.append(batch)

            cons_task = asyncio.create_task(consumer_1999())
            await asyncio.sleep(0)
            await pub.send_pyobj((1999,))
            await asyncio.wait_for(cons_task, timeout=1.0)
            assert observed_batches == [["A"], ["B"], ["C"]]

            # 3) Monotonic deadline recovery on Worker B even while Worker A keeps ZMQ busy!
            # Push token into Worker B's req 2000 WITHOUT publishing 2000 on ZMQ (simulating dropped PUB frame).
            req_2000 = mgr_b.req_id_to_out_inf[2000].group_req_objs.shm_req_objs[0]
            req_2000.out_tokens_queue.push("recovered", 1, False, 1)
            for _ in range(6):
                await pub.send_pyobj((1000,))  # keeps Worker B's recv_pyobj from ever timing out!
                await asyncio.sleep(0.02)
            await asyncio.wait_for(mgr_b.req_id_to_out_inf[2000].event.wait(), timeout=1.0)
            assert mgr_b.req_id_to_out_inf[2000].out_token_info_list[0][1] == "recovered"
        finally:
            task_a.cancel()
            task_b.cancel()
            await asyncio.gather(task_a, task_b, return_exceptions=True)
            pub.close()
            sub_a.close()
            sub_b.close()
            ctx.term()

    asyncio.run(run())


def test_decode_encode_array_q_zero_copy_fast_path():
    async def run():
        mgr = object.__new__(HttpServerManager)
        mgr.pd_mode = NodeRole.D
        mgr.enable_multimodal = False
        prompt_arr = array("q", [10, 20, 30, 40])
        out = await mgr._encode(prompt_arr, None, None)
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.int64
        np.testing.assert_array_equal(out, np.array([10, 20, 30, 40], dtype=np.int64))

    asyncio.run(run())
