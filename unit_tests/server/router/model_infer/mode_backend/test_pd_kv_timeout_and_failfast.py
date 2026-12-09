import asyncio
import pickle
import queue
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, ReqStatus
from lightllm.server.httpserver_for_pd_master.pd_normal_master import (
    PD_PREFILL_PROMPT_IDS_TIMEOUT_SECS_ENV,
    get_pd_prefill_prompt_ids_timeout_secs,
)
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import (
    ObjType,
    PDAbortReq,
    PDChunckedTransTask,
    PDChunckedTransTaskGroup,
    PDDecodeNodeInfo,
    PD_Client_Obj,
)
from lightllm.server.router.model_infer.infer_batch import InferReqUpdatePack
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import decode_trans_process
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl.decode_impl import PDDecodeNode
from lightllm.server.router.model_infer.mode_backend.pd.helper import (
    PD_KV_WAIT_TIMEOUT_SECS_ENV,
    PD_PREFILL_KV_WAIT_TIMEOUT_SECS_ENV,
    get_pd_kv_wait_timeout_secs,
)
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import prefill_impl, prefill_trans_process
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_impl import (
    PDChunkedPrefillForPrefillNode,
)
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_impl_for_dp import (
    PDDPChunkedForPrefillNode,
)


class _StopLoop(Exception):
    pass


class _SequenceQueue:
    def __init__(self, *values):
        self.values = list(values)

    def get(self):
        if self.values:
            return self.values.pop(0)
        raise _StopLoop()


def _make_decode_node_info() -> PDDecodeNodeInfo:
    return PDDecodeNodeInfo(
        decode_node_id=2,
        pd_master_node_id=1,
        agent_name="decode_agent_0",
        agent_metadata=b"meta",
        num_pages=16,
        page_reg_desc=b"desc",
        request_id=101,
        ready_kv_len=0,
    )


def _make_trans_task(request_id: int = 101, start: int = 0, end: int = 4) -> PDChunckedTransTask:
    return PDChunckedTransTask(
        request_id=request_id,
        start_kv_index=start,
        end_kv_index=end,
        time_out_secs=180,
        pd_master_node_id=1,
        prefill_dp_index=0,
        decode_dp_index=0,
        src_device_id=0,
        dst_device_id=0,
        mem_indexes=np.arange(start, end, dtype=np.int32),
        prefill_agent_name="prefill_0",
        prefill_agent_metadata=b"pmeta",
        prefill_num_pages=16,
        prefill_page_reg_desc=b"pdesc",
        decode_agent_name="decode_0",
        decode_agent_metadata=b"dmeta",
        decode_num_pages=16,
        decode_page_reg_desc=b"ddesc",
        first_gen_token_id=None,
        first_gen_token_logprob=None,
    )


def test_pd_kv_wait_timeout_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv(PD_KV_WAIT_TIMEOUT_SECS_ENV, raising=False)
    monkeypatch.delenv(PD_PREFILL_KV_WAIT_TIMEOUT_SECS_ENV, raising=False)
    assert get_pd_kv_wait_timeout_secs(is_prefill=False) == 180
    assert get_pd_kv_wait_timeout_secs(is_prefill=True) == 182

    monkeypatch.setenv(PD_KV_WAIT_TIMEOUT_SECS_ENV, "600")
    assert get_pd_kv_wait_timeout_secs(is_prefill=False) == 600
    assert get_pd_kv_wait_timeout_secs(is_prefill=True) == 602

    monkeypatch.setenv(PD_PREFILL_KV_WAIT_TIMEOUT_SECS_ENV, "615")
    assert get_pd_kv_wait_timeout_secs(is_prefill=False) == 600
    assert get_pd_kv_wait_timeout_secs(is_prefill=True) == 615


@pytest.mark.parametrize("bad_val", ["0", "-10", "abc", "12.5"])
def test_pd_kv_wait_timeout_rejects_invalid_values(monkeypatch, bad_val):
    monkeypatch.setenv(PD_KV_WAIT_TIMEOUT_SECS_ENV, bad_val)
    with pytest.raises(ValueError):
        get_pd_kv_wait_timeout_secs(is_prefill=False)


def test_decode_and_prefill_create_pd_trans_task_use_configured_timeout(monkeypatch):
    monkeypatch.setenv(PD_KV_WAIT_TIMEOUT_SECS_ENV, "540")
    monkeypatch.delenv(PD_PREFILL_KV_WAIT_TIMEOUT_SECS_ENV, raising=False)

    dec_backend = PDDecodeNode.__new__(PDDecodeNode)
    dec_backend.dp_rank_in_node = 0
    dec_backend.node_world_size = 8
    dec_req = SimpleNamespace(
        req_id=101,
        req_idx=3,
        pd_trans_device_id=-1,
        pd_task_num=0,
        sampling_param=SimpleNamespace(pd_master_node_id=7),
    )
    group = PDChunckedTransTaskGroup()
    dec_backend._create_pd_trans_task(
        req_obj=dec_req,
        mem_indexes=np.array([0, 1, 2, 3], dtype=np.int32),
        kv_start_index=0,
        kv_end_index=4,
        group=group,
    )
    assert len(group.task_list) == 1
    assert group.task_list[0].time_out_secs == 540

    pref_backend = PDChunkedPrefillForPrefillNode.__new__(PDChunkedPrefillForPrefillNode)
    pref_backend.args = SimpleNamespace(enable_prefill_cp=False)
    pref_backend.dp_world_size = 1
    pref_backend.dp_rank_in_node = 0
    pref_backend.node_world_size = 8
    token_index = SimpleNamespace(
        get_cpu_token_indexes=lambda start, end: SimpleNamespace(
            numpy=lambda: np.arange(start, end, dtype=np.int32)
        )
    )
    pref_req = SimpleNamespace(
        req_id=101,
        req_idx=3,
        pd_trans_device_id=-1,
        pd_task_num=0,
        token_index=token_index,
        sampling_param=SimpleNamespace(
            pd_master_node_id=7,
            pd_decode_node=_make_decode_node_info(),
        ),
    )
    pref_task = pref_backend._create_pd_trans_task(
        req_obj=pref_req,
        kv_start_index=0,
        kv_end_index=4,
    )
    assert pref_task.time_out_secs == 542


@pytest.mark.parametrize("backend_cls", [PDChunkedPrefillForPrefillNode, PDDPChunkedForPrefillNode])
def test_prefill_failfast_on_pd_transfer_failure(monkeypatch, backend_cls):
    request_id = 74992
    mark_sim = MagicMock()
    req = SimpleNamespace(
        req_id=request_id,
        infer_aborted=False,
        pd_task_num=2,
        pd_task_failed_num=1,
        pd_task_success_num=0,
        pd_trans_device_id=5,
        cur_kv_len=16384,
        cur_output_len=0,
        finish_status=FinishStatus(FinishStatus.NO_FINISH),
        shm_req=SimpleNamespace(input_len=381555, shm_cur_output_len=0, mark_simulated_finished=mark_sim),
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(pd_prefill_first=False)),
        is_output_constraint_ready=lambda: True,
    )
    monkeypatch.setattr(prefill_impl.g_infer_context, "requests_mapping", {request_id: req})

    backend = backend_cls.__new__(backend_cls)
    backend.is_master_in_dp = True
    backend.args = SimpleNamespace(enable_cpu_cache=False, pd_kv_page_size=8192, page_size=256)
    backend.info_queue = queue.Queue()

    # Immediately upon detecting pd_task_failed_num > 0, Prefill publishes FINISHED_ERROR and
    # forwards PDAbortReq while withholding req from ans_list until all sibling tasks drain.
    assert backend._filter_not_ready_reqs([request_id]) == []
    assert backend.info_queue.get_nowait() == PDAbortReq(request_id=request_id, device_id=5)
    assert req.finish_status.is_finished_error()
    mark_sim.assert_called_once_with(FinishStatus.FINISHED_ERROR, output_len=0)

    req.pd_task_failed_num = 2
    ready = backend._filter_not_ready_reqs([request_id])
    assert ready == [req]
    assert req.finish_status.is_finished_error()
    mark_sim.assert_called_once()


def test_prefill_overlap_final_chunk_suppresses_token_publication_after_transfer_failure(monkeypatch):
    """Regression for F2: failure arriving between final _pre_post_handle and _post_handle."""
    request_id = 74994
    mark_sim = MagicMock()
    shm_req = SimpleNamespace(
        input_len=16384,
        shm_cur_output_len=0,
        candetoken_out_len=0,
        finish_token_index=-1,
        finish_status=FinishStatus(FinishStatus.NO_FINISH),
        mark_simulated_finished=mark_sim,
    )
    req = SimpleNamespace(
        req_id=request_id,
        infer_aborted=False,
        pd_task_num=1,
        pd_task_failed_num=1,
        pd_task_success_num=0,
        pd_trans_device_id=5,
        pd_trans_kv_start_index=8192,
        # _pre_post_handle already advanced cur_kv_len to input_len and cur_output_len to 1,
        # while _post_handle has not published shm_cur_output_len yet.
        cur_kv_len=16384,
        cur_output_len=1,
        finish_status=FinishStatus(FinishStatus.NO_FINISH),
        shm_req=shm_req,
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(pd_prefill_first=False, max_new_tokens=1)),
        output_constraint=None,
        is_output_constraint_ready=lambda: True,
        set_next_gen_token_id=MagicMock(),
        update_finish_status=MagicMock(),
    )
    monkeypatch.setattr(prefill_impl.g_infer_context, "requests_mapping", {request_id: req})

    backend = PDDPChunkedForPrefillNode.__new__(PDDPChunkedForPrefillNode)
    backend.is_master_in_dp = True
    backend.args = SimpleNamespace(enable_cpu_cache=False, pd_kv_page_size=8192, page_size=256)
    backend.info_queue = queue.Queue()

    # Even if _post_handle runs first (before _filter_not_ready_reqs), InferReqUpdatePack.handle
    # must latch FINISHED_ERROR with published_output_len=0 and suppress normal token publication.
    pack = InferReqUpdatePack(req_obj=req, output_len=1)
    pack.handle(
        next_token_id=42,
        next_token_logprob=-0.1,
        next_token_rank=0,
        eos_ids=[1],
        is_master_in_dp=True,
        pd_prefill_chunked_handle_func=backend._normal_prefill_chuncked_handle_func,
    )
    assert req.finish_status.is_finished_error()
    mark_sim.assert_called_once_with(FinishStatus.FINISHED_ERROR, output_len=0)
    req.update_finish_status.assert_not_called()
    assert shm_req.candetoken_out_len == 0
    assert req.pd_task_num == 1

    # Subsequent _filter_not_ready_reqs must not call mark_simulated_finished a second time.
    ready = backend._filter_not_ready_reqs([request_id])
    assert ready == [req]
    mark_sim.assert_called_once()


def test_prefill_failfast_non_master_rank_updates_finish_status_without_shm_write(monkeypatch):
    request_id = 74993
    mark_sim = MagicMock()
    req = SimpleNamespace(
        req_id=request_id,
        infer_aborted=False,
        pd_task_num=1,
        pd_task_failed_num=1,
        pd_task_success_num=0,
        pd_trans_device_id=2,
        cur_kv_len=8192,
        cur_output_len=0,
        finish_status=FinishStatus(FinishStatus.NO_FINISH),
        shm_req=SimpleNamespace(input_len=65536, shm_cur_output_len=0, mark_simulated_finished=mark_sim),
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(pd_prefill_first=False)),
        is_output_constraint_ready=lambda: True,
    )
    monkeypatch.setattr(prefill_impl.g_infer_context, "requests_mapping", {request_id: req})

    backend = PDChunkedPrefillForPrefillNode.__new__(PDChunkedPrefillForPrefillNode)
    backend.is_master_in_dp = False
    backend.args = SimpleNamespace(enable_cpu_cache=False)
    backend.info_queue = queue.Queue()

    ready = backend._filter_not_ready_reqs([request_id])
    assert ready == [req]
    assert req.finish_status.is_finished_error()
    mark_sim.assert_not_called()
    assert backend.info_queue.empty()


def test_prefill_trans_abort_racing_send_exception_enqueues_failure_once(monkeypatch):
    """Regression for F1: concurrent _abort and send_write_request exception must not double-fail."""
    monkeypatch.setattr(prefill_trans_process.torch.cuda, "set_device", lambda _dev: None)
    task = _make_trans_task(request_id=202)
    task.src_page_index = 7

    module = prefill_trans_process._PrefillTransModule.__new__(prefill_trans_process._PrefillTransModule)
    module.device_id = 0
    module.args = SimpleNamespace(pd_detail_log=False)
    module.waiting_dict_lock = threading.Lock()
    module.waiting_dict = {}
    module.failed_queue = queue.Queue()

    def send_that_races_with_abort(t):
        # Simulate _abort popping the task and queueing failure while send fails.
        module._abort(request_id=t.request_id)
        raise RuntimeError("rdma send failed")

    module.transporter = SimpleNamespace(
        send_write_request_task_to_decode_node=send_that_races_with_abort,
        remove_remote_agent=MagicMock(),
    )
    sync_event = SimpleNamespace(synchronize=lambda: None)
    module.ready_transfer_queue = _SequenceQueue((sync_event, task))

    with pytest.raises(_StopLoop):
        module.ready_transfer_loop()

    # Exactly one failure entry (from _abort); the send-exception path must not duplicate it.
    assert module.failed_queue.qsize() == 1
    assert module.failed_queue.get_nowait() is task
    assert module.waiting_dict == {}


def test_decode_trans_pop_racing_send_ready_exception_enqueues_failure_once(monkeypatch):
    """Regression for F1 (decode mirror): concurrent waiting_dict removal + send_write_ready error."""
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _dev: None)
    task = _make_trans_task(request_id=203)

    module = decode_trans_process._DecodeTransModule.__new__(decode_trans_process._DecodeTransModule)
    module.device_id = 0
    module.args = SimpleNamespace(pd_detail_log=False)
    module.waiting_dict_lock = threading.Lock()
    module.waiting_dict = {}
    module.failed_queue = queue.Queue()
    module.page_index_queue = _SequenceQueue(3)
    module.request_page_task_queue = _SequenceQueue(task)

    def send_ready_that_races_with_timeout(trans_task):
        with module.waiting_dict_lock:
            popped = module.waiting_dict.pop(trans_task.get_key(), None)
        assert popped is trans_task
        module.failed_queue.put(popped)
        raise RuntimeError("ready notify failed")

    module.transporter = SimpleNamespace(
        send_write_ready_task_to_prefill_node=send_ready_that_races_with_timeout,
        remove_remote_agent=MagicMock(),
    )

    with pytest.raises(_StopLoop):
        module.request_page_loop()

    assert module.failed_queue.qsize() == 1
    assert module.failed_queue.get_nowait() is task


def test_pd_prefill_prompt_ids_timeout_env(monkeypatch):
    monkeypatch.delenv(PD_PREFILL_PROMPT_IDS_TIMEOUT_SECS_ENV, raising=False)
    assert get_pd_prefill_prompt_ids_timeout_secs() == 60.0

    monkeypatch.setenv(PD_PREFILL_PROMPT_IDS_TIMEOUT_SECS_ENV, "120")
    assert get_pd_prefill_prompt_ids_timeout_secs() == 120.0

    for bad in ("0", "-5", "nan", "inf", "bad"):
        monkeypatch.setenv(PD_PREFILL_PROMPT_IDS_TIMEOUT_SECS_ENV, bad)
        with pytest.raises(ValueError):
            get_pd_prefill_prompt_ids_timeout_secs()


@pytest.mark.parametrize("error_first", [True, False])
def test_master_prioritizes_decode_error_over_prefill_token_and_aborts_prefill(error_first):
    """Regression for F3: Decode error must not be shadowed by a Prefill LENGTH token in same batch."""

    async def run() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {80}
        manager.args = SimpleNamespace(pd_node_id=1)
        p_ws = SimpleNamespace(send_bytes=AsyncMock())
        d_ws = SimpleNamespace(send_bytes=AsyncMock())
        req_status = ReqStatus(req_id=123, p_node=None, d_node=None, p_websocket=p_ws, d_websocket=d_ws)
        manager.req_id_to_out_inf = {123: req_status}

        decode_err_token = (
            123,
            "",
            {"count_output_tokens": 1, "node_mode": "decode", "prompt_tokens": 381555},
            FinishStatus(FinishStatus.FINISHED_ERROR),
        )
        prefill_ok_token = (
            123,
            "ok",
            {"count_output_tokens": 1, "node_mode": "prefill", "prompt_cache_len": 100, "prompt_tokens": 381555},
            FinishStatus(FinishStatus.FINISHED_LENGTH),
        )
        batch = [decode_err_token, prefill_ok_token] if error_first else [prefill_ok_token, decode_err_token]
        req_status.out_token_info_list.extend(batch)
        req_status.event.set()

        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        cached_len = await manager._wait_for_prefill_token_if_needed(
            req_status=req_status,
            request=request,
            group_request_id=123,
            needs_prefill_first_token=True,
            ready_kv_len=0,
        )
        assert cached_len == 0
        p_ws.send_bytes.assert_awaited_once()
        assert pickle.loads(p_ws.send_bytes.call_args[0][0]) == (ObjType.ABORT, 123)
        d_ws.send_bytes.assert_not_awaited()
        assert 123 in manager.req_id_to_out_inf
        popped = await req_status.pop_all_tokens()
        assert popped == [decode_err_token]

    asyncio.run(run())


def test_master_aborts_decode_symmetrically_when_prefill_errors_before_first_token():
    """Regression for F4: Prefill-originated FINISHED_ERROR must send control-plane ABORT to Decode."""

    async def run() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {80}
        manager.args = SimpleNamespace(pd_node_id=1)
        p_ws = SimpleNamespace(send_bytes=AsyncMock())
        d_ws = SimpleNamespace(send_bytes=AsyncMock())
        req_status = ReqStatus(req_id=124, p_node=None, d_node=None, p_websocket=p_ws, d_websocket=d_ws)
        manager.req_id_to_out_inf = {124: req_status}

        prefill_err_token = (
            124,
            "",
            {"count_output_tokens": 1, "node_mode": "prefill", "prompt_tokens": 381555},
            FinishStatus(FinishStatus.FINISHED_ERROR),
        )
        req_status.out_token_info_list.append(prefill_err_token)
        req_status.event.set()

        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        cached_len = await manager._wait_for_prefill_token_if_needed(
            req_status=req_status,
            request=request,
            group_request_id=124,
            needs_prefill_first_token=True,
            ready_kv_len=0,
        )
        assert cached_len == 0
        d_ws.send_bytes.assert_awaited_once()
        assert pickle.loads(d_ws.send_bytes.call_args[0][0]) == (ObjType.ABORT, 124)
        p_ws.send_bytes.assert_not_awaited()
        popped = await req_status.pop_all_tokens()
        assert popped == [prefill_err_token]

    asyncio.run(run())


def test_master_bounded_peer_abort_does_not_hang_on_stalled_websocket(monkeypatch):
    """Regression for F5: hung peer websocket must time out cleanly without blocking error delivery."""
    from lightllm.server.httpserver_for_pd_master import pd_normal_master

    monkeypatch.setattr(pd_normal_master, "PEER_ABORT_SEND_TIMEOUT_SECS", 0.05)

    async def run() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {80}
        manager.args = SimpleNamespace(pd_node_id=1)

        async def stalled_send(_payload):
            await asyncio.sleep(10.0)

        p_ws = SimpleNamespace(send_bytes=stalled_send)
        d_ws = SimpleNamespace(send_bytes=AsyncMock())
        req_status = ReqStatus(req_id=125, p_node=None, d_node=None, p_websocket=p_ws, d_websocket=d_ws)
        manager.req_id_to_out_inf = {125: req_status}

        decode_err_token = (
            125,
            "",
            {"count_output_tokens": 1, "node_mode": "decode", "prompt_tokens": 1000},
            FinishStatus(FinishStatus.FINISHED_ERROR),
        )
        req_status.out_token_info_list.append(decode_err_token)
        req_status.event.set()

        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        cached_len = await asyncio.wait_for(
            manager._wait_for_prefill_token_if_needed(
                req_status=req_status,
                request=request,
                group_request_id=125,
                needs_prefill_first_token=True,
                ready_kv_len=0,
            ),
            timeout=1.0,
        )
        assert cached_len == 0
        assert await req_status.pop_all_tokens() == [decode_err_token]

    asyncio.run(run())


def test_master_fetch_pd_stream_uses_configured_prefill_prompt_ids_timeout(monkeypatch):
    monkeypatch.setenv(PD_PREFILL_PROMPT_IDS_TIMEOUT_SECS_ENV, "135")

    async def run() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {80}
        manager.args = SimpleNamespace(pd_node_id=1)
        manager.req_id_to_out_inf = {}
        params = SamplingParams()
        params.group_request_id, params.max_new_tokens = 123, 4
        params.pd_node_resource_wait_timeout_seconds = 300

        seen = {}

        async def handshake(event, request, timeout, group_request_id, origin_request_id, stage):
            seen[stage] = timeout
            raise RuntimeError("checked")

        manager._wait_for_event_or_disconnect = handshake
        node = PD_Client_Obj(1, "node:8000", "prefill", {})
        node.sub_connections["test"] = SimpleNamespace(send_bytes=AsyncMock())
        stream = manager.fetch_pd_stream(
            p_node=node,
            d_node=node,
            prompt="prompt",
            sampling_params=params,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            origin_request_id=80,
        )
        try:
            with pytest.raises(RuntimeError, match="checked"):
                await anext(stream)
        finally:
            await stream.aclose()
        assert seen["prefill"] == 135.0

    asyncio.run(run())


def test_prefill_overlap_final_chunk_preserves_eos_slot_with_real_writers(monkeypatch):
    """Regression for F2 round 2: real set_next_gen_token_id must not overwrite EOS slot written by mark_simulated_finished."""
    from lightllm.server.router.model_infer.infer_batch import InferReq

    input_len = 8
    eos_id = 2
    arr = np.zeros(input_len + 4, dtype=np.int64)
    logprobs = np.zeros(input_len + 4, dtype=np.float32)
    ranks = np.full(input_len + 4, -1, dtype=np.int32)

    class _FakeShmReq:
        def __init__(self):
            self.input_len = input_len
            self.shm_cur_output_len = 0
            self.candetoken_out_len = 0
            self.finish_token_index = -1
            self.finish_status = FinishStatus(FinishStatus.NO_FINISH)
            self.shm_prompt_ids = SimpleNamespace(arr=arr)
            self.shm_logprobs = SimpleNamespace(arr=logprobs)
            self.shm_output_ranks = SimpleNamespace(arr=ranks)
            self.sample_params = SimpleNamespace(eos_id=eos_id)

        def mark_simulated_finished(self, status, output_len=0):
            idx = self.input_len + output_len
            arr[idx] = eos_id
            logprobs[idx] = -10.0
            ranks[idx] = 0
            self.finish_token_index = idx
            self.finish_status.set_status(status)
            self.shm_cur_output_len = output_len + 1
            self.candetoken_out_len = output_len + 1

    shm_req = _FakeShmReq()
    req = InferReq.__new__(InferReq)
    req.req_id = 74995
    req.infer_aborted = False
    req.pd_task_num = 1
    req.pd_task_failed_num = 1
    req.pd_task_success_num = 0
    req.pd_trans_device_id = 0
    req.pd_trans_kv_start_index = 0
    req.cur_kv_len = input_len
    req.cur_output_len = 1
    req.finish_status = FinishStatus(FinishStatus.NO_FINISH)
    req.shm_req = shm_req
    req.sampling_param = SimpleNamespace(shm_param=SimpleNamespace(pd_prefill_first=False, max_new_tokens=1))
    req.output_constraint = None

    backend = PDDPChunkedForPrefillNode.__new__(PDDPChunkedForPrefillNode)
    backend.is_master_in_dp = True
    backend.args = SimpleNamespace(enable_cpu_cache=False, pd_kv_page_size=8, page_size=4)
    backend.info_queue = queue.Queue()

    pack = InferReqUpdatePack(req_obj=req, output_len=1)
    pack.handle(
        next_token_id=42,
        next_token_logprob=-0.25,
        next_token_rank=3,
        eos_ids=[eos_id],
        is_master_in_dp=True,
        pd_prefill_chunked_handle_func=backend._normal_prefill_chuncked_handle_func,
    )

    assert req.finish_status.is_finished_error()
    assert shm_req.finish_status.is_finished_error()
    assert shm_req.candetoken_out_len == 1
    # Terminal slot must retain EOS (2), not sampled token 42.
    assert arr[input_len] == eos_id
    assert logprobs[input_len] == pytest.approx(-10.0)
    assert ranks[input_len] == 0


def test_fetch_pd_stream_error_between_helper_and_first_yield_and_post_first_token():
    """Regressions for F3 & F4 round 2 via real fetch_pd_stream."""

    async def run_between_helper_and_first_yield() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {80}
        manager.args = SimpleNamespace(pd_node_id=1)
        manager.req_id_to_out_inf = {}
        params = SamplingParams()
        params.group_request_id, params.max_new_tokens = 200, 1
        params.pd_node_resource_wait_timeout_seconds = 300

        p_ws = SimpleNamespace(send_bytes=AsyncMock())
        d_ws = SimpleNamespace(send_bytes=AsyncMock())
        p_node = PD_Client_Obj(1, "p:8000", "prefill", {})
        d_node = PD_Client_Obj(2, "d:8000", "decode", {})
        p_node.sub_connections["p"] = p_ws
        d_node.sub_connections["d"] = d_ws

        decode_info = _make_decode_node_info()

        async def fake_handshake(event, request, timeout, group_request_id, origin_request_id, stage):
            if stage == "prefill":
                event.prompt_ids = [1, 2, 3, 4]
            else:
                event.upkv_status = SimpleNamespace(pd_kv_trans_params=pickle.dumps(decode_info))
                # Enqueue Prefill LENGTH token first so helper selects it.
                rs = manager.req_id_to_out_inf[group_request_id]
                rs.out_token_info_list.append(
                    (
                        group_request_id,
                        "ok",
                        {"count_output_tokens": 1, "node_mode": "prefill", "prompt_cache_len": 2, "prompt_tokens": 4},
                        FinishStatus(FinishStatus.FINISHED_LENGTH),
                    )
                )
                rs.event.set()

        orig_helper = manager._wait_for_prefill_token_if_needed

        async def inject_error_after_helper(**kwargs):
            ret = await orig_helper(**kwargs)
            # Decode error arrives after helper requeued Prefill LENGTH and before first yield.
            rs = kwargs["req_status"]
            rs.out_token_info_list.append(
                (
                    kwargs["group_request_id"],
                    "",
                    {"count_output_tokens": 1, "node_mode": "decode", "prompt_tokens": 4},
                    FinishStatus(FinishStatus.FINISHED_ERROR),
                )
            )
            rs.event.set()
            return ret

        manager._wait_for_event_or_disconnect = fake_handshake
        manager._wait_for_prefill_token_if_needed = inject_error_after_helper

        stream = manager.fetch_pd_stream(
            p_node=p_node,
            d_node=d_node,
            prompt="prompt",
            sampling_params=params,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            origin_request_id=80,
        )
        try:
            first_out = await anext(stream)
            assert first_out[3].is_finished_error()
            # Prefill received ABORT (in addition to REQ and PD_REQ_DECODE_NODE_INFO).
            sent_types = [pickle.loads(c[0][0])[0] for c in p_ws.send_bytes.call_args_list]
            assert sent_types.count(ObjType.ABORT) == 1
        finally:
            await stream.aclose()

    async def run_error_after_first_token_aborts_peer() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {81}
        manager.args = SimpleNamespace(pd_node_id=1)
        manager.req_id_to_out_inf = {}
        params = SamplingParams()
        params.group_request_id, params.max_new_tokens = 201, 4
        params.pd_node_resource_wait_timeout_seconds = 300

        p_ws = SimpleNamespace(send_bytes=AsyncMock())
        d_ws = SimpleNamespace(send_bytes=AsyncMock())
        p_node = PD_Client_Obj(1, "p:8000", "prefill", {})
        d_node = PD_Client_Obj(2, "d:8000", "decode", {})
        p_node.sub_connections["p"] = p_ws
        d_node.sub_connections["d"] = d_ws
        decode_info = _make_decode_node_info()

        async def fake_handshake(event, request, timeout, group_request_id, origin_request_id, stage):
            if stage == "prefill":
                event.prompt_ids = [1, 2, 3, 4]
            else:
                event.upkv_status = SimpleNamespace(pd_kv_trans_params=pickle.dumps(decode_info))
                rs = manager.req_id_to_out_inf[group_request_id]
                rs.out_token_info_list.append(
                    (
                        group_request_id,
                        "tok1",
                        {"count_output_tokens": 1, "node_mode": "prefill", "prompt_cache_len": 0, "prompt_tokens": 4},
                        FinishStatus(FinishStatus.FINISHED_LENGTH),
                    )
                )
                rs.event.set()

        manager._wait_for_event_or_disconnect = fake_handshake
        stream = manager.fetch_pd_stream(
            p_node=p_node,
            d_node=d_node,
            prompt="prompt",
            sampling_params=params,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            origin_request_id=81,
        )
        try:
            tok1 = await anext(stream)
            assert not tok1[3].is_finished()
            # Now Decode fails mid-stream; streaming loop must yield error AND send ABORT to Prefill once.
            rs = manager.req_id_to_out_inf[201]
            rs.out_token_info_list.append(
                (
                    201,
                    "",
                    {"count_output_tokens": 1, "node_mode": "decode", "prompt_tokens": 4},
                    FinishStatus(FinishStatus.FINISHED_ERROR),
                )
            )
            rs.event.set()
            tok_err = await anext(stream)
            assert tok_err[3].is_finished_error()
            sent_types = [pickle.loads(c[0][0])[0] for c in p_ws.send_bytes.call_args_list]
            assert sent_types.count(ObjType.ABORT) == 1
        finally:
            await stream.aclose()

    asyncio.run(run_between_helper_and_first_yield())
    asyncio.run(run_error_after_first_token_aborts_peer())


def test_prefill_trans_late_send_exception_does_not_pop_active_write(monkeypatch):
    """Regression for #212 Item 1: READY -> active write submission -> late send exception must not pop or recycle."""
    monkeypatch.setattr(prefill_trans_process.torch.cuda, "set_device", lambda _dev: None)
    task = _make_trans_task(request_id=301)
    task.src_page_index = 4

    module = prefill_trans_process._PrefillTransModule.__new__(prefill_trans_process._PrefillTransModule)
    module.device_id = 0
    module.args = SimpleNamespace(pd_detail_log=False)
    module.waiting_dict_lock = threading.Lock()
    module.waiting_dict = {}
    module.failed_queue = queue.Queue()
    remove_agent = MagicMock()

    def send_that_raises_after_active_write_started(t):
        # Simulate Decode READY arriving and _submit_write_group assigning xfer_handle and reinserting key.
        with module.waiting_dict_lock:
            popped = module.waiting_dict.pop(t.get_key(), None)
            assert popped is t
            t.xfer_handle = object()
            module.waiting_dict[t.get_key()] = t
        raise RuntimeError("late post-send notification exception")

    module.transporter = SimpleNamespace(
        send_write_request_task_to_decode_node=send_that_raises_after_active_write_started,
        remove_remote_agent=remove_agent,
    )
    sync_event = SimpleNamespace(synchronize=lambda: None)
    module.ready_transfer_queue = _SequenceQueue((sync_event, task))

    with pytest.raises(_StopLoop):
        module.ready_transfer_loop()

    # Active write must remain intact in waiting_dict with zero failed_queue entry and no remote-agent teardown.
    assert module.waiting_dict.get(task.get_key()) is task
    assert module.failed_queue.empty()
    remove_agent.assert_not_called()


def test_master_abort_uses_bounded_concurrent_sends_when_prefill_stalls(monkeypatch):
    """Regression for #212 Item 3: stalled Prefill socket must not block abort() from reaching Decode."""
    from lightllm.server.httpserver_for_pd_master import pd_normal_master

    monkeypatch.setattr(pd_normal_master, "PEER_ABORT_SEND_TIMEOUT_SECS", 0.05)

    async def run() -> None:
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)

        async def stalled_send(_payload):
            await asyncio.sleep(10.0)

        p_ws = SimpleNamespace(send_bytes=stalled_send)
        d_ws = SimpleNamespace(send_bytes=AsyncMock())
        req_status = ReqStatus(req_id=302, p_node=None, d_node=None, p_websocket=p_ws, d_websocket=d_ws)
        manager.req_id_to_out_inf = {302: req_status}

        await asyncio.wait_for(manager.abort(group_request_id=302), timeout=1.0)
        assert 302 not in manager.req_id_to_out_inf
        d_ws.send_bytes.assert_awaited_once()
        assert pickle.loads(d_ws.send_bytes.call_args[0][0]) == (ObjType.ABORT, 302)

    asyncio.run(run())


def test_init_custom_validates_pd_kv_wait_timeout_env_at_startup(monkeypatch):
    """Regression for #212 Item 4: invalid timeout env fails fast during init_custom."""
    from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import decode_impl

    monkeypatch.setenv(PD_KV_WAIT_TIMEOUT_SECS_ENV, "not_an_int")
    monkeypatch.setattr(decode_impl, "kv_trans_use_p2p", lambda: True)
    monkeypatch.setattr(prefill_impl, "kv_trans_use_p2p", lambda: True)

    dec_backend = PDDecodeNode.__new__(PDDecodeNode)
    with pytest.raises(ValueError):
        dec_backend.init_custom()

    pref_backend = PDChunkedPrefillForPrefillNode.__new__(PDChunkedPrefillForPrefillNode)
    pref_backend.dp_world_size = 1
    with pytest.raises(ValueError):
        pref_backend.init_custom()
