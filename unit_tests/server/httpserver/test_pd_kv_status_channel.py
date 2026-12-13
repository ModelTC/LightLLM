"""Decode trans packs the KV handshake and pd_report forwards it to the PD master."""

import asyncio
import logging
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.pd_io_struct import (
    ObjType,
    PDDecodeNodeInfo,
    PDUpKVStatus,
    PdPfPrefillPromptIds,
    PdPfPrefillPromptIdsRef,
)
from lightllm.server.pd_report.ipc import ReportIpc
from lightllm.server.pd_report.manager import PdReportManager
from lightllm.server.pd_report.manager import logger as pd_report_logger
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import decode_trans_process


def test_decode_trans_sends_the_handshake_to_pd_report():
    sent = []
    module = decode_trans_process._DecodeTransModule.__new__(decode_trans_process._DecodeTransModule)
    module.args = SimpleNamespace(pd_node_id=7)
    module.pd_report_push = SimpleNamespace(send=lambda message: sent.append(pickle.dumps(message)))
    module.transporter = SimpleNamespace(
        agent_name="7_1",
        agent_metadata=b"meta",
        num_pages=3,
        local_page_mem_desc=b"desc",
    )
    task = SimpleNamespace(request_id=8, pd_master_node_id=100, start_kv_index=6)

    module._push_up_kv_status(task=task)

    status = pickle.loads(sent[0])
    assert status == PDUpKVStatus(
        group_request_id=8,
        pd_master_node_id=100,
        pd_kv_trans_params=pickle.dumps(
            PDDecodeNodeInfo(
                decode_node_id=7,
                pd_master_node_id=100,
                agent_name="7_1",
                agent_metadata=b"meta",
                num_pages=3,
                page_reg_desc=b"desc",
                request_id=8,
                ready_kv_len=6,
            )
        ),
    )


def _deliver(manager: PdReportManager, messages: list) -> None:
    pending = list(messages)

    async def recv():
        if pending:
            return pending.pop(0)
        raise asyncio.CancelledError

    manager._pull = SimpleNamespace(recv=recv)

    async def run():
        try:
            await manager._recv_reports()
        except asyncio.CancelledError:
            return

    asyncio.run(run())


def test_pd_report_connects_with_protocol_ping(monkeypatch):
    import websockets

    seen = {}

    class IdleSocket:
        def __init__(self):
            self.transport = SimpleNamespace(get_extra_info=lambda key: None)

        async def send(self, payload):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

    def connect(**kwargs):
        seen.update(kwargs)
        return IdleSocket()

    monkeypatch.setattr(websockets, "connect", connect)

    async def run():
        manager = PdReportManager(args=SimpleNamespace(), pull=None)
        master = SimpleNamespace(node_id=1, host_ip_port="127.0.0.1:1")
        task = asyncio.create_task(manager._serve_master(master=master, outgoing=asyncio.Queue()))
        for _ in range(50):
            if seen:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert seen["ping_interval"] == 60
    assert seen["ping_timeout"] == 60


def test_local_report_ipc_carries_prefill_prompt_array_and_decode_status(tmp_path, monkeypatch):
    address = f"ipc://{tmp_path / 'report.sock'}"
    monkeypatch.setattr("lightllm.server.pd_report.ipc.get_pd_report_ipc_address", lambda: address)

    async def run():
        pull = ReportIpc.Pull(address=address)
        push = ReportIpc.Push()
        pull.bind()
        try:
            notice = PdPfPrefillPromptIdsRef(
                group_request_id=9, pd_master_node_id=100, shm_index=3, input_len=1_000_000
            )
            decode_status = PDUpKVStatus(8, 200, b"metadata")
            push.send(notice)
            push.send(decode_status)

            received = await pull.recv()
            assert received == notice
            assert await pull.recv() == decode_status
        finally:
            push.close()
            pull.close()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_read_prefill_prompt_ids_copies_the_shared_prefix(monkeypatch):
    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.shm_utils import create_or_link_shm

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "pdreporttest_0")
    get_unique_server_name.cache_clear()
    tokens = np.array([11, 22, 33, 44], dtype=np.int64)
    shm = create_or_link_shm(name="shm_prompts_4", expected_size=int(tokens.nbytes), force_mode="create")
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    try:
        np.ndarray(shape=(4,), dtype=np.int64, buffer=shm.buf)[:] = tokens
        copied = manager._read_prefill_prompt_ids(shm_index=4, input_len=3)
        shm_view = np.ndarray(shape=(4,), dtype=np.int64, buffer=shm.buf)
        shm_view[:] = 0
        np.testing.assert_array_equal(copied, np.array([11, 22, 33], dtype=np.int64))
    finally:
        shm.close()
        shm.unlink()
        get_unique_server_name.cache_clear()


def test_pd_report_reads_prefill_prompt_from_shared_memory(caplog, monkeypatch):
    monkeypatch.setattr(pd_report_logger, "handlers", [caplog.handler])
    caplog.set_level("INFO", logger=pd_report_logger.name)
    prompt_ids = np.array([9876543, 8765432], dtype=np.int64)
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    manager._read_prefill_prompt_ids = lambda shm_index, input_len: prompt_ids[:input_len].copy()
    manager._queues[100] = asyncio.Queue()
    notice = PdPfPrefillPromptIdsRef(group_request_id=9, pd_master_node_id=100, shm_index=3, input_len=2)

    _deliver(manager, [notice])

    kind, received = manager._queues[100].get_nowait()
    assert kind == ObjType.PD_PF_PREFILL_PROMPT_IDS
    assert isinstance(received, PdPfPrefillPromptIds)
    assert (received.group_request_id, received.pd_master_node_id) == (9, 100)
    np.testing.assert_array_equal(received.prompt_ids, prompt_ids)
    assert received.prompt_ids is not prompt_ids
    log = caplog.text
    assert "pd report queued PD_PF_PREFILL_PROMPT_IDS for master 100" in log
    assert "shm_index=3, input_len=2" in log
    assert "9876543" not in log
    assert "8765432" not in log


def test_read_prefill_prompt_ids_follows_a_reused_slot(monkeypatch):
    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.shm_utils import create_or_link_shm

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "pdreportreuse_0")
    get_unique_server_name.cache_clear()
    shm = create_or_link_shm(name="shm_prompts_7", expected_size=32, force_mode="create")
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    try:
        view = np.ndarray(shape=(4,), dtype=np.int64, buffer=shm.buf)
        view[:] = np.array([1, 2, 3, 4], dtype=np.int64)
        first = manager._read_prefill_prompt_ids(shm_index=7, input_len=3)
        view[:] = np.array([9, 8, 7, 6], dtype=np.int64)
        second = manager._read_prefill_prompt_ids(shm_index=7, input_len=3)
        np.testing.assert_array_equal(first, np.array([1, 2, 3], dtype=np.int64))
        np.testing.assert_array_equal(second, np.array([9, 8, 7], dtype=np.int64))
    finally:
        shm.close()
        shm.unlink()
        get_unique_server_name.cache_clear()


def test_pd_report_keeps_reading_after_a_prompt_read_failure():
    manager = PdReportManager(args=SimpleNamespace(), pull=None)

    def _fail(shm_index: int, input_len: int) -> np.ndarray:
        raise ValueError(f"shm gone, shm_index={shm_index}, input_len={input_len}")

    manager._read_prefill_prompt_ids = _fail
    manager._queues[100] = asyncio.Queue()
    failed = PdPfPrefillPromptIdsRef(group_request_id=9, pd_master_node_id=100, shm_index=3, input_len=2)
    prompt_ids = np.array([5, 6], dtype=np.int64)
    followed = PdPfPrefillPromptIds(group_request_id=10, pd_master_node_id=100, prompt_ids=prompt_ids)

    _deliver(manager, [failed, followed])

    kind, group_request_id, error_info = manager._queues[100].get_nowait()
    assert (kind, group_request_id) == (ObjType.PD_UPLOAD_GENERATE_ERROR, 9)
    assert error_info.startswith("ValueError:")
    kind, received = manager._queues[100].get_nowait()
    assert kind == ObjType.PD_PF_PREFILL_PROMPT_IDS
    assert received.group_request_id == 10
    np.testing.assert_array_equal(received.prompt_ids, prompt_ids)


def _gate_long_sleep(monkeypatch) -> tuple:
    real_sleep = asyncio.sleep
    release = asyncio.Event()

    async def gated(seconds: float) -> None:
        if seconds == 0:
            await real_sleep(0)
            return None
        await release.wait()
        return None

    monkeypatch.setattr(asyncio, "sleep", gated)
    return real_sleep, release


def _prompt_ids_notice(master_id: int) -> PdPfPrefillPromptIds:
    return PdPfPrefillPromptIds(
        group_request_id=9,
        pd_master_node_id=master_id,
        prompt_ids=np.array([7, 8], dtype=np.int64),
    )


async def _queue_one_report(
    manager: PdReportManager,
    notice: PdPfPrefillPromptIds,
    real_sleep,
) -> asyncio.Task:
    pending = [notice]

    async def recv():
        if pending:
            return pending.pop(0)
        await real_sleep(3600)

    manager._pull = SimpleNamespace(recv=recv)
    task = asyncio.create_task(manager._recv_reports())
    for _ in range(50):
        await real_sleep(0)
        if notice.pd_master_node_id in manager._queues:
            return task
    raise AssertionError("prompt report did not create a master queue")


def test_unconnected_master_queue_is_dropped_after_the_wait(monkeypatch):
    real_sleep, release = _gate_long_sleep(monkeypatch)
    notice = _prompt_ids_notice(master_id=404)

    async def run():
        manager = PdReportManager(args=SimpleNamespace(), pull=None)
        task = await _queue_one_report(manager=manager, notice=notice, real_sleep=real_sleep)
        assert manager._queues[404].qsize() == 1
        release.set()
        for _ in range(50):
            await real_sleep(0)
            if 404 not in manager._queues:
                break
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert 404 not in manager._queues

    asyncio.run(run())


def test_stale_drop_leaves_a_replacement_queue(monkeypatch):
    real_sleep, release = _gate_long_sleep(monkeypatch)
    notice = _prompt_ids_notice(master_id=406)

    async def run():
        manager = PdReportManager(args=SimpleNamespace(), pull=None)
        task = await _queue_one_report(manager=manager, notice=notice, real_sleep=real_sleep)
        replacement = asyncio.Queue()
        replacement.put_nowait(("kept",))
        manager._queues[406] = replacement
        release.set()
        for _ in range(50):
            await real_sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert manager._queues[406] is replacement
        assert manager._queues[406].get_nowait() == ("kept",)

    asyncio.run(run())


def test_stopped_master_connection_leaves_a_replacement_queue():
    async def run():
        manager = PdReportManager(args=SimpleNamespace(), pull=None)
        outgoing = asyncio.Queue()
        manager._queues[7] = outgoing
        master = SimpleNamespace(node_id=7, host_ip_port="127.0.0.1:1")
        task = asyncio.create_task(manager._serve_master(master=master, outgoing=outgoing))
        await asyncio.sleep(0.05)
        replacement = asyncio.Queue()
        manager._queues[7] = replacement
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)
        assert manager._queues[7] is replacement

        same = asyncio.Queue()
        manager._queues[8] = same
        master.node_id = 8
        task = asyncio.create_task(manager._serve_master(master=master, outgoing=same))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)
        assert 8 not in manager._queues

    asyncio.run(run())


def test_prompt_ids_pickle_is_not_the_main_message_name():
    reported = PdPfPrefillPromptIds(
        group_request_id=9,
        pd_master_node_id=100,
        prompt_ids=np.array([1, 2], dtype=np.int64),
    )
    blob = pickle.dumps(reported)
    assert b"PdPfPrefillPromptIds" in blob
    assert b"PdPfPrefillKvReady" not in blob
    main_repo = Path("/mtc/wzj/lightllm_dev2/lightllm_origin_main")
    if not (main_repo / "lightllm/server/pd_io_struct.py").exists():
        return
    script = (
        "import pickle,sys\n"
        "try:\n"
        "    pickle.loads(open(sys.argv[1],'rb').read())\n"
        "except Exception as exc:\n"
        "    print(type(exc).__name__)\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(2)\n"
    )
    blob_path = Path("/tmp/pd_pf_prompt_ids.pkl")
    blob_path.write_bytes(blob)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(main_repo)
    result = subprocess.run(
        [sys.executable, "-c", script, str(blob_path)],
        env=env,
        cwd=str(main_repo),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Error" in result.stdout


def test_prompt_ref_rejects_negative_fields_and_an_overlong_copy(monkeypatch):
    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.shm_utils import create_or_link_shm

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "pdreportedge_0")
    get_unique_server_name.cache_clear()
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    with pytest.raises(ValueError, match="shm_index=-1"):
        manager._read_prefill_prompt_ids(shm_index=-1, input_len=1)
    with pytest.raises(ValueError, match="input_len=-1"):
        manager._read_prefill_prompt_ids(shm_index=0, input_len=-1)

    shm = create_or_link_shm(name="shm_prompts_8", expected_size=20, force_mode="create")
    try:
        view = np.ndarray(shape=(2,), dtype=np.int64, buffer=shm.buf)
        view[:] = np.array([-(2 ** 63), 2 ** 63 - 1], dtype=np.int64)
        copied = manager._read_prefill_prompt_ids(shm_index=8, input_len=2)
        empty = manager._read_prefill_prompt_ids(shm_index=8, input_len=0)
        with pytest.raises(ValueError, match="exceeds shared memory"):
            manager._read_prefill_prompt_ids(shm_index=8, input_len=3)
    finally:
        shm.close()
        shm.unlink()
        get_unique_server_name.cache_clear()
    np.testing.assert_array_equal(copied, np.array([-(2 ** 63), 2 ** 63 - 1], dtype=np.int64))
    assert empty.shape == (0,)
    assert empty.dtype == np.int64


def test_missing_prompt_slot_is_reported_as_generate_error(monkeypatch):
    from lightllm.utils.envs_utils import get_unique_server_name

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "pdreportmissing_0")
    get_unique_server_name.cache_clear()
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    manager._queues[100] = asyncio.Queue()
    notice = PdPfPrefillPromptIdsRef(group_request_id=9, pd_master_node_id=100, shm_index=909090, input_len=1)

    _deliver(manager, [notice])

    kind, group_request_id, error_info = manager._queues[100].get_nowait()
    assert kind == ObjType.PD_UPLOAD_GENERATE_ERROR
    assert group_request_id == 9
    assert "909090" in error_info or "shm_prompts_909090" in error_info
    get_unique_server_name.cache_clear()


def test_cancelled_prompt_read_is_not_a_generate_error():
    manager = PdReportManager(args=SimpleNamespace(), pull=None)

    def _cancel(shm_index: int, input_len: int) -> np.ndarray:
        raise asyncio.CancelledError()

    manager._read_prefill_prompt_ids = _cancel
    manager._queues[100] = asyncio.Queue()
    notice = PdPfPrefillPromptIdsRef(group_request_id=9, pd_master_node_id=100, shm_index=3, input_len=1)

    async def run():
        pending = [notice]

        async def recv():
            if pending:
                return pending.pop(0)
            await asyncio.Event().wait()

        manager._pull = SimpleNamespace(recv=recv)
        task = asyncio.create_task(manager._recv_reports())
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert manager._queues[100].empty()


def test_connected_master_queue_is_kept(monkeypatch):
    real_sleep, release = _gate_long_sleep(monkeypatch)
    notice = _prompt_ids_notice(master_id=405)

    async def run():
        manager = PdReportManager(args=SimpleNamespace(), pull=None)
        manager._tasks[405] = object()
        task = await _queue_one_report(manager, notice, real_sleep)
        assert manager._queues[405].qsize() == 1
        release.set()
        for _ in range(50):
            await real_sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert manager._queues[405].qsize() == 1
        queued = manager._queues[405].get_nowait()
        assert queued[0] == ObjType.PD_PF_PREFILL_PROMPT_IDS
        np.testing.assert_array_equal(queued[1].prompt_ids, np.array([7, 8], dtype=np.int64))

    asyncio.run(run())


def test_prompt_report_for_a_missing_request_does_not_raise():
    from lightllm.server.httpserver_for_pd_master.manager import ReqStatus
    from lightllm.server.httpserver_for_pd_master.pd_pf_master import HttpPdPrefillFirstManagerHelper

    helper = SimpleNamespace(req_id_to_out_inf={})
    reported = PdPfPrefillPromptIds(
        group_request_id=404,
        pd_master_node_id=1,
        prompt_ids=np.array([1], dtype=np.int64),
    )
    HttpPdPrefillFirstManagerHelper.record_pf_prefill_prompt_ids(helper, reported=reported)
    assert 404 not in helper.req_id_to_out_inf

    status = ReqStatus(9, None, None, None, None)
    helper.req_id_to_out_inf[9] = status

    async def fail_and_wake():
        await status.set_error(error_info="ValueError: shm gone")

    asyncio.run(fail_and_wake())
    assert status.pf_prefill_prompt_ids_event.is_set()
    assert status.error_info == "ValueError: shm gone"


def test_pd_report_reports_prefill_prompt_read_failure_to_master():
    class _FatalRead(BaseException):
        pass

    manager = PdReportManager(args=SimpleNamespace(), pull=None)

    def _fail(shm_index: int, input_len: int) -> np.ndarray:
        raise _FatalRead(f"shm gone, shm_index={shm_index}, input_len={input_len}")

    manager._read_prefill_prompt_ids = _fail
    manager._queues[100] = asyncio.Queue()
    notice = PdPfPrefillPromptIdsRef(group_request_id=9, pd_master_node_id=100, shm_index=3, input_len=2)

    _deliver(manager, [notice])

    kind, group_request_id, error_info = manager._queues[100].get_nowait()
    assert kind == ObjType.PD_UPLOAD_GENERATE_ERROR
    assert group_request_id == 9
    assert error_info == "_FatalRead: shm gone, shm_index=3, input_len=2"


def test_pd_report_routes_the_handshake_by_master_id():
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    manager._queues[100] = asyncio.Queue()
    manager._queues[200] = asyncio.Queue()
    status = PDUpKVStatus(9, 100, b"metadata")

    _deliver(manager, [status])

    assert manager._queues[100].get_nowait() == (ObjType.PD_UPLOAD_KV_STATUS, status)
    assert manager._queues[200].empty()


def test_pd_report_holds_a_handshake_until_the_master_connects():
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    manager._queues[100] = asyncio.Queue()
    first = PDUpKVStatus(8, 200, b"metadata")
    second = PDUpKVStatus(8, 300, b"metadata")
    _deliver(manager, [first, second])
    assert manager._queues[100].empty()
    assert manager._queues[200].get_nowait() == (ObjType.PD_UPLOAD_KV_STATUS, first)
    assert manager._queues[300].get_nowait() == (ObjType.PD_UPLOAD_KV_STATUS, second)


def test_successful_report_send_resets_consecutive_failures(monkeypatch):
    sent = []
    attempts = 0

    class FlakySocket:
        def __init__(self):
            self.transport = SimpleNamespace(get_extra_info=lambda key: None)

        async def send(self, payload):
            nonlocal attempts
            attempts += 1
            # Each report succeeds after eleven failed attempts.
            if attempts % 12 != 0:
                raise ConnectionError("send failed")
            sent.append(payload)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

    monkeypatch.setattr("websockets.connect", lambda **kwargs: FlakySocket())

    original_sleep = asyncio.sleep

    async def no_sleep(delay):
        await original_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    async def run():
        manager = PdReportManager(args=SimpleNamespace(), pull=None)
        outgoing = asyncio.Queue()
        for request_id in (8, 16):
            outgoing.put_nowait((ObjType.PD_UPLOAD_KV_STATUS, PDUpKVStatus(request_id, 100, b"metadata")))
        task = asyncio.create_task(
            manager._serve_master(master=SimpleNamespace(node_id=100, host_ip_port="127.0.0.1:1"), outgoing=outgoing)
        )
        for _ in range(50):
            if len(sent) == 2:
                break
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert [pickle.loads(payload) for payload in sent] == [
        (ObjType.PD_UPLOAD_KV_STATUS, PDUpKVStatus(request_id, 100, b"metadata")) for request_id in (8, 16)
    ]


@pytest.mark.parametrize("failure_stage", ["connect", "send"])
def test_twelve_failures_drop_only_the_stalled_masters_backlog(monkeypatch, caplog, failure_stage):
    master = SimpleNamespace(node_id=100, host_ip_port="127.0.0.1:1")
    manager = PdReportManager(args=SimpleNamespace(), pull=None)
    outgoing = asyncio.Queue()
    manager._queues = {100: outgoing, 200: asyncio.Queue()}
    outgoing.put_nowait((ObjType.PD_PF_PREFILL_PROMPT_IDS, _prompt_ids_notice(master_id=100)))
    outgoing.put_nowait((ObjType.PD_UPLOAD_KV_STATUS, PDUpKVStatus(16, 100, b"metadata")))
    outgoing.put_nowait((ObjType.PD_UPLOAD_GENERATE_ERROR, 24, "ValueError: shm gone"))
    manager._queues[200].put_nowait("other master")

    websocket = MagicMock()
    websocket.__aenter__.return_value = websocket
    websocket.transport.get_extra_info.return_value = None
    # Stop when the first report reaches the recovered connection.
    websocket.send = AsyncMock(side_effect=asyncio.CancelledError)
    failures = [ConnectionError] * 12
    if failure_stage == "connect":
        websocket.__aenter__.side_effect = [*failures, websocket]
    else:
        websocket.send.side_effect = [*failures, asyncio.CancelledError]
    monkeypatch.setattr("websockets.connect", lambda **kwargs: websocket)

    queue_sizes = []

    async def retry(delay):
        queue_sizes.append(outgoing.qsize())
        assert len(queue_sizes) <= 12, "unexpected reconnect after recovery"
        if len(queue_sizes) == 12:
            manager._queues[100].put_nowait("fresh")

    monkeypatch.setattr(asyncio, "sleep", retry)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(asyncio.wait_for(manager._serve_master(master=master, outgoing=outgoing), timeout=2))

    waiting = 3 if failure_stage == "connect" else 2  # A failed send holds the first report in pending.
    assert queue_sizes == [waiting] * 11 + [0]
    assert pickle.loads(websocket.send.await_args.args[0]) == "fresh"
    assert manager._queues[200].get_nowait() == "other master"
    warning = "pd report dropped 3 reports for master 100 after 12 consecutive failures, group_request_ids=[9, 16, 24]"
    assert (pd_report_logger.name, logging.WARNING, warning) in caplog.record_tuples


def test_master_reports_kv_status_from_the_register_channel(monkeypatch):
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.args = SimpleNamespace(config_server_host=None, config_server_port=None)
        manager.update_req_status = AsyncMock()

        async def idle(self):
            await asyncio.Event().wait()

        monkeypatch.setattr(HttpServerManagerForPDMaster, "timer_log", idle)
        task = asyncio.create_task(manager.handle_loop())
        try:
            for _ in range(50):
                if getattr(manager, "infos_queues", None) is not None:
                    break
                await asyncio.sleep(0.01)
            status = PDUpKVStatus(8, 100, b"metadata")
            await manager.infos_queues.put((ObjType.PD_UPLOAD_KV_STATUS, status))
            for _ in range(50):
                if manager.update_req_status.await_count:
                    break
                await asyncio.sleep(0.01)
            manager.update_req_status.assert_awaited_once_with(status)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
