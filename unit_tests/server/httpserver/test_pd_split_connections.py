import asyncio
import json
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.server.httpserver import pd_loop
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.httpserver_for_pd_master import manager as pd_master_manager
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.pd_io_struct import ObjType, PD_Master_Obj
from lightllm.utils.websocket_utils import PD_WEBSOCKET_WRITE_LIMIT

pytestmark = pytest.mark.usefixtures("single_http_worker_start_args")


def _registration(args, dp_index=None, mode="prefill"):
    info = {
        "node_id": 1,
        "client_ip_port": "p:8000" if mode == "prefill" else "d:8000",
        "mode": mode,
        "start_args": dict(vars(args), dp=8, nnodes=2),
    }
    if dp_index is not None:
        info["dp_index"] = dp_index
    return info


def test_split_connections_register_select_update_and_reconnect_independently():
    args = StartArgs(select_p_d_node_strategy="cache_aware", pd_master_mode="1p1d")
    manager = PDManager(args)
    sockets = [object() for _ in range(4)]
    for rank, websocket in enumerate(sockets):
        manager.register_pd(_registration(args, rank), websocket)
    manager.register_pd(_registration(args, mode="decode"), object())
    assert len(manager.prefill_nodes) == 4
    assert manager.is_pd_nodes_ready()
    assert {node.to_llm_url() for node in manager.prefill_nodes} == {"http://p:8000/pd_generate_stream"}

    prompt = "x" * 1025
    cached_node = manager.prefill_nodes[3]
    asyncio.run(manager.selector.insert_prompt_cache(prompt, cached_node))
    selected, _, extra = asyncio.run(manager.selector.select_p_d_node(prompt, None, None))
    assert selected is cached_node
    assert extra.estimated_cache_hit_rate == 1.0
    for rank in range(4):
        manager.update_node_load_info({"connection_key": f"p:8000/dp{rank}", "total_token_usage_rate": rank / 10})
    assert [node.run_status.total_token_usage_rate for node in manager.prefill_nodes] == [0, 0.1, 0.2, 0.3]
    replacement_socket = object()
    manager.register_pd(dict(_registration(args, 3), connection_id="replacement"), replacement_socket)
    assert manager.url_to_pd_nodes["p:8000/dp3"] is cached_node
    manager.remove_pd(cached_node, sockets[3])
    assert cached_node.sub_connections == {"replacement": replacement_socket}
    assert cached_node in manager.prefill_nodes
    assert cached_node in manager.selector.prefill_nodes
    manager.remove_pd(cached_node, replacement_socket)
    assert len(manager.prefill_nodes) == 3
    assert "p:8000/dp3" not in manager.url_to_pd_nodes


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_unsplit_reconnection_ignores_old_connection_id_cleanup(mode):
    args = StartArgs()
    manager = PDManager(args)
    info = dict(_registration(args, mode=mode), connection_id="old")
    new_info = dict(info, connection_id="new")
    old_socket, new_socket = object(), object()
    node = manager.register_pd(info, old_socket)
    manager.register_pd(new_info, new_socket)
    key = f"{info['client_ip_port']}/dpNone"
    manager.remove_pd(node, old_socket)
    assert manager.url_to_pd_nodes[key] is node
    assert node.sub_connections == {"new": new_socket}
    manager.remove_pd(node, new_socket)
    assert key not in manager.url_to_pd_nodes


def test_master_picks_one_live_websocket(monkeypatch):
    import lightllm.server.pd_io_struct as pd_io_struct

    args = StartArgs()
    manager = PDManager(args)
    info = dict(_registration(args, mode="decode"), connection_id="worker-0")
    first_ws, second_ws = object(), object()
    node = manager.register_pd(info, first_ws)
    manager.register_pd(dict(info, connection_id="worker-1"), second_ws)
    del node.sub_connections["worker-0"]
    assert node.pick_websocket() is second_ws
    monkeypatch.setattr(pd_io_struct.random, "choice", lambda items: second_ws)
    assert node.pick_websocket() is second_ws


@pytest.mark.parametrize(
    "split, dp, nnodes, expected",
    [(False, 8, 2, [None]), (True, 8, 2, [0, 1, 2, 3]), (True, 1, 1, [0]), (True, 1, 2, [0])],
)
def test_prefill_opens_local_dp_connections(monkeypatch, split, dp, nnodes, expected):
    async def run():
        args = StartArgs(host="p", run_mode="prefill", dp=dp, nnodes=nnodes, use_dp_split_mode_connect_pd_master=split)
        manager = HttpServerManager.__new__(HttpServerManager)
        manager.args = args
        manager.pd_mode = pd_loop.NodeRole.P
        manager.is_multinode_tp_slave = False
        manager.recycle_resource_loop = AsyncMock()
        started = []

        async def connect(_manager, dp_index=None):
            started.append(dp_index)

        async def receive():
            while len(started) < len(expected):
                await asyncio.sleep(0)
            raise asyncio.CancelledError()

        manager.zmq_recv_socket = SimpleNamespace(recv_pyobj=receive)
        timer = AsyncMock()
        monkeypatch.setattr(pd_loop, "timer_log", timer)
        monkeypatch.setattr(pd_loop, "pd_handle_loop", connect)
        with pytest.raises(asyncio.CancelledError):
            await manager.handle_loop()
        assert started == expected
        timer.assert_awaited_once_with(manager)

    asyncio.run(run())


@pytest.mark.parametrize("dp_index", [None, 0, 3])
def test_pd_handle_loop_passes_its_fixed_rank_to_each_master(monkeypatch, dp_index):
    async def run():
        manager = SimpleNamespace(args=StartArgs(host="p", run_mode="prefill"), pd_mode=pd_loop.NodeRole.P)
        started = []
        tasks = []
        masters = {rank: PD_Master_Obj(rank, f"master{rank}:8000") for rank in (1, 2)}

        async def connect(_manager, master, rank):
            started.append((master.node_id, rank))
            tasks.append(asyncio.current_task())
            await asyncio.Event().wait()

        async def stop_after_connections(_seconds):
            while len(started) < len(masters):
                await original_sleep(0)
            raise asyncio.CancelledError()

        original_sleep = asyncio.sleep
        monkeypatch.setattr(pd_loop, "_get_pd_master_objs", AsyncMock(return_value=masters))
        monkeypatch.setattr(pd_loop, "_pd_handle_task", connect)
        monkeypatch.setattr(pd_loop.asyncio, "sleep", stop_after_connections)
        try:
            with pytest.raises(asyncio.CancelledError):
                await pd_loop.pd_handle_loop(manager, dp_index)
            assert started == [(1, dp_index), (2, dp_index)]
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("dp_index", [None, 0, 3])
def test_connection_registers_rank_binds_requests_and_reports_rank_load(monkeypatch, dp_index):
    from lightllm.server import api_http

    async def run():
        args = StartArgs(run_mode="prefill", dp=8, nnodes=2)
        manager = SimpleNamespace(
            args=args,
            host_ip="p",
            pd_mode=pd_loop.NodeRole.P,
        )
        monkeypatch.setattr(
            api_http,
            "g_objs",
            SimpleNamespace(
                args=args,
                httpserver_manager=manager,
                shared_token_load=SimpleNamespace(get_dynamic_max_load=lambda rank: rank / 10),
            ),
        )
        monkeypatch.setattr(pd_loop, "get_shm_port_args", lambda: SimpleNamespace(port=8000))
        params = SamplingParams()
        params.init(None, max_new_tokens=1)
        params.group_request_id = 123
        params.suggested_dp_index = -1
        dispatched = asyncio.Event()
        payloads = []

        async def generate(**kwargs):
            req_params = kwargs["sampling_params"]
            assert req_params.suggested_dp_index == (-1 if dp_index is None else dp_index)
            assert kwargs["pd_upload_websocket"] is websocket
            await kwargs["forwarding_queue"].put((123, "P", {}, FinishStatus()))
            dispatched.set()

        requests = 0

        async def receive():
            nonlocal requests
            requests += 1
            if requests == 1:
                return pickle.dumps((ObjType.REQ, ("prompt", params, None)))
            await dispatched.wait()
            while not any(isinstance(payload, tuple) and payload[0] == ObjType.TOKEN_PACKS for payload in payloads):
                await asyncio.sleep(0)
            raise asyncio.CancelledError()

        async def send(payload):
            payloads.append(json.loads(payload) if isinstance(payload, str) else pickle.loads(payload))

        websocket = SimpleNamespace(
            send=send, recv=receive, transport=SimpleNamespace(get_extra_info=lambda _key: MagicMock())
        )

        class Connection:
            async def __aenter__(self):
                return websocket

            async def __aexit__(self, *_args):
                return False

        def connect(uri, **kwargs):
            assert uri == "ws://master:8000/pd_register"
            assert kwargs["write_limit"] == PD_WEBSOCKET_WRITE_LIMIT
            assert kwargs["compression"] is None
            return Connection()

        monkeypatch.setattr(pd_loop.websockets, "connect", connect)
        monkeypatch.setattr(pd_loop, "_pd_process_generate", generate)
        await asyncio.wait_for(pd_loop._pd_handle_task(manager, PD_Master_Obj(1, "master:8000"), dp_index), 2)
        assert payloads[0].get("dp_index") == dp_index
        assert "dp_index" in payloads[0]
        for payload in payloads[1:]:
            if payload[0] != ObjType.TOKEN_PACKS:
                continue
            load = payload[-1]
            assert "dp_index" not in load
            assert load["connection_key"] == f"p:8000/dp{dp_index}"
            assert load["total_token_usage_rate"] == pytest.approx(0.15 if dp_index is None else dp_index / 10)
        assert args.host != "p"  # Registration must not mutate shared startup arguments.

    asyncio.run(run())


@pytest.mark.parametrize("dp_index", [None, 0, 3])
@pytest.mark.parametrize("with_source", [False, True], ids=["legacy", "connection-source"])
def test_reported_load_key_matches_registered_connection_without_rewriting(monkeypatch, dp_index, with_source):
    from fastapi import WebSocketDisconnect
    from lightllm.server import api_http, api_http_pd

    args = StartArgs(dp=8, nnodes=2, pd_node_id=1)
    manager = PDManager(args)
    info = _registration(args, dp_index)
    if with_source:
        info["connection_id"] = f"load-source-{dp_index}"
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(
            args=args,
            httpserver_manager=SimpleNamespace(host_ip="p"),
            shared_token_load=SimpleNamespace(get_dynamic_max_load=lambda _rank: 0.7),
        ),
    )
    monkeypatch.setattr(pd_loop, "get_shm_port_args", lambda: SimpleNamespace(port=8000))
    load_info = pd_loop._get_load_info(dp_index)
    message = (ObjType.TOKEN_PACKS, [], load_info)
    messages = iter([pickle.dumps(message)])
    updated_nodes = []

    async def receive():
        try:
            return next(messages)
        except StopIteration:
            raise WebSocketDisconnect()

    async def handle(obj):
        assert obj[2] == load_info
        manager.update_node_load_info(obj[2])
        assert manager.url_to_pd_nodes[obj[2]["connection_key"]].sub_connections[info.get("connection_id")] is websocket
        updated_nodes.append(manager.url_to_pd_nodes[obj[2]["connection_key"]])

    websocket = SimpleNamespace(
        accept=AsyncMock(),
        client=("p", 8000),
        receive_text=AsyncMock(return_value=json.dumps(info)),
        receive_bytes=receive,
    )
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(
            httpserver_manager=SimpleNamespace(
                register_pd=AsyncMock(side_effect=manager.register_pd),
                remove_pd=AsyncMock(side_effect=manager.remove_pd),
                put_to_handle_queue=handle,
            )
        ),
    )
    asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    assert len(updated_nodes) == 1
    assert updated_nodes[0].dp_index == dp_index
    assert info.get("connection_id") not in updated_nodes[0].sub_connections
    assert updated_nodes[0].run_status.total_token_usage_rate == 0.7


def test_queue_skips_batch_wait_by_default_and_on_timeout(monkeypatch):
    async def run():
        queue = pd_loop.AsyncQueue()
        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)

        await queue.put("a")
        assert await queue.wait_to_get_all_data() == ["a"]

        # 模拟空队列等待超时，此时即使启用了合并也应立即返回。
        monkeypatch.setattr(queue, "wait_to_ready", AsyncMock())
        assert await queue.wait_to_get_all_data(batch_wait_window_ms=3) == []
        sleep.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    "role, wait_ms, expected",
    [("prefill", 3, ["a"]), ("decode", 0, ["a"]), ("decode", 7, ["a", "b"])],
)
def test_token_forwarding_batch_wait(monkeypatch, role, wait_ms, expected):
    async def run():
        queue = pd_loop.AsyncQueue()
        await queue.put("a")
        sent = []

        # 用第二条数据入队模拟等待期间另一个请求产生输出，避免测试依赖实际调度时序。
        async def put_during_wait(delay):
            assert delay == wait_ms / 1000
            await queue.put("b")

        async def send(payload):
            sent.append(pickle.loads(payload)[1])
            # 只检查第一次发送的内容，随后结束常驻的转发协程。
            raise asyncio.CancelledError

        monkeypatch.setattr(pd_loop, "get_env_start_args", lambda: SimpleNamespace(run_mode=role))
        monkeypatch.setattr(pd_loop, "get_pd_decode_token_batch_wait_ms", lambda: wait_ms)
        monkeypatch.setattr(pd_loop, "_get_load_info", lambda _: {})
        monkeypatch.setattr(asyncio, "sleep", put_during_wait)
        with pytest.raises(asyncio.CancelledError):
            await pd_loop._up_tokens_to_pd_master(queue, SimpleNamespace(send=send))
        assert sent == [expected]

    asyncio.run(run())


def test_token_packs_split_before_they_exceed_the_websocket_limit(monkeypatch):
    from lightllm.server.httpserver.async_queue import AsyncQueue

    sent = []

    async def send(payload):
        sent.append(pickle.loads(payload))

    async def run():
        load_info = {"connection_key": "p:8000/dpNone"}
        one_item = pickle.dumps((ObjType.TOKEN_PACKS, ["a"], load_info))
        monkeypatch.setattr(pd_loop, "_get_load_info", lambda dp_index=None: load_info)
        monkeypatch.setattr(pd_loop, "websocket_message_exceeds_limit", lambda payload: len(payload) > len(one_item))
        queue = AsyncQueue()
        await queue.put("a")
        await queue.put("b")
        task = asyncio.create_task(
            pd_loop._up_tokens_to_pd_master(forwarding_queue=queue, websocket=SimpleNamespace(send=send))
        )
        try:
            for _ in range(50):
                if len(sent) == 2:
                    break
                await asyncio.sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert [message[1] for message in sent] == [["a"], ["b"]]

    asyncio.run(run())


@pytest.mark.parametrize("role, packet_sizes", [("decode", [256, 256, 1]), ("prefill", [513])])
def test_token_packs_bound_a_decode_backlog_before_pickle_and_preserve_order(monkeypatch, role, packet_sizes):
    """A stalled send must not turn the next queue drain into one giant frame."""

    sent = []
    fairness_yields = []
    real_sleep = asyncio.sleep

    async def send(payload):
        sent.append(pickle.loads(payload))

    async def fair_sleep(delay):
        fairness_yields.append(delay)
        await real_sleep(0)

    async def run():
        queue = pd_loop.AsyncQueue()
        terminal_at = 512
        for index in range(513):
            status = FinishStatus(FinishStatus.FINISHED_STOP if index == terminal_at else FinishStatus.NO_FINISH)
            await queue.put((8 + index, str(index), {"index": index}, status))
        task = asyncio.create_task(
            pd_loop._up_tokens_to_pd_master(forwarding_queue=queue, websocket=SimpleNamespace(send=send))
        )
        try:
            for _ in range(100):
                if len(sent) == len(packet_sizes):
                    break
                await real_sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert [len(message[1]) for message in sent] == packet_sizes
        entries = [entry for message in sent for entry in message[1]]
        assert [entry[2]["index"] for entry in entries] == list(range(513))
        assert entries[-1][3].is_stopped()
        assert fairness_yields == [0] * (len(packet_sizes) - 1)

    monkeypatch.setattr(pd_loop, "get_env_start_args", lambda: StartArgs(run_mode=role))
    monkeypatch.setattr(pd_loop, "get_pd_decode_token_batch_wait_ms", lambda: 0)
    monkeypatch.setattr(pd_loop, "websocket_message_exceeds_limit", lambda **_: False)
    monkeypatch.setattr(pd_loop, "_get_load_info", lambda dp_index=None: {"connection_key": "p:8000/dpNone"})
    monkeypatch.setattr(pd_loop.asyncio, "sleep", fair_sleep)
    asyncio.run(run())


def test_token_packs_normal_packet_has_no_extra_fairness_yield(monkeypatch):
    sent = []
    fairness_yields = []
    real_sleep = asyncio.sleep

    async def send(payload):
        sent.append(pickle.loads(payload))

    async def fair_sleep(delay):
        fairness_yields.append(delay)
        await real_sleep(0)

    async def run():
        queue = pd_loop.AsyncQueue()
        await queue.put((8, "first", {}, FinishStatus()))
        await queue.put((9, "last", {}, FinishStatus(FinishStatus.FINISHED_STOP)))
        task = asyncio.create_task(
            pd_loop._up_tokens_to_pd_master(forwarding_queue=queue, websocket=SimpleNamespace(send=send))
        )
        try:
            for _ in range(50):
                if sent:
                    break
                await real_sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert [entry[1] for entry in sent[0][1]] == ["first", "last"]
        assert sent[0][1][-1][3].is_stopped()
        assert fairness_yields == []

    monkeypatch.setattr(pd_loop, "get_env_start_args", lambda: StartArgs(run_mode="decode"))
    monkeypatch.setattr(pd_loop, "get_pd_decode_token_batch_wait_ms", lambda: 0)
    monkeypatch.setattr(pd_loop, "websocket_message_exceeds_limit", lambda **_: False)
    monkeypatch.setattr(pd_loop, "_get_load_info", lambda dp_index=None: {"connection_key": "p:8000/dpNone"})
    monkeypatch.setattr(pd_loop.asyncio, "sleep", fair_sleep)
    asyncio.run(run())


def test_pd_master_token_packets_keep_order_and_yield_across_legacy_frames(monkeypatch):
    """Master fairness applies to old large packets and consecutive small packets."""

    fairness_yields = []
    real_sleep = asyncio.sleep

    async def fair_sleep(delay):
        fairness_yields.append(delay)
        await real_sleep(0)

    async def run():
        master = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        load_updates = []
        master.pd_manager = SimpleNamespace(update_node_load_info=load_updates.append)
        request_status = SimpleNamespace(lock=asyncio.Lock(), out_token_info_list=[], event=asyncio.Event())
        master.req_id_to_out_inf = {8: request_status}
        status = FinishStatus(FinishStatus.FINISHED_STOP)

        small = [(8, "first", {"index": 0}, FinishStatus()), (8, "last", {"index": 1}, status)]
        remaining = await master._handle_token_packs(small, {"load": 1}, 0)
        assert remaining == 2
        assert fairness_yields == []
        assert [item[1] for item in request_status.out_token_info_list] == ["first", "last"]
        assert request_status.out_token_info_list[-1][3].is_stopped()

        request_status.out_token_info_list.clear()
        first_frame = [(8, str(index), {"index": index}, FinishStatus()) for index in range(255)]
        second_frame = [(8, "terminal", {"index": 255}, status)]
        third_frame = [(8, "after-boundary", {"index": 256}, FinishStatus())]
        remaining = await master._handle_token_packs(first_frame, {"load": 2}, 0)
        assert remaining == 255
        remaining = await master._handle_token_packs(second_frame, {"load": 3}, remaining)
        # Exactly reaching the budget remains a normal packet.  The first
        # token work of the next frame is where Master yields fairly.
        assert remaining == 256
        assert fairness_yields == []
        remaining = await master._handle_token_packs(third_frame, {"load": 4}, remaining)
        assert remaining == 1
        assert fairness_yields == [0]
        assert [item[2]["index"] for item in request_status.out_token_info_list] == list(range(257))
        assert request_status.out_token_info_list[255][3].is_stopped()
        assert load_updates == [{"load": 1}, {"load": 2}, {"load": 3}, {"load": 4}]

        request_status.out_token_info_list.clear()
        fairness_yields.clear()
        old_large_packet = [(8, str(index), {"index": index}, FinishStatus()) for index in range(257)]
        remaining = await master._handle_token_packs(old_large_packet, {"load": 5}, 0)
        assert remaining == 1
        assert fairness_yields == [0]
        assert [item[2]["index"] for item in request_status.out_token_info_list] == list(range(257))

    monkeypatch.setattr(pd_master_manager.asyncio, "sleep", fair_sleep)
    asyncio.run(run())


def test_pd_master_cancels_during_backlog_yield(monkeypatch):
    real_sleep = asyncio.sleep

    async def run():
        master = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        master.args = SimpleNamespace(config_server_host=None, config_server_port=None)
        master.timer_log = AsyncMock()
        master.pd_manager = SimpleNamespace(update_node_load_info=lambda _: None)
        status = SimpleNamespace(lock=asyncio.Lock(), out_token_info_list=[], event=asyncio.Event())
        master.req_id_to_out_inf = {8: status}
        yielding = asyncio.Event()

        async def pause(_delay):
            yielding.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(pd_master_manager.asyncio, "sleep", pause)
        task = asyncio.create_task(master.handle_loop())
        try:
            await real_sleep(0)
            budget = pd_master_manager.PD_MASTER_TOKEN_PACK_YIELD_ITEMS
            packet = [(8, "token", {}, FinishStatus())] * (budget // 2)
            for entries in (packet, packet, packet[:1]):
                await master.put_to_handle_queue((ObjType.TOKEN_PACKS, entries, {}))
            await asyncio.wait_for(yielding.wait(), timeout=1)
            assert len(status.out_token_info_list) == budget
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_split_option_defaults_off_and_is_prefill_only():
    from lightllm.server.api_server import launch_server

    parser = make_argument_parser()
    assert parser.parse_args([]).use_dp_split_mode_connect_pd_master is False
    assert parser.parse_args(["--use_dp_split_mode_connect_pd_master"]).use_dp_split_mode_connect_pd_master is True
    assert StartArgs().use_dp_split_mode_connect_pd_master is False
    with pytest.raises(ValueError, match="only supports prefill"):
        launch_server(StartArgs(run_mode="decode", use_dp_split_mode_connect_pd_master=True))
