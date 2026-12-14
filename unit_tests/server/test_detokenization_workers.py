import argparse
import asyncio
import json
import os
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq
import zmq.asyncio

from lightllm.server import api_cli, api_server, api_start
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.detokenization import manager as detoken_manager_module
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name
from lightllm.utils.service_shm_cleanup import ServiceShmCleanup
from lightllm.utils.shm_port_args import ShmPortArgs, get_shm_port_args


def test_detokenization_workers_cli_and_start_args_default_to_none():
    assert StartArgs().detokenization_workers is None

    parser = argparse.ArgumentParser()
    api_cli.add_cli_args(parser)
    assert parser.parse_args([]).detokenization_workers is None
    assert parser.parse_args(["--detokenization_workers", "4"]).detokenization_workers == 4


@pytest.mark.parametrize(
    ("run_mode", "workers", "dp", "nnodes", "node_rank", "expected"),
    [
        ("normal", None, 1, 1, 0, 1),
        ("prefill", None, 1, 1, 0, 1),
        ("decode", None, 1, 1, 0, 2),
        ("decode", 1, 1, 1, 0, 1),
        ("normal", 3, 1, 1, 0, 3),
        ("prefill", 4, 1, 1, 0, 4),
        ("decode", None, 1, 2, 1, 2),
        ("normal", None, 1, 2, 1, 1),
        ("pd_master", None, 1, 1, 0, None),
        ("config_server", None, 1, 1, 0, None),
        ("visual_only", None, 1, 1, 0, None),
    ],
)
def test_detokenization_workers_follow_run_mode(monkeypatch, run_mode, workers, dp, nnodes, node_rank, expected):
    seen = {}

    def capture(args):
        seen["workers"] = args.detokenization_workers

    monkeypatch.setattr(api_start, "normal_or_p_d_start", capture)
    monkeypatch.setattr(api_start, "pd_master_start", capture)
    monkeypatch.setattr(api_start, "pd_master_multi_worker_start", capture)
    monkeypatch.setattr(api_start, "config_server_start", capture)
    monkeypatch.setattr(api_start, "visual_only_start", capture)
    monkeypatch.setattr(api_server, "set_log_node_role", Mock())
    monkeypatch.setattr(api_server.torch.multiprocessing, "set_start_method", Mock())

    api_server.launch_server(
        StartArgs(
            run_mode=run_mode,
            detokenization_workers=workers,
            dp=dp,
            nnodes=nnodes,
            node_rank=node_rank,
        )
    )
    assert seen["workers"] == expected


@pytest.mark.parametrize("invalid_workers", [0, -2])
def test_detokenization_workers_rejects_non_positive(invalid_workers):
    args = StartArgs(run_mode="decode", detokenization_workers=invalid_workers)
    with pytest.raises(ValueError, match="detokenization_workers must be at least 1"):
        api_server.configure_detokenization_workers(args)


def test_detoken_worker_disables_tokenizer_parallelism_before_init(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setattr(detoken_manager_module, "graceful_registry", Mock())
    monkeypatch.setattr(detoken_manager_module.setproctitle, "setproctitle", Mock())

    def init_manager(args, worker_id):
        assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
        return Mock()

    monkeypatch.setattr(detoken_manager_module, "DeTokenizationManager", init_manager)
    detoken_manager_module.start_detokenization_process(StartArgs(detokenization_workers=2), 1, Mock())


def test_shm_port_args_allocates_detoken_port_lists(monkeypatch):
    service_name = f"test_detoken_ports_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(vars(StartArgs(detokenization_workers=3))))
    get_unique_server_name.cache_clear()
    get_env_start_args.cache_clear()
    ShmPortArgs._instance = None

    try:
        ports = get_shm_port_args(create=True)
        detoken_ports = ports.detokenization_ports
        http_ports = ports.http_server_ports

        assert len(detoken_ports) == 3
        assert len(http_ports) == 3
        assert len(set(detoken_ports + http_ports)) == 6
        assert not hasattr(ports, "detokenization_port")
        assert not hasattr(ports, "http_server_port")
    finally:
        if ShmPortArgs._instance is not None:
            ShmPortArgs._instance.close()
        ServiceShmCleanup.cleanup_posix_shm(service_name)
        ServiceShmCleanup.cleanup_ipc_files(service_name)
        get_unique_server_name.cache_clear()
        get_env_start_args.cache_clear()


def test_multi_detoken_zmq_push_pull_and_pub_sub(monkeypatch):
    service_name = f"test_detoken_zmq_{uuid.uuid4().hex[:8]}"
    args = StartArgs(run_mode="decode", detokenization_workers=2, zmq_mode="tcp://", eos_id=[2])
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(vars(args)))
    get_unique_server_name.cache_clear()
    get_env_start_args.cache_clear()
    ShmPortArgs._instance = None

    monkeypatch.setattr(
        detoken_manager_module,
        "get_tokenizer",
        lambda *a, **kw: SimpleNamespace(all_special_ids=[]),
    )
    monkeypatch.setattr(detoken_manager_module, "ShmReqManager", lambda: SimpleNamespace())

    managers = []
    ctx = zmq.Context(1)
    async_ctx = zmq.asyncio.Context(1)
    push_sock = ctx.socket(zmq.PUSH)
    sub_sock = async_ctx.socket(zmq.SUB)

    try:
        ports = get_shm_port_args(create=True)
        managers = [
            detoken_manager_module.DeTokenizationManager(args=args, worker_id=0),
            detoken_manager_module.DeTokenizationManager(args=args, worker_id=1),
        ]

        for port in ports.detokenization_ports:
            push_sock.connect(f"{args.zmq_mode}127.0.0.1:{port}")
        for port in ports.http_server_ports:
            sub_sock.connect(f"{args.zmq_mode}127.0.0.1:{port}")
        sub_sock.setsockopt(zmq.SUBSCRIBE, b"")

        # 验证 PUSH 轮询分发到两个 Detoken worker 的 PULL 端口
        for idx in range(4):
            push_sock.send_pyobj(idx)

        received_by_worker = [
            [managers[0].zmq_recv_socket.recv_pyobj() for _ in range(2)],
            [managers[1].zmq_recv_socket.recv_pyobj() for _ in range(2)],
        ]
        assert sorted(received_by_worker[0] + received_by_worker[1]) == [0, 1, 2, 3]
        assert len(received_by_worker[0]) == 2
        assert len(received_by_worker[1]) == 2

        # 验证两个 Detoken worker 的 PUB 通知都能唤醒同一个 HttpServer SUB
        async def check_sub():
            await asyncio.sleep(0.05)
            managers[0].pub_to_httpserver.send_pyobj(("w0",))
            managers[1].pub_to_httpserver.send_pyobj(("w1",))
            await asyncio.sleep(0.02)
            first = await asyncio.wait_for(sub_sock.recv_pyobj(), timeout=1.0)
            drained = [first]
            while sub_sock.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                drained.append(await sub_sock.recv_pyobj(zmq.NOBLOCK))
            assert set(drained) == {("w0",), ("w1",)}

        asyncio.run(check_sub())
    finally:
        push_sock.close(linger=0)
        sub_sock.close(linger=0)
        for m in managers:
            m.zmq_recv_socket.close(linger=0)
            m.pub_to_httpserver.close(linger=0)
        ctx.term()
        async_ctx.term()
        if ShmPortArgs._instance is not None:
            ShmPortArgs._instance.close()
        ServiceShmCleanup.cleanup_posix_shm(service_name)
        ServiceShmCleanup.cleanup_ipc_files(service_name)
        get_unique_server_name.cache_clear()
        get_env_start_args.cache_clear()


def test_launch_subprocesses_starts_configured_detoken_workers(monkeypatch, tmp_path):
    captured = {}
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "llama", "max_position_embeddings": 1024, "torch_dtype": "bfloat16", "eos_token_id": [2]}
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(api_start, "_validate_pd_features", lambda args: None)
    monkeypatch.setattr(api_start, "configure_decode_open_file_limit", lambda args: None)
    monkeypatch.setattr(api_start, "_set_envs_and_config", lambda args: None)
    monkeypatch.setattr(api_start, "has_vision_module", lambda _: False)
    monkeypatch.setattr(api_start, "has_audio_module", lambda _: False)
    monkeypatch.setattr(api_start, "is_hybrid_att_model", lambda _: False)
    monkeypatch.setattr(api_start, "auto_set_page_size", lambda args: None)
    monkeypatch.setattr(api_start, "auto_set_fused_shared_experts", lambda args: None)
    monkeypatch.setattr(api_start, "auto_set_response_parsers", lambda args: None)
    monkeypatch.setattr(api_start, "auto_configure_allreduce_flags_from_args", lambda args: None)
    monkeypatch.setattr(api_start, "auto_set_cpu_cache_token_page_size", lambda args, is_hybrid: None)
    monkeypatch.setattr(api_start, "check_recommended_shm_size", lambda args: None)
    monkeypatch.setattr(api_start, "validate_ports", lambda ports: None)
    monkeypatch.setattr(api_start, "send_and_receive_node_ip", lambda args: None)
    monkeypatch.setattr(api_start, "get_shm_port_args", lambda create=False: None)
    monkeypatch.setattr(api_start.process_manager, "setup_exit_controller", lambda: None)
    monkeypatch.setattr(api_start.process_manager, "register_process_tree", lambda proc: None)
    monkeypatch.setattr(api_start, "start_pd_report_process", object(), raising=False)

    def fake_start(start_funcs=None, start_args=None):
        if api_start.start_router_process in start_funcs:
            captured["funcs"] = list(start_funcs)
            captured["args"] = list(start_args)
            return ["router_proc"] + [f"detoken_{i}" for i in range(len(start_funcs) - 1)]
        return [None] * len(start_funcs)

    monkeypatch.setattr(api_start.process_manager, "start_submodule_processes", fake_start)
    monkeypatch.setattr("lightllm.server.pd_report.manager.start_pd_report_process", lambda *a, **kw: None)

    args = StartArgs(
        run_mode="decode",
        model_dir=str(model_dir),
        disable_vision=True,
        disable_audio=True,
        disable_shm_warning=True,
        max_req_total_len=512,
        data_type="bf16",
        eos_id=[2],
    )
    api_start._launch_subprocesses(args)

    assert args.detokenization_workers == 2
    assert captured["funcs"] == [
        api_start.start_router_process,
        api_start.start_detokenization_process,
        api_start.start_detokenization_process,
    ]
    assert captured["args"] == [(args,), (args, 0), (args, 1)]


@pytest.mark.parametrize(
    ("detoken_workers", "burst_count", "expected_scans", "expect_remaining_pollin"),
    [
        (1, 3, 3, False),
        (2, 3, 1, False),
        (2, 12, 1, True),
    ],
)
def test_httpserver_handle_loop_wakeup_coalescing(
    detoken_workers, burst_count, expected_scans, expect_remaining_pollin
):
    from lightllm.server.httpserver.manager import HttpServerManager
    from lightllm.server.pd_io_struct import NodeRole

    async def run():
        ctx = zmq.asyncio.Context(1)
        pub_sock = ctx.socket(zmq.PUB)
        sub_sock = ctx.socket(zmq.SUB)
        port = pub_sock.bind_to_random_port("tcp://127.0.0.1")
        sub_sock.connect(f"tcp://127.0.0.1:{port}")
        sub_sock.setsockopt(zmq.SUBSCRIBE, b"")

        manager = HttpServerManager.__new__(HttpServerManager)
        manager.args = StartArgs(detokenization_workers=detoken_workers)
        manager.zmq_recv_socket = sub_sock
        manager.is_multinode_tp_slave = False
        manager.pd_mode = NodeRole.NORMAL
        scan_count = 0

        class CountingDict(dict):
            def keys(self):
                nonlocal scan_count
                scan_count += 1
                if scan_count == expected_scans:
                    # 在本轮扫描处立即停止，避免下一轮 recv 先取走剩余通知。
                    raise asyncio.CancelledError
                return super().keys()

        manager.req_id_to_out_inf = CountingDict()
        manager.recycle_resource_loop = lambda: asyncio.sleep(10)

        try:
            await asyncio.sleep(0.05)
            for _ in range(burst_count):
                await pub_sock.send_pyobj(None)
            await asyncio.sleep(0.02)

            with pytest.raises(asyncio.CancelledError):
                await manager.handle_loop()

            assert scan_count == expected_scans
            assert bool(sub_sock.getsockopt(zmq.EVENTS) & zmq.POLLIN) is expect_remaining_pollin
        finally:
            pub_sock.close(linger=0)
            sub_sock.close(linger=0)
            ctx.term()

    asyncio.run(run())
