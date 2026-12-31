from __future__ import annotations

import concurrent.futures
import socket
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import rpyc
import pytest
import torch

from lightllm.distributed import pynccl_wrapper
from lightllm.server.router.model_infer.mode_backend.pd import nccl_kv_transporter as module


def test_missing_nccl_fails_before_starting_control_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(target=pynccl_wrapper, name="find_nccl_library", value=lambda: "libnccl_missing_for_test.so")
    monkeypatch.setattr(target=module, name="get_env_start_args", value=lambda: SimpleNamespace(run_mode="prefill"))
    channel = Mock()
    monkeypatch.setattr(target=module, name="_NcclControlChannel", value=channel)
    with pytest.raises(OSError, match="libnccl_missing_for_test"):
        module.NcclKVTransporter(
            node_id=0,
            tp_idx=0,
            kv_move_buffer=module.torch.empty(size=(1, 8), dtype=module.torch.uint8),
            pd_page_kind_payload_bytes={"kv": 8},
            host_ip="127.0.0.1",
        )
    channel.assert_not_called()

    group = module.StatelessP2PProcessGroup(src_id=0, dest_id=1, is_server=True)
    with pytest.raises(OSError, match="libnccl_missing_for_test"):
        module.PyNcclCommunicator(group=group, device=0)


def test_page_events_are_recorded_after_send_and_receive(monkeypatch: pytest.MonkeyPatch):
    page_buffers = module.torch.empty(size=(2, 8), dtype=module.torch.uint8, device="cpu")
    transporter = SimpleNamespace(
        kv_move_buffer=page_buffers,
        pd_page_kind_payload_bytes={"kv": 6},
        args=SimpleNamespace(pd_detail_log=False),
    )
    peer = module._NcclPeer(transporter, "remote")
    stream = object()
    operations = []
    comm = SimpleNamespace(
        send=Mock(side_effect=lambda tensor, dst, stream: operations.append(("send", tensor.numel(), dst, stream))),
        recv=Mock(side_effect=lambda tensor, src, stream: operations.append(("recv", tensor.numel(), src, stream))),
    )
    monkeypatch.setattr(peer, "_ensure_comm", lambda is_server: comm)
    monkeypatch.setattr(peer, "_get_stream", lambda: stream)
    event = Mock()
    event.record.side_effect = lambda stream: operations.append(("record", stream))
    monkeypatch.setattr(module.torch.cuda, "Event", lambda: event)
    task = SimpleNamespace(src_page_index=1, dst_page_index=0, page_kind="kv")

    handle = peer.send_page(task)
    assert operations == [("send", 6, 1, stream), ("record", stream)]
    assert handle.mode == "send"
    assert handle.finish_cuda_event is event
    event.query.return_value = True
    assert handle.check_status() == "DONE"

    operations.clear()
    receive_queue = Mock()
    monkeypatch.setattr(peer, "_get_recv_queue", lambda: receive_queue)
    peer.start_recv(task)
    queued_task = receive_queue.put.call_args.args[0]
    assert queued_task.xfer_handle is task.xfer_handle
    assert task.xfer_handle.mode == "recv"
    assert task.xfer_handle.finish_cuda_event is None
    peer._recv_page(queued_task)
    assert operations == [("recv", 6, 0, stream), ("record", stream)]
    assert task.xfer_handle.finish_cuda_event is event
    assert task.xfer_handle.check_status() == "DONE"
    assert event.query.call_count == 2


def test_receive_waits_for_record_to_return(monkeypatch: pytest.MonkeyPatch):
    record_started = threading.Event()
    finish_record = threading.Event()
    event = Mock()

    def record(stream: object) -> None:
        record_started.set()
        assert finish_record.wait(timeout=5)

    event.record.side_effect = record
    monkeypatch.setattr(module.torch.cuda, "Event", lambda: event)
    transporter = SimpleNamespace(
        kv_move_buffer=module.torch.empty(size=(1, 8), dtype=module.torch.uint8),
        pd_page_kind_payload_bytes={"kv": 8},
        args=SimpleNamespace(pd_detail_log=False),
    )
    peer = module._NcclPeer(transporter, "remote")
    monkeypatch.setattr(peer, "_ensure_comm", lambda is_server: SimpleNamespace(recv=Mock()))
    monkeypatch.setattr(peer, "_get_stream", object)
    handle = module._NcclXferHandle(peer_name="remote", mode="recv")
    task = SimpleNamespace(dst_page_index=0, page_kind="kv", xfer_handle=handle)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        receive = executor.submit(peer._recv_page, task)
        try:
            assert record_started.wait(timeout=5)
            assert handle.check_status() == "PROC"
            assert handle.finish_cuda_event is None
            event.query.assert_not_called()
        finally:
            finish_record.set()
        receive.result(timeout=5)
        assert handle.check_status() == "DONE"
    assert handle.finish_cuda_event is event
    event.query.assert_called_once()


def test_receive_submission_failure_wakes_waiter(monkeypatch: pytest.MonkeyPatch):
    transporter = SimpleNamespace(
        kv_move_buffer=module.torch.empty(size=(1, 8), dtype=module.torch.uint8),
        pd_page_kind_payload_bytes={"kv": 8},
        send_error_info_to_prefill_node=Mock(),
    )
    peer = module._NcclPeer(transporter, "remote")
    comm = SimpleNamespace(recv=Mock(side_effect=RuntimeError("recv failed")))
    monkeypatch.setattr(peer, "_ensure_comm", lambda is_server: comm)
    monkeypatch.setattr(peer, "_get_stream", object)
    monkeypatch.setattr(peer, "_drop_comm", Mock())
    handle = module._NcclXferHandle(peer_name="remote", mode="recv")
    task = SimpleNamespace(dst_page_index=0, page_kind="kv", xfer_handle=handle)

    peer._recv_page(task)

    assert handle.check_status() == "ERR"
    assert handle.error_info == "recv failed"
    transporter.send_error_info_to_prefill_node.assert_called_once_with(task)


def test_concurrent_control_channels_retry_port_before_publishing_metadata(monkeypatch: pytest.MonkeyPatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        first_port = probe.getsockname()[1]

    original = module.ThreadedServer
    both_bound = threading.Barrier(2)

    def bind_before_listening(*args: object, **kwargs: object):
        server = original(*args, **kwargs)
        if kwargs["port"] == first_port:
            # Force both SO_REUSEADDR sockets to bind before either listens.
            both_bound.wait(timeout=10)
        return server

    monkeypatch.setattr(module, "ThreadedServer", bind_before_listening)
    channels = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    module._NcclControlChannel,
                    "127.0.0.1",
                    first_port,
                    first_port + 4,
                )
                for _ in range(2)
            ]
            for future in futures:
                channels.append(future.result(timeout=15))
        assert len({channel.port for channel in channels}) == 2
        for index, channel in enumerate(channels):
            payload = f"channel-{index}".encode()
            connection = rpyc.connect("127.0.0.1", channel.port)
            try:
                connection.root.push_notif(payload)
            finally:
                connection.close()
            assert channel.get_notifs() == [payload]
    finally:
        for channel in channels:
            channel.close()


def test_find_mccl_library_priority_and_platform_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.distributed import pymccl_wrapper, pynccl

    # 1. NCCL/MCCL 选库优先级：显式路径 > LIGHTLLM_NCCL_SO_PATH > 自动发现
    monkeypatch.setenv("LIGHTLLM_NCCL_SO_PATH", "/env/libmccl.so")
    assert pymccl_wrapper.find_mccl_library(so_file="/explicit/libmccl.so") == "/explicit/libmccl.so"
    assert pymccl_wrapper.find_mccl_library() == "/env/libmccl.so"
    assert pynccl_wrapper.find_nccl_library() == "/env/libmccl.so"

    monkeypatch.delenv("LIGHTLLM_NCCL_SO_PATH", raising=False)
    monkeypatch.setattr(target=pymccl_wrapper.ctypes.util, name="find_library", value=lambda name: "/musa/libmccl.so.2")
    assert pymccl_wrapper.find_mccl_library() == "/musa/libmccl.so.2"

    monkeypatch.setattr(target=pymccl_wrapper.ctypes.util, name="find_library", value=lambda name: None)
    assert pymccl_wrapper.find_mccl_library() == "libmccl.so"

    # 2. 按平台路由通信封装类：MUSA -> MCCLLibrary，CUDA / ROCm -> NCCLLibrary
    monkeypatch.setattr(
        target=pynccl,
        name="get_hardware_backend",
        value=lambda: SimpleNamespace(platform_name="musa"),
    )
    assert pynccl.get_collective_library_cls() is pymccl_wrapper.MCCLLibrary

    monkeypatch.setattr(
        target=pynccl,
        name="get_hardware_backend",
        value=lambda: SimpleNamespace(platform_name="cuda"),
    )
    monkeypatch.setattr(target=pynccl.torch, name="version", value=SimpleNamespace(cuda="12.8", hip=None))
    assert pynccl.get_collective_library_cls() is pynccl_wrapper.NCCLLibrary
    assert pynccl_wrapper.find_nccl_library() == "libnccl.so.2"

    monkeypatch.setattr(target=pynccl.torch, name="version", value=SimpleNamespace(cuda=None, hip="6.2"))
    assert pynccl.get_collective_library_cls() is pynccl_wrapper.NCCLLibrary
    assert pynccl_wrapper.find_nccl_library() == "librccl.so.1"

    monkeypatch.setattr(target=pynccl.torch, name="version", value=SimpleNamespace(cuda=None, hip=None))
    monkeypatch.setattr(target=pynccl.torch, name="musa", value=SimpleNamespace(), raising=False)
    assert pynccl.get_collective_library_cls() is pymccl_wrapper.MCCLLibrary


def test_mccl_library_loads_symbols_falls_back_soname_and_rejects_missing_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lightllm.distributed import pymccl_wrapper, pynccl

    def _make_fake_mccl_lib(missing: set[str] | None = None) -> SimpleNamespace:
        missing = missing or set()
        calls: list[str] = []
        attrs: dict[str, object] = {"_calls": calls}
        for func in pymccl_wrapper.MCCLLibrary.exported_functions:
            mccl_name = f"mccl{func.name[4:]}"
            if mccl_name in missing:
                continue

            def _fn(*args, _name=mccl_name):
                calls.append(_name)
                return 0

            attrs[mccl_name] = _fn
        return SimpleNamespace(**attrs)

    fake_so_ok = "/fake/musa/libmccl_ok.so"
    fake_so_bad = "/fake/musa/libmccl_missing_recv.so"
    fake_lib_ok = _make_fake_mccl_lib()
    fake_lib_soname = _make_fake_mccl_lib()
    fake_lib_bad = _make_fake_mccl_lib(missing={"mcclRecv"})

    def _fake_cdll(path: str):
        if path == fake_so_ok:
            return fake_lib_ok
        if path == "libmccl.so":
            raise OSError("libmccl.so not found")
        if path == "libmccl.so.2":
            return fake_lib_soname
        return fake_lib_bad

    monkeypatch.setattr(target=pymccl_wrapper.ctypes, name="CDLL", value=_fake_cdll)
    monkeypatch.delenv("LIGHTLLM_NCCL_SO_PATH", raising=False)
    monkeypatch.setattr(
        target=pynccl,
        name="get_hardware_backend",
        value=lambda: SimpleNamespace(platform_name="musa"),
    )

    try:
        # 1. 完整 MCCL 符号库可正常加载并路由 mcclSend / mcclRecv
        wrapper = pymccl_wrapper.MCCLLibrary(so_file=fake_so_ok)
        wrapper.ncclSend(sendbuff=0, count=8, datatype=0, dest=1, comm=0, stream=0)
        wrapper.ncclRecv(recvbuff=0, count=8, datatype=0, src=0, comm=0, stream=0)
        assert fake_lib_ok._calls == ["mcclSend", "mcclRecv"]

        # 2. 自动发现 libmccl.so 失败时回退到 libmccl.so.2
        monkeypatch.setattr(target=pymccl_wrapper.ctypes.util, name="find_library", value=lambda name: None)
        wrapper_soname = pymccl_wrapper.MCCLLibrary()
        wrapper_soname.ncclSend(sendbuff=0, count=8, datatype=0, dest=1, comm=0, stream=0)
        assert fake_lib_soname._calls == ["mcclSend"]

        # 3. 缺失必需符号时立即中止且不缓存；prefill / decode 两端均中止初始化
        with pytest.raises(AttributeError, match="mcclRecv"):
            pymccl_wrapper.MCCLLibrary(so_file=fake_so_bad)
        assert fake_so_bad not in pymccl_wrapper.MCCLLibrary.path_to_dict_mapping
        assert fake_so_bad not in pymccl_wrapper.MCCLLibrary.path_to_library_cache

        monkeypatch.setattr(target=pymccl_wrapper, name="find_mccl_library", value=lambda: fake_so_bad)
        for run_mode in ("prefill", "decode"):
            monkeypatch.setattr(
                target=module, name="get_env_start_args", value=lambda m=run_mode: SimpleNamespace(run_mode=m)
            )
            channel = Mock()
            monkeypatch.setattr(target=module, name="_NcclControlChannel", value=channel)
            with pytest.raises(AttributeError, match="mcclRecv"):
                module.NcclKVTransporter(
                    node_id=0,
                    tp_idx=0,
                    kv_move_buffer=module.torch.empty(size=(1, 8), dtype=module.torch.uint8),
                    pd_page_kind_payload_bytes={"kv": 8},
                    host_ip="127.0.0.1",
                )
            channel.assert_not_called()
    finally:
        for key in (fake_so_ok, fake_so_bad, "libmccl.so", "libmccl.so.2"):
            pymccl_wrapper.MCCLLibrary.path_to_dict_mapping.pop(key, None)
            pymccl_wrapper.MCCLLibrary.path_to_library_cache.pop(key, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("device", ["cuda", torch.device("cuda")])
def test_pynccl_communicator_binds_unindexed_device(
    monkeypatch: pytest.MonkeyPatch, device: str | torch.device
) -> None:
    from lightllm.distributed import pynccl
    from lightllm.platform.backends.cuda.runtime import CudaRuntime

    # 使用真实 CUDA 设备和流，只替换需要另一个 rank 的通信库。
    runtime = CudaRuntime()
    library_cls = Mock()
    library_cls.return_value.ncclGetUniqueId.return_value = pynccl.ncclUniqueId()
    monkeypatch.setattr(target=pynccl, name="get_runtime", value=lambda: runtime)
    monkeypatch.setattr(target=pynccl, name="get_collective_library_cls", value=lambda: library_cls)
    group = pynccl.StatelessP2PProcessGroup.create(src_id=0, dest_id=1, is_server=True, store=Mock())
    with runtime.device_context(device=runtime.device_count() - 1):
        expected = runtime.target_device()
        comm = pynccl.PyNcclCommunicator(group=group, device=device)
    assert comm.device == expected
    library_cls.return_value.ncclAllReduce.assert_called_once()


def test_pynccl_communicator_uses_runtime_device_context_and_stream_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    from lightllm.distributed import pynccl

    events: list[tuple[str, object]] = []
    musa_stream = SimpleNamespace(
        device=torch.device("cpu"), musa_stream=4096, synchronize=lambda: events.append(("sync", 4096))
    )

    @contextlib.contextmanager
    def _fake_device_ctx(dev):
        events.append(("enter_ctx", dev))
        yield
        events.append(("exit_ctx", dev))

    fake_runtime = SimpleNamespace(
        target_device=lambda device: module.torch.device("cpu"),
        device_context=_fake_device_ctx,
        current_stream=lambda device=None: musa_stream,
    )

    class _FakeCollectiveLib:
        def __init__(self, so_file=None):
            events.append(("init_lib", so_file))

        def ncclGetVersion(self):
            return "2.20.0"

        def ncclGetUniqueId(self):
            return pynccl.ncclUniqueId()

        def ncclCommInitRank(self, world_size, unique_id, rank):
            events.append(("init_rank", (world_size, rank)))
            return 99

        def ncclAllReduce(self, sendbuff, recvbuff, count, datatype, op, comm, stream):
            events.append(("all_reduce", stream.value))

        def ncclSend(self, sendbuff, count, datatype, dest, comm, stream):
            events.append(("send", (dest, stream.value)))

        def ncclRecv(self, recvbuff, count, datatype, src, comm, stream):
            events.append(("recv", (src, stream.value)))

    store_data: dict[str, bytes] = {}
    fake_store = SimpleNamespace(
        set=lambda k, v: store_data.__setitem__(k, v),
        get=lambda k: store_data[k],
        delete_key=lambda k: store_data.pop(k, None),
    )
    group = pynccl.StatelessP2PProcessGroup.create(src_id="p0", dest_id="d0", is_server=True, store=fake_store)

    monkeypatch.setattr(target=pynccl, name="get_runtime", value=lambda: fake_runtime)
    monkeypatch.setattr(target=pynccl, name="get_collective_library_cls", value=lambda: _FakeCollectiveLib)

    comm = pynccl.PyNcclCommunicator(group=group, device=0)
    assert comm.device == module.torch.device("cpu")
    assert ("enter_ctx", module.torch.device("cpu")) in events
    assert ("all_reduce", 4096) in events
    assert ("sync", 4096) in events

    buf = module.torch.empty(4, dtype=module.torch.uint8)
    comm.send(tensor=buf, dst=1, stream=SimpleNamespace(musa_stream=8192))
    comm.recv(tensor=buf, src=0, stream=SimpleNamespace(cuda_stream=16384))
    assert ("send", (1, 8192)) in events
    assert ("recv", (0, 16384)) in events

    with pytest.raises(AttributeError, match="cuda_stream/musa_stream"):
        pynccl._get_stream_handle(SimpleNamespace())
