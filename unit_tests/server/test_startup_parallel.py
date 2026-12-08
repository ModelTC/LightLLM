import asyncio
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lightllm.server import api_start
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.router.model_infer.mode_backend.pd import base_kv_move_manager
from lightllm.server.router.model_infer.mode_backend.pd.base_kv_move_manager import BaseKVMoveManager
from lightllm.server.router.model_infer.mode_backend.pd.trans_process_obj import KVTransProcess
from lightllm.server.visualserver import manager as visual_manager_mod
from lightllm.server.visualserver import visual_only_manager as visual_only_manager_mod


_REAL_THREAD = threading.Thread


class _FakeProcess:
    def __init__(self, target=None):
        self._alive = True
        self.killed = False
        self._thread = None
        if target is not None:
            self._thread = _REAL_THREAD(target=self._run, args=(target,), daemon=True)
            self._thread.start()

    def _run(self, target):
        try:
            target(self)
        finally:
            self._alive = False

    def is_alive(self):
        return self._alive

    def kill(self):
        self.killed = True
        self._alive = False


class _DummyKVMoveManager(BaseKVMoveManager):
    def task_dispatcher_loop(self):
        return

    def task_ret_upload_loop(self):
        return

    def task_ret_handle_loop(self, trans_process):
        return

    def check_trans_process_loop(self):
        return


def test_base_kv_move_manager_spawns_trans_processes_in_parallel(monkeypatch):
    monkeypatch.setattr(base_kv_move_manager, "ShmObjsIOBuffer", lambda tail_str: object())
    monkeypatch.setattr(
        base_kv_move_manager.threading,
        "Thread",
        lambda *a, **kw: SimpleNamespace(start=lambda: None),
    )

    # Use lightweight in-process queues so the test needs no real subprocesses.
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.pd.trans_process_obj.mp.Queue",
        queue.Queue,
    )

    started_devices = []
    all_started = threading.Event()
    node_world_size = 4

    def fake_start_func(args, device_id, task_in_queue, task_out_queue):
        started_devices.append(device_id)
        if len(started_devices) == node_world_size:
            all_started.set()

        def worker(proc):
            # Only proceed once all workers have been spawned; if spawning were sequential
            # this would time out and fail the test immediately.
            assert all_started.wait(timeout=2.0), "start_func calls were not issued before waiting"
            time.sleep(0.25)
            task_out_queue.put("proc_start")
            time.sleep(0.10)
            task_out_queue.put("get_resources_ok")
            time.sleep(0.10)
            task_out_queue.put("module_ready")
            while proc.is_alive():
                time.sleep(0.02)

        return _FakeProcess(target=worker)

    args = SimpleNamespace(dp=4, tp=4, nnodes=1)
    t0 = time.monotonic()
    mgr = _DummyKVMoveManager(args=args, info_queue=queue.Queue(), start_trans_process_func=fake_start_func)
    elapsed = time.monotonic() - t0

    try:
        assert started_devices == [0, 1, 2, 3]
        assert [tp.device_id for tp in mgr.kv_trans_processes] == [0, 1, 2, 3]
        assert elapsed < 1.2, f"expected parallel startup (<1.2s), took {elapsed:.2f}s"
    finally:
        for tp in mgr.kv_trans_processes:
            tp.killself()


def test_base_kv_move_manager_cleans_up_all_processes_on_init_failure(monkeypatch):
    monkeypatch.setattr(base_kv_move_manager, "ShmObjsIOBuffer", lambda tail_str: object())
    monkeypatch.setattr(
        base_kv_move_manager.threading,
        "Thread",
        lambda *a, **kw: SimpleNamespace(start=lambda: None),
    )
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.pd.trans_process_obj.mp.Queue",
        queue.Queue,
    )

    spawned = []

    def fake_start_func(args, device_id, task_in_queue, task_out_queue):
        def worker(proc):
            task_out_queue.put("proc_start")
            if device_id == 2:
                # Crash before sending get_resources_ok
                return
            task_out_queue.put("get_resources_ok")
            while proc.is_alive():
                time.sleep(0.02)

        proc = _FakeProcess(target=worker)
        spawned.append((device_id, proc))
        return proc

    args = SimpleNamespace(dp=4, tp=4, nnodes=1)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="device 2 failed to initialize"):
        _DummyKVMoveManager(args=args, info_queue=queue.Queue(), start_trans_process_func=fake_start_func)
    elapsed = time.monotonic() - t0

    assert elapsed < 3.0, f"expected fast failure on dead worker, took {elapsed:.2f}s"
    assert len(spawned) == 4
    for device_id, proc in spawned:
        if device_id != 2:
            assert proc.killed, f"live worker for device {device_id} was not killed on cleanup"


def test_base_kv_move_manager_cleans_up_earlier_processes_on_start_failure(monkeypatch):
    monkeypatch.setattr(base_kv_move_manager, "ShmObjsIOBuffer", lambda tail_str: object())
    monkeypatch.setattr(
        base_kv_move_manager.threading,
        "Thread",
        lambda *a, **kw: SimpleNamespace(start=lambda: None),
    )
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.pd.trans_process_obj.mp.Queue",
        queue.Queue,
    )

    spawned = []

    def fake_start_func(args, device_id, task_in_queue, task_out_queue):
        if device_id == 2:
            raise OSError("boom")

        def worker(proc):
            while proc.is_alive():
                time.sleep(0.02)

        proc = _FakeProcess(target=worker)
        spawned.append((device_id, proc))
        return proc

    args = SimpleNamespace(dp=4, tp=4, nnodes=1)
    with pytest.raises(RuntimeError, match="device 2 failed to start"):
        _DummyKVMoveManager(args=args, info_queue=queue.Queue(), start_trans_process_func=fake_start_func)

    assert [d for d, _ in spawned] == [0, 1]
    assert all(proc.killed for _, proc in spawned)


def test_kv_trans_process_init_all_backwards_compatible(monkeypatch):
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.pd.trans_process_obj.mp.Queue",
        queue.Queue,
    )

    def fake_start_func(args, device_id, task_in_queue, task_out_queue):
        def worker(proc):
            task_out_queue.put("proc_start")
            task_out_queue.put("get_resources_ok")
            while proc.is_alive():
                time.sleep(0.02)

        return _FakeProcess(target=worker)

    tp = KVTransProcess()
    mgr = SimpleNamespace(args=SimpleNamespace())
    try:
        assert tp.init_all(device_id=0, manager=mgr, start_func=fake_start_func) is True
    finally:
        tp.killself()


@pytest.mark.parametrize(
    "module,cls_name",
    [
        (visual_manager_mod, "VisualManager"),
        (visual_only_manager_mod, "VisualOnlyManager"),
    ],
)
def test_visual_manager_spawns_model_processes_in_parallel(monkeypatch, module, cls_name):
    vit_dp, vit_tp = 4, 2
    total = vit_dp * vit_tp
    in_flight = 0
    max_in_flight = 0
    created_ids = []
    init_calls = []

    class _FakeRpcClient:
        def __init__(self, idx):
            self.idx = idx

        async def init_model(self, kvargs):
            init_calls.append((self.idx, kvargs["dp_rank_id"], kvargs["tp_rank_id"], kvargs["device_id"]))

    async def fake_start_model_process():
        nonlocal in_flight, max_in_flight
        idx = len(created_ids)
        created_ids.append(idx)
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.25)
        in_flight -= 1
        return _FakeRpcClient(idx)

    monkeypatch.setattr(module, "start_model_process", fake_start_model_process)
    monkeypatch.setattr(module, "init_vit_att_backend", lambda index=0: "sdpa")
    monkeypatch.setattr(
        module,
        "get_shm_port_args",
        lambda: SimpleNamespace(cache_port=12345, visual_nccl_ports=[20000 + i for i in range(vit_dp)]),
    )

    cls = getattr(module, cls_name)
    mgr = object.__new__(cls)
    mgr.vit_dp = vit_dp
    mgr.vit_tp = vit_tp
    mgr.model_weightdir = "/tmp/fake-model"
    mgr.infer_batch_size = 8
    mgr.args = SimpleNamespace(
        visual_gpu_ids=list(range(total)),
        data_type="bfloat16",
        vit_quant_type="none",
        vit_quant_cfg=None,
    )

    t0 = time.monotonic()
    asyncio.run(mgr.wait_to_model_ready())
    elapsed = time.monotonic() - t0

    assert max_in_flight == total, f"expected all {total} visual spawns concurrently, peak was {max_in_flight}"
    assert elapsed < 0.8, f"expected parallel visual spawn (<0.8s), took {elapsed:.2f}s"
    assert [[c.idx for c in row] for row in mgr.model_rpcs] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert init_calls == [
        (0, 0, 0, 0),
        (1, 0, 1, 1),
        (2, 1, 0, 2),
        (3, 1, 1, 3),
        (4, 2, 0, 4),
        (5, 2, 1, 5),
        (6, 3, 0, 6),
        (7, 3, 1, 7),
    ]


def _patch_api_start_common(monkeypatch):
    monkeypatch.setattr(api_start, "_set_envs_and_config", lambda args: None)
    monkeypatch.setattr(api_start, "auto_set_max_req_total_len", lambda args: None)
    monkeypatch.setattr(api_start, "auto_set_fused_shared_experts", lambda args: None)
    if hasattr(api_start, "auto_set_ep_moe_backend"):
        monkeypatch.setattr(api_start, "auto_set_ep_moe_backend", lambda args: None)
    monkeypatch.setattr(api_start, "set_unique_server_name", lambda args: None)
    if hasattr(api_start, "get_model_type"):
        monkeypatch.setattr(api_start, "get_model_type", lambda model_dir: "llama")
    if hasattr(api_start, "_validate_and_normalize_ssm_config"):
        monkeypatch.setattr(api_start, "_validate_and_normalize_ssm_config", lambda args: None)
    monkeypatch.setattr(api_start, "get_unique_server_name", lambda: "test_srv")
    monkeypatch.setattr(api_start, "auto_set_response_parsers", lambda args: None)
    monkeypatch.setattr(api_start, "auto_configure_allreduce_flags_from_args", lambda args: None)
    monkeypatch.setattr(api_start, "validate_ports", lambda ports: None)
    monkeypatch.setattr(api_start, "set_env_start_args", lambda args: None)
    monkeypatch.setattr(api_start, "get_shm_port_args", lambda create=False: None)
    monkeypatch.setattr(api_start, "send_and_receive_node_ip", lambda args: None)
    if hasattr(api_start, "is_sm100_gpu"):
        monkeypatch.setattr(api_start, "is_sm100_gpu", lambda: False)
    monkeypatch.setattr(api_start.process_manager, "setup_exit_controller", lambda: None)
    monkeypatch.setattr(api_start.process_manager, "register_process_tree", lambda p: None)


def test_api_start_batches_independent_auxiliary_submodules(monkeypatch):
    _patch_api_start_common(monkeypatch)
    batches = []

    def fake_start_submodule_processes(*, start_funcs, start_args):
        batches.append(([fn.__name__ for fn in start_funcs], start_args))
        return [Mock() for _ in start_funcs]

    monkeypatch.setattr(api_start.process_manager, "start_submodule_processes", fake_start_submodule_processes)

    args = StartArgs(
        model_dir="test-model",
        eos_id=0,
        data_type="bfloat16",
        enable_multimodal=True,
        disable_vision=False,
        disable_audio=True,
        enable_cpu_cache=False,
        disable_shm_warning=True,
    )
    api_start._launch_subprocesses(args)

    assert [names for names, _ in batches] == [
        ["start_cache_manager"],
        ["start_visual_process", "start_metric_manager", "start_req_id_generator_server"],
        ["start_router_process", "start_detokenization_process"],
    ]


def test_api_start_batches_cpu_cache_metric_and_req_id_on_decode(monkeypatch):
    _patch_api_start_common(monkeypatch)
    batches = []

    def fake_start_submodule_processes(*, start_funcs, start_args):
        batches.append(([fn.__name__ for fn in start_funcs], start_args))
        return [Mock() for _ in start_funcs]

    monkeypatch.setattr(api_start.process_manager, "start_submodule_processes", fake_start_submodule_processes)

    args = StartArgs(
        model_dir="test-model",
        eos_id=0,
        data_type="bfloat16",
        enable_multimodal=False,
        disable_vision=True,
        disable_audio=True,
        enable_cpu_cache=True,
        enable_disk_cache=False,
        disable_shm_warning=True,
    )
    api_start._launch_subprocesses(args)

    assert [names for names, _ in batches] == [
        ["start_multi_level_kv_cache_manager", "start_metric_manager", "start_req_id_generator_server"],
        ["start_router_process", "start_detokenization_process"],
    ]
    assert batches[0][1] == [(args,), (args,), (args,)]
