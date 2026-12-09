import asyncio
import os
import queue
import signal
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lightllm.server.core.objs.io_objs.group_req import GroupReqIndexes
from lightllm.server.embed_cache.impl.naive_memory_cache import InMemoryCache
from lightllm.server.multimodal_params import MultimodalParams, _read_local_image_file
from lightllm.server.router.model_infer.mode_backend import generic_post_process
from lightllm.server.router.model_infer.mtp_speculative.planner.base import _InferCostMsTable
from lightllm.server.visualserver.manager import VisualManager
from lightllm.server.visualserver.model_infer.model_rpc import VisualModelRpcServer
from lightllm.utils.watchdog_utils import Watchdog


def test_local_image_file_rejects_oversized_and_special_files(monkeypatch, tmp_path):
    img = tmp_path / "img.bin"
    img.write_bytes(b"123456")
    monkeypatch.setenv("LIGHTLLM_MAX_LOCAL_MEDIA_BYTES", "4")
    with pytest.raises(ValueError, match="exceeds limit"):
        _read_local_image_file(str(img))

    monkeypatch.setenv("LIGHTLLM_MAX_LOCAL_MEDIA_BYTES", "1024")
    assert _read_local_image_file(str(img)) == b"123456"

    with pytest.raises(ValueError, match="regular file"):
        _read_local_image_file("/dev/null")

    # Direct ImageItem(type="file") must also enforce LIGHTLLM_ALLOWED_LOCAL_MEDIA_PATH default-deny.
    from lightllm.server import multimodal_params as mp

    monkeypatch.setattr(mp, "get_env_start_args", lambda: SimpleNamespace(max_image_pixels=1_000_000, disable_image_resize=False))
    monkeypatch.delenv("LIGHTLLM_ALLOWED_LOCAL_MEDIA_PATH", raising=False)
    direct_item = mp.ImageItem(type="file", data=str(img))
    with pytest.raises(ValueError, match="disabled"):
        asyncio.run(direct_item.preload(None))

    # F1: Pinned dir_fd open rejects intermediate symlink components under allowed_root.
    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()
    secret = outside_dir / "secret.bin"
    secret.write_bytes(b"secret")
    link_sub = allowed_dir / "sub"
    os.symlink(str(outside_dir), str(link_sub))
    with pytest.raises(ValueError, match="regular file"):
        _read_local_image_file(str(link_sub / "secret.bin"), allowed_root=str(allowed_dir))

    # F7: Symlink loop translates into a static path-free ValueError (no path leakage).
    loop_a = allowed_dir / "loop_a"
    loop_b = allowed_dir / "loop_b"
    os.symlink(str(loop_b), str(loop_a))
    os.symlink(str(loop_a), str(loop_b))
    monkeypatch.setenv("LIGHTLLM_ALLOWED_LOCAL_MEDIA_PATH", str(allowed_dir))
    with pytest.raises(ValueError, match="could not be resolved") as exc_loop:
        mp.resolve_allowed_local_media_path(str(loop_a))
    assert str(allowed_dir) not in str(exc_loop.value)


def test_naive_memory_cache_evicts_last_record_and_locks_item_ops(monkeypatch):
    class _FakeCpuEmbedCacheClient:
        def __init__(self, *args, **kwargs):
            self.token_num = 100
            self.released = []
            self.free = 100

        def alloc_indexes(self, token_num):
            if token_num > self.free:
                return None
            self.free -= token_num
            return SimpleNamespace(start=0, token_num=token_num)

        def release_indexes(self, block):
            self.released.append(block)
            self.free += block.token_num

    monkeypatch.setattr(
        "lightllm.server.embed_cache.impl.naive_memory_cache.CpuEmbedCacheClient",
        _FakeCpuEmbedCacheClient,
    )
    monkeypatch.setattr("lightllm.server.embed_cache.impl.naive_memory_cache.free_shm", lambda _name: None)
    args = SimpleNamespace(cache_capacity=1, config_server_host=None, config_server_port=None, run_mode="normal")
    cache = InMemoryCache(args)

    res1 = cache.alloc(["md5_1"], [10])
    assert len(res1) == 1
    id1 = res1[0]["id"]
    cache.set_items_data([id1, 999999])
    cache.set_items_embed([id1, 999999])
    assert cache.get_items_data([id1, 999999]) == [True, False]
    assert cache.get_items_embed([id1, 999999]) == [True, False]

    cache.release([id1])
    res2 = cache.alloc(["md5_2"], [10])
    assert len(res2) == 1
    assert res2[0]["id"] != id1


def test_visual_worker_survives_exception_and_manager_aborts_failed_request(monkeypatch):
    server = VisualModelRpcServer.__new__(VisualModelRpcServer)
    server.device_id = 0
    server.tp_rank_id = 0
    server.infer_max_batch_size = 1
    server.is_visual_only_mode = False
    server.sempare = threading.Semaphore(1)
    server.infer_queue = queue.Queue()
    server.store_queue = queue.Queue()
    server.gloo_group = None

    monkeypatch.setattr("lightllm.server.visualserver.model_infer.model_rpc.torch.cuda.set_device", lambda _d: None)
    monkeypatch.setattr(
        "lightllm.server.visualserver.model_infer.model_rpc.dist.broadcast_object_list", lambda *a, **kw: None
    )

    ev1 = threading.Event()
    ev2 = threading.Event()
    img1 = SimpleNamespace(uuid="u1", md5="m1", start_time=0.0, event=ev1)
    img2 = SimpleNamespace(uuid="u2", md5="m2", start_time=0.0, event=ev2)

    class _StopTest(BaseException):
        pass

    calls = [0]

    def fake_forward(imgs):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("corrupt image")
        raise _StopTest()

    server._forward = fake_forward
    server._log_latency = lambda *a, **kw: None
    server.infer_queue.put(img1)
    server.infer_queue.put(img2)

    with pytest.raises(_StopTest):
        server._infer_worker()

    assert ev1.is_set()
    assert calls[0] == 2
    assert server.sempare._value == 0

    # Verify VisualManager marks shm_req aborted and still forwards group_req_indexes when embed fails.
    vm = VisualManager.__new__(VisualManager)
    fake_shm_req = SimpleNamespace(is_aborted=False, sample_params=SimpleNamespace(disable_prompt_cache=False))
    vm.shm_req_manager = SimpleNamespace(
        get_req_obj_by_index=lambda idx: fake_shm_req,
        put_back_req_obj=lambda req: None,
    )
    vm.cache_client = SimpleNamespace(root=SimpleNamespace(get_items_embed=lambda uuids: [False for _ in uuids]))
    sent = []
    vm.send_to_next_module = SimpleNamespace(send_pyobj=lambda obj, protocol=None: sent.append(obj))

    async def fail_handle_images(imgs):
        return None

    vm.handle_images = fail_handle_images
    req = GroupReqIndexes(
        group_req_id=1,
        shm_req_indexes=[0],
        multimodal_params=MultimodalParams(images=[{"type": "base64", "data": "AA=="}]),
        time_mark=0.0,
    )
    req.multimodal_params.images[0].uuid = "u1"
    asyncio.run(vm.handle_group_indexes(req))
    assert fake_shm_req.is_aborted is True
    assert sent == [req]

    # F2: VisualManager.handle_images waits for every image event, not only the last one,
    # and _wake_failed_images synchronizes any recorded cuda_event before waking callers.
    synced = []
    ev_sync = threading.Event()
    img_with_ev = SimpleNamespace(
        event=ev_sync,
        cuda_event=SimpleNamespace(synchronize=lambda: synced.append("synced")),
    )
    server._wake_failed_images([img_with_ev])
    assert synced == ["synced"]
    assert ev_sync.is_set()

    vm2 = VisualManager.__new__(VisualManager)
    vm2.vit_dp = 1
    vm2.lock = asyncio.Lock()
    captured_events = []

    async def fake_infer_images(_dp_index, images, events):
        captured_events.extend(events)
        # Signal the LAST image immediately (simulating out-of-order inference error),
        # while the FIRST image finishes slightly later on _store_worker.
        events[-1].set()

        def finish_first():
            threading.Event().wait(0.02)
            events[0].set()

        threading.Thread(target=finish_first, daemon=True).start()

    vm2.infer_images = fake_infer_images
    asyncio.run(vm2.handle_images([SimpleNamespace(uuid="a"), SimpleNamespace(uuid="b")]))
    assert all(ev.is_set() for ev in captured_events)


def test_watchdog_and_health_monitor_and_planner_empty_table(monkeypatch):
    exited = []
    monkeypatch.setattr(os, "_exit", lambda code: exited.append(code))
    Watchdog(10).handle_timeout()
    assert exited == [1]

    from lightllm.server.health_monitor import manager as hm

    killed = []

    def fake_kill(pid, sig):
        if pid == 102:
            raise ProcessLookupError()
        killed.append((pid, sig))

    monkeypatch.setattr(os, "kill", fake_kill)
    monkeypatch.setattr(hm, "all_is_alive", lambda _pids: False)
    monkeypatch.setattr("sys.exit", lambda code: exited.append(("sys", code)))
    hm.consecutive_failures = 2
    hm.health_monitor("http://127.0.0.1/healthz", [100, 101, 102, 103])
    assert killed == [(101, signal.SIGKILL), (103, signal.SIGKILL), (100, signal.SIGKILL)]

    table = _InferCostMsTable()
    assert table.estimate(4) == 4000.0


def test_mtp_post_sample_tensors_advances_out_token_len(monkeypatch):
    class _PinMgr:
        def gen_from_list(self, key, data, dtype):
            return torch.tensor(data, dtype=dtype)

    monkeypatch.setattr(generic_post_process, "g_pin_mem_manager", _PinMgr())
    spm = SimpleNamespace(req_to_bitmask_enabled=None, vocab_size=100)
    shm_param = SimpleNamespace(
        exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: (2, 1.1)),
        min_new_tokens=4,
        temperature=1.0,
        top_p=1.0,
        top_k=100,
    )
    req = SimpleNamespace(
        req_idx=0,
        vocab_size=100,
        generator=None,
        get_cur_total_len=lambda: 11,
        shm_req=SimpleNamespace(input_len=10),
        sampling_param=SimpleNamespace(shm_param=shm_param, invalid_token_ids=[]),
    )

    _, _, _, _, pen_cpu, mask_eos_cpu, *_ = generic_post_process._get_post_sample_tensors(
        [req, req, req], spm, has_mtp_index=True
    )
    # out_token_len per verify row is 1, 2, 3; start=2 -> [0, 0, 1]; min_new_tokens-1=3 -> [True, True, False]
    assert pen_cpu.tolist() == [0, 0, 1]
    assert mask_eos_cpu.tolist() == [True, True, False]


def test_metrics_endpoint_uses_media_type(monkeypatch):
    from fastapi.testclient import TestClient
    from lightllm.server import api_http

    async def fake_gen():
        return "metric_a 1\n"

    monkeypatch.setattr(api_http.g_objs, "metric_client", SimpleNamespace(generate_latest=fake_gen))
    resp = TestClient(api_http.app).get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert resp.text == "metric_a 1\n"
