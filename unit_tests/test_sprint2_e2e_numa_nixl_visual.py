"""Sprint-2 E2E unit tests for NUMA pinning, PIX-HCA pinning, batched NIXL WRITEs, and visualserver MPS/polling."""

import os
import pickle
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lightllm.server.pd_io_struct import PDAgentMetadata, PDChunckedTransTask
from lightllm.server.router.model_infer.mode_backend.pd import nixl_kv_transporter as nixl_mod
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import prefill_trans_process
from lightllm.server.router.model_infer.model_rpc import (
    _parse_cpulist,
    compute_numa_cpu_affinity,
    detect_two_socket_physical_cores,
    pin_process_to_numa_socket,
)
from lightllm.server.visualserver.model_infer import _configure_visual_mps_env


def test_numa_topology_and_cpu_partition_separates_model_and_trans(tmp_path):
    # Simulate 2-socket 96-core / 192-thread H200 host:
    # NUMA0 = 0-47,96-143; NUMA1 = 48-95,144-191
    node_root = tmp_path / "node"
    (node_root / "node0").mkdir(parents=True)
    (node_root / "node1").mkdir(parents=True)
    (node_root / "node0" / "cpulist").write_text("0-47,96-143\n")
    (node_root / "node1" / "cpulist").write_text("48-95,144-191\n")

    cpu_root = tmp_path / "cpu"
    for c in range(96):
        tdir = cpu_root / f"cpu{c}" / "topology"
        tdir.mkdir(parents=True)
        (tdir / "thread_siblings_list").write_text(f"{c},{c + 96}\n")
        tdir2 = cpu_root / f"cpu{c + 96}" / "topology"
        tdir2.mkdir(parents=True)
        (tdir2 / "thread_siblings_list").write_text(f"{c},{c + 96}\n")

    topo = detect_two_socket_physical_cores(
        sys_node_root=str(node_root),
        sys_cpu_root=str(cpu_root),
        allowed_cpus=list(range(192)),
    )
    assert topo == (list(range(0, 48)), list(range(48, 96)))

    # Verify RANK0..3 on NUMA0 physical cores 0-39, trans Device0..3 on disjoint slices of 40-47.
    for r in range(4):
        model_cpus = compute_numa_cpu_affinity(r, 8, "model_infer", topo)
        trans_cpus = compute_numa_cpu_affinity(r, 8, "trans", topo)
        assert model_cpus == list(range(0, 40))
        assert set(trans_cpus).issubset(set(range(40, 48)))
        assert set(model_cpus).isdisjoint(set(trans_cpus))

    # Verify RANK4..7 on NUMA1 physical cores 48-87, trans Device4..7 on disjoint slices of 88-95.
    trans_n1 = []
    for r in range(4, 8):
        model_cpus = compute_numa_cpu_affinity(r, 8, "model_infer", topo)
        trans_cpus = compute_numa_cpu_affinity(r, 8, "trans", topo)
        assert model_cpus == list(range(48, 88))
        assert set(trans_cpus).issubset(set(range(88, 96)))
        assert set(model_cpus).isdisjoint(set(trans_cpus))
        trans_n1.append(set(trans_cpus))
    # All 4 trans devices on socket 1 get disjoint dedicated core pairs.
    assert len(set().union(*trans_n1)) == 8

    # Non-2-socket (e.g. 4-socket) returns None gracefully.
    (node_root / "node2").mkdir(parents=True)
    (node_root / "node2" / "cpulist").write_text("192-239\n")
    assert detect_two_socket_physical_cores(sys_node_root=str(node_root), sys_cpu_root=str(cpu_root)) is None


def test_numa_pin_respects_disable_flag(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_NUMA_PIN", "0")
    assert pin_process_to_numa_socket(0, 8, role="model_infer") is None
    assert _parse_cpulist("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]


def test_configure_nixl_pix_hca_modes(monkeypatch, tmp_path):
    monkeypatch.delenv("LIGHTLLM_NIXL_PIX_HCA_PIN", raising=False)
    monkeypatch.delenv("LIGHTLLM_NIXL_PIX_HCA_MAP", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # Mode 0: Disabled by default (safe for rail-optimized multi-subnet RoCE clusters).
    all8 = ",".join(f"mlx5_{10 + i}:1" for i in range(8))
    monkeypatch.setenv("UCX_NET_DEVICES", all8)
    assert nixl_mod.configure_nixl_pix_hca(3) is None
    assert os.environ["UCX_NET_DEVICES"] == all8

    # Mode 1: Opt-in via LIGHTLLM_NIXL_PIX_HCA_PIN=1 with multi-device UCX_NET_DEVICES
    monkeypatch.setenv("LIGHTLLM_NIXL_PIX_HCA_PIN", "1")
    assert nixl_mod.configure_nixl_pix_hca(3) == "mlx5_13:1"
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_13:1"

    # Respects already-pinned single HCA when no explicit map is provided.
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_99:1")
    assert nixl_mod.configure_nixl_pix_hca(0) == "mlx5_99:1"

    # Mode 2: Explicit LIGHTLLM_NIXL_PIX_HCA_MAP (k=v and list forms) + CUDA_VISIBLE_DEVICES
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("LIGHTLLM_NIXL_PIX_HCA_MAP", "4=mlx5_14:1,5=mlx5_15:1,6=mlx5_16:1,7=mlx5_17:1")
    assert nixl_mod.configure_nixl_pix_hca(1) == "mlx5_15:1"
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_15:1"

    # Mode 3: Sysfs auto-detection of 8-HCA ConnectX-7 topology
    ib_root = tmp_path / "infiniband"
    for i in range(8):
        (ib_root / f"mlx5_{10 + i}").mkdir(parents=True)
    assert nixl_mod._detect_pix_hca_from_sysfs_or_env(6, existing_ucx_devices="", ib_root=str(ib_root)) == "mlx5_16:1"

    # Mode 4: Explicit opt-out via LIGHTLLM_NIXL_PIX_HCA_PIN=0
    monkeypatch.setenv("LIGHTLLM_NIXL_PIX_HCA_PIN", "0")
    assert nixl_mod.configure_nixl_pix_hca(0) is None

    # Mode 5: Explicit multi-HCA allowlist must never fall through to an excluded sysfs HCA.
    assert (
        nixl_mod._detect_pix_hca_from_sysfs_or_env(
            6, existing_ucx_devices="mlx5_10:1,mlx5_11:1", ib_root=str(ib_root)
        )
        is None
    )

    # Mode 6: GPU UUIDs in CUDA_VISIBLE_DEVICES must gracefully no-op (never map logical idx to wrong NIC).
    monkeypatch.setenv("LIGHTLLM_NIXL_PIX_HCA_PIN", "1")
    monkeypatch.delenv("LIGHTLLM_NIXL_PIX_HCA_MAP", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-bbbb,GPU-cccc-dddd")
    monkeypatch.setenv("UCX_NET_DEVICES", all8)
    assert nixl_mod.configure_nixl_pix_hca(0) is None
    assert os.environ["UCX_NET_DEVICES"] == all8


def _make_prefill_task(req_id: int, page_idx: int, peer: str = "2_0", kind: str = "kv") -> PDChunckedTransTask:
    t = PDChunckedTransTask(
        request_id=req_id,
        start_kv_index=page_idx * 16,
        end_kv_index=(page_idx + 1) * 16,
        time_out_secs=30,
        pd_master_node_id=1,
        prefill_dp_index=0,
        decode_dp_index=0,
        src_device_id=0,
        dst_device_id=0,
        mem_indexes=np.arange(16, dtype=np.int32),
        prefill_agent_name="1_0",
        prefill_agent_metadata=b"pmeta",
        prefill_num_pages=16,
        prefill_page_reg_desc=b"preg",
        decode_agent_name=peer,
        decode_agent_metadata=b"dmeta",
        decode_num_pages=16,
        decode_page_reg_desc=b"dreg",
        first_gen_token_id=42,
        first_gen_token_logprob=-0.5,
        page_kind=kind,
    )
    t.src_page_index = page_idx
    t.dst_page_index = page_idx + 10
    return t


def test_nixl_caches_metadata_and_batches_writes_with_single_release():
    fake_agent = MagicMock()
    fake_agent.get_agent_metadata.return_value = b"agent_meta_bytes"
    fake_agent.get_serialized_descs.return_value = b"serialized_descs"
    fake_agent.make_prepped_xfer.return_value = 777
    fake_agent.check_xfer_state.return_value = "DONE"

    transporter = nixl_mod.NixlKVTransporter.__new__(nixl_mod.NixlKVTransporter)
    transporter.node_id = 1
    transporter.tp_idx = 0
    transporter.num_pages = 16
    transporter.nixl_agent = fake_agent
    transporter.page_reg_desc = object()
    transporter.pd_page_kind_payload_bytes = {"kv": 1024, "att_state": 256}
    transporter.page_local_xfer_handles = {"kv": "src_kv_h", "att_state": "src_att_h"}
    transporter.capture_telemetry = False
    transporter._remote_agents_lock = threading.Lock()
    transporter._cached_agent_metadata = None
    transporter._cached_local_page_mem_desc = None
    peer_meta = PDAgentMetadata(
        agent_name="2_0",
        agent_metadata=b"dmeta",
        num_pages=16,
        page_reg_desc=b"dreg",
        page_xfer_handles={"kv": "dst_kv_h", "att_state": "dst_att_h"},
    )
    transporter.remote_agents = {"2_0": peer_meta}

    # Verify caching: multiple accesses call native NIXL only once.
    assert transporter.agent_metadata == b"agent_meta_bytes"
    assert transporter.agent_metadata == b"agent_meta_bytes"
    assert fake_agent.get_agent_metadata.call_count == 1

    desc1 = transporter.local_page_mem_desc
    desc2 = transporter.local_page_mem_desc
    assert desc1 == desc2
    assert pickle.loads(desc1)["memory"] == b"serialized_descs"
    assert fake_agent.get_serialized_descs.call_count == 1

    # Verify write_blocks_paged_batch submits ONE batched RDMA WRITE for 3 pages.
    tasks = [_make_prefill_task(100, i) for i in range(3)]
    handle = transporter.write_blocks_paged_batch(tasks)
    assert handle == 777
    fake_agent.make_prepped_xfer.assert_called_once_with(
        "WRITE",
        "src_kv_h",
        [0, 1, 2],
        "dst_kv_h",
        [10, 11, 12],
        b"",
    )
    fake_agent.transfer.assert_called_once_with(777)

    # Verify _PrefillTransModule polls shared handle ONCE per tick and releases ONCE after all 3 finish.
    mod = prefill_trans_process._PrefillTransModule.__new__(prefill_trans_process._PrefillTransModule)
    mod.args = SimpleNamespace(pd_detail_log=False)
    mod.transporter = transporter
    mod.waiting_dict_lock = threading.Lock()
    mod.waiting_dict = {}
    mod.success_queue = queue.Queue()
    mod.failed_queue = queue.Queue()
    mod.page_index_queue = queue.Queue()

    fake_agent.make_prepped_xfer.reset_mock()
    fake_agent.transfer.reset_mock()
    fake_agent.make_prepped_xfer.return_value = 888

    batch_tasks = [_make_prefill_task(200, i) for i in range(3)]
    mod._submit_write_group(batch_tasks)
    assert len(mod.waiting_dict) == 3
    fake_agent.make_prepped_xfer.assert_called_once()

    mod._update_task_status_once()
    # Polled ONCE for all 3 tasks sharing handle 888!
    fake_agent.check_xfer_state.assert_called_once_with(888)
    assert mod.waiting_dict == {}
    assert mod.success_queue.qsize() == 3

    # Release each task's handle: native release_xfer_handle must be called strictly ONCE on the 3rd release!
    t0 = mod.success_queue.get_nowait()
    t1 = mod.success_queue.get_nowait()
    t2 = mod.success_queue.get_nowait()
    mod._release_task_xfer_handle(t0)
    assert fake_agent.release_xfer_handle.call_count == 0
    mod._release_task_xfer_handle(t1)
    assert fake_agent.release_xfer_handle.call_count == 0
    mod._release_task_xfer_handle(t2)
    fake_agent.release_xfer_handle.assert_called_once_with(handle=888)
    # Re-releasing is a safe no-op.
    mod._release_task_xfer_handle(t2)
    assert fake_agent.release_xfer_handle.call_count == 1

    # Verify transfer() exception releases prepared handle (no native handle leak).
    fake_agent.release_xfer_handle.reset_mock()
    fake_agent.make_prepped_xfer.return_value = 999
    fake_agent.transfer.side_effect = RuntimeError("rdma submit err")
    with pytest.raises(RuntimeError, match="rdma submit err"):
        transporter.write_blocks_paged_batch([_make_prefill_task(300, 0)])
    fake_agent.release_xfer_handle.assert_called_once_with(handle=999)
    fake_agent.transfer.side_effect = None

    # Verify deferred page recycling on failed batch holds ALL pages until last release.
    fake_agent.release_xfer_handle.reset_mock()
    fake_agent.make_prepped_xfer.return_value = 1001
    mod.waiting_dict.clear()
    fail_batch = [_make_prefill_task(400, i) for i in range(2)]
    mod._submit_write_group(fail_batch)
    r0 = mod._release_task_xfer_handle(fail_batch[0], defer_page_recycle=True)
    assert r0 == []
    assert fake_agent.release_xfer_handle.call_count == 0
    r1 = mod._release_task_xfer_handle(fail_batch[1], defer_page_recycle=True)
    assert sorted(r1) == [0, 1]
    fake_agent.release_xfer_handle.assert_called_once_with(handle=1001)

    # Verify mixed-success batch (task 0 failed & deferred page 0, task 1 succeeded & releases last ref)
    # returns deferred page 0 to success_loop caller rather than leaking it.
    fake_agent.release_xfer_handle.reset_mock()
    fake_agent.make_prepped_xfer.return_value = 1002
    mod.waiting_dict.clear()
    mixed_batch = [_make_prefill_task(500, 0), _make_prefill_task(500, 1)]
    mod._submit_write_group(mixed_batch)
    assert mod._release_task_xfer_handle(mixed_batch[0], defer_page_recycle=True) == []
    # Task 1 completes in success_loop (defer_page_recycle=False) and releases the last ref -> returns [0]!
    assert mod._release_task_xfer_handle(mixed_batch[1], defer_page_recycle=False) == [0]
    fake_agent.release_xfer_handle.assert_called_once_with(handle=1002)

    # Verify non-batched / NCCL transporter preserves strict FIFO order (no peer/kind grouping).
    nccl_order = []

    class _FakeNcclTransporter:
        def write_blocks_paged(self, trans_task):
            nccl_order.append((trans_task.request_id, trans_task.decode_agent_name, trans_task.page_kind))
            return trans_task.request_id

    class _Stop(Exception):
        pass

    nccl_mod = prefill_trans_process._PrefillTransModule.__new__(prefill_trans_process._PrefillTransModule)
    nccl_mod.device_id = 0
    nccl_mod.args = SimpleNamespace(pd_detail_log=False)
    nccl_mod.transporter = _FakeNcclTransporter()
    nccl_mod.waiting_dict_lock = threading.Lock()
    nccl_mod.waiting_dict = {}
    nccl_mod.failed_queue = queue.Queue()
    nccl_mod._write_batch_max = 16
    items = [
        _make_prefill_task(1, 0, peer="2_0", kind="kv"),
        _make_prefill_task(2, 1, peer="3_0", kind="kv"),
        _make_prefill_task(3, 2, peer="2_0", kind="kv"),
    ]

    class _SeqQ:
        def get(self):
            if items:
                return items.pop(0)
            raise _Stop()

    nccl_mod.write_peer_kv_queue = _SeqQ()
    import torch

    orig_set_dev = torch.cuda.set_device
    torch.cuda.set_device = lambda _d: None
    try:
        with pytest.raises(_Stop):
            nccl_mod.write_peer_kv_loop()
    finally:
        torch.cuda.set_device = orig_set_dev
    assert nccl_order == [(1, "2_0", "kv"), (2, "3_0", "kv"), (3, "2_0", "kv")]


def test_visual_mps_priority_and_sm_cap(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_VISUAL_MPS_DISABLE", raising=False)
    monkeypatch.delenv("LIGHTLLM_VISUAL_MPS_CLIENT_PRIORITY", raising=False)
    monkeypatch.delenv("LIGHTLLM_VISUAL_MPS_ACTIVE_THREAD_PERCENTAGE", raising=False)
    monkeypatch.delenv("CUDA_MPS_CLIENT_PRIORITY", raising=False)
    monkeypatch.delenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", raising=False)

    _configure_visual_mps_env()
    assert os.environ["CUDA_MPS_CLIENT_PRIORITY"] == "1"
    assert os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "15"
