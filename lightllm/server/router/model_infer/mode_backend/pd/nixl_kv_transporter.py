import pickle
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set
from torch import Tensor
from lightllm.server.pd_io_struct import PDChunckedTransTask, PDAgentMetadata
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)
_NIXL_SYNC_INIT_LOCK = threading.Lock()


class UnresolvedXferSubmissionError(RuntimeError):
    """Raised when native RDMA submission failed and its xfer handle could not be released."""

    def __init__(self, xfer_handle, original_error: BaseException):
        self.xfer_handle = xfer_handle
        self.original_error = original_error
        super().__init__(f"Unresolved RDMA xfer submission (handle={xfer_handle}): {original_error}")


def _resolve_physical_gpu_index(device_id: int) -> Optional[int]:
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return device_id
    parts = [p.strip() for p in visible.split(",") if p.strip()]
    if 0 <= device_id < len(parts):
        try:
            return int(parts[device_id])
        except ValueError:
            # GPU/MIG UUIDs (e.g. 'GPU-...') cannot be safely mapped by logical index.
            return None
    return None


def _parse_pix_hca_map(map_str: str, physical_gpu: int) -> Optional[str]:
    entries = [p.strip() for p in map_str.split(",") if p.strip()]
    if not entries:
        return None
    if any("=" in entry or ":" in entry and entry.split(":", 1)[0].isdigit() for entry in entries):
        mapping: Dict[int, str] = {}
        for entry in entries:
            if "=" in entry:
                k, v = entry.split("=", 1)
            else:
                k, v = entry.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k.isdigit() and v:
                mapping[int(k)] = v
        return mapping.get(physical_gpu)
    if 0 <= physical_gpu < len(entries):
        return entries[physical_gpu]
    return None


def _detect_pix_hca_from_sysfs_or_env(
    physical_gpu: int,
    existing_ucx_devices: str = "",
    ib_root: str = "/sys/class/infiniband",
) -> Optional[str]:
    """Detect the PIX-local ConnectX-7 HCA (mlx5_<10+gpu>:1) on 8-GPU/8-HCA hosts."""
    candidate_hca = f"mlx5_{10 + physical_gpu}"
    candidate_dev = f"{candidate_hca}:1"

    # Case 1: UCX_NET_DEVICES already lists multiple HCAs (e.g. deploy_pd.sh exports mlx5_10:1..mlx5_17:1).
    # Never select an HCA outside an explicit multi-device allowlist.
    env_entries = [p.strip() for p in existing_ucx_devices.split(",") if p.strip()]
    if len(env_entries) > 1:
        if candidate_dev in env_entries:
            return candidate_dev
        if len(env_entries) == 8 and 0 <= physical_gpu < 8:
            return env_entries[physical_gpu]
        return None

    # Case 2: Auto-detect 8-HCA ConnectX-7 topology directly from /sys/class/infiniband.
    if os.path.isdir(ib_root):
        try:
            ib_devs = set(os.listdir(ib_root))
        except OSError:
            ib_devs = set()
        expected_8 = {f"mlx5_{10 + i}" for i in range(8)}
        if expected_8.issubset(ib_devs) and 0 <= physical_gpu < 8:
            return candidate_dev
    return None


def configure_nixl_pix_hca(device_id: int) -> Optional[str]:
    """Pin UCX_NET_DEVICES to the GPU's PIX-local HCA before create_kv_transporter().

    Opt-in via LIGHTLLM_NIXL_PIX_HCA_PIN=1 (disabled by default because rail-optimized
    RoCE clusters place mlx5_10..17 on separate subnets and break cross-rank KV transfers
    when pinned to a single HCA). Supports explicit LIGHTLLM_NIXL_PIX_HCA_MAP
    (either 'mlx5_10:1,mlx5_11:1,...' or '0=mlx5_10:1,1=mlx5_11:1,...') or auto-detection
    of 8-HCA ConnectX-7 hosts. Graceful no-op when topology does not match.
    """
    if os.getenv("LIGHTLLM_NIXL_PIX_HCA_PIN", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    existing = os.getenv("UCX_NET_DEVICES", "").strip()
    # Respect an explicit single-device UCX_NET_DEVICES override unless LIGHTLLM_NIXL_PIX_HCA_MAP is set.
    explicit_map = os.getenv("LIGHTLLM_NIXL_PIX_HCA_MAP", "").strip()
    physical_gpu = _resolve_physical_gpu_index(device_id)
    if physical_gpu is None:
        return None
    if explicit_map:
        selected = _parse_pix_hca_map(explicit_map, physical_gpu)
    else:
        if existing and "," not in existing and existing.lower() != "all":
            return existing
        selected = _detect_pix_hca_from_sysfs_or_env(physical_gpu, existing_ucx_devices=existing)

    if not selected:
        return None
    os.environ["UCX_NET_DEVICES"] = selected
    logger.info(
        "Pinned NIXL PIX HCA for device_id=%d (physical_gpu=%d): UCX_NET_DEVICES=%s",
        device_id,
        physical_gpu,
        selected,
    )
    return selected

try:
    from nixl._api import nixl_agent as NixlWrapper
    from nixl._api import nixlBind
    from nixl._api import nixl_agent_config

    logger.info("Nixl is available")
except ImportError:
    logger.warning("nixl is not installed, which is required for pd disagreggation!!!")
    NixlWrapper = None


class NixlKVTransporter:
    def __init__(
        self,
        node_id: int,
        tp_idx: int,
        kv_move_buffer: Tensor,
        pd_page_kind_payload_bytes: dict[str, int],
        host_ip: Optional[str] = None,
    ):
        self.node_id = node_id
        self.tp_idx = tp_idx
        self.host_ip = str(host_ip).strip() if host_ip else None
        self.capture_telemetry = os.getenv("LIGHTLLM_NIXL_CAPTURE_TELEMETRY", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        conf = None
        if self.capture_telemetry:
            conf = nixl_agent_config()
            conf.capture_telemetry = True
            logger.info("NIXL telemetry enabled")
        self.nixl_agent = NixlWrapper(self.agent_name, conf)
        page_bytes = kv_move_buffer[0].numel() * kv_move_buffer.element_size()
        self.pd_page_kind_payload_bytes = dict(pd_page_kind_payload_bytes)
        assert set(self.pd_page_kind_payload_bytes) <= {"kv", "att_state"} and self.pd_page_kind_payload_bytes
        assert all(0 < size <= page_bytes for size in self.pd_page_kind_payload_bytes.values())
        self._cached_agent_metadata: Optional[bytes] = None
        self._cached_local_page_mem_desc: Optional[bytes] = None
        self._register_kv_move_buffer(kv_move_buffer=kv_move_buffer)
        self.remote_agents: Dict[str, PDAgentMetadata] = {}
        # Map active native RDMA xfer handles back to the exact PDAgentMetadata instance
        # so peer removal / dlist handle destruction is deferred until inflight_xfers == 0.
        self._handle_to_agent: Dict[int, PDAgentMetadata] = {}
        # Track Decode-side advertised destination pages (between READY and DONE/quiescence)
        # so shutdown() never deregisters local RDMA memory while inbound WRITEs are authorized.
        self._active_inbound_write_keys: Set[str] = set()
        # Per-peer transition table ("connecting" / "removing") so blocking native NIXL calls run
        # outside _remote_agents_lock without stalling unrelated peers.
        self._peer_transitions: Dict[str, str] = {}
        # Serialize complete peer add/remove, lookup, and refcount transitions across worker threads (GH-1470).
        self._remote_agents_lock = threading.Lock()
        self._agents_cond = threading.Condition(self._remote_agents_lock)
        self._closing = False
        return

    def _ensure_sync_state(self) -> None:
        """Initialize lock/tracking structures lazily for __new__-constructed test instances."""
        d = self.__dict__
        if (
            "_remote_agents_lock" in d
            and "_agents_cond" in d
            and "_handle_to_agent" in d
            and "_active_inbound_write_keys" in d
            and "_peer_transitions" in d
            and "_closing" in d
        ):
            return
        with _NIXL_SYNC_INIT_LOCK:
            if "_remote_agents_lock" not in d:
                d["_remote_agents_lock"] = threading.Lock()
            if "_agents_cond" not in d:
                d["_agents_cond"] = threading.Condition(d["_remote_agents_lock"])
            if "_handle_to_agent" not in d:
                d["_handle_to_agent"] = {}
            if "_active_inbound_write_keys" not in d:
                d["_active_inbound_write_keys"] = set()
            if "_peer_transitions" not in d:
                d["_peer_transitions"] = {}
            if "_closing" not in d:
                d["_closing"] = False
            if "remote_agents" not in d:
                d["remote_agents"] = {}

    @property
    def agent_name(self) -> str:
        host_ip = getattr(self, "host_ip", None)
        if host_ip:
            return f"{host_ip}_{self.node_id}_{self.tp_idx}"
        return f"{self.node_id}_{self.tp_idx}"

    @property
    def agent_metadata(self):
        cached = getattr(self, "_cached_agent_metadata", None)
        if cached is None:
            cached = self.nixl_agent.get_agent_metadata()
            self._cached_agent_metadata = cached
        return cached

    @property
    def local_page_mem_desc(self):
        cached = getattr(self, "_cached_local_page_mem_desc", None)
        if cached is None:
            cached = pickle.dumps(
                {
                    "memory": self.nixl_agent.get_serialized_descs(self.page_reg_desc),
                    "pd_page_kind_payload_bytes": self.pd_page_kind_payload_bytes,
                }
            )
            self._cached_local_page_mem_desc = cached
        return cached

    def get_new_notifs(self) -> Dict[str, list[bytes]]:
        return self.nixl_agent.get_new_notifs()

    def _register_kv_move_buffer(self, kv_move_buffer: Tensor):
        self.num_pages = kv_move_buffer.shape[0]
        self.page_bytes = kv_move_buffer[0].numel() * kv_move_buffer.element_size()
        self.page_reg_desc = self.nixl_agent.register_memory(kv_move_buffer)
        self.page_local_xfer_handles = self._create_paged_xfer_handles(self.page_reg_desc, self.num_pages)
        # Pre-warm immutable descriptor caches once after registration.
        self._cached_agent_metadata = self.nixl_agent.get_agent_metadata()
        self._cached_local_page_mem_desc = pickle.dumps(
            {
                "memory": self.nixl_agent.get_serialized_descs(self.page_reg_desc),
                "pd_page_kind_payload_bytes": self.pd_page_kind_payload_bytes,
            }
        )

    def _create_paged_xfer_handles(
        self,
        reg_desc: "nixlBind.nixlRegDList",
        page_num: int,
        agent_name: str = "",
        out_handles: Optional[Dict[str, object]] = None,
    ):
        base_addr, registered_bytes, device_id, _ = reg_desc[0]
        # NIXL 原生描述记录整块注册内存的字节数，按对端页数检查单页容量是否一致。
        assert registered_bytes == page_num * self.page_bytes, "PD peers must use the same page byte capacity"
        handles = out_handles if out_handles is not None else {}
        try:
            for kind, payload_bytes in self.pd_page_kind_payload_bytes.items():
                pages_data = [
                    (base_addr + page_id * self.page_bytes, payload_bytes, device_id) for page_id in range(page_num)
                ]
                descs = self.nixl_agent.get_xfer_descs(pages_data, "VRAM")
                handles[kind] = self.nixl_agent.prep_xfer_dlist(agent_name, descs, "VRAM")
        except BaseException:
            for kind in list(handles.keys()):
                handle = handles[kind]
                try:
                    self.nixl_agent.release_dlist_handle(handle)
                    handles.pop(kind, None)
                except BaseException:
                    logger.exception(f"release_dlist_handle rollback failed for kind={kind}")
            raise
        return handles

    def _run_native_remove_agent(self, remote_agent: PDAgentMetadata) -> bool:
        """Destroy native peer + prepared dlists OUTSIDE _remote_agents_lock."""
        peer_name = remote_agent.agent_name
        start_time = time.monotonic()
        cleanup_ok = True
        if not getattr(remote_agent, "native_removed", False):
            try:
                self.nixl_agent.remove_remote_agent(peer_name)
                remote_agent.native_removed = True
            except BaseException as e:
                cleanup_ok = False
                logger.error(
                    f"remove remote agent {peer_name} failed, cost time: {time.monotonic() - start_time:.6f} s"
                )
                logger.exception(str(e))
        if remote_agent.page_xfer_handles is not None:
            for kind in list(remote_agent.page_xfer_handles.keys()):
                handle = remote_agent.page_xfer_handles[kind]
                try:
                    self.nixl_agent.release_dlist_handle(handle)
                    del remote_agent.page_xfer_handles[kind]
                except BaseException as e:
                    cleanup_ok = False
                    logger.error(f"release_dlist_handle({peer_name}, {kind}) failed: {e}")
                    logger.exception(str(e))
            if not remote_agent.page_xfer_handles:
                remote_agent.page_xfer_handles = None
        if cleanup_ok:
            logger.info(f"Removed remote agent {peer_name}, cost time: {time.monotonic() - start_time:.6f} s")
        return cleanup_ok

    def _try_finalize_remove_agent(
        self,
        peer_name: str,
        expected_agent: Optional[PDAgentMetadata] = None,
        mark_stale: bool = True,
        deadline: Optional[float] = None,
    ) -> bool:
        """Mark stale and tear down a peer outside _remote_agents_lock; return True iff native removal completed."""
        self._ensure_sync_state()
        with self._remote_agents_lock:
            cond = self._agents_cond
            while peer_name in self._peer_transitions:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    cond.wait(timeout=min(0.05, remaining))
                else:
                    cond.wait(timeout=0.05)
            remote_agent = self.remote_agents.get(peer_name)
            if remote_agent is None:
                if expected_agent is None:
                    logger.warning(f"try to remove remote agent, but peer name {peer_name} agent did not exist")
                    return False
                return True
            if expected_agent is not None and remote_agent is not expected_agent:
                return True
            if not hasattr(remote_agent, "inflight_xfers"):
                self.remote_agents.pop(peer_name, None)
                return True
            assert remote_agent.agent_name == peer_name
            if mark_stale:
                remote_agent.stale = True
            if not remote_agent.stale:
                return False
            if remote_agent.inflight_xfers > 0:
                if expected_agent is None:
                    logger.warning(
                        f"Deferring removal of remote agent {peer_name} until "
                        f"{remote_agent.inflight_xfers} inflight xfer(s) finish"
                    )
                return False
            self._peer_transitions[peer_name] = "removing"

        cleanup_ok = False
        try:
            cleanup_ok = self._run_native_remove_agent(remote_agent)
        finally:
            with self._remote_agents_lock:
                self._peer_transitions.pop(peer_name, None)
                if cleanup_ok and self.remote_agents.get(peer_name) is remote_agent:
                    self.remote_agents.pop(peer_name, None)
                self._notify_agents_cond_locked()
        return cleanup_ok

    def _connect_or_acquire_agent(
        self,
        peer_name: str,
        create_agent_fn,
        acquire_ref: bool,
    ) -> PDAgentMetadata:
        self._ensure_sync_state()
        while True:
            stale_to_remove: Optional[PDAgentMetadata] = None
            with self._remote_agents_lock:
                cond = self._agents_cond
                while peer_name in self._peer_transitions:
                    cond.wait(timeout=0.05)
                if getattr(self, "_closing", False):
                    raise RuntimeError(f"NixlKVTransporter is shutting down; cannot acquire {peer_name}")
                existing = self.remote_agents.get(peer_name)
                if existing is not None:
                    if not getattr(existing, "stale", False):
                        if acquire_ref and hasattr(existing, "inflight_xfers"):
                            existing.inflight_xfers += 1
                        return existing
                    if getattr(existing, "inflight_xfers", 0) > 0:
                        raise RuntimeError(
                            f"Remote agent {peer_name} is stale/reconnecting with "
                            f"{existing.inflight_xfers} inflight xfer(s)"
                        )
                    self._peer_transitions[peer_name] = "removing"
                    stale_to_remove = existing
                else:
                    if acquire_ref:
                        logger.warning(f"remote agent {peer_name} not exist")
                    self._peer_transitions[peer_name] = "connecting"

            if stale_to_remove is not None:
                cleanup_ok = False
                try:
                    cleanup_ok = self._run_native_remove_agent(stale_to_remove)
                finally:
                    with self._remote_agents_lock:
                        self._peer_transitions.pop(peer_name, None)
                        if cleanup_ok and self.remote_agents.get(peer_name) is stale_to_remove:
                            self.remote_agents.pop(peer_name, None)
                        self._notify_agents_cond_locked()
                if not cleanup_ok:
                    raise RuntimeError(f"Remote agent {peer_name} cleanup incomplete; cannot reconnect yet")
                continue

            # Blocking native connect/prep runs OUTSIDE _remote_agents_lock so unrelated peers proceed.
            start_time = time.time()
            stale_meta: Optional[PDAgentMetadata] = None
            connected_agent: Optional[PDAgentMetadata] = None
            try:
                remote_agent = create_agent_fn()
                page_reg_desc = pickle.loads(remote_agent.page_reg_desc)
                assert (
                    page_reg_desc["pd_page_kind_payload_bytes"] == self.pd_page_kind_payload_bytes
                ), "PD peers must use the same payload byte lengths"

                resolved_name = self.nixl_agent.add_remote_agent(remote_agent.agent_metadata)
                if isinstance(resolved_name, bytes):
                    resolved_name = resolved_name.decode()

                prepared_handles: Dict[str, object] = {}
                try:
                    assert (
                        resolved_name == remote_agent.agent_name
                    ), f"Peer name {resolved_name} does not match remote name {remote_agent.agent_name}"
                    assert (
                        resolved_name == peer_name
                    ), f"Peer name {resolved_name} does not match requested peer {peer_name}"

                    page_mem_desc = self.nixl_agent.deserialize_descs(page_reg_desc["memory"])
                    page_kind_xfer_handles = self._create_paged_xfer_handles(
                        page_mem_desc,
                        remote_agent.num_pages,
                        agent_name=resolved_name,
                        out_handles=prepared_handles,
                    )
                except BaseException:
                    native_removed = False
                    try:
                        self.nixl_agent.remove_remote_agent(resolved_name)
                        native_removed = True
                    except BaseException:
                        logger.exception(f"rollback remove_remote_agent({resolved_name}) failed")
                    if not native_removed or prepared_handles:
                        stale_meta = PDAgentMetadata(
                            agent_name=resolved_name,
                            agent_metadata=remote_agent.agent_metadata,
                            num_pages=remote_agent.num_pages,
                            page_reg_desc=remote_agent.page_reg_desc,
                            page_xfer_handles=prepared_handles if prepared_handles else None,
                            inflight_xfers=0,
                            stale=True,
                            native_removed=native_removed,
                        )
                    raise

                remote_agent.page_xfer_handles = page_kind_xfer_handles
                remote_agent.inflight_xfers = 0
                remote_agent.stale = False
                remote_agent.native_removed = False
                logger.info(
                    f"Added remote agent {resolved_name} with mem desc {page_mem_desc} "
                    f"cost time: {time.time() - start_time} s"
                )
                connected_agent = remote_agent
            finally:
                closing_during_connect = False
                with self._remote_agents_lock:
                    self._peer_transitions.pop(peer_name, None)
                    if connected_agent is not None:
                        self.remote_agents[peer_name] = connected_agent
                        if getattr(self, "_closing", False):
                            connected_agent.stale = True
                            closing_during_connect = True
                        elif acquire_ref:
                            connected_agent.inflight_xfers = 1
                    elif stale_meta is not None:
                        self.remote_agents[stale_meta.agent_name] = stale_meta
                    self._notify_agents_cond_locked()

            if closing_during_connect and connected_agent is not None:
                self._try_finalize_remove_agent(peer_name, expected_agent=connected_agent, mark_stale=True)
                raise RuntimeError(f"NixlKVTransporter is shutting down; aborting connect to {peer_name}")
            return connected_agent

    def _acquire_remote_agent(self, peer_name: str, create_agent_fn) -> PDAgentMetadata:
        return self._connect_or_acquire_agent(peer_name, create_agent_fn, acquire_ref=True)

    def _notify_agents_cond_locked(self) -> None:
        cond = getattr(self, "_agents_cond", None)
        if cond is not None:
            cond.notify_all()

    def _release_remote_agent(self, remote_agent: PDAgentMetadata) -> None:
        self._ensure_sync_state()
        if not hasattr(remote_agent, "inflight_xfers"):
            return
        need_remove = False
        with self._remote_agents_lock:
            if remote_agent.inflight_xfers > 0:
                remote_agent.inflight_xfers -= 1
            if getattr(remote_agent, "stale", False) and remote_agent.inflight_xfers == 0:
                need_remove = True
            if remote_agent.inflight_xfers == 0:
                self._notify_agents_cond_locked()
        if need_remove:
            self._try_finalize_remove_agent(remote_agent.agent_name, expected_agent=remote_agent, mark_stale=False)

    def acquire_inbound_write_ref(self, task_key: str) -> None:
        """Hold a local memory-registration reference while a Decode page is advertised via READY."""
        self._ensure_sync_state()
        with self._remote_agents_lock:
            if getattr(self, "_closing", False):
                raise RuntimeError(
                    f"NixlKVTransporter is shutting down; cannot advertise inbound write for {task_key}"
                )
            self._active_inbound_write_keys.add(task_key)

    def release_inbound_write_ref(self, task_key: str) -> None:
        """Release the Decode-side inbound write reference once DONE/quiescence/fence completes."""
        self._ensure_sync_state()
        with self._remote_agents_lock:
            self._active_inbound_write_keys.discard(task_key)
            if not self._active_inbound_write_keys:
                self._notify_agents_cond_locked()

    def fence_remote_agent(self, peer_name: Optional[str]) -> bool:
        """Mark an unresponsive peer stale and tear it down; return True only when native removal completed."""
        if not peer_name:
            return False
        return self.remove_remote_agent(peer_name)

    def connect_add_remote_agent(self, remote_agent: PDAgentMetadata):
        self._connect_or_acquire_agent(remote_agent.agent_name, lambda: remote_agent, acquire_ref=False)
        return

    def remove_remote_agent(self, peer_name: str) -> bool:
        return self._try_finalize_remove_agent(peer_name, expected_agent=None, mark_stale=True)

    def send_write_done_task_to_decode_node(self, trans_task: PDChunckedTransTask):
        decode_agent_name = trans_task.decode_agent_name
        remote_agent = self._acquire_remote_agent(decode_agent_name, trans_task.create_decode_agent_obj)
        try:
            new_trans_task: PDChunckedTransTask = trans_task.copy_for_notify()
            new_trans_task.write_stage = "done"
            new_trans_task.decode_agent_metadata = None
            new_trans_task.decode_page_reg_desc = None
            new_trans_task.prefill_agent_name = self.agent_name
            new_trans_task.prefill_agent_metadata = self.agent_metadata
            new_trans_task.prefill_num_pages = self.num_pages
            new_trans_task.prefill_page_reg_desc = self.local_page_mem_desc
            self.nixl_agent.send_notif(
                remote_agent_name=decode_agent_name,
                notif_msg=pickle.dumps(new_trans_task),
            )
        finally:
            self._release_remote_agent(remote_agent)
        return

    def send_write_request_task_to_decode_node(self, trans_task: PDChunckedTransTask):
        decode_agent_name = trans_task.decode_agent_name
        remote_agent = self._acquire_remote_agent(decode_agent_name, trans_task.create_decode_agent_obj)
        try:
            new_trans_task: PDChunckedTransTask = trans_task.copy_for_notify()
            new_trans_task.write_stage = "request"
            new_trans_task.prefill_agent_name = self.agent_name
            new_trans_task.prefill_agent_metadata = self.agent_metadata
            new_trans_task.prefill_num_pages = self.num_pages
            new_trans_task.prefill_page_reg_desc = self.local_page_mem_desc
            self.nixl_agent.send_notif(
                remote_agent_name=decode_agent_name,
                notif_msg=pickle.dumps(new_trans_task),
            )
        finally:
            self._release_remote_agent(remote_agent)
        return

    def send_write_ready_task_to_prefill_node(self, trans_task: PDChunckedTransTask):
        prefill_agent_name = trans_task.prefill_agent_name
        remote_agent = self._acquire_remote_agent(prefill_agent_name, trans_task.create_prefill_agent_obj)
        try:
            new_trans_task: PDChunckedTransTask = trans_task.copy_for_notify()
            new_trans_task.write_stage = "ready"
            new_trans_task.decode_agent_name = self.agent_name
            new_trans_task.decode_agent_metadata = self.agent_metadata
            new_trans_task.decode_num_pages = self.num_pages
            new_trans_task.decode_page_reg_desc = self.local_page_mem_desc
            self.nixl_agent.send_notif(
                remote_agent_name=prefill_agent_name,
                notif_msg=pickle.dumps(new_trans_task),
            )
        finally:
            self._release_remote_agent(remote_agent)
        return

    def send_error_info_to_prefill_node(self, trans_task: PDChunckedTransTask):
        # decode node 主动发送错误信息给 prefill node, 但是只有到达一定阶段的任务才有对端的信息
        # 才能发送
        if trans_task.prefill_agent_name is None:
            return

        prefill_agent_name = trans_task.prefill_agent_name
        remote_agent = None
        try:
            remote_agent = self._acquire_remote_agent(prefill_agent_name, trans_task.create_prefill_agent_obj)
            assert trans_task.error_info is not None
            new_trans_task: PDChunckedTransTask = trans_task.copy_for_notify()
            new_trans_task.write_stage = "error"
            new_trans_task.decode_agent_name = self.agent_name
            new_trans_task.decode_agent_metadata = self.agent_metadata
            new_trans_task.decode_num_pages = self.num_pages
            new_trans_task.decode_page_reg_desc = self.local_page_mem_desc
            self.nixl_agent.send_notif(
                remote_agent_name=prefill_agent_name,
                notif_msg=pickle.dumps(new_trans_task),
            )
        except BaseException as e:
            logger.error(f"send error info to prefill node failed: {trans_task.to_str()}")
            logger.exception(str(e))
            if remote_agent is not None:
                self._release_remote_agent(remote_agent)
                remote_agent = None
            self.remove_remote_agent(peer_name=prefill_agent_name)
        finally:
            if remote_agent is not None:
                self._release_remote_agent(remote_agent)
        return

    def send_error_info_to_decode_node(self, trans_task: PDChunckedTransTask):
        decode_agent_name = trans_task.decode_agent_name
        remote_agent = None
        try:
            remote_agent = self._acquire_remote_agent(decode_agent_name, trans_task.create_decode_agent_obj)
            assert trans_task.error_info is not None
            new_trans_task: PDChunckedTransTask = trans_task.copy_for_notify()
            new_trans_task.write_stage = "error"
            new_trans_task.prefill_agent_name = self.agent_name
            new_trans_task.prefill_agent_metadata = self.agent_metadata
            new_trans_task.prefill_num_pages = self.num_pages
            new_trans_task.prefill_page_reg_desc = self.local_page_mem_desc
            self.nixl_agent.send_notif(
                remote_agent_name=decode_agent_name,
                notif_msg=pickle.dumps(new_trans_task),
            )
        except BaseException as e:
            logger.error(f"send error info to decode node failed: {trans_task.to_str()}")
            logger.exception(str(e))
            if remote_agent is not None:
                self._release_remote_agent(remote_agent)
                remote_agent = None
            self.remove_remote_agent(peer_name=decode_agent_name)
        finally:
            if remote_agent is not None:
                self._release_remote_agent(remote_agent)
        return

    def write_blocks_paged(
        self,
        trans_task: PDChunckedTransTask,
    ) -> int:
        """
        prefill node call this function to write kv blocks into decode node pages
        """
        return self.write_blocks_paged_batch([trans_task])

    def write_blocks_paged_batch(
        self,
        trans_tasks: Sequence[PDChunckedTransTask],
    ) -> int:
        """Submit a single batched NIXL RDMA WRITE for pages sharing (peer, page_kind)."""
        assert len(trans_tasks) > 0, "trans_tasks must be non-empty"
        first = trans_tasks[0]
        decode_agent_name = first.decode_agent_name
        page_kind = first.page_kind

        src_indices: List[int] = []
        dst_indices: List[int] = []
        for task in trans_tasks:
            assert task.decode_agent_name == decode_agent_name, "batched tasks must target the same decode peer"
            assert task.page_kind == page_kind, "batched tasks must share the same page_kind"
            assert task.src_page_index is not None and task.dst_page_index is not None
            src_indices.append(task.src_page_index)
            dst_indices.append(task.dst_page_index)

        remote_agent = self._acquire_remote_agent(decode_agent_name, first.create_decode_agent_obj)
        handle = None
        try:
            src_handle = self.page_local_xfer_handles[page_kind]
            dst_handle = remote_agent.page_xfer_handles[page_kind]
            handle = self.nixl_agent.make_prepped_xfer(
                "WRITE",
                src_handle,
                src_indices,
                dst_handle,
                dst_indices,
                b"",
            )
            if not handle:
                raise RuntimeError(
                    f"make_prepped_xfer failed for batch of {len(trans_tasks)} tasks: {first.to_str()}"
                )

            self.nixl_agent.transfer(handle)
        except BaseException as exc:
            release_ok = True
            if handle:
                try:
                    self.nixl_agent.release_xfer_handle(handle=handle)
                except BaseException:
                    release_ok = False
                    logger.exception("release_xfer_handle cleanup failed after transfer() exception")
            if release_ok:
                self._release_remote_agent(remote_agent)
                raise
            # Retain handle mapping and peer refcount so descriptors are never freed while
            # a native xfer handle may still reference them; mark peer stale to reject new work,
            # and surface the unresolved handle to the caller so source/dst pages stay quarantined.
            with self._remote_agents_lock:
                self._handle_to_agent[handle] = remote_agent
                remote_agent.stale = True
            raise UnresolvedXferSubmissionError(handle, exc) from exc

        with self._remote_agents_lock:
            self._handle_to_agent[handle] = remote_agent
        return handle

    def check_handle_status(self, handle, task_desc: str = "") -> str:
        xfer_state = self.nixl_agent.check_xfer_state(handle)
        if xfer_state == "ERR":
            logger.warning(f"Transfer failed with trans task {task_desc} for handle {handle}")
        return xfer_state

    def check_task_status(self, trans_task: PDChunckedTransTask) -> str:
        assert trans_task.xfer_handle is not None
        return self.check_handle_status(trans_task.xfer_handle, task_desc=trans_task.to_str())

    def release_xfer_handle(self, handle):
        self._ensure_sync_state()
        try:
            self.nixl_agent.release_xfer_handle(handle=handle)
        except BaseException:
            # Keep handle mapping and inflight_xfers elevated on native release failure so peer
            # dlist handles are never destroyed underneath an un-released native transfer handle.
            with self._remote_agents_lock:
                remote_agent = self._handle_to_agent.get(handle)
                if remote_agent is not None:
                    remote_agent.stale = True
            raise
        need_remove_agent: Optional[PDAgentMetadata] = None
        with self._remote_agents_lock:
            remote_agent = self._handle_to_agent.pop(handle, None)
            if remote_agent is not None:
                if remote_agent.inflight_xfers > 0:
                    remote_agent.inflight_xfers -= 1
                if remote_agent.stale and remote_agent.inflight_xfers == 0:
                    need_remove_agent = remote_agent
                if remote_agent.inflight_xfers == 0:
                    self._notify_agents_cond_locked()
        if need_remove_agent is not None:
            self._try_finalize_remove_agent(
                need_remove_agent.agent_name, expected_agent=need_remove_agent, mark_stale=False
            )
        return

    def shutdown(self, drain_timeout_sec: float = 1.0):
        self._ensure_sync_state()
        deadline = time.monotonic() + max(0.0, float(drain_timeout_sec))
        with self._remote_agents_lock:
            self._closing = True
            for agent in list(self.remote_agents.values()):
                if hasattr(agent, "stale"):
                    agent.stale = True
            initial_idle = [
                agent
                for agent in list(self.remote_agents.values())
                if getattr(agent, "inflight_xfers", 0) == 0 and getattr(agent, "agent_name", None) is not None
            ]
        for agent in initial_idle:
            if time.monotonic() >= deadline:
                break
            self._try_finalize_remove_agent(agent.agent_name, expected_agent=agent, mark_stale=False, deadline=deadline)

        with self._remote_agents_lock:
            cond = getattr(self, "_agents_cond", None)
            while (
                any(getattr(agent, "inflight_xfers", 0) > 0 for agent in self.remote_agents.values())
                or bool(self._active_inbound_write_keys)
                or bool(self._peer_transitions)
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or cond is None:
                    break
                cond.wait(timeout=min(0.05, remaining))
            final_idle = [
                agent
                for agent in list(self.remote_agents.values())
                if getattr(agent, "inflight_xfers", 0) == 0 and getattr(agent, "agent_name", None) is not None
            ]
        for agent in final_idle:
            if time.monotonic() >= deadline:
                break
            self._try_finalize_remove_agent(agent.agent_name, expected_agent=agent, mark_stale=False, deadline=deadline)

        with self._remote_agents_lock:
            still_active = sum(getattr(agent, "inflight_xfers", 0) for agent in self.remote_agents.values())
            still_inbound = len(self._active_inbound_write_keys)
            still_transitions = len(self._peer_transitions)
            if still_active > 0 or still_inbound > 0 or still_transitions > 0:
                logger.error(
                    f"NixlKVTransporter.shutdown(): {still_active} outbound xfer(s), "
                    f"{still_inbound} inbound write(s), and {still_transitions} peer transition(s) still active "
                    f"after {drain_timeout_sec:.2f}s; skipping local dlist/memory deregistration to avoid UAF"
                )
                return
        for handle in self.page_local_xfer_handles.values():
            self.nixl_agent.release_dlist_handle(handle)
        self.nixl_agent.deregister_memory(self.page_reg_desc)
        return
