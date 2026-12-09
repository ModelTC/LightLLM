import pickle
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
from torch import Tensor
from lightllm.server.pd_io_struct import PDChunckedTransTask, PDAgentMetadata
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)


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
    ):
        self.node_id = node_id
        self.tp_idx = tp_idx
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
        # Serialize complete peer add/remove operations, including native NIXL
        # calls and descriptor cleanup, across worker threads (see GH-1470).
        self._remote_agents_lock = threading.Lock()
        return

    @property
    def agent_name(self) -> str:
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

    def _create_paged_xfer_handles(self, reg_desc: "nixlBind.nixlRegDList", page_num: int, agent_name: str = ""):
        base_addr, registered_bytes, device_id, _ = reg_desc[0]
        # NIXL 原生描述记录整块注册内存的字节数，按对端页数检查单页容量是否一致。
        assert registered_bytes == page_num * self.page_bytes, "PD peers must use the same page byte capacity"
        handles = {}
        for kind, payload_bytes in self.pd_page_kind_payload_bytes.items():
            pages_data = [
                (base_addr + page_id * self.page_bytes, payload_bytes, device_id) for page_id in range(page_num)
            ]
            descs = self.nixl_agent.get_xfer_descs(pages_data, "VRAM")
            handles[kind] = self.nixl_agent.prep_xfer_dlist(agent_name, descs, "VRAM")
        return handles

    def connect_add_remote_agent(self, remote_agent: PDAgentMetadata):
        with self._remote_agents_lock:
            if remote_agent.agent_name in self.remote_agents:
                return

            start_time = time.time()
            page_reg_desc = pickle.loads(remote_agent.page_reg_desc)
            assert (
                page_reg_desc["pd_page_kind_payload_bytes"] == self.pd_page_kind_payload_bytes
            ), "PD peers must use the same payload byte lengths"

            peer_name = self.nixl_agent.add_remote_agent(remote_agent.agent_metadata)
            if isinstance(peer_name, bytes):
                peer_name = peer_name.decode()

            assert (
                peer_name == remote_agent.agent_name
            ), f"Peer name {peer_name} does not match remote name {remote_agent.agent_name}"

            page_mem_desc = self.nixl_agent.deserialize_descs(page_reg_desc["memory"])
            page_kind_xfer_handles = self._create_paged_xfer_handles(
                page_mem_desc, remote_agent.num_pages, agent_name=peer_name
            )
            remote_agent.page_xfer_handles = page_kind_xfer_handles

            logger.info(
                f"Added remote agent {peer_name} with mem desc {page_mem_desc} cost time: {time.time() - start_time} s"
            )

            self.remote_agents[remote_agent.agent_name] = remote_agent
        return

    def remove_remote_agent(self, peer_name: str):
        with self._remote_agents_lock:
            remote_agent: PDAgentMetadata = self.remote_agents.pop(peer_name, None)
            if remote_agent is not None:
                start_time = time.monotonic()
                try:
                    assert remote_agent.agent_name == peer_name
                    self.nixl_agent.remove_remote_agent(remote_agent.agent_name)
                    if remote_agent.page_xfer_handles is not None:
                        for handle in remote_agent.page_xfer_handles.values():
                            self.nixl_agent.release_dlist_handle(handle)
                    logger.info(f"Removed remote agent {peer_name}, cost time: {time.monotonic() - start_time:.6f} s")
                except BaseException as e:
                    logger.error(
                        f"remove remote agent {peer_name} failed, cost time: {time.monotonic() - start_time:.6f} s"
                    )
                    logger.exception(str(e))
            else:
                logger.warning(f"try to remove remote agent, but peer name {peer_name} agent did not exist")

    def send_write_done_task_to_decode_node(self, trans_task: PDChunckedTransTask):
        decode_agent_name = trans_task.decode_agent_name
        if decode_agent_name not in self.remote_agents:
            logger.warning(f"decode_agent_name {decode_agent_name} not exist")
            _remote_agent = trans_task.create_decode_agent_obj()
            self.connect_add_remote_agent(_remote_agent)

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
        return

    def send_write_request_task_to_decode_node(self, trans_task: PDChunckedTransTask):
        decode_agent_name = trans_task.decode_agent_name
        if decode_agent_name not in self.remote_agents:
            logger.warning(f"decode_agent_name {decode_agent_name} not exist")
            _remote_agent = trans_task.create_decode_agent_obj()
            self.connect_add_remote_agent(_remote_agent)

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
        return

    def send_write_ready_task_to_prefill_node(self, trans_task: PDChunckedTransTask):
        prefill_agent_name = trans_task.prefill_agent_name
        if prefill_agent_name not in self.remote_agents:
            logger.warning(f"prefill_agent_name {prefill_agent_name} not exist")
            _remote_agent = trans_task.create_prefill_agent_obj()
            self.connect_add_remote_agent(_remote_agent)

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
        return

    def send_error_info_to_prefill_node(self, trans_task: PDChunckedTransTask):
        # decode node 主动发送错误信息给 prefill node, 但是只有到达一定阶段的任务才有对端的信息
        # 才能发送
        if trans_task.prefill_agent_name is None:
            return

        try:
            prefill_agent_name = trans_task.prefill_agent_name
            if prefill_agent_name not in self.remote_agents:
                logger.warning(f"prefill_agent_name {prefill_agent_name} not exist")
                _remote_agent = trans_task.create_prefill_agent_obj()
                self.connect_add_remote_agent(_remote_agent)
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
            self.remove_remote_agent(peer_name=prefill_agent_name)
        return

    def send_error_info_to_decode_node(self, trans_task: PDChunckedTransTask):
        try:
            decode_agent_name = trans_task.decode_agent_name
            if decode_agent_name not in self.remote_agents:
                logger.warning(f"decode_agent_name {decode_agent_name} not exist")
                _remote_agent = trans_task.create_decode_agent_obj()
                self.connect_add_remote_agent(_remote_agent)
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
            self.remove_remote_agent(peer_name=decode_agent_name)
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
        if decode_agent_name not in self.remote_agents:
            logger.warning(f"decode_agent_name {decode_agent_name} not exist")
            _remote_agent = first.create_decode_agent_obj()
            self.connect_add_remote_agent(_remote_agent)

        src_indices: List[int] = []
        dst_indices: List[int] = []
        for task in trans_tasks:
            assert task.decode_agent_name == decode_agent_name, "batched tasks must target the same decode peer"
            assert task.page_kind == page_kind, "batched tasks must share the same page_kind"
            assert task.src_page_index is not None and task.dst_page_index is not None
            src_indices.append(task.src_page_index)
            dst_indices.append(task.dst_page_index)

        remote_agent: PDAgentMetadata = self.remote_agents[decode_agent_name]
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
            raise RuntimeError(f"make_prepped_xfer failed for batch of {len(trans_tasks)} tasks: {first.to_str()}")

        try:
            self.nixl_agent.transfer(handle)
        except BaseException:
            try:
                self.nixl_agent.release_xfer_handle(handle=handle)
            except BaseException:
                logger.exception("release_xfer_handle cleanup failed after transfer() exception")
            raise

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
        self.nixl_agent.release_xfer_handle(handle=handle)
        return

    def shutdown(self):
        self.nixl_agent.deregister_memory(self.page_reg_desc)
        for handle in self.page_local_xfer_handles.values():
            self.nixl_agent.release_dlist_handle(handle)
        agent_names = list(self.remote_agents.keys())
        for agent_name in agent_names:
            self.remove_remote_agent(agent_name)
        return
