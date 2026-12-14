import enum
import os
import random
import time
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from lightllm.server.httpserver.req_id_generator_server import convert_sub_id_to_group_id

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

DEFAULT_PD_PREFILL_TRANSFER_TIMEOUT_SECS = 66
DEFAULT_PD_DECODE_TRANSFER_TIMEOUT_SECS = 100
DEFAULT_PD_DECODE_TRANSFER_TIMEOUT_MARGIN_SECS = 34
PD_PREFILL_TRANSFER_TIMEOUT_SECS_ENV = "LIGHTLLM_PD_PREFILL_TRANSFER_TIMEOUT_SECS"
PD_DECODE_TRANSFER_TIMEOUT_SECS_ENV = "LIGHTLLM_PD_DECODE_TRANSFER_TIMEOUT_SECS"


def _parse_positive_int_env(env_name: str, default: int) -> int:
    raw = os.getenv(env_name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{env_name} must be a positive integer, got {raw!r}")
    return value


def get_pd_transfer_timeout_secs(is_prefill: bool = False) -> int:
    """Resolve active RDMA transfer timeout in seconds with Decode > Prefill margin.

    Prefill defaults to 66s (`LIGHTLLM_PD_PREFILL_TRANSFER_TIMEOUT_SECS`).
    Decode defaults to `max(100, prefill_timeout + 34)` (`LIGHTLLM_PD_DECODE_TRANSFER_TIMEOUT_SECS`)
    so Prefill times out and cancels in-flight unilateral NIXL RDMA WRITEs before Decode times out.
    """
    prefill_timeout = _parse_positive_int_env(
        PD_PREFILL_TRANSFER_TIMEOUT_SECS_ENV,
        DEFAULT_PD_PREFILL_TRANSFER_TIMEOUT_SECS,
    )
    if is_prefill:
        return prefill_timeout
    default_decode = max(
        DEFAULT_PD_DECODE_TRANSFER_TIMEOUT_SECS,
        prefill_timeout + DEFAULT_PD_DECODE_TRANSFER_TIMEOUT_MARGIN_SECS,
    )
    decode_timeout = _parse_positive_int_env(PD_DECODE_TRANSFER_TIMEOUT_SECS_ENV, default_decode)
    if decode_timeout <= prefill_timeout:
        raise ValueError(
            f"{PD_DECODE_TRANSFER_TIMEOUT_SECS_ENV} ({decode_timeout}s) must exceed "
            f"{PD_PREFILL_TRANSFER_TIMEOUT_SECS_ENV} ({prefill_timeout}s) so Prefill times out before Decode"
        )
    return decode_timeout


# 节点的行为
class NodeRole(enum.Enum):
    P = "prefill"
    D = "decode"
    NORMAL = "normal"
    PD_MASTER = "pd_master"

    def is_D(self):
        return self == NodeRole.D

    def is_P(self):
        return self == NodeRole.P

    def is_normal(self):
        return self == NodeRole.NORMAL

    def is_P_or_NORMAL(self):
        return self.is_P() or self.is_normal()

    def is_P_or_D(self):
        return self.is_P() or self.is_D()


class ObjType(enum.Enum):
    ABORT = 1
    REQ = 2
    TOKEN_PACKS = 3
    PD_UPLOAD_PREFILL_PROMPT_IDS = 4  # prefill 节点上报生成的 prompt ids 信息。
    PD_REQ_DECODE_NODE_INFO = 5  # pd master 节点下发给 prefill 节点的请求对应的 decode 节点信息。
    HEARTBEAT = 6  # P/D 节点向 pd master 上报的心跳。
    PD_UPLOAD_GENERATE_ERROR = 7  # P/D 节点向 pd master 上报本地请求生成异常。
    PD_UPLOAD_SERVER_BUSY = 8  # P/D 节点向 pd master 上报本地服务繁忙。
    PD_UPLOAD_KV_STATUS = 9  # Decode 推理进程经 pd_report 上报 KV 握手信息。
    # 下面三条只用于 PD 分离的 Prefill 先推理模式。PF 是 PREFILL_FIRST 的简写。
    PD_PF_PREFILL_REQ = 10  # PD 分离的 Prefill 先推理模式：Master 让 prefill 先算，不等 decode 端点。
    PD_PF_PREFILL_PROMPT_IDS = 11  # 最后一段被调度时 Prefill 上报 prompt ids。Master 据此把请求下发给 decode 占页，此时仍在计算。
    PD_PF_DECODE_KV_READY = 12  # Decode 的 KV 页已备好，master 把端点交给 prefill，可以开始传输。
    PD_SWITCH_ROLE = 13


@dataclass(frozen=True)
class SwitchRole:
    mode: str
    epoch: int


@dataclass
class PdPfPrefillPromptIdsRef:
    """推理进程发给本机 pd_report 的最后一段通知。

    只带请求槽位。prompt 留在共享内存里，由 pd_report 读出后再交给 Master 下发 decode。
    """

    group_request_id: int
    pd_master_node_id: int
    shm_index: int
    input_len: int

    def __repr__(self) -> str:
        return (
            f"PdPfPrefillPromptIdsRef(group_request_id={self.group_request_id}, "
            f"shm_index={self.shm_index}, input_len={self.input_len})"
        )


@dataclass(eq=False)
class PdPfPrefillPromptIds:
    """PD_PF_PREFILL_PROMPT_IDS 的载荷。PF 是 PREFILL_FIRST，只用于 PD 分离的 Prefill 先推理模式。

    本机 pd_report 根据 pd_master_node_id 选择目标 PD Master。Master 把 prompt 下发给 decode 占页。
    发出时最后一段仍在计算。首 token 走 token 流，并在最后一块传输 done 上带给 decode。页号留在 prefill 进程里。
    """

    group_request_id: int
    pd_master_node_id: int
    prompt_ids: np.ndarray

    def __repr__(self) -> str:
        return f"PdPfPrefillPromptIds(group_request_id={self.group_request_id}, prompt_len={len(self.prompt_ids)})"


@dataclass
class _PD_Client_RunStatus:
    total_token_usage_rate: float = 0.0  # pd 节点上的 token 使用率


@dataclass
class PD_Client_Obj:
    node_id: int
    client_ip_port: str
    mode: str  # 只能是 prefill 或者 decode 节点
    start_args: object  # 节点的启动参数信息，用于做匹配性的校验，防止运行过程中出现问题。
    run_status: _PD_Client_RunStatus = field(default_factory=_PD_Client_RunStatus)
    # cache-aware 选点用：当前派发到该节点且尚未产出首 token 的 prompt 字符数。
    dispatched_prompt_chars: int = 0
    # 当前派发到该节点且尚未产出首 token 的请求数。
    dispatched_req_num: int = 0
    # length-tiered 选点用：当前派发到该节点且尚未产出首 token 的长请求数。
    dispatched_long_req_num: int = 0

    dp_index: Optional[int] = None
    # connection_id -> 该 httpserver worker 到本 Master 的存活 websocket。断开后从这里 pop 掉。
    sub_connections: Dict[Optional[str], object] = field(default_factory=dict)
    # connection_id -> 该存活 websocket 注册时上报的 start_args，用于滚动升级时按连接校验能力。
    sub_connection_start_args: Dict[Optional[str], dict] = field(default_factory=dict)

    def all_connections_support(self, flag_name: str) -> bool:
        if self.sub_connection_start_args:
            return all(bool(args.get(flag_name, False)) for args in self.sub_connection_start_args.values())
        return bool((self.start_args or {}).get(flag_name, False))

    def websocket_supports(self, websocket, flag_name: str) -> bool:
        if self.sub_connection_start_args:
            for conn_id, current in self.sub_connections.items():
                if current is websocket:
                    return bool(self.sub_connection_start_args.get(conn_id, {}).get(flag_name, False))
            return False
        return bool((self.start_args or {}).get(flag_name, False))

    @staticmethod
    def make_connection_key(client_ip_port: str, dp_index: Optional[int]) -> str:
        return f"{client_ip_port}/dp{dp_index}"

    @property
    def connection_key(self) -> str:
        return self.make_connection_key(self.client_ip_port, self.dp_index)

    def __post_init__(self):
        if self.mode not in ["prefill", "decode"]:
            error_info = f"""mode must in ["prefill", "decode"], but get {self.mode}"""
            logger.error(error_info)
            raise ValueError(error_info)
        return

    def to_llm_url(self):
        return f"http://{self.client_ip_port}/pd_generate_stream"

    def pick_websocket(self):
        """从 sub_connections 里随机选一条。字典里的连接都是存活的。"""
        if not self.sub_connections:
            return None
        return random.choice(list(self.sub_connections.values()))


@dataclass
class PD_Master_Obj:
    node_id: int
    host_ip_port: str

    def to_log_str(self):
        return f"PD_MASTER host_ip_port: {self.host_ip_port} node_id: {self.node_id}"


def format_pd_regist_summary(regist_json: object) -> str:
    """Return a concise single-line summary of PD registration payload without dumping full start_args."""
    if not isinstance(regist_json, dict):
        return str(regist_json)
    parts = [
        f"mode={regist_json.get('mode')}",
        f"client={regist_json.get('client_ip_port')}",
        f"node_id={regist_json.get('node_id')}",
    ]
    dp_index = regist_json.get("dp_index")
    if dp_index is not None:
        parts.append(f"dp_index={dp_index}")
    conn_id = regist_json.get("connection_id")
    if conn_id is not None:
        parts.append(f"conn={str(conn_id)[:8]}")
    start_args = regist_json.get("start_args")
    if isinstance(start_args, dict):
        topo = []
        for key in ("tp", "dp", "nnodes", "node_rank"):
            if key in start_args:
                topo.append(f"{key}={start_args[key]}")
        if topo:
            parts.extend(topo)
    return " ".join(parts)


####### 下边是 pd kv 传输使用的对象 ########


@dataclass
class PDUpKVStatus:
    group_request_id: int
    pd_master_node_id: int
    pd_kv_trans_params: bytes  # pd kv 传输建立连接所使用的元数据对象

    def __post_init__(self):

        if not isinstance(self.group_request_id, int):
            error_info = "group_request_id only can be int"
            logger.error(error_info)
            raise ValueError(error_info)

        if not isinstance(self.pd_master_node_id, int):
            error_info = "pd_master_node_id only can be int"
            logger.error(error_info)
            raise ValueError(error_info)
        return

    def __str__(self):
        req_id = self.group_request_id
        pd_m_id = self.pd_master_node_id
        return (
            f"group_request_id: {req_id} pd_master_node_id: {pd_m_id} "
            f"pd_kv_trans_params_len: {len(self.pd_kv_trans_params)}"
        )


@dataclass
class PDDecodeNodeInfo:
    decode_node_id: int
    pd_master_node_id: int

    agent_name: str
    agent_metadata: bytes
    num_pages: int
    page_reg_desc: bytes

    request_id: int
    ready_kv_len: int  # decode 节点上已经准备好的kv长度


@dataclass
class PDAgentMetadata:
    agent_name: str
    agent_metadata: bytes
    num_pages: int
    page_reg_desc: Optional[bytes] = None
    page_xfer_handles: Optional[Dict[str, int]] = None
    inflight_xfers: int = 0
    stale: bool = False
    native_removed: bool = False


@dataclass(eq=False)
class PDChunckedTransTask:
    request_id: int
    start_kv_index: int
    end_kv_index: int
    time_out_secs: int

    pd_master_node_id: int
    prefill_dp_index: Optional[int]
    decode_dp_index: Optional[int]
    src_device_id: Optional[int]  # 传输设备 id
    dst_device_id: Optional[int]  # 接收设备 id

    mem_indexes: np.ndarray  # 本地任务必填一维 int32 索引，跨节点通知副本用 None 省略索引。

    prefill_agent_name: Optional[str]
    prefill_agent_metadata: Optional[bytes]
    prefill_num_pages: Optional[int]
    prefill_page_reg_desc: Optional[bytes]

    decode_agent_name: Optional[str]
    decode_agent_metadata: Optional[bytes]
    decode_num_pages: Optional[int]
    decode_page_reg_desc: Optional[bytes]

    first_gen_token_id: Optional[int]
    first_gen_token_logprob: Optional[float]

    write_stage: Optional[str] = None

    # transfer params
    src_page_index: Optional[int] = None
    dst_page_index: Optional[int] = None

    # xfer_handle
    xfer_handle: Optional[int] = None

    create_time: float = None
    start_trans_time: float = None  # 用于标记传输开始的时间。同时标记是否正在传输中

    error_info: Optional[str] = None
    transfer_time_out_secs: int = 66
    # Set by Prefill when it guarantees no RDMA WRITE will target dst_page_index (never submitted or handle released).
    peer_write_quiesced: bool = False
    # kv: 通过 mem_indexes 传输 [start_kv_index, end_kv_index) 的 token KV。
    # att_state: 混合注意力模型的请求运行态 buffer（如 linear attention 的 conv/SSM 状态）。
    # start_kv_index == end_kv_index 标记 prefill 状态对应的 token 位置，mem_indexes 为空。
    # tail PD 读写用该位置在固定逻辑窗口与本地 MTP ring 之间转换，不另存长度字段。
    # 通过本地 req_idx 定位运行态 buffer，具体打包和恢复由模型 AttentionStateManager 负责。
    page_kind: str = "kv"
    # Only valid for the local task owner; remote notify copies may carry the sender-local req_idx.
    req_idx: Optional[int] = None

    def __post_init__(self):
        if self.start_kv_index < 0 or self.end_kv_index < self.start_kv_index:
            error_info = "start_kv_index must >=0 and end_kv_index > start_kv_index"
            logger.error(error_info)
            raise ValueError(error_info)
        assert self.mem_indexes.dtype == np.int32
        if self.page_kind == "kv":
            assert self.mem_indexes.shape == (self.end_kv_index - self.start_kv_index,)
        elif self.page_kind == "att_state":
            assert self.start_kv_index == self.end_kv_index
            assert self.mem_indexes.shape == (0,)
        else:
            raise ValueError(f"unknown PD trans page kind {self.page_kind}")
        self.create_time = time.time()
        return

    def time_out(self) -> bool:
        if self.start_trans_time is None:
            if time.time() - self.create_time > self.time_out_secs:
                return True
            return False
        else:
            if time.time() - self.start_trans_time > self.transfer_time_out_secs:
                return True
            else:
                return False

    def waiting_time(self):
        return time.time() - self.create_time

    def transfer_time(self):
        return time.time() - self.start_trans_time

    def copy_for_notify(self) -> "PDChunckedTransTask":
        task = copy.copy(self)
        task.__dict__.pop("shared_time_out_mark", None)
        task.mem_indexes = None
        task.xfer_handle = None
        return task

    def get_key(self) -> str:
        # page_kind 参与 P/D 任务匹配，发送端和接收端必须使用一致的协议取值。
        return f"{self.request_id}_{self.page_kind}_{self.start_kv_index}_{self.end_kv_index}"

    def to_str(self):
        obj: PDChunckedTransTask = copy.copy(self)
        obj.mem_indexes = None
        if obj.decode_agent_metadata is not None:
            obj.decode_agent_metadata = b"xxx"
        if obj.prefill_agent_metadata is not None:
            obj.prefill_agent_metadata = b"xxx"
        if obj.decode_page_reg_desc is not None:
            obj.decode_page_reg_desc = b"xxx"
        if obj.prefill_page_reg_desc is not None:
            obj.prefill_page_reg_desc = b"xxx"
        return obj.__str__()

    def transfer_kv_num(self):
        if self.page_kind != "kv":
            return 0
        return self.end_kv_index - self.start_kv_index

    def need_transfer_page(self):
        # att_state 虽然没有 token 区间，仍需传一页；空 kv 任务仅用于完成通知。
        return self.page_kind != "kv" or self.transfer_kv_num() != 0

    def createRetObj(self) -> "PDChunckedTransTaskRet":
        ret = PDChunckedTransTaskRet(
            request_id=self.request_id,
            start_kv_index=self.start_kv_index,
            end_kv_index=self.end_kv_index,
            has_error=self.error_info is not None,
            error_info=self.error_info,
            first_gen_token_id=self.first_gen_token_id,
            first_gen_token_logprob=self.first_gen_token_logprob,
        )
        return ret

    def create_prefill_agent_obj(self) -> PDAgentMetadata:
        return PDAgentMetadata(
            agent_name=self.prefill_agent_name,
            agent_metadata=self.prefill_agent_metadata,
            num_pages=self.prefill_num_pages,
            page_reg_desc=self.prefill_page_reg_desc,
        )

    def create_decode_agent_obj(self) -> PDAgentMetadata:
        return PDAgentMetadata(
            agent_name=self.decode_agent_name,
            agent_metadata=self.decode_agent_metadata,
            num_pages=self.decode_num_pages,
            page_reg_desc=self.decode_page_reg_desc,
        )


@dataclass
class PDChunckedTransTaskRet:
    request_id: int
    start_kv_index: int
    end_kv_index: int
    has_error: bool
    error_info: str = None
    first_gen_token_id: Optional[int] = None
    first_gen_token_logprob: Optional[float] = None

    def get_key(self) -> str:
        return f"{self.request_id}_{self.start_kv_index}_{self.end_kv_index}"


@dataclass
class PDChunckedTransTaskGroup:
    task_list: List[PDChunckedTransTask] = field(default_factory=list)


@dataclass
class PDAbortReq:
    request_id: int
    device_id: int
