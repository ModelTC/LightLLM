import enum
import random
import pickle
from functools import lru_cache
import time
import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np

from lightllm.server.httpserver.req_id_generator_server import convert_sub_id_to_group_id

from lightllm.utils.log_utils import init_logger

if TYPE_CHECKING:
    from lightllm.server.core.objs import SamplingParams
    from lightllm.server.multimodal_params import MultimodalParams

logger = init_logger(__name__)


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


@dataclass(frozen=True, eq=False)
class PDTextPrompt:
    """Initial text and reusable tokens owned by the PD Master."""

    text: str
    packed_ids: bytes
    tokenizer_signature: str

    @staticmethod
    def signature_for(tokenizer) -> str | None:
        # Older workers advertise only the tokenizer digest or use an incompatible array format.
        digest = getattr(tokenizer, "pd_text_tokenizer_signature", None)
        return "uint24-v1:" + digest if digest else None

    @staticmethod
    def prepare(
        tokenizer, prompt: str, add_special_tokens: bool, max_message_size: int, max_req_total_len: int
    ) -> tuple[int, bytes | None]:
        token_ids = tokenizer.encode_pd_text_ids(prompt, add_special_tokens=add_special_tokens)
        count = len(token_ids)
        # A zero limit requests only the length, including during rolling upgrades.
        # Leave length errors and output-length repair to the existing admission check.
        if not max_message_size or not 0 < count < max_req_total_len:
            return count, None
        packed_size = 3 * count
        # Reject dense ASCII before checking the envelope or allocating encoded text.
        if packed_size > len(prompt) and prompt.isascii():
            return count, None
        if not PDTextPrompt.fits_handshake(prompt, packed_size, max_message_size):
            return count, None
        # The existing text is pickled as UTF-8. Never grow a message on a slow link.
        if packed_size > len(prompt) and packed_size > len(prompt.encode("utf-8")):
            return count, None
        if not tokenizer.can_reuse_pd_text_ids(token_ids):
            return count, None
        return count, PDTextPrompt.pack(token_ids)

    @staticmethod
    @lru_cache(maxsize=1)
    def _empty_request_size() -> int:
        # Measure the fixed sampling structure once. Its size depends on the server configuration.
        from lightllm.server.core.objs import SamplingParams
        from lightllm.server.multimodal_params import MultimodalParams

        return len(pickle.dumps((ObjType.REQ, (b"", SamplingParams(), MultimodalParams()))))

    @staticmethod
    def fits_handshake(text: str, packed_size: int, limit: int, request_size: int | None = None) -> bool:
        # Keep the original local rejection near the limit. The compact REQ must not
        # admit a text request that used to be too large, then break the shared
        # connection when Prefill returns int64 IDs. Reserve the whole compact
        # request for framing and metadata, and fall back to the exact text check.
        if request_size is None:
            request_size = packed_size + PDTextPrompt._empty_request_size()
        raw_text_bound = len(text) if text.isascii() else 4 * len(text)
        reply_ids_size = (packed_size // 3) * 8
        return request_size + max(raw_text_bound, reply_ids_size) <= limit

    def serialize_prefill_request(
        self,
        capability: Optional["PDPrefillTextCapability"],
        max_message_size: int,
        sampling_params: "SamplingParams",
        multimodal_params: "MultimodalParams",
    ) -> bytes:
        # Recheck the actual connection after tokenization, including on a busy retry.
        if capability is not None and capability.tokenizer_signature == self.tokenizer_signature:
            limit = min(capability.max_message_size, max_message_size)
            packed_size = len(self.packed_ids)
            if self.fits_handshake(self.text, packed_size, limit):
                payload = pickle.dumps((ObjType.REQ, (self.packed_ids, sampling_params, multimodal_params)))
                if self.fits_handshake(self.text, packed_size, limit, len(payload)):
                    return payload
                del payload
        return pickle.dumps((ObjType.REQ, (self.text, sampling_params, multimodal_params)))

    @staticmethod
    def pack(token_ids: np.ndarray) -> bytes | None:
        # uint24 on the wire: the little-endian low words followed by the high bytes.
        # Never narrow an out-of-range ID. The Prefill worker still validates its vocabulary.
        if not token_ids.size or token_ids.min() < 0 or token_ids.max() >= 1 << 24:
            return None
        return token_ids.astype("<u2").tobytes() + (token_ids >> 16).astype("u1").tobytes()

    @staticmethod
    def unpack(payload: bytes) -> np.ndarray:
        count, remainder = divmod(len(payload), 3)
        if not count or remainder:
            raise ValueError("Invalid packed PD text prompt size")
        ids = np.frombuffer(payload, dtype="u1", offset=2 * count).astype(np.int64)
        ids <<= 16
        ids += np.frombuffer(payload, dtype="<u2", count=count)
        return ids


@dataclass(frozen=True)
class PDPrefillTextCapability:
    tokenizer_signature: str
    max_message_size: int

    @classmethod
    def from_registration(cls, start_args: dict) -> Optional["PDPrefillTextCapability"]:
        # Detailed Prefill logging includes the original text, not just IDs.
        # In multi-node pure TP, rank 0 forwards the original prompt to every peer.
        # Expanding packed IDs to int64 before that hop could increase network traffic.
        if start_args.get("detail_log") or (start_args.get("dp", 1) == 1 and start_args.get("nnodes", 1) != 1):
            return None
        value = start_args.get("pd_text_prompt")
        if isinstance(value, dict):
            signature = value.get("tokenizer_signature")
            limit = value.get("max_message_size")
            if isinstance(signature, str) and signature and type(limit) is int and limit > 0:
                return cls(signature, limit)
        return None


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

    dp_index: Optional[int] = None
    # connection_id -> 该 httpserver worker 到本 Master 的存活 websocket。断开后从这里 pop 掉。
    sub_connections: Dict[Optional[str], object] = field(default_factory=dict)
    text_prompt_capabilities: Dict[Optional[str], PDPrefillTextCapability] = field(default_factory=dict)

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

    def get_text_prompt_capability(self, websocket) -> Optional[PDPrefillTextCapability]:
        for connection_id, connection in self.sub_connections.items():
            if connection is websocket:
                return self.text_prompt_capabilities.get(connection_id)
        return None


@dataclass
class PD_Master_Obj:
    node_id: int
    host_ip_port: str

    def to_log_str(self):
        return f"PD_MASTER host_ip_port: {self.host_ip_port} node_id: {self.node_id}"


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
