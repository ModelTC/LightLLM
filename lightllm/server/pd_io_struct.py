import asyncio
import enum
import time
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
from numpy import ndarray
from lightllm.server.httpserver.req_id_generator_server import convert_sub_id_to_group_id
from fastapi import WebSocket

from lightllm.utils.log_utils import init_logger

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


class PDDecodeAllocationPolicy(enum.IntEnum):
    EARLY = 0
    PREFILL_COMPLETE = 1
    LAST_CHUNK = 2


class ObjType(enum.Enum):
    ABORT = 1
    REQ = 2
    TOKEN_PACKS = 3
    PD_UPLOAD_PREFILL_PROMPT_IDS = 4  # prefill 节点上报生成的 prompt ids 信息。
    PD_REQ_DECODE_NODE_INFO = 5  # pd master 节点下发给 prefill 节点的请求对应的 decode 节点信息。
    HEARTBEAT = 6  # P/D 节点向 pd master 上报的心跳。
    TOKEN_PACKS_COMPACT = 7  # 不含 logprobs 等可选字段的紧凑 token 包。
    PD_UPLOAD_GENERATE_ERROR = 8  # P/D 节点向 pd master 上报本地请求生成异常。
    PD_UPLOAD_SERVER_BUSY = 9  # P/D 节点向 pd master 上报本地服务繁忙。

    PD_BIND_DECODE_NODE_INFO = 10


PD_COMPACT_TOKEN_INFO_LEN = 12
PDCompactTokenInfo = Tuple[
    int,  # sub request id
    str,  # decoded text
    int,  # count_output_tokens
    int,  # prompt_tokens
    int,  # prompt_cache_len
    int,  # mtp_accepted_token_num
    int,  # mtp_verify_token_num
    int,  # mtp_verify_step_num
    int,  # finish status
    Optional[str],  # node_mode, first token only
    Optional[Tuple[int, int, int]],  # input text/audio/image tokens, first token only
    Optional[int],  # token id
]
_PD_COMPACT_METADATA_KEYS = frozenset(
    {
        "count_output_tokens",
        "id",
        "prompt_tokens",
        "prompt_cache_len",
        "mtp_accepted_token_num",
        "mtp_verify_token_num",
        "mtp_verify_step_num",
        "node_mode",
        "input_usage",
    }
)
_PD_INPUT_USAGE_KEYS = frozenset({"input_text_tokens", "input_audio_tokens", "input_image_tokens"})


def build_pd_compact_token_info(sub_req_id, text, metadata, finish_status) -> Optional[PDCompactTokenInfo]:
    """Build the lossless compact form, or return None for optional metadata."""
    if not metadata.keys() <= _PD_COMPACT_METADATA_KEYS:
        return None

    input_usage = metadata.get("input_usage")
    compact_input_usage = None
    if input_usage is not None:
        if input_usage.keys() != _PD_INPUT_USAGE_KEYS:
            return None
        compact_input_usage = (
            input_usage["input_text_tokens"],
            input_usage["input_audio_tokens"],
            input_usage["input_image_tokens"],
        )

    return (
        sub_req_id,
        text,
        metadata["count_output_tokens"],
        metadata["prompt_tokens"],
        metadata["prompt_cache_len"],
        metadata["mtp_accepted_token_num"],
        metadata["mtp_verify_token_num"],
        metadata["mtp_verify_step_num"],
        finish_status.status,
        metadata.get("node_mode"),
        compact_input_usage,
        metadata.get("id"),
    )


def unpack_pd_compact_token_info(token_info: PDCompactTokenInfo):
    (
        sub_req_id,
        text,
        count_output_tokens,
        prompt_tokens,
        prompt_cache_len,
        mtp_accepted_token_num,
        mtp_verify_token_num,
        mtp_verify_step_num,
        finish_status,
        node_mode,
        input_usage,
        token_id,
    ) = token_info
    metadata = {
        "id": token_id,
        "count_output_tokens": count_output_tokens,
        "prompt_tokens": prompt_tokens,
        "prompt_cache_len": prompt_cache_len,
        "mtp_accepted_token_num": mtp_accepted_token_num,
        "mtp_verify_token_num": mtp_verify_token_num,
        "mtp_verify_step_num": mtp_verify_step_num,
    }
    if node_mode is not None:
        metadata["node_mode"] = node_mode
    if input_usage is not None:
        metadata["input_usage"] = {
            "input_text_tokens": input_usage[0],
            "input_audio_tokens": input_usage[1],
            "input_image_tokens": input_usage[2],
        }
    return sub_req_id, text, metadata, finish_status


class PDTransferStatus:
    """Node-local transfer capacity, one writer per local CUDA device.

    Only quarantined pages count here. Ordinary in-flight transfers retain the
    existing queueing behavior. HTTP workers read this without touching CUDA.
    """

    def __init__(self, args):
        import numpy as np
        from lightllm.server.router.dynamic_prompt.shared_arr import SharedArray

        self.page_capacity = args.pd_kv_page_num
        self.quarantined_pages = SharedArray("pd_transfer_quarantined_pages", (args.tp // args.nnodes,), dtype=np.int64)

    def set_quarantined_pages(self, device_id, count):
        self.quarantined_pages.arr[device_id] = count

    def is_available(self):
        return bool((self.quarantined_pages.arr < self.page_capacity).all())


@dataclass
class _PD_Client_RunStatus:
    total_token_usage_rate: float = 0.0  # pd 节点上的 token 使用率
    transfer_available: bool = True


@dataclass
class PD_Client_Obj:
    node_id: int
    client_ip_port: str
    mode: str  # 只能是 prefill 或者 decode 节点
    start_args: object  # 节点的启动参数信息，用于做匹配性的校验，防止运行过程中出现问题。
    websocket: WebSocket = None  # 用于通信的 websocket 连接对象
    run_status: _PD_Client_RunStatus = field(default_factory=_PD_Client_RunStatus)
    # cache-aware 选点用：当前派发到该节点且尚未产出首 token 的 prompt 字符数。
    dispatched_prompt_chars: int = 0
    # 当前派发到该节点且尚未产出首 token 的请求数。
    dispatched_req_num: int = 0
    _send_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)
    _send_task: Optional[asyncio.Task] = field(default=None, init=False, repr=False, compare=False)

    dp_index: Optional[int] = None
    connection_id: Optional[str] = None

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

    async def send_control_message(self, payload: bytes) -> None:
        # A disconnected client may still have an old send holding the lock. Do not
        # let cleanup messages wait for that send before noticing the invalidation.
        if self.websocket is None:
            raise ConnectionError(f"PD control connection unavailable: {self.client_ip_port}")

        # Waiting requests remain cancellable BEFORE they advance the compression dictionary.
        await self._send_lock.acquire()
        try:
            if self.websocket is None:
                raise ConnectionError(f"PD control connection unavailable: {self.client_ip_port}")
            send_task = asyncio.create_task(self.websocket.send_bytes(payload))
            self._send_task = send_task
        except BaseException:
            self._send_lock.release()
            raise

        def finish_send(task: asyncio.Task):
            self._send_task = None
            try:
                task.result()
            except BaseException:
                self.websocket = None
                logger.exception("PD control send failed: peer=%s", self.client_ip_port)
            finally:
                self._send_lock.release()

        # The connection owns the task AND the lock until the complete frame is sent.
        # Hypercorn compresses before awaiting its TCP send lock. Cancelling that wait
        # drops the frame but leaves the deflate dictionary advanced for later messages.
        send_task.add_done_callback(finish_send)
        try:
            await asyncio.shield(send_task)
        except asyncio.CancelledError:
            logger.warning(
                "PD control send caller cancelled; connection-owned send continues: " "peer=%s",
                self.client_ip_port,
            )
            raise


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
class PDAllocationReady:
    # Master generates a fresh group_request_id for each attempt and continuation.
    group_request_id: int
    pd_master_node_id: int
    expires_at: float  # P-local monotonic deadline; never compared on the master.
    # Optional LAST_CHUNK accounting. Older masters ignore this pickle field.
    # Cached tokens, total prompt tokens, image tokens, audio tokens.
    first_token_usage: Optional[Tuple[int, int, int, int]] = None


@dataclass
class PDAgentMetadata:
    agent_name: str
    agent_metadata: bytes
    num_pages: int
    page_reg_desc: Optional[bytes] = None
    page_xfer_handles: Optional[Dict[int, int]] = None


@dataclass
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

    mem_indexes: Union[List[int], ndarray]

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
    # D 分配 staging page 时生成，停止确认必须匹配这次分配。
    write_id: Optional[str] = None
    # P 本地提交状态；submitting 覆盖 native transfer 调用尚未返回的窗口。
    write_submitting: bool = False
    write_submitted: bool = False
    write_quiesced: bool = False
    write_uncertain: bool = False

    # transfer params
    src_page_index: Optional[int] = None
    dst_page_index: Optional[int] = None
    # Valid packed bytes; None retains full-page transfers for other models.
    transfer_nbytes: Optional[int] = None

    # xfer_handle
    xfer_handle: Optional[int] = None

    create_time: float = None
    start_trans_time: float = None  # 用于标记传输开始的时间。同时标记是否正在传输中

    error_info: Optional[str] = None
    transfer_time_out_secs: int = 66
    # kv: 通过 mem_indexes 传输 [start_kv_index, end_kv_index) 的 token KV。
    # att_state: 混合注意力模型的请求运行态 buffer（如 linear attention 的 conv/SSM 状态）。
    # start_kv_index == end_kv_index 标记状态对应的 token 位置，mem_indexes 为空。
    # 通过本地 req_idx 定位运行态 buffer，具体打包和恢复由模型 mem_manager 负责。
    page_kind: str = "kv"
    # Only valid for the local task owner; remote notify copies may carry the sender-local req_idx.
    req_idx: Optional[int] = None
    # Local checkpoint destination/source; never adopt the peer's buffer index.
    checkpoint_buffer_id: Optional[int] = None
    checkpoint_page_kind: Optional[str] = None
    checkpoint_len: int = 0

    def __post_init__(self):
        if self.start_kv_index < 0 or self.end_kv_index < self.start_kv_index:
            error_info = "start_kv_index must >=0 and end_kv_index > start_kv_index"
            logger.error(error_info)
            raise ValueError(error_info)
        if self.page_kind == "kv":
            assert len(self.mem_indexes) == (self.end_kv_index - self.start_kv_index)
        elif self.page_kind == "att_state":
            assert self.start_kv_index == self.end_kv_index
            assert len(self.mem_indexes) == 0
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
            page_kind=self.page_kind,
            checkpoint_len=self.checkpoint_len,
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
    page_kind: str = "kv"
    checkpoint_len: int = 0

    def get_key(self) -> str:
        return f"{self.request_id}_{self.page_kind}_{self.start_kv_index}_{self.end_kv_index}"


@dataclass
class PDChunckedTransTaskGroup:
    task_list: List[PDChunckedTransTask] = field(default_factory=list)


@dataclass
class PDAbortReq:
    request_id: int
    device_id: int
