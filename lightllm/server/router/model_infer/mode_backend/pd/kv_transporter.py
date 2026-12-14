from torch import Tensor

from lightllm.server.core.objs import StartArgs
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_hostname_ip

logger = init_logger(__name__)

_NCCL_CONTROL_PORT_MIN = 30000
_NCCL_CONTROL_PORT_MAX = 40000


def create_kv_transporter(
    args: StartArgs,
    node_id: int,
    tp_idx: int,
    kv_move_buffer: Tensor,
    pd_page_kind_payload_bytes: dict[str, int],
):
    backend = args.pd_trans_mode
    if backend == "nixl":
        from .nixl_kv_transporter import NixlKVTransporter

        host_ip = args.host if args.host and args.host not in ("0.0.0.0", "::") else get_hostname_ip()
        return NixlKVTransporter(
            node_id=node_id,
            tp_idx=tp_idx,
            kv_move_buffer=kv_move_buffer,
            pd_page_kind_payload_bytes=pd_page_kind_payload_bytes,
            host_ip=host_ip,
        )

    if backend == "nccl":
        from .nccl_kv_transporter import NcclKVTransporter

        logger.info("Use NCCL as pd KV transporter backend")
        port_min = _NCCL_CONTROL_PORT_MIN + tp_idx * 100
        port_max = min(_NCCL_CONTROL_PORT_MAX, port_min + 99)
        if port_min > _NCCL_CONTROL_PORT_MAX:
            port_min = _NCCL_CONTROL_PORT_MIN
            port_max = _NCCL_CONTROL_PORT_MAX
        return NcclKVTransporter(
            node_id=node_id,
            tp_idx=tp_idx,
            kv_move_buffer=kv_move_buffer,
            host_ip=get_hostname_ip() or args.host,
            control_port_min=port_min,
            control_port_max=port_max,
            pd_page_kind_payload_bytes=pd_page_kind_payload_bytes,
        )

    raise ValueError(f"unsupported pd_trans_mode={backend}")
