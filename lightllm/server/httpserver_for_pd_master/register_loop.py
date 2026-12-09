import asyncio
import pickle
import websockets
import socket
from lightllm.utils.net_utils import get_hostname_ip, format_host_port
from lightllm.utils.log_utils import init_logger
from lightllm.server.httpserver.pd_loop import _ws_auth_connect_kwargs
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.utils.pd_wire_codec import pd_wire_dumps, resolve_pd_control_auth_token
from lightllm.utils.shm_port_args import get_shm_port_args
from lightllm.utils.websocket_utils import PD_WEBSOCKET_WRITE_LIMIT
from ..pd_io_struct import PD_Master_Obj

logger = init_logger(__name__)


async def register_loop(manager: HttpServerManagerForPDMaster):
    assert manager.args.host not in ["127.0.0.1", "localhost"], "pd mode must specify host ip"

    if manager.args.host in ["0.0.0.0", "::"]:
        manager.host_ip = get_hostname_ip()
    else:
        manager.host_ip = manager.args.host

    ports = get_shm_port_args()
    auth_kwargs = _ws_auth_connect_kwargs(resolve_pd_control_auth_token(manager.args))
    while True:

        try:
            uri = f"ws://{manager.args.config_server_host}:{ports.config_server_port}/pd_master_register"
            async with websockets.connect(
                uri,
                compression=None,
                write_limit=PD_WEBSOCKET_WRITE_LIMIT,
                max_queue=(2048 * 1024, 2048 * 1023),
                **auth_kwargs,
            ) as websocket:

                sock = websocket.transport.get_extra_info("socket")
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                pd_master_obj = PD_Master_Obj(
                    node_id=manager.args.pd_node_id, host_ip_port=format_host_port(manager.host_ip, ports.port)
                )

                await websocket.send(pd_wire_dumps(pd_master_obj))
                logger.info(f"Sent registration pd_master obj: {pd_master_obj}")

                while True:
                    await websocket.send("heartbeat")
                    await asyncio.sleep(60)

        except Exception as e:
            logger.error("connetion to config_server has error")
            logger.exception(str(e))
            await asyncio.sleep(10)
            logger.info("reconnection to config_server")
