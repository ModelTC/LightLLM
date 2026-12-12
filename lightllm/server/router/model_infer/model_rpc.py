import os
import sys
import asyncio
import rpyc
import socket
import uuid
import torch.multiprocessing as mp
import multiprocessing
import threading
import inspect
import setproctitle
from typing import Dict, List, Optional, Sequence, Tuple
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer
from rpyc.utils.factory import unix_connect
from lightllm.server.router.model_infer.mode_backend import (
    ChunkedPrefillBackend,
    RewardModelBackend,
    DPChunkedPrefillBackend,
    DiversehBackend,
    PDChunkedPrefillForPrefillNode,
    PDDPChunkedForPrefillNode,
    PDDecodeNode,
    PDDPForDecodeNode,
)
from lightllm.server.router.model_infer.mode_backend.rl_backend_ops import RlBackendOps
from lightllm.server.router.model_infer.mode_backend.ep_balance_monitor import (
    EPBalanceMonitor,
    should_enable_ep_balance_monitor,
)
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.log_utils import init_logger
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.utils.process_check import start_parent_check_thread
from lightllm.utils.envs_utils import get_unique_server_name, get_model_infer_recursion_limit
from lightllm.utils.torch_memory_saver_utils import MemoryTag
from lightllm.server.io_struct import RlOpReq, RlOpRsp

logger = init_logger(__name__)


def _parse_cpulist(cpulist_str: str) -> List[int]:
    """Parse Linux sysfs cpulist strings like '0-47,96-143' into sorted CPU IDs."""
    cpus: List[int] = []
    for part in cpulist_str.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _extract_physical_cores(socket_cpus: Sequence[int], sys_cpu_root: str = "/sys/devices/system/cpu") -> List[int]:
    """Return primary physical core CPU IDs (excluding HT siblings) for one socket."""
    if not socket_cpus:
        return []
    cpu_set = set(socket_cpus)
    seen_groups = set()
    physical: List[int] = []
    topology_ok = False
    for cpu in sorted(socket_cpus):
        sib_path = os.path.join(sys_cpu_root, f"cpu{cpu}", "topology", "thread_siblings_list")
        try:
            with open(sib_path, "r", encoding="utf-8") as f:
                siblings = [c for c in _parse_cpulist(f.read()) if c in cpu_set]
            topology_ok = True
        except OSError:
            continue
        if not siblings:
            continue
        primary = min(siblings)
        if primary not in seen_groups:
            seen_groups.add(primary)
            physical.append(primary)
    if topology_ok and physical:
        return sorted(physical)
    # Fallback when topology sysfs is unavailable: if the CPU list has two equal-sized
    # contiguous halves (typical Intel HT layout 0-47,96-143), take the lower half.
    sorted_cpus = sorted(socket_cpus)
    n = len(sorted_cpus)
    if n >= 4 and n % 2 == 0:
        first_half = sorted_cpus[: n // 2]
        second_half = sorted_cpus[n // 2 :]
        if second_half[0] > first_half[-1] + 1:
            return first_half
    return sorted_cpus


def detect_two_socket_physical_cores(
    sys_node_root: str = "/sys/devices/system/node",
    sys_cpu_root: str = "/sys/devices/system/cpu",
    allowed_cpus: Optional[Sequence[int]] = None,
) -> Optional[Tuple[List[int], List[int]]]:
    """Detect physical cores for a 2-socket NUMA topology, intersected with allowed CPUs."""
    node0_path = os.path.join(sys_node_root, "node0", "cpulist")
    node1_path = os.path.join(sys_node_root, "node1", "cpulist")
    if not (os.path.exists(node0_path) and os.path.exists(node1_path)):
        return None
    # Only apply 2-socket pinning when node0 and node1 are the two sockets (not >2 NUMA nodes).
    if os.path.exists(os.path.join(sys_node_root, "node2", "cpulist")):
        return None
    try:
        with open(node0_path, "r", encoding="utf-8") as f:
            n0_all = _parse_cpulist(f.read())
        with open(node1_path, "r", encoding="utf-8") as f:
            n1_all = _parse_cpulist(f.read())
    except OSError:
        return None
    if allowed_cpus is None:
        try:
            allowed_set = set(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return None
    else:
        allowed_set = set(allowed_cpus)

    n0_phys = [c for c in _extract_physical_cores(n0_all, sys_cpu_root=sys_cpu_root) if c in allowed_set]
    n1_phys = [c for c in _extract_physical_cores(n1_all, sys_cpu_root=sys_cpu_root) if c in allowed_set]
    if not n0_phys or not n1_phys:
        return None
    return (n0_phys, n1_phys)


def _resolve_socket_id_for_local_gpu(local_index: int, node_world_size: int) -> int:
    """Resolve socket 0 vs 1 for a local GPU index, respecting CUDA_VISIBLE_DEVICES."""
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        parts = [p.strip() for p in visible.split(",") if p.strip()]
        if 0 <= local_index < len(parts) and parts[local_index].isdigit():
            phys_gpu = int(parts[local_index])
            if 0 <= phys_gpu < 8:
                return 0 if phys_gpu < 4 else 1
    world = max(1, int(node_world_size))
    half = max(1, (world + 1) // 2)
    return 0 if local_index < half else 1


def compute_numa_cpu_affinity(
    local_index: int,
    node_world_size: int,
    role: str,
    socket_physical_cores: Tuple[List[int], List[int]],
) -> List[int]:
    """Compute socket-local physical CPU affinity separating model_infer from trans UCX pollers."""
    world = max(1, int(node_world_size))
    half = max(1, (world + 1) // 2)
    socket_id = _resolve_socket_id_for_local_gpu(local_index, world)
    cores = list(socket_physical_cores[socket_id])
    if len(cores) < 8:
        return cores

    devices_per_socket = half if socket_id == 0 else max(1, world - half)
    # Reserve up to 2 dedicated physical cores per trans device at the top of each socket
    # (e.g. 40-47 on NUMA0, 88-95 on NUMA1) so 100%-CPU UCX pollers never share physical
    # cores or SMT siblings with model_infer ranks (0-39 / 48-87).
    trans_core_count = min(max(devices_per_socket * 2, 2), max(1, len(cores) // 4))
    model_cores = cores[:-trans_core_count]
    trans_cores = cores[-trans_core_count:]

    if role == "trans":
        idx_in_socket = local_index if socket_id == 0 else (local_index - half)
        per_dev = max(1, len(trans_cores) // max(1, devices_per_socket))
        start = (idx_in_socket * per_dev) % len(trans_cores)
        end = min(len(trans_cores), start + per_dev)
        chosen = trans_cores[start:end]
        return chosen if chosen else trans_cores
    return model_cores if model_cores else cores


def pin_process_to_numa_socket(
    local_index: int,
    node_world_size: int,
    role: str = "model_infer",
) -> Optional[List[int]]:
    """Pin current process to NUMA-local physical cores when LIGHTLLM_NUMA_PIN=1 (default ON)."""
    if os.getenv("LIGHTLLM_NUMA_PIN", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if node_world_size <= 1:
        return None
    topology = detect_two_socket_physical_cores()
    if topology is None:
        return None
    target_cpus = compute_numa_cpu_affinity(
        local_index=local_index,
        node_world_size=node_world_size,
        role=role,
        socket_physical_cores=topology,
    )
    if not target_cpus:
        return None
    try:
        os.sched_setaffinity(0, set(target_cpus))
    except (AttributeError, OSError) as exc:
        logger.debug("NUMA CPU pinning skipped for role=%s idx=%d: %s", role, local_index, exc)
        return None
    logger.info(
        "NUMA CPU pinned role=%s local_index=%d socket=%d cpus=%d-%d (count=%d)",
        role,
        local_index,
        0 if local_index < max(1, (node_world_size + 1) // 2) else 1,
        target_cpus[0],
        target_cpus[-1],
        len(target_cpus),
    )
    return target_cpus


class ModelRpcServer(rpyc.Service):
    def __init__(self, args, rank: int, rank_in_node: int, node_world_size: int, info_queue: mp.Queue):
        super().__init__()
        self.args: StartArgs = args
        self.node_world_size = node_world_size
        self.info_queue = info_queue

        self.rank = rank
        self.rank_in_node = rank_in_node
        self.backend = None
        self.rl_backend_ops = None
        logger.info(f"Initialized RPC server for rank {self.rank}.")
        return

    def exposed_init_model(self, kvargs):
        # 填充真正的 rank_id 参数
        kvargs = obtain(kvargs)
        kvargs["rank_id"] = self.rank
        self.world_size = kvargs["world_size"]
        use_reward_model = self.args.use_reward_model
        diverse_mode = self.args.diverse_mode

        is_prefill_node = self.args.run_mode == "prefill"
        is_decode_node = self.args.run_mode == "decode"

        if os.getenv("LIGHTLLM_PD_SWING") == "1":
            from lightllm.server.router.model_infer.mode_backend.pd.elastic import ElasticDPBackend

            self.backend = ElasticDPBackend(self.info_queue)
        elif is_prefill_node:
            if self.args.dp > 1:
                self.backend = PDDPChunkedForPrefillNode(self.info_queue)
            else:
                self.backend = PDChunkedPrefillForPrefillNode(self.info_queue)

        elif is_decode_node:
            if self.args.dp > 1:
                self.backend = PDDPForDecodeNode(self.info_queue)
            else:
                self.backend = PDDecodeNode(self.info_queue)

        elif self.args.dp > 1:
            self.backend = DPChunkedPrefillBackend()
        elif use_reward_model:
            self.backend = RewardModelBackend()
        elif diverse_mode:
            self.backend = DiversehBackend()
        else:
            self.backend = ChunkedPrefillBackend()

        logger.info(f"use {self.backend.__class__.__name__}")
        self.backend.init_model(kvargs)
        self.rl_backend_ops = RlBackendOps(self.backend) if self.args.enable_rl else None

        if should_enable_ep_balance_monitor(self.args):
            monitor = EPBalanceMonitor(self.backend.model)
            if monitor.enabled:
                self.backend.model.ep_balance_monitor = monitor
        return

    def exposed_get_max_total_token_num(self):
        return self.backend.get_max_total_token_num()

    def exposed_rl_op(self, req: RlOpReq) -> RlOpRsp:
        try:
            req = obtain(req)
            if self.rl_backend_ops is None:
                raise ValueError("RL backend ops is not initialized")
            if not RlBackendOps.supports(req.op_name):
                raise ValueError(f"Unsupported RL op {req.op_name}. Supported ops: {sorted(RlBackendOps.SUPPORTED)}")
            success, ret = self.rl_backend_ops.dispatch(req.op_name, req.op_args)
            return RlOpRsp(success=success, msg=str(ret), op_name=req.op_name, op_result=ret)
        except BaseException as e:
            logger.exception(f"rl op failed: {str(e)}")
            return RlOpRsp(success=False, msg=f"rl op failed: {str(e)}", op_name=req.op_name)


class ModelRpcClient:
    def __init__(self, conn):
        self.conn = conn

        def async_wrap(f):
            f = rpyc.async_(f)

            async def _func(*args, **kwargs):
                try:
                    ans = f(*args, **kwargs)
                except BaseException as e:
                    logger.exception(str(e))
                    os._exit(-1)

                await asyncio.to_thread(ans.wait)
                # raise if exception
                return ans.value

            return _func

        self._init_model = async_wrap(self.conn.root.init_model)
        self._get_max_total_token_num = async_wrap(self.conn.root.get_max_total_token_num)
        self._rl_op = async_wrap(self.conn.root.rl_op)
        return

    async def init_model(self, kvargs):
        ans = self._init_model(kvargs)
        await ans
        return

    async def get_max_total_token_num(self):
        ans = self._get_max_total_token_num()
        return obtain(await ans)

    async def rl_op(self, req: RlOpReq) -> RlOpRsp:
        ans = self._rl_op(req)
        return obtain(await ans)


def _init_env(
    args,
    rank,
    rank_in_node,
    node_world_size,
    info_queue,
    socket_path,
    success_event,
):
    import lightllm.utils.rpyc_fix_utils as _

    # spawn 不继承父进程的递归上限；在启动推理线程前为每个 rank 显式设置。
    sys.setrecursionlimit(get_model_infer_recursion_limit())
    logger.info(f"Model inference rank {rank} Python recursion limit: {sys.getrecursionlimit()}")

    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::model_infer:RANK{rank}")
    start_parent_check_thread()
    pin_process_to_numa_socket(local_index=rank_in_node, node_world_size=node_world_size, role="model_infer")

    model_rpc_server = ModelRpcServer(args, rank, rank_in_node, node_world_size, info_queue)
    # Start rpyc server with Unix socket
    t = ThreadedServer(model_rpc_server, socket_path=socket_path, protocol_config={"allow_pickle": True})

    success_event.set()
    t.start()
    return


async def start_model_process(
    args,
    rank,
    rank_in_node,
    node_world_size,
    info_queue: mp.Queue,
):
    import lightllm.utils.rpyc_fix_utils as _

    socket_path = _generate_unix_socket_path()
    if os.path.exists(socket_path):
        os.remove(socket_path)

    success_event = mp.Event()
    proc = mp.Process(
        target=_init_env,
        args=(
            args,
            rank,
            rank_in_node,
            node_world_size,
            info_queue,
            socket_path,
            success_event,
        ),
    )
    # 若开启 --enable_torch_memory_saver：必须在 configure_subprocess() 内
    # 调用 proc.start()，以便子进程继承/完成 torch_memory_saver 的初始化钩子；
    # 后续 Infer 才能对 KV / weight / cudagraph 等显存做 pause/resume。
    # 未开启时 Wrapper 为空实现，with 块无额外开销。
    from lightllm.utils.torch_memory_saver_utils import TorchMemorySaverWrapper

    torch_memory_saver = TorchMemorySaverWrapper(args.enable_torch_memory_saver)
    with torch_memory_saver.configure_subprocess():
        proc.start()

    # Use asyncio.to_thread to make the blocking wait non-blocking
    await asyncio.to_thread(success_event.wait, timeout=40)
    assert proc.is_alive()

    from lightllm.utils.retry_utils import retry

    conn = retry(max_attempts=20, wait_time=2)(unix_connect)(socket_path, config={"allow_pickle": True})

    return ModelRpcClient(conn=conn)


def _generate_unix_socket_path() -> str:
    """Generate a random Unix socket path"""
    unique_id = uuid.uuid4().hex[:8]
    return f"/tmp/lightllm_model_infer_{unique_id}.sock"
