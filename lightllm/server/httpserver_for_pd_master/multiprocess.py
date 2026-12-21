"""Launch independent PD masters behind a streaming HTTP reverse proxy.

P/D nodes discover and connect to every worker directly. HAProxy only handles
public HTTP requests; generated tokens never cross a Python proxy process.
"""

from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import tempfile

import psutil

from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.envs_utils import (
    get_env_start_args,
    get_unique_server_name,
)
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import format_host_port
from lightllm.utils.shm_port_args import ShmPortArgs, get_shm_port_args
from lightllm.utils.start_utils import process_manager

logger = init_logger(__name__)

MAX_PROXY_THREADS = 64


def validate_multiprocess_pd_master_args(args: StartArgs) -> str:
    """Validate prerequisites before allocating SHM or launching subprocesses."""
    if args.config_server_host is not None or args.config_server_port is not None:
        raise ValueError("Multiprocess PD master does not yet support --config_server_host/--config_server_port")
    if args.port is None or not 1 <= args.port <= 65535:
        raise ValueError("PD master public port must be between 1 and 65535")

    try:
        from ray_haproxy import get_haproxy_binary

        return get_haproxy_binary()
    except ImportError as exc:
        raise RuntimeError(
            "Multiprocess PD master requires the native HAProxy wheel. "
            "Install requirements.txt or run pip install ray-haproxy==2.8.25."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Cannot locate the packaged HAProxy executable: {exc}") from exc


def start_multiprocess_pd_master(
    args: StartArgs,
    ports: ShmPortArgs,
    haproxy_binary: str,
) -> None:
    with ExitStack() as resources:
        resources.callback(ports.close)
        runtime_dir = resources.enter_context(
            tempfile.TemporaryDirectory(prefix=f"lightllm-pd-master-{get_unique_server_name()}-")
        )
        # 启动中途失败时也通过统一进程管理器清理已经注册的子进程。
        resources.callback(process_manager.terminate_all_processes)
        # PD Master 由专用线程池控制请求级分词并发；默认关闭 tokenizers 的 rayon 线程池，
        # 避免每个 worker 进程按宿主机核数拉起大量多余 OS 线程；保留外部显式配置入口（建议配合 RAYON_NUM_THREADS 限流）。
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        worker_ports = ports.pd_master_multi_ports
        _start_backends(len(worker_ports))

        server_state_path = Path(runtime_dir) / "haproxy-health.state"
        server_state_path.write_text(_build_initial_health_state(worker_ports), encoding="utf-8")
        config_path = Path(runtime_dir) / "haproxy.cfg"
        config_path.write_text(_build_haproxy_config(args, worker_ports, server_state_path), encoding="utf-8")
        logger.info("PD master HAProxy configuration file %s", config_path)
        subprocess.run([haproxy_binary, "-c", "-f", str(config_path)], check=True, timeout=10)
        # -db 使 HAProxy 保持前台运行，便于统一进程管理器直接监督。
        proxy_process = subprocess.Popen(
            [haproxy_binary, "-db", "-f", str(config_path)],
            start_new_session=True,
        )
        managed_proxy = psutil.Process(proxy_process.pid)
        process_manager.processes.append(managed_proxy)
        process_manager.process_names[managed_proxy] = "pd_master_haproxy"
        # launcher 收到 SIGTERM/SIGHUP 后，先让 HAProxy 停止接收新连接并等待
        # 已建立的 SSE 请求结束。HAProxy 退出后，统一进程管理器再清理后端 worker。
        process_manager.setup_signal_handlers(proxy_process, graceful_shutdown_signal=signal.SIGUSR1)
        if args.health_monitor:
            from lightllm.server.health_monitor.manager import start_health_check_process

            process_manager.start_submodule_processes(
                start_funcs=[start_health_check_process],
                start_args=[(args,)],
            )
        process_manager.supervise_processes(proxy_process)


def _build_haproxy_config(args: StartArgs, worker_ports: list[int], server_state_path: Path) -> str:
    """生成 PD master 多 worker 的 HAProxy 配置。"""
    worker_servers = [
        f"    server worker_{worker_index} {format_host_port(args.host, worker_port)}"
        for worker_index, worker_port in enumerate(worker_ports)
    ]
    worker_count = len(worker_ports)
    listen_address = format_host_port(args.host, args.port)
    proxy_threads = min(args.httpserver_workers, MAX_PROXY_THREADS)
    keep_alive_timeout_s = 10
    # 默认保持 10s 兼容现有行为；允许调高以高于客户端连接池空闲超时，避免代理先发 FIN/RST 竞态。
    for env_name in (
        "LIGHTLLM_PD_MASTER_HAPROXY_KEEP_ALIVE_TIMEOUT",
        "LIGHTLLM_PD_MASTER_HTTP_KEEP_ALIVE_TIMEOUT",
    ):
        raw = os.getenv(env_name)
        if raw is None or raw.strip() == "":
            continue
        val = int(raw.strip())
        if val < 1:
            raise ValueError(f"{env_name} must be >= 1, got {raw!r}")
        keep_alive_timeout_s = val
        break

    # 进程级配置和所有 HTTP frontend/backend 共用的连接策略。
    config = [
        "global",
        "    log stdout format raw local0",
        f"    server-state-file {server_state_path}",
        # 让 HAProxy 根据进程的 FD 硬上限自动计算 maxconn，同时限制其最多使用的 FD 数量。
        "    fd-hard-limit 131072",
        f"    nbthread {proxy_threads}",
        "",
        "defaults",
        "    mode http",
        "    log global",
        "    option httplog",
        "    option http-server-close",
        "    option abortonclose",
        "    option forwardfor",
        "    no option http-buffer-request",
        "    retries 0",
        "    retry-on none",
        "    timeout connect 10s",
        "    timeout client 3600s",
        "    timeout server 3600s",
        "    timeout http-request 3600s",
        f"    timeout http-keep-alive {keep_alive_timeout_s}s",
        "",
        # 对外入口：拒绝内部 P/D 通道，健康接口进入聚合 backend。
        "frontend pd_master_public",
        f"    bind {listen_address}",
        "    acl private_pd_channel path -i /pd_register /pd_report",
        "    http-request return status 426 if private_pd_channel",
        "    http-request set-header X-Forwarded-Proto http",
        "    use_backend pd_master_liveness if { path /liveness } { method GET POST }",
        "    use_backend pd_master_readiness if { path /readiness } { method GET POST }",
        "    use_backend pd_master_health if { path /health } { method GET HEAD }",
        "    use_backend pd_master_health if { path /healthz } { method GET }",
        "    default_backend pd_master_workers",
        "",
        # 普通请求继续使用全部 worker，不受健康聚合 backend 状态影响。
        "backend pd_master_workers",
        "    balance leastconn",
        *worker_servers,
    ]

    # 每类健康接口使用独立 backend。nbsrv 只有在全部 worker 正常时才满足条件。
    for name, interval, timeout, success_body, failure_body in (
        ("liveness", "6s", "6s", {"status": "ok"}, {"status": "not alive"}),
        ("readiness", "6s", "6s", {"status": "ok"}, {"status": "not ready"}),
        ("health", "16s", "30s", {"message": "Ok"}, {"message": "Error"}),
    ):
        backend_name = f"pd_master_{name}"
        success_json = json.dumps(success_body, separators=(",", ":"))
        failure_json = json.dumps(failure_body, separators=(",", ":"))
        config.extend(
            [
                "",
                f"backend {backend_name}",
                # 首次探测成功前保持 DOWN，避免 HAProxy 启动窗口误报健康。
                "    load-server-state-from-file global",
                f"    option httpchk GET /{name}",
                "    http-check expect status 200",
                f"    timeout check {timeout}",
                # 连续两次失败才下线，避免单次探测超时导致整个入口返回 503。
                f"    default-server check inter {interval} fall 2 rise 1",
                (
                    "    http-request return status 503 content-type application/json "
                    f"string '{failure_json}' unless {{ nbsrv({backend_name}) eq {worker_count} }}"
                ),
                ("    http-request return status 200 content-type application/json " f"string '{success_json}'"),
                *worker_servers,
            ]
        )

    return "\n".join(config) + "\n"


def _build_initial_health_state(worker_ports: list[int]) -> str:
    """生成 HAProxy 2.8 server-state 文件，将健康检查节点初始化为 DOWN。"""
    state_lines = [
        "1",
        (
            "# be_id be_name srv_id srv_name srv_addr srv_op_state srv_admin_state "
            "srv_uweight srv_iweight srv_time_since_last_change srv_check_status "
            "srv_check_result srv_check_health srv_check_state srv_agent_state "
            "bk_f_forced_id srv_f_forced_id srv_fqdn srv_port srvrecord srv_use_ssl "
            "srv_check_port srv_check_addr srv_agent_addr srv_agent_port"
        ),
    ]

    # 只写入三个健康 backend。普通请求 backend 不加载该文件，因此 worker 在
    # 首次健康探测期间仍可接收业务请求。HAProxy state v1 中：
    #   srv_op_state=0     表示 DOWN；
    #   srv_check_health=0 表示尚无成功探测；
    #   srv_check_state=6  表示健康检查已配置且启用。
    # forced_id 均为 0，HAProxy 会按 backend/server 名称匹配对应配置项。
    for backend_id, name in enumerate(("liveness", "readiness", "health"), start=4):
        backend_name = f"pd_master_{name}"
        for server_id, worker_port in enumerate(worker_ports, start=1):
            fields = (
                backend_id,
                backend_name,
                server_id,
                f"worker_{server_id - 1}",
                "-",  # srv_addr: keep the address from the HAProxy configuration
                0,  # srv_op_state: DOWN
                0,  # srv_admin_state
                1,  # srv_uweight
                1,  # srv_iweight
                0,  # srv_time_since_last_change
                1,  # srv_check_status: HCHK_STATUS_INI
                0,  # srv_check_result
                0,  # srv_check_health
                6,  # srv_check_state: configured and enabled
                0,  # srv_agent_state
                0,  # bk_f_forced_id
                0,  # srv_f_forced_id
                "-",  # srv_fqdn
                worker_port,
                "-",  # srvrecord
                0,  # srv_use_ssl
                0,  # srv_check_port
                "-",  # srv_check_addr
                "-",  # srv_agent_addr
                0,  # srv_agent_port
            )
            state_lines.append(" ".join(str(field) for field in fields))

    return "\n".join(state_lines) + "\n"


def _start_pd_master_worker() -> None:
    """Start one worker on the HTTP port assigned by the launcher."""
    from hypercorn.__main__ import main
    from lightllm.server.api_start import _hypercorn_config_args

    args = get_env_start_args()
    worker_index = int(os.environ["LIGHTLLM_PD_MASTER_WORKER_INDEX"])
    ports = get_shm_port_args()
    worker_port = ports.pd_master_multi_ports[worker_index]
    # 所有 worker 共享同一份启动参数，仅节点 ID 需要区分。请求携带该 ID，
    # P/D 节点据此将状态回传给发起请求的 PD master worker。
    args.pd_node_id = worker_port
    # Hypercorn workers=0 runs one ASGI worker in this process. This makes every
    # backend directly supervised and prevents a hidden worker pool respawn.
    main(
        [
            *_hypercorn_config_args(args),
            "--workers",
            "0",
            "--bind",
            format_host_port(args.host, worker_port),
            "--log-level",
            "info",
            "--access-logfile",
            "-",
            "--error-logfile",
            "-",
            "lightllm.server.api_http:app",
        ]
    )


def _run_pd_master_worker(worker_index: int) -> None:
    os.environ["LIGHTLLM_PD_MASTER_WORKER_INDEX"] = str(worker_index)
    _start_pd_master_worker()


def _start_backends(worker_count: int) -> None:
    process_context = multiprocessing.get_context("spawn")
    for worker_index in range(worker_count):
        process = process_context.Process(
            target=_run_pd_master_worker,
            args=(worker_index,),
        )
        process.start()
        managed = psutil.Process(process.pid)
        process_manager.processes.append(managed)
        process_manager.process_names[managed] = f"pd_master_worker_{worker_index}"
