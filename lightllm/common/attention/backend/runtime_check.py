"""选择实现时，在子进程里跑 backend 的机器检查。"""

from functools import lru_cache
import multiprocessing as mp
import os
import sys
from importlib import import_module

import torch

from lightllm.common.attention.backend.backend import AttentionBackend
from lightllm.utils.dist_utils import get_global_rank
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def runtime_is_available(backend_cls: type, role: str, att_config, build_info) -> bool:
    """当前机器能不能跑这个已经构造成功的 backend。

    基类的空检查直接返回 True，不启动子进程。rank 0 跑子进程，再把结果广播给其余 rank。
    日志用 backend_cls.__name__ 指出正在查哪一个实现。

    backend_cls 是要检查的类。子进程用它的 __module__ 和 __name__ 重新导入，再调用
    check_runtime_available，不用父进程里的类对象。
    role 是 "main" 或 "draft0" .. "draft35"，原样传给检查。
    att_config 是这份静态配置。检查用它组一个短输入，例如 FA3 按 head 数、dtype 和量化建探针。
    build_info 是登记时已经固定的容量，例如 page_size 和 decode 行数，检查要从里面取的值也从这里拿。

    选择器在 FA3 的 GQA prefill 构造成功后这样调用::

        runtime_is_available(
            backend_cls=FA3GQAPrefillBackend,
            role="main",
            att_config=那份 GQAAttConfig,
            build_info=这个角色的 AttentionBuildInfo,
        )

    对应的日志是 "Checking FA3GQAPrefillBackend on this machine, please wait ..."。
    """
    if backend_cls.check_runtime_available.__func__ is AttentionBackend.check_runtime_available.__func__:
        return True
    if get_global_rank() == 0:
        available = _spawn_check(backend_cls, role, att_config, build_info)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list([available], src=0)
        return available
    available = [None]
    torch.distributed.broadcast_object_list(available, src=0)
    return available[0]


# --- 子进程检查 ---
_CHECK_TIMEOUT_SECONDS = 30 * 60


@lru_cache(maxsize=1024)
def _spawn_check(backend_cls: type, role: str, att_config, build_info) -> bool:
    """在子进程里跑一次检查。日志用 backend_cls.__name__，其余参数含义与 runtime_is_available 相同。"""
    label = backend_cls.__name__
    try:
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=False)
        logger.info(f"Checking {label} on this machine, please wait ...")
        proc = ctx.Process(
            target=_child_check,
            args=(backend_cls.__module__, backend_cls.__name__, role, att_config, build_info, child),
        )
        proc.start()
        proc.join(timeout=_CHECK_TIMEOUT_SECONDS)
        if proc.is_alive():
            proc.kill()
            proc.join()
            logger.warning(f"{label} runtime check timed out")
            return False
        if proc.exitcode != 0:
            logger.warning(f"{label} runtime check crashed (exit {proc.exitcode})")
            return False
        if parent.poll():
            success, err = parent.recv()
            if success:
                logger.info(f"{label} is available")
                return True
            logger.warning(f"{label} is not available: {str(err)[0:88]}")
        return False
    except Exception as exc:
        logger.warning(f"{label} runtime check error: {exc}")
        return False


def _child_check(module_name: str, class_name: str, role: str, att_config, build_info, pipe) -> None:
    """在新进程里导入类并跑检查，把结果从 pipe 送回父进程。

    spawn 不继承父进程已经导入的类，所以用 module_name 和 class_name 重新导入。上面的例子里这两个值是
    "lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_prefill" 和 "FA3GQAPrefillBackend"。
    role、att_config、build_info 原样传给 check_runtime_available。成功时 pipe 送出 (True, None)；
    失败时送出 (False, "异常类型: 信息")。
    """
    devnull = open(os.devnull, "w")
    sys.stdout = devnull
    sys.stderr = devnull
    try:
        backend_cls = getattr(import_module(module_name), class_name)
        backend_cls.check_runtime_available(role, att_config, build_info)
        pipe.send((True, None))
    except Exception as exc:
        pipe.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        devnull.close()
