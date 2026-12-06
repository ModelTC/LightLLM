"""Run a backend's machine check in a child process while selecting an implementation."""

import multiprocessing as mp
import os
import sys
from importlib import import_module

import torch

from lightllm.common.attention.backend import AttentionBackend
from lightllm.utils.dist_utils import get_global_rank
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_CHECK_TIMEOUT_SECONDS = 30 * 60


def _child_check(module_name: str, class_name: str, role: str, att_config, build_info, pipe) -> None:
    """Import the backend and run its machine check, reporting the outcome to the parent."""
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


def _spawn_check(backend_cls: type, role: str, att_config, build_info, label: str) -> bool:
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


def runtime_is_available(backend_cls: type, role: str, att_config, build_info, *, label: str) -> bool:
    """Whether this constructed backend can run on this machine.

    Backends that use the base check are available without a child process. Rank 0 runs the
    child process and the result is shared with the other ranks. label is the backend class name.
    """
    if backend_cls.check_runtime_available.__func__ is AttentionBackend.check_runtime_available.__func__:
        return True
    if get_global_rank() == 0:
        available = _spawn_check(backend_cls, role, att_config, build_info, label=label)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list([available], src=0)
        return available
    available = [None]
    torch.distributed.broadcast_object_list(available, src=0)
    return available[0]
