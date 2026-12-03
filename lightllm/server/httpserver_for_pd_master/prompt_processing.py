"""Bound CPU-heavy prompt work separately from the HTTP worker's default executor."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import lru_cache, partial
from pathlib import Path


def _cpu_quota(directory, unified):
    try:
        if unified:
            quota, period = (directory / "cpu.max").read_text().split()
        else:
            quota = (directory / "cpu.cfs_quota_us").read_text()
            period = (directory / "cpu.cfs_period_us").read_text()
        quota, period = int(quota), int(period)
    except (OSError, ValueError):
        return None
    return max(1, quota // period) if quota > 0 and period > 0 else None


def _prompt_workers(cgroups=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        entries = membership.read_text().splitlines()
    except OSError:
        entries = []
    for entry in entries:
        _, controllers, group = entry.split(":", 2)
        if controllers and "cpu" not in controllers.split(","):
            continue
        unified = not controllers
        roots = (cgroups,) if unified else (cgroups / "cpu", cgroups / "cpu,cpuacct", cgroups / "cpuacct,cpu")
        for root in roots:
            if not root.is_dir():
                continue
            # Containers may expose just their subtree at the mount root. On a
            # host mount the process can also inherit a tighter parent quota.
            relative = Path(group.lstrip("/"))
            directory = root if ".." in relative.parts else root / relative
            while True:
                quota = _cpu_quota(directory, unified)
                if quota is not None:
                    available = min(available, quota)
                if directory == root:
                    break
                directory = directory.parent
    # Leave room for control-plane I/O when multiple CPUs are available.
    return max(1, min(4, available - 1))


@lru_cache(maxsize=1)
def _prompt_executor():
    return ThreadPoolExecutor(max_workers=_prompt_workers(), thread_name_prefix="pd-prompt")


async def run_pd_prompt_work(function, *args):
    call = partial(copy_context().run, function, *args)
    return await asyncio.get_running_loop().run_in_executor(_prompt_executor(), call)
