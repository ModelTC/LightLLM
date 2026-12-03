"""Bound CPU-heavy prompt work separately from the HTTP worker's default executor."""

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import lru_cache
from itertools import islice
from pathlib import Path
from threading import Lock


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
    return quota / period if quota > 0 and period > 0 else None


def _cpu_budget(cgroups=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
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
    return available


class PDPromptPool:
    def __init__(self, cpu_budget):
        self.subcore = cpu_budget < 1
        # Leave room for HTTP and socket callbacks when multiple CPUs are available.
        self.workers = max(1, min(4, int(cpu_budget) - 1))
        self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="pd-prompt")
        self.pending = {}
        self._pending_lock = Lock()

    def backed_up(self):
        # At most 'workers' jobs can be executing. Allow one more per worker
        # to absorb bursts. Shed new HTTP requests if the excess persists for a second.
        with self._pending_lock:
            if len(self.pending) <= 2 * self.workers:
                return False
            excess_since = next(islice(self.pending.values(), 2 * self.workers, None))
        return time.monotonic() - excess_since >= 1

    def _finished(self, job):
        with self._pending_lock:
            del self.pending[job]

    async def run(self, function, *args):
        # Cancelling the HTTP task can cancel a queued job. A running thread
        # still occupies capacity until its executor future actually finishes.
        job = self.executor.submit(copy_context().run, function, *args)
        with self._pending_lock:
            self.pending[job] = time.monotonic()
        job.add_done_callback(self._finished)
        return await asyncio.wrap_future(job)


@lru_cache(maxsize=1)
def get_pd_prompt_pool():
    return PDPromptPool(_cpu_budget())


_use_pd_prompt_pool = False


def configure_prompt_processing(run_mode):
    global _use_pd_prompt_pool
    _use_pd_prompt_pool = run_mode == "pd_master"


async def run_prompt_work(function, *args):
    """Run synchronous prompt work in the PD worker's pool when configured."""
    if _use_pd_prompt_pool:
        return await get_pd_prompt_pool().run(function, *args)
    return function(*args)
