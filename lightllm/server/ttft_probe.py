"""Optional sampled PD timestamps. Only numeric ids, fixed labels and numbers leave a worker."""
import os
import queue
import threading
import time

ROOT = os.getenv("LIGHTLLM_TTFT_PROBE_DIR")
_sink = None
_lock = threading.Lock()


def sampled(rid):
    # Group ids advance by 8. Take every eighth group, consistently across ranks.
    return bool(ROOT) and isinstance(rid, int) and (rid >> 3) % 8 == 3


def _drain(pid, pending):
    path = os.path.join(ROOT, "events-%d.tsv" % pid)
    try:
        with open(path, "x", buffering=65536) as stream:
            while stream.tell() < 32 * 1024 * 1024:
                batch = [pending.get()]
                until = time.monotonic() + 0.25
                while len(batch) < 512:
                    try:
                        batch.append(pending.get(timeout=max(0, until - time.monotonic())))
                    except queue.Empty:
                        break
                stream.writelines("%d\t%s\t%d\t%d\n" % row for row in batch)
                stream.flush()
    except OSError:
        return


def mark(rid, name, value=0, timestamp=None):
    global _sink
    if not sampled(rid):
        return
    try:
        stamp = timestamp or time.time_ns()
        pid = os.getpid()
        if _sink is None or _sink[0] != pid:
            with _lock:
                if _sink is None or _sink[0] != pid:
                    pending = queue.Queue(maxsize=4096)
                    threading.Thread(target=_drain, args=(pid, pending), daemon=True).start()
                    _sink = pid, pending
        _sink[1].put_nowait((rid, name, stamp, int(value)))
    except (queue.Full, RuntimeError, OSError, ValueError, TypeError):
        pass


def remember(request, name):
    if ROOT:
        scope = getattr(request, "scope", None)
        if isinstance(scope, dict):
            scope.setdefault("_ttft", {})[name] = time.time_ns()


def attach(request, rid):
    if ROOT:
        scope = getattr(request, "scope", None)
        if isinstance(scope, dict):
            for name, timestamp in scope.get("_ttft", {}).items():
                mark(rid, name, timestamp=timestamp)
            scope["_ttft_id"] = rid


def timed_encode(request, function, *args):
    remember(request, "token_start")
    ids = function(*args)
    remember(request, "token_end")
    return ids


def gpu_stamp():
    """Record on the caller's current CUDA stream, only for a sampled batch."""
    import torch

    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def gpu_intervals(reqs, stamps):
    """Read only completed events after the normal prefill synchronization."""
    labels = ("forward_us", "forward_gap_us", "sample_us", "draft_us")
    if not stamps[-1].query():
        return
    costs = [round(a.elapsed_time(b) * 1000) for a, b in zip(stamps, stamps[1:])]
    for req in reqs:
        pair = getattr(req, "_ttft_load", None)
        if pair is not None and pair[1].query():
            mark(req.req_id, "restore_us", round(pair[0].elapsed_time(pair[1]) * 1000))
            req._ttft_load = None
        for label, us in zip(labels, costs):
            mark(req.req_id, label, us)
