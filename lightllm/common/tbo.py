"""Drive model forwards on the calling thread with greenlets. Only DeepEP yields."""

from typing import Any, Callable, Iterable, TypeVar

try:
    import greenlet
except ImportError:
    greenlet = None

Item = TypeVar("Item")
Output = TypeVar("Output")


def is_microbatch_overlap_active() -> bool:
    """Return True only while running inside a microbatch greenlet created by run_microbatches()."""
    return greenlet is not None and isinstance(greenlet.getcurrent(), _MicrobatchGreenlet)


def yield_microbatch() -> None:
    """Suspend the current microbatch greenlet so the scheduler can run the peer."""
    if greenlet is None:
        return
    current = greenlet.getcurrent()
    if isinstance(current, _MicrobatchGreenlet) and current.parent is not None:
        current.parent.switch()


def run_microbatches(fn: Callable[[Item], Output], items: Iterable[Item]) -> tuple[Output, ...]:
    """Run one item inline (without requiring greenlet), or alternate multiple items on yield_microbatch()."""
    item_list = list(items)
    if len(item_list) <= 1:
        return tuple(fn(item) for item in item_list)
    if greenlet is None:
        raise ModuleNotFoundError("Microbatch overlap requires greenlet (`pip install greenlet`).")

    pending: list[greenlet.greenlet | None] = [_MicrobatchGreenlet(fn) for _ in item_list]
    started = [False] * len(pending)
    outputs: list[Any] = [None] * len(pending)
    try:
        while any(runner is not None for runner in pending):
            for i, runner in enumerate(pending):
                if runner is None:
                    continue
                if started[i]:
                    result = runner.switch()
                else:
                    started[i] = True
                    result = runner.switch(item_list[i])
                if runner.dead:
                    outputs[i] = result
                    pending[i] = None
        return tuple(outputs)
    finally:
        # Unwind suspended microbatch greenlets before releasing the outer cache lifetime.
        cleanup_error: BaseException | None = None
        for runner, was_started in zip(pending, started):
            if runner is not None and was_started and not runner.dead:
                try:
                    runner.throw(greenlet.GreenletExit)
                except BaseException as exc:
                    if cleanup_error is None:
                        cleanup_error = exc
        if cleanup_error is not None:
            raise cleanup_error


if greenlet is not None:

    class _MicrobatchGreenlet(greenlet.greenlet):
        pass

else:

    class _MicrobatchGreenlet:
        pass
