"""Drive model forwards on the calling thread with greenlets. Only DeepEP pauses."""

from typing import Any, Callable, Iterable, TypeVar

Item = TypeVar("Item")
Output = TypeVar("Output")


def yield_microbatch() -> None:
    """Suspend the current microbatch greenlet so the scheduler can run the peer."""
    import greenlet

    current = greenlet.getcurrent()
    if current.parent is not None:
        current.parent.switch()


def run_microbatches(fn: Callable[[Item], Output], items: Iterable[Item]) -> tuple[Output, ...]:
    """Run one item inline (without importing greenlet), or alternate multiple items on yield_microbatch()."""
    item_list = list(items)
    if len(item_list) <= 1:
        return tuple(fn(item) for item in item_list)

    import greenlet

    pending: list[greenlet.greenlet | None] = [greenlet.greenlet(fn) for _ in item_list]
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
        # Unwind suspended greenlets before releasing the outer cache lifetime.
        for runner in pending:
            if runner is not None and not runner.dead:
                runner.throw(greenlet.GreenletExit)
