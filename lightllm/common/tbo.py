"""Drive model forwards on the calling thread. Only DeepEP yields to the peer."""

from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Generator, TypeVar

Output = TypeVar("Output")


@dataclass(frozen=True)
class OverlapPoint:
    tag: str


Forward = Generator[OverlapPoint, None, Output]

DISPATCH_INPUT_READY = OverlapPoint("DISPATCH_INPUT_READY")
DISPATCH_SUBMITTED = OverlapPoint("DISPATCH_SUBMITTED")
COMBINE_INPUT_READY = OverlapPoint("COMBINE_INPUT_READY")
COMBINE_SUBMITTED = OverlapPoint("COMBINE_SUBMITTED")

_two_batch = ContextVar("two_batch", default=False)


def is_two_batch() -> bool:
    return _two_batch.get()


def _advance(forward: Forward) -> OverlapPoint:
    point = next(forward)
    if not isinstance(point, OverlapPoint):
        raise RuntimeError(f"Unexpected suspension in model forward: {point!r}")
    return point


def run_single(forward: Forward[Output]) -> Output:
    """Return a synchronous result, including for CUDA Graph capture callbacks."""
    try:
        while True:
            _advance(forward)
    except StopIteration as done:
        return done.value
    finally:
        forward.close()


def run_two_batch(first: Forward[Output], second: Forward[Output]) -> tuple[Output, Output]:
    """Alternate at overlap points, draining uneven forwards in input order."""
    contexts = (copy_context(), copy_context())
    for context in contexts:
        context.run(_two_batch.set, True)

    pending: list[Forward[Output] | None] = [first, second]
    outputs: dict[int, Output] = {}
    try:
        while pending[0] is not None or pending[1] is not None:
            for i, forward in enumerate(pending):
                if forward is None:
                    continue
                try:
                    contexts[i].run(_advance, forward)
                except StopIteration as done:
                    outputs[i] = done.value
                    pending[i] = None
        return outputs[0], outputs[1]
    finally:
        # Unwind suspended forwards inside their own contexts before releasing the cache.
        for context, forward in zip(contexts, pending):
            if forward is not None:
                context.run(forward.close)
