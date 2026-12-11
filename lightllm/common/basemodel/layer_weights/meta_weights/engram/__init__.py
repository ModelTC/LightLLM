"""TP-sharded Engram table weights and host prefetch."""

from itertools import count
from math import isqrt

from .lookup import DenseLookupOp, EngramLookupOp, MXFP8LookupOp
from .prefetch import EngramPrefetch, PrefetchSession
from .table_weight import EngramTableWeight

__all__ = [
    "EngramTableWeight",
    "EngramLookupOp",
    "DenseLookupOp",
    "MXFP8LookupOp",
    "EngramPrefetch",
    "PrefetchSession",
    "prime_bucket_counts",
]


def prime_bucket_counts(minimum: int):
    """Yield successive prime bucket counts in checkpoint order."""
    for size in count(max(minimum, 2)):
        if all(size % divisor for divisor in range(2, isqrt(size) + 1)):
            yield size
