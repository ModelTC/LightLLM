from typing import Any, Iterator

import torch

from lightllm.platform import DeviceStream, HardwareBackendRuntime, get_runtime


class EngramPrefetch:
    """Run one local lookup ahead for each active decode batch."""

    def __init__(self, layers):
        self._layers = tuple(layers)
        self._stream: DeviceStream = get_runtime().create_stream()

    def start(self, row_ids_for_layer) -> "PrefetchSession":
        lookups = ((layer, weight, row_ids_for_layer(layer)) for layer, weight in self._layers)
        return PrefetchSession(self._stream, lookups)


class PrefetchSession:
    """Track the next prefetched layer for one decode batch."""

    def __init__(self, stream: DeviceStream, lookups: Iterator[tuple[int, Any, torch.Tensor]]) -> None:
        self._stream = stream
        self._lookups = lookups
        self._submit_next()

    def _submit_next(self) -> None:
        lookup = next(self._lookups, None)
        self._pending = None
        if lookup is None:
            return
        layer, embedding_weight, row_ids = lookup
        runtime: HardwareBackendRuntime = get_runtime()
        stream = self._stream
        stream.wait_stream(runtime.current_stream())
        with runtime.stream(stream):
            embedding_shard = embedding_weight._lookup_shard(row_ids)
            row_ids.record_stream(stream)
            ready = stream.record_event()
        self._pending = layer, embedding_shard, ready

    def take_shard(self, layer: int) -> torch.Tensor | None:
        """Wait for this layer's prefetched TP shard on the compute stream."""
        pending = self._pending
        if pending is None or pending[0] != layer:
            return None
        _, embedding_shard, ready = pending
        # Submit the next layer before waiting for this layer's copy on the compute stream.
        self._submit_next()
        current: DeviceStream = get_runtime().current_stream()
        current.wait_event(ready)
        embedding_shard.record_stream(current)
        return embedding_shard
