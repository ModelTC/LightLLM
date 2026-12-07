import math
import os
from typing import Dict, List, Optional, Sequence

import torch

from lightllm.utils.log_utils import init_logger
from .base import BaseDiskCacheBackend, BaseDiskCacheTask, DiskTaskState

logger = init_logger(__name__)


class LightMemDiskCacheTask(BaseDiskCacheTask):
    """Adapter wrapping ``light_mem.PyTask`` as a ``BaseDiskCacheTask``."""

    def __init__(self, py_task, state_map: Dict):
        self._py_task = py_task
        self._state_map = state_map

    def ready(self) -> bool:
        return bool(self._py_task.ready())

    def data_safe(self) -> bool:
        return bool(self._py_task.data_safe())

    def state(self) -> List[DiskTaskState]:
        return [self._state_map.get(s, DiskTaskState.ABORTED) for s in self._py_task.state()]

    @property
    def page_already_list(self) -> List[int]:
        return list(self._py_task.page_already_list)


class LightMemDiskCacheBackend(BaseDiskCacheBackend):
    """Adapter wrapping ``light_mem.PyLocalCacheService`` behind ``BaseDiskCacheBackend``."""

    def __init__(
        self,
        kvcache_tensor: torch.Tensor,
        storage_size: int,
        cache_dirs: Sequence[str],
        num_workers: int = 8,
        num_shards: Optional[int] = None,
        **kwargs,
    ):
        try:
            from light_mem import PyLocalCacheService, PyState
        except ImportError as e:
            logger.error(
                "Failed to import LightMem library. Please install it first.\n"
                "You can install it by building from source: https://github.com/ModelTC/LightMem"
            )
            raise ImportError("LightMem library is required when --disk_cache_backend=lightmem") from e

        normalized_dirs = [d.strip() for d in cache_dirs if d and d.strip()]
        if not normalized_dirs:
            raise ValueError("cache_dirs must contain at least one non-empty directory path")
        if len(normalized_dirs) > 1:
            logger.warning(
                "LightMemDiskCacheBackend only supports a single directory; using %s and ignoring %s",
                normalized_dirs[0],
                normalized_dirs[1:],
            )

        cache_dir = normalized_dirs[0]
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "cache_file")

        storage_size_gb = storage_size / (1024**3)
        if num_shards is None or num_shards <= 0:
            actual_shards = max(8, math.ceil(storage_size_gb / 1024) * 4)
        else:
            actual_shards = max(1, int(num_shards))

        actual_workers = max(1, int(num_workers))
        self._state_map = {
            PyState.Initial: DiskTaskState.INITIAL,
            PyState.Working: DiskTaskState.WORKING,
            PyState.Finished: DiskTaskState.FINISHED,
            PyState.Aborted: DiskTaskState.ABORTED,
        }
        self._service = PyLocalCacheService(
            kvcache_tensor=kvcache_tensor,
            file=cache_file,
            storage_size=int(storage_size),
            num_shard=actual_shards,
            num_worker=actual_workers,
        )
        self._pages_per_block = int(self._service._n)
        self._closed = False

        logger.info(
            "LightMemDiskCacheBackend initialized: dir=%s size_bytes=%d shards=%d workers=%d pages_per_block=%d",
            cache_dir,
            storage_size,
            actual_shards,
            actual_workers,
            self._pages_per_block,
        )

    @property
    def pages_per_block(self) -> int:
        return self._pages_per_block

    def query(self, hash_128s: Sequence[int]) -> List[bool]:
        return list(self._service.query(list(hash_128s)))

    def create(
        self,
        hash_128s: Sequence[int],
        kv_page_indexer: torch.Tensor,
        mode: str,
        start_pos: int = 0,
    ) -> LightMemDiskCacheTask:
        py_task = self._service.create(
            hash_128s=list(hash_128s),
            kv_page_indexer=kv_page_indexer,
            mode=mode,
            start_pos=start_pos,
        )
        return LightMemDiskCacheTask(py_task=py_task, state_map=self._state_map)

    def abort(self, task: BaseDiskCacheTask) -> None:
        if isinstance(task, LightMemDiskCacheTask):
            self._service.abort(task._py_task)
        else:
            self._service.abort(task)

    def active_threads(self, mode: str) -> int:
        return int(self._service.active_threads(mode))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._service = None
