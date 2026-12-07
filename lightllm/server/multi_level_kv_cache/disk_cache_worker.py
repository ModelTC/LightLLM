import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import torch
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name
from lightllm.utils.log_utils import init_logger
from .cpu_cache_client import CpuKvCacheClient
from .disk_backends import (
    BaseDiskCacheBackend,
    DiskTaskState,
    create_disk_cache_backend,
    parse_disk_cache_dirs,
    resolve_default_num_workers,
)

logger = init_logger(__name__)

TASK_WAIT_TIMEOUT_S = 120.0


def _try_get_start_args():
    try:
        return get_env_start_args()
    except Exception:
        return None


def _is_state_finished(state) -> bool:
    if state == DiskTaskState.FINISHED:
        return True
    name = getattr(state, "name", None)
    return isinstance(name, str) and name.lower() == "finished"


@dataclass
class _PagePayload:
    index: int
    hash_key: int


class DiskCacheWorker:
    """Background worker that offloads CPU KV pages to disk via a pluggable disk cache backend."""

    def __init__(
        self,
        disk_cache_storage_size: float,
        cpu_cache_client: CpuKvCacheClient,
        disk_cache_dir: Optional[str] = None,
        disk_cache_backend: Optional[str] = None,
        disk_cache_num_workers: Optional[int] = None,
        disk_cache_dirs: Optional[str] = None,
        disk_cache_num_shards: Optional[int] = None,
        start_args=None,
    ):
        self.cpu_cache_client = cpu_cache_client
        self._pages_all_idle = False
        self._stop_event = threading.Event()

        assert disk_cache_storage_size > 0
        storage_size = int(disk_cache_storage_size * (1024**3))

        env_args = start_args if start_args is not None else _try_get_start_args()
        backend_name = (
            disk_cache_backend
            or (getattr(env_args, "disk_cache_backend", None) if env_args is not None else None)
            or "direct_io"
        )
        num_workers = (
            disk_cache_num_workers
            if disk_cache_num_workers is not None
            else (getattr(env_args, "disk_cache_num_workers", None) if env_args is not None else None)
        )
        num_shards = (
            disk_cache_num_shards
            if disk_cache_num_shards is not None
            else (getattr(env_args, "disk_cache_num_shards", None) if env_args is not None else None)
        )

        env_dirs = getattr(env_args, "disk_cache_dirs", None) if env_args is not None else None
        env_dir = getattr(env_args, "disk_cache_dir", None) if env_args is not None else None
        if disk_cache_dirs:
            cache_dirs = parse_disk_cache_dirs(disk_cache_dirs=disk_cache_dirs)
        elif disk_cache_dir is not None and disk_cache_dir != env_dir:
            cache_dirs = parse_disk_cache_dirs(disk_cache_dir=disk_cache_dir)
        elif env_dirs:
            cache_dirs = parse_disk_cache_dirs(disk_cache_dirs=env_dirs)
        else:
            cache_dirs = parse_disk_cache_dirs(disk_cache_dir=disk_cache_dir or env_dir)

        if not cache_dirs:
            default_dir = os.path.join(tempfile.gettempdir(), f"lightllm_disk_cache_{get_unique_server_name()}")
            cache_dirs = [default_dir]

        resolved_workers = (
            int(num_workers)
            if (num_workers is not None and num_workers > 0)
            else resolve_default_num_workers(backend_name, len(cache_dirs))
        )
        # 读写同时进行时限制写入并发量，给读取操作留资源
        self.max_concurrent_write_tasks = max(1, resolved_workers // 3)
        self.backend_name = backend_name
        self._page_major_tensor = self._prepare_tensor(cpu_cache_client.cpu_kv_cache_tensor)

        self.service: BaseDiskCacheBackend = create_disk_cache_backend(
            backend=backend_name,
            kvcache_tensor=self._page_major_tensor,
            storage_size=storage_size,
            cache_dirs=cache_dirs,
            num_workers=resolved_workers,
            num_shards=num_shards,
            max_concurrent_writes=self.max_concurrent_write_tasks,
        )

        logger.info(
            "disk cache worker initialized: backend=%s dirs=%s size_bytes=%d workers=%d pages_per_block=%d",
            backend_name,
            cache_dirs,
            storage_size,
            resolved_workers,
            self._pages_per_block(),
        )

    def _prepare_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.flatten(1).view(dtype=torch.uint8)

    def _pages_per_block(self) -> int:
        return int(getattr(self.service, "pages_per_block", getattr(self.service, "_n", 1)))

    def _wait_task(self, task, cond_name: str) -> bool:
        wait_fn = getattr(task, "wait", None)
        if callable(wait_fn):
            ok = wait_fn(timeout=TASK_WAIT_TIMEOUT_S, for_data_safe=(cond_name == "data_safe"))
            if not ok:
                logger.error(
                    f"disk cache task '{cond_name}' wait timeout after "
                    f"{TASK_WAIT_TIMEOUT_S:.1f}s, aborting task to avoid hang"
                )
                try:
                    self.service.abort(task)
                except Exception as e:
                    logger.error(f"disk cache abort task failed: {e}")
                return False
            return True

        cond = getattr(task, cond_name)
        deadline = time.monotonic() + TASK_WAIT_TIMEOUT_S
        while not cond():
            if time.monotonic() >= deadline:
                logger.error(
                    f"disk cache task '{cond_name}' wait timeout after "
                    f"{TASK_WAIT_TIMEOUT_S:.1f}s, aborting task to avoid hang"
                )
                try:
                    self.service.abort(task)
                except Exception as e:
                    logger.error(f"disk cache abort task failed: {e}")
                return False
            time.sleep(0.001)
        return True

    def stop(self) -> None:
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()

    def close(self) -> None:
        self.stop()
        service = getattr(self, "service", None)
        close_fn = getattr(service, "close", None)
        if callable(close_fn):
            close_fn()

    def run(self) -> None:
        stop_event = getattr(self, "_stop_event", None)
        while True:
            if stop_event is not None:
                if stop_event.wait(0.1):
                    break
            else:
                time.sleep(0.1)
            payload_groups = self._gather_offload_payloads()
            if not payload_groups:
                continue
            for payloads in payload_groups:
                if not payloads:
                    continue
                self._persist_pages_to_disk(payloads)

    def _gather_offload_payloads(self) -> List[List[_PagePayload]]:
        self.cpu_cache_client.lock.acquire_sleep1ms()
        grouped_indexes = self.cpu_cache_client.get_pages_to_offloading()
        self.cpu_cache_client.lock.release()

        payload_groups: List[List[_PagePayload]] = []
        if not grouped_indexes:
            return payload_groups

        page_items = self.cpu_cache_client.page_items.linked_items
        for group in grouped_indexes:
            payloads: List[_PagePayload] = []
            for page_index in group:
                page_item = page_items[page_index]
                payloads.append(_PagePayload(index=page_index, hash_key=int(page_item.hash_key)))
            payload_groups.append(payloads)

        return payload_groups

    # 数据写入磁盘
    def _persist_pages_to_disk(self, payloads: List[_PagePayload]) -> None:
        if not payloads:
            return
        page_indexes = [payload.index for payload in payloads]
        hashs = [payload.hash_key for payload in payloads]
        if not page_indexes:
            return

        kv_indexer = torch.tensor(page_indexes, dtype=torch.int32, device="cpu")
        query_result = self.service.query(hashs)
        if not all(query_result):
            # 限制写入并发量，给读取操作留资源
            throttle_deadline = time.monotonic() + TASK_WAIT_TIMEOUT_S
            while (
                self.service.active_threads("r") and self.service.active_threads("w") >= self.max_concurrent_write_tasks
            ):
                if time.monotonic() >= throttle_deadline:
                    logger.error(
                        f"disk cache write throttle wait timeout after {TASK_WAIT_TIMEOUT_S:.1f}s, "
                        "proceeding to submit"
                    )
                    break
                time.sleep(0.001)

            task = self.service.create(hash_128s=hashs, kv_page_indexer=kv_indexer, mode="w")
            # 立即释放已经在disk cache中的页面
            if task.page_already_list:
                self.cpu_cache_client.lock.acquire_sleep1ms()
                self.cpu_cache_client.deref_pages(page_list=task.page_already_list)
                self.cpu_cache_client.lock.release()

            self._wait_task(task, "data_safe")

            # 释放剩余需要写入的页面
            remining_indexes = list(set(page_indexes) - set(task.page_already_list))
            if remining_indexes:
                self.cpu_cache_client.lock.acquire_sleep1ms()
                self.cpu_cache_client.deref_pages(page_list=remining_indexes)
                self.cpu_cache_client.lock.release()
        else:
            self.cpu_cache_client.lock.acquire_sleep1ms()
            self.cpu_cache_client.deref_pages(page_list=page_indexes)
            self.cpu_cache_client.lock.release()

    def query_loadable_pages(self, hashs: List[int], start_pos: int) -> int:
        """
        查询从start_pos位置开始,可以从disk cache加载的最长前缀长度
        Returns:
            loadable_len: 从start_pos开始可以加载的长度
        """
        if not hashs or start_pos < 0 or start_pos >= len(hashs):
            return 0

        query_result = self.service.query(hashs)
        n = self._pages_per_block()
        start_block = start_pos // n
        try:
            first_false_idx = start_block + query_result[start_block:].index(False)
        except ValueError:
            return len(hashs) - start_pos
        first_missing_pos = first_false_idx * n
        return max(0, first_missing_pos - start_pos)

    # 从磁盘读取数据到内存
    def load_pages(self, hashs: List[int], page_indexes: List[int], start_pos: int = 0) -> bool:
        if not hashs or not page_indexes or len(hashs) != len(page_indexes):
            return False
        if start_pos < 0 or start_pos >= len(hashs):
            return False

        n = self._pages_per_block()
        start_pos -= start_pos % n
        if start_pos:
            hashs = hashs[start_pos:]
            page_indexes = page_indexes[start_pos:]
        kv_indexer = torch.tensor(page_indexes, dtype=torch.int32, device="cpu")
        task = self.service.create(hash_128s=hashs, kv_page_indexer=kv_indexer, mode="r")
        if not self._wait_task(task, "ready"):
            return False
        return all(_is_state_finished(state) for state in task.state())
