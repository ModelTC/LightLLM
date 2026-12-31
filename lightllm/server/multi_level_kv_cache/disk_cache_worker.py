import os
import tempfile
import time
import math
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

import torch
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.log_utils import init_logger
from .cpu_cache_client import CpuKvCacheClient

logger = init_logger(__name__)

try:
    from light_mem import PyLocalCacheService, PyState
except ImportError as e:
    logger.error(
        "Failed to import LightMem library. Please install it first.\n"
        "You can install it by building from source: https://github.com/ModelTC/LightMem"
    )
    raise ImportError("LightMem library is required for disk cache functionality") from e

TASK_WAIT_TIMEOUT_S = 120.0


@dataclass
class _PagePayload:
    index: int
    hash_key: int


class DiskCacheWorker:
    """Background worker that offloads CPU KV pages to disk using kvcache."""

    def __init__(
        self,
        disk_cache_storage_size: float,
        cpu_cache_client: CpuKvCacheClient,
        disk_cache_dir: Optional[str] = None,
    ):
        self.cpu_cache_client = cpu_cache_client
        self._pending_reads = deque()
        self._pages_all_idle = False

        assert disk_cache_storage_size > 0
        storage_size = int(disk_cache_storage_size * (1024 ** 3))
        # 为了发挥afs性能，2TiB以内使用8个shard；容量超过2TiB后，每增加1TiB增加4个shard。
        num_shard = max(8, math.ceil(disk_cache_storage_size / 1024) * 4)
        num_worker = 24
        # 读写同时进行时，分配8线程用来写，16线程用来读
        max_concurrent_write_tasks = 8

        cache_dir = disk_cache_dir
        if not cache_dir:
            cache_dir = os.path.join(tempfile.gettempdir(), f"lightllm_disk_cache_{get_unique_server_name()}")
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "cache_file")

        self.max_concurrent_write_tasks = max_concurrent_write_tasks
        self._page_major_tensor = self._prepare_tensor(cpu_cache_client.cpu_kv_cache_tensor)

        self.service = PyLocalCacheService(
            kvcache_tensor=self._page_major_tensor,
            file=cache_file,
            storage_size=storage_size,
            num_shard=num_shard,
            num_worker=num_worker,
        )

        logger.info(
            "disk cache worker initialized: dir=%s size_bytes=%d shards=%d workers=%d pages_per_block=%d",
            cache_dir,
            storage_size,
            num_shard,
            num_worker,
            self.service._n,
        )

    def _prepare_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.flatten(1).view(dtype=torch.uint8)

    def _wait_task(self, task, cond_name: str) -> bool:
        cond = getattr(task, cond_name)
        deadline = time.monotonic() + TASK_WAIT_TIMEOUT_S
        while not cond():
            if time.monotonic() >= deadline:
                logger.error(
                    f"disk cache task '{cond_name}' wait timeout after "
                    f"{TASK_WAIT_TIMEOUT_S:.1f}s, aborting task to avoid hang"
                )
                # Reads handle timeout and polling errors together in load_pages.
                if cond_name != "ready":
                    try:
                        self.service.abort(task)
                    except Exception as e:
                        logger.error(f"disk cache abort task failed: {e}")
                return False
            time.sleep(0.001)
        return True

    def reap_pending_reads(self) -> None:
        # Only the manager loop drains this queue. Match threads append when
        # LightMem cannot confirm that a read stopped writing to its pages.
        for _ in range(len(self._pending_reads)):
            task, pages = self._pending_reads.popleft()
            try:
                safe = task.data_safe()
            except Exception:
                safe = False
            if not safe:
                self._pending_reads.append((task, pages))
                continue
            self.cpu_cache_client.lock.acquire_sleep1ms()
            try:
                self.cpu_cache_client.recycle_pages(pages)
            finally:
                self.cpu_cache_client.lock.release()

    def run(self) -> None:
        while True:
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
        n = self.service._n
        start_block = start_pos // n
        try:
            first_false_idx = start_block + query_result[start_block:].index(False)
        except ValueError:
            return len(hashs) - start_pos
        first_missing_pos = first_false_idx * n
        return max(0, first_missing_pos - start_pos)

    # 从磁盘读取数据到内存
    def load_pages(self, hashs: List[int], page_indexes: List[int], start_pos: int = 0) -> Optional[bool]:
        """Return success, or None if the worker must release the read's pages later."""
        if not hashs or not page_indexes or len(hashs) != len(page_indexes):
            return False
        if start_pos < 0 or start_pos >= len(hashs):
            return False

        # 检测当前是否有写操作在进行，若有则跳过本次load请求，暂时不用
        # if self.service.active_threads("w") > 0:
        #     logger.warning("disk cache worker is busy writing, skip load_pages")
        #     return False

        start_pos -= start_pos % self.service._n
        if start_pos:
            hashs = hashs[start_pos:]
            page_indexes = page_indexes[start_pos:]
        kv_indexer = torch.tensor(page_indexes, dtype=torch.int32, device="cpu")
        task = self.service.create(hash_128s=hashs, kv_page_indexer=kv_indexer, mode="r")
        try:
            ready = self._wait_task(task, "ready")
        except Exception:
            logger.exception("Disk cache read failed while waiting for completion")
            ready = False
        if not ready:
            # Stop in-flight reads before the manager recycles their destination pages.
            try:
                self.service.abort(task)
            except Exception:
                logger.exception("Disk read abort failed, deferring page release until completion")
                self._pending_reads.append((task, page_indexes))
                return None
            return False
        return all(state == PyState.Finished for state in task.state())
