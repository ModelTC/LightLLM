import ctypes
import concurrent.futures
import time
from lightllm.utils.envs_utils import get_env_start_args, get_disk_cache_prompt_limit_length
from typing import List, Optional, Tuple
from lightllm.utils.log_utils import init_logger
from lightllm.common.cpu_cache import CpuCacheCreator, CpuCacheTensorSpec
from .shm_objs import ShmDict, ShmLinkedList, _LinkedListItem, IntList
from lightllm.server.core.objs import AtomicShmLock
from lightllm.utils.kv_cache_utils import calcu_cpu_cache_meta

logger = init_logger(__name__)


class CpuKvCacheClient(object):
    """
    This class is responsible for handling cpu kv cache meta data.
    """

    def __init__(self, only_create_meta_data: bool, init_shm_data: bool, *, defer_registration: bool = False):
        self.args = get_env_start_args()
        # to do here need calcu from from settings.
        self.kv_cache_tensor_meta = calcu_cpu_cache_meta()
        self.page_num: int = self.kv_cache_tensor_meta.page_num
        self.lock = AtomicShmLock(lock_name="cpu_kv_cache_client_lock")
        self._create_cpu_status_list(init_shm_data)

        if not only_create_meta_data:
            tensor_spec = CpuCacheTensorSpec(
                shm_key=self.args.cpu_kv_cache_shm_id,
                shape=(
                    self.kv_cache_tensor_meta.page_num,
                    self.kv_cache_tensor_meta.layer_num,
                    self.kv_cache_tensor_meta.token_page_size,
                    self.kv_cache_tensor_meta.num_heads,
                    self.kv_cache_tensor_meta.get_merged_head_dim(),
                ),
                dtype=self.kv_cache_tensor_meta.data_type,
                size_bytes=self.kv_cache_tensor_meta.calcu_size(),
            )
            self.tensor_creator = CpuCacheCreator(tensor_spec=tensor_spec)
            self._registration_executor = None
            if defer_registration:
                assert not init_shm_data, "Only inference consumers register CPU cache asynchronously"
                self._registration_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="cpu-cache-registration"
                )
                self._registration_future = self._registration_executor.submit(
                    self.tensor_creator.create_or_attach, init_shm_data=False, pin=True
                )
            else:
                self.cpu_kv_cache_tensor = self.tensor_creator.create_or_attach(
                    init_shm_data=init_shm_data, pin=not init_shm_data
                )
        return

    def wait_registration(self):
        """Publish the full tensor only after every host segment is mapped in this process."""
        if self._registration_executor is not None:
            started = time.monotonic()
            try:
                self.cpu_kv_cache_tensor = self._registration_future.result()
            finally:
                self._registration_executor.shutdown(wait=True)
                self._registration_executor = None
            logger.info(f"CPU KV registration remaining startup wait: {time.monotonic() - started:.3f}s")

    def _take_free_page(self, disk_offload_enable: bool) -> Optional[int]:
        head = self.page_items.head
        tail = self.page_items.tail
        cur_page: _CpuPageStatus = head.get_next_item()
        if cur_page.self_index == tail.self_index:
            return None

        if cur_page.can_realloc(disk_offload_enable=disk_offload_enable):
            page_index = cur_page.self_index
            if not cur_page.is_empty():
                self.page_hash_dict.remove(cur_page.hash_key)
            cur_page.hash_key = 0
            cur_page.status = cur_page.LOADING
            assert cur_page.ref_count == 0
            cur_page.ref_count += 1
            if cur_page.ref_count == 1:
                cur_page.del_self_from_list()
            return page_index
        else:
            return None

    def _reserve_unmapped_page(self, hash_key: int, disk_offload_enable: bool) -> Optional[int]:
        index = self._take_free_page(disk_offload_enable)
        if index is not None:
            self.page_items.linked_items[index].hash_key = hash_key
            self.page_hash_dict.put(hash_key, index)
        return index

    def import_ready_page(self, key: int, data, *, outcomes=None) -> Optional[int]:
        """Publish a complete remote page, returning one held reference or None.

        A private slot is invisible to concurrent disk/GPU writers until the copy
        finishes. A local writer always wins, including while it is still loading.
        """
        self.lock.acquire_sleep1ms()
        try:
            if self.page_hash_dict.get(key) is not None:
                slot = self.query_one_page(key)[0]
                if outcomes is not None:
                    outcomes["local_ready" if slot is not None else "local_loading"] += 1
                return slot
            index = self._take_free_page(False)
        finally:
            self.lock.release()
        if index is None:
            if outcomes is not None:
                outcomes["no_free_page"] += 1
            return None

        copied = False
        try:
            self.cpu_kv_cache_tensor[index].view(-1).numpy()[:] = data
            copied = True
        finally:
            self.lock.acquire_sleep1ms()
            try:
                item = self.page_items.linked_items[index]
                if copied and self.page_hash_dict.get(key) is None:
                    item.hash_key = key
                    item.status = item.READY
                    self.page_hash_dict.put(key, index)
                else:
                    item.status = item.EMPTY
                    item.ref_count = 0
                    self.page_items.add_item_to_head(index)
                    if copied:
                        index = self.query_one_page(key)[0]
                        if outcomes is not None:
                            outcomes["concurrent_ready" if index is not None else "concurrent_loading"] += 1
            finally:
                self.lock.release()
        return index

    def allocate_pages(
        self, hash_keys: List[int], disk_offload_enable: bool, *, return_ownership: bool = False
    ) -> Tuple[List[int], List[bool]]:
        """
        allocate_pages will add _CpuPageStaus ref_count.
        With return_ownership, the second list identifies newly reserved pages,
        not pages already being written by another request. Caller holds lock.
        """
        page_list = []
        ready_list = []
        page_items = self.page_items.linked_items
        for hash_key in hash_keys:
            page_index = self.page_hash_dict.get(hash_key)
            if page_index is None:
                page_index = self._reserve_unmapped_page(hash_key, disk_offload_enable)
                if page_index is None:
                    break
                page_list.append(page_index)
                ready_list.append(return_ownership)
            else:
                page_item: _CpuPageStatus = page_items[page_index]
                page_item.ref_count += 1
                if page_item.ref_count == 1:
                    page_item.del_self_from_list()
                page_list.append(page_index)
                ready_list.append(not return_ownership and page_item.is_data_ready())

        left_num = len(hash_keys) - len(page_list)
        page_list.extend([-1 for _ in range(left_num)])
        ready_list.extend([False for _ in range(left_num)])
        return page_list, ready_list

    def update_pages_status_to_ready(
        self,
        page_list: List[int],
        deref: bool = True,
        disk_offload_enable: bool = False,
        token_num_in_page_list: Optional[int] = None,
    ):
        """
        token_num_in_page_list, 只有在 disk_offload_enable 为True时, 需要传入，用于
        判断当前请求的长度是否适合将其卸载到 disk 中, 避免往disk cache中卸载过短的数据
        照成性能下降。
        """
        if disk_offload_enable and token_num_in_page_list is None:
            raise ValueError("token_num_in_page_list must be provided when disk_offload_enable is True")

        offload_candidates: List[int] = []
        page_items = self.page_items.linked_items
        not_exist_none_page = True
        for page_index in page_list:
            if page_index != -1:
                cur_page: _CpuPageStatus = page_items[page_index]
                if cur_page.status < _CpuPageStatus.READY:
                    cur_page.status = _CpuPageStatus.READY

                if deref:
                    assert cur_page.ref_count > 0
                    cur_page.ref_count -= 1
                    if cur_page.ref_count == 0:
                        # 放回 LRU 列表尾部
                        self.page_items.add_item_to_tail(cur_page.self_index)

                # 全部落盘，已落盘前缀部分会在落盘中自动剔除
                if disk_offload_enable and not_exist_none_page:
                    offload_candidates.append(cur_page.self_index)

            else:
                not_exist_none_page = False

        # 控制prompt长度，较短的prompt不进行disk offload
        limit_length = get_disk_cache_prompt_limit_length()

        if disk_offload_enable and offload_candidates and token_num_in_page_list >= limit_length:
            # 加引用计数，落盘成功后再减掉
            for offload_page_index in offload_candidates:
                offload_page_item: _CpuPageStatus = page_items[offload_page_index]
                offload_page_item.ref_count += 1
                if offload_page_item.ref_count == 1:
                    # 从 LRU 列表中移除
                    offload_page_item.del_self_from_list()
            # 写入到 offload_page_indexes 中的数据是分组的，其中
            # 开头的元素标记后续多少个元素是一组，便于读取时进行分组处理
            # 写入数据为 group_page_size, page_index1, page_index2, ...
            self.offload_page_indexes.add_item(len(offload_candidates))
            self.offload_page_indexes.add_items(offload_candidates)
        return

    def query_one_page(self, hash_key: int) -> Tuple[Optional[int], bool]:
        """
        返回的cpu page必然是数据ready可以被复用的。
        """
        page_index = self.page_hash_dict.get(hash_key)
        if page_index is not None:
            page_item: _CpuPageStatus = self.page_items.get_item_by_index(page_index)
            if page_item.is_data_ready():
                page_item.ref_count += 1
                if page_item.ref_count == 1:
                    page_item.del_self_from_list()
                return page_index, True
            else:
                if page_item.ref_count == 0:
                    # lru 更新
                    page_item.del_self_from_list()
                    self.page_items.add_item_to_tail(index=page_index)
                return None, False
        else:
            return None, False

    def check_allpages_ready(self, page_list: List[int]) -> bool:
        page_items = self.page_items.linked_items
        for page_index in page_list:
            if page_index == -1:
                continue
            page_item: _CpuPageStatus = page_items[page_index]
            if not page_item.is_data_ready():
                return False
        return True

    def deref_pages(self, page_list: List[int]):
        """
        deref_pages
        """
        page_items = self.page_items.linked_items
        for page_index in page_list:
            if page_index != -1:
                page_item: _CpuPageStatus = page_items[page_index]
                assert page_item.ref_count > 0
                page_item.ref_count -= 1
                if page_item.ref_count == 0:
                    # 放回 LRU 列表头部
                    self.page_items.add_item_to_tail(page_item.self_index)
        return

    def deref_one_page(self, page_index: int):
        page_item: _CpuPageStatus = self.page_items.get_item_by_index(page_index)
        assert page_item.ref_count > 0
        page_item.ref_count -= 1
        if page_item.ref_count == 0:
            # 放回 LRU 列表头部
            self.page_items.add_item_to_tail(page_item.self_index)
        return

    def get_pages_to_offloading(self) -> List[List[int]]:
        page_list = self.offload_page_indexes.pop_all_item()
        groups: List[List[int]] = []

        if page_list is None:
            return groups

        page_items = self.page_items.linked_items
        index = 0
        while index < len(page_list):
            group_size = page_list[index]
            groups.append(page_list[index + 1 : index + 1 + group_size])
            for page_index in groups[-1]:
                page_item: _CpuPageStatus = page_items[page_index]
                assert page_item.is_ready()

            index = index + 1 + group_size

        return groups

    def recycle_pages(self, page_list: List[int]):
        """
        当从硬盘cache中读取数据失败时,调用此函数回收页面
        """
        page_items = self.page_items.linked_items
        for page_index in page_list:
            if page_index == -1:
                continue
            cur_page: _CpuPageStatus = page_items[page_index]

            if cur_page.ref_count > 0:
                cur_page.ref_count -= 1
                if cur_page.ref_count == 0:
                    if cur_page.is_loading():
                        existing_index = self.page_hash_dict.get(cur_page.hash_key)
                        assert existing_index is not None and existing_index == cur_page.self_index
                        self.page_hash_dict.remove(cur_page.hash_key)
                        cur_page.hash_key = 0
                        cur_page.status = _CpuPageStatus.EMPTY
                        self.page_items.add_item_to_head(cur_page.self_index)
                    else:
                        self.page_items.add_item_to_tail(cur_page.self_index)

        return

    def _create_cpu_status_list(self, init_shm_data: bool):
        self.page_items = ShmLinkedList(
            name="cpu_kv_cache_page_items",
            item_class=_CpuPageStatus,
            capacity=self.page_num,
            init_shm_data=init_shm_data,
        )
        self.page_hash_dict = ShmDict(
            name="cpu_kv_cache_hash",
            capacity=self.page_num * 2,
            init_shm_data=init_shm_data,
        )
        self.offload_page_indexes = IntList(
            name="cpu_kv_cache_offload_page_indexes",
            capacity=self.page_num * 2,
            init_shm_data=init_shm_data,
        )
        return


class _CpuPageStatus(_LinkedListItem):
    _pack_ = 4
    _fields_ = [
        ("status", ctypes.c_int),
        ("ref_count", ctypes.c_int),
        ("hash_key_low", ctypes.c_uint64),  # 128位key的低64位
        ("hash_key_high", ctypes.c_uint64),  # 128位key的高64位
    ]

    EMPTY = 0  # 空闲
    LOADING = 1  # 从 gpu buffer 加载到 cpu 的状态，或者是从磁盘加载到 cpu 的状态
    READY = 2  # 数据已经加载到 cpu ok 的状态

    def __init__(self):
        self.init()

    def init(self):
        super().init()
        self.ref_count = 0
        self.status = self.EMPTY
        self.hash_key = 0
        return

    @property
    def hash_key(self) -> int:
        """获取完整的128位key"""
        return (self.hash_key_high << 64) | self.hash_key_low

    @hash_key.setter
    def hash_key(self, value: int):
        """设置128位key"""
        self.hash_key_low = value & 0xFFFFFFFFFFFFFFFF
        self.hash_key_high = (value >> 64) & 0xFFFFFFFFFFFFFFFF

    def is_empty(self):
        return self.status == self.EMPTY

    def is_loading(self):
        return self.status == self.LOADING

    def is_ready(self):
        return self.status == self.READY

    def is_data_ready(self):
        """
        判断数据是否是填充ok的，可能包含多种状态下属于数据是可填充的状态。
        """
        return self.status >= self.READY

    def can_realloc(self, disk_offload_enable: bool):
        return (self.is_empty() or self.is_data_ready()) and self.ref_count == 0
