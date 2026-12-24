"""纯 4 KiB 页面分配器：只管理空闲页栈与单调递增版本号，不做 SHM 读写。"""

from typing import Iterable, List, Tuple


class ShmPageManager:
    """管理空闲 4 KiB 页面与分片单调递增版本号。

    本类位于内部信任域，不维护未提交页面表，也不涉及 SHM 映射或数据读写；
    调用方负责加锁，并在操作失败、连接断开或 LRU 淘汰时调用 ``release`` 归还页面。
    """

    def __init__(self, num_pages: int):
        assert num_pages >= 0, f"num_pages must be non-negative, got {num_pages}"
        self.num_pages = int(num_pages)
        # 按降序存放空闲页号，使 pop() 能以 O(1) 优先分配升序页号
        self._free_pages: List[int] = list(range(self.num_pages - 1, -1, -1))
        self._next_generation = 1

    @property
    def free_count(self) -> int:
        """返回当前空闲页数量。"""
        return len(self._free_pages)

    def alloc(self, page_count: int) -> Tuple[Tuple[int, ...], int]:
        """分配 ``page_count`` 个页面并返回 ``(page_indexes, 单调递增版本号)``；空闲页不足时返回 ``((), 0)``。"""
        page_count = int(page_count)
        assert page_count > 0, f"page_count must be positive, got {page_count}"
        if len(self._free_pages) < page_count:
            return ((), 0)
        page_indexes = tuple(self._free_pages.pop() for _ in range(page_count))
        generation = self._next_generation
        self._next_generation += 1
        return (page_indexes, generation)

    def release(self, page_indexes: Iterable[int]) -> None:
        """将 ``page_indexes`` 归还到空闲页栈（不校验版本号，用于写失败、断连清理或 LRU 淘汰）。"""
        pages = [int(p) for p in page_indexes]
        if not pages:
            return
        assert all(
            0 <= p < self.num_pages for p in pages
        ), f"Invalid page_indexes for num_pages={self.num_pages}: {pages}"
        self._free_pages.extend(pages)

    def clear(self) -> None:
        """清空页管理器状态（服务关闭时调用）。"""
        self.num_pages = 0
        self._free_pages.clear()
