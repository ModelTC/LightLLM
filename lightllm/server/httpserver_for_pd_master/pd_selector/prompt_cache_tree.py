from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Lock, RLock
from typing import Dict, Optional

from sortedcontainers import SortedDict


@dataclass(slots=True)
class PromptCacheMatchResult:
    """prefix_match 的返回结果。"""

    # 匹配终点关联的 prefill 连接标识（connection_key），可区分同一服务的不同 DP 连接；
    # 匹配停在 root 时为 None。该标识记录历史处理位置，不保证 KV cache 仍然驻留。
    prefill_node: Optional[str]
    # 匹配到的原始 prompt 字符数：从 text[0] 到最后一个命中采样点（含）的连续前缀长度。
    matched_char_count: int
    # 输入 prompt 的原始字符数 len(text)。
    input_char_count: int
    # 命中节点最近一次由 prompt 插入更新的单调时钟时间戳；未命中时为 None。
    last_insert_time: Optional[float]


@dataclass(slots=True)
class _PromptCacheNode:
    """单字符边的 trie 节点：parent --edge_char--> self。"""

    children: Dict[str, "_PromptCacheNode"] = field(default_factory=dict)
    parent: Optional["_PromptCacheNode"] = None
    edge_char: Optional[str] = None
    last_prefill_node: Optional[str] = None
    last_insert_time: Optional[float] = None
    last_time_mark: int = 0


class PromptCacheTree:
    """
    用于 cache-aware 选点的 prompt 前缀缓存树。

    调用方先按 sample_stride 将 prompt 抽稀成 key，树再按单字符建树/匹配。
    整棵树节点数有上限；超限时按 LRU 从叶节点批量删除。
    """

    def __init__(
        self,
        sample_stride: int = 512,
        max_node_count: int = 1_000_000,
        evict_node_batch: int = 10_000,
        max_evict_per_insert: Optional[int] = None,
    ) -> None:
        """
        Args:
            sample_stride: 每隔多少个字符抽 1 个作为 trie key。
            max_node_count: 树中允许的最大节点数（不含 root）；超限时触发 LRU 驱逐。
            evict_node_batch: 每次驱逐时在超出量基础上额外腾出的节点缓冲数。
            max_evict_per_insert: 单次 insert_key 最多同步驱逐的节点数；为 None 时一次性驱逐完，
                设置正整数时将大批量驱逐分摊到连续写入中，避免长时间持有锁。
        """
        if sample_stride < 1:
            raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")
        if max_node_count < 0:
            raise ValueError(f"max_node_count must be >= 0, got {max_node_count}")
        if evict_node_batch < 1:
            raise ValueError(f"evict_node_batch must be >= 1, got {evict_node_batch}")
        if max_evict_per_insert is not None and max_evict_per_insert < 1:
            raise ValueError(f"max_evict_per_insert must be >= 1, got {max_evict_per_insert}")
        self.sample_stride = sample_stride
        self.max_node_count = max_node_count
        self.evict_node_batch = evict_node_batch
        self.max_evict_per_insert = max_evict_per_insert
        self.root = _PromptCacheNode()
        self._node_count = 0
        self._pending_evict_target: Optional[int] = None
        self._leaf_lru: SortedDict[int, _PromptCacheNode] = SortedDict()
        self._lock = RLock()
        self._time_mark_lock = Lock()

    def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        """将抽稀后的 prompt key 写入树，并关联到 prefill_node。

        路径上的节点会更新 last_prefill_node 与 LRU 时间戳；写入后若超
        max_node_count 会立即按 LRU 驱逐一批叶节点。

        Args:
            key: 已按 sample_stride 抽稀的 prompt key。
            prefill_node: 处理该 prompt 的 prefill 连接标识（connection_key），不可为 None。
            sample_stride: 调用方生成 key 时使用的抽样步长，必须与树配置一致。

        Raises:
            ValueError: prefill_node 为 None 时抛出。
        """
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        self.insert_key(key, prefill_node, time.monotonic())

    def clear(self) -> None:
        """Discard all cached prefix nodes and break reference cycles for GC-disabled servers."""
        with self._lock:
            # 显式断开 parent/children 双向引用，使节点在关闭循环 GC 时也能靠引用计数立即回收。
            stack = [self.root]
            while stack:
                cur = stack.pop()
                if cur.children:
                    stack.extend(cur.children.values())
                    cur.children.clear()
                cur.parent = None
            self.root = _PromptCacheNode()
            self._node_count = 0
            self._pending_evict_target = None
            self._leaf_lru.clear()

    def insert_key(self, key: str, prefill_node: str, last_insert_time: Optional[float]) -> None:
        if prefill_node is None:
            raise ValueError("prefill_node must not be None")
        insert_ts = time.monotonic() if last_insert_time is None else last_insert_time
        with self._lock:
            # 使用循环沿 key 向下构建路径，避免 key 很长时递归层数超过 Python
            # 调用栈上限。path 按访问顺序保存根节点和每个命中的子节点，后面
            # 通过逆序遍历模拟原递归实现从终点逐层返回根节点的过程。
            node = self.root
            path = [self.root]
            added_nodes = 0
            for ch in key:
                child = node.children.get(ch)
                if child is None:
                    child = _PromptCacheNode(
                        parent=node,
                        edge_char=ch,
                        last_insert_time=insert_ts,
                    )
                    child.last_time_mark = self._gen_time_mark()
                    node.children[ch] = child
                    self._node_count += 1
                    added_nodes += 1
                node = child
                path.append(node)

            # 逆序遍历路径：终点叶节点先进入 LRU，祖先随后移除自己的旧叶节点
            # 记录。该顺序与原递归 finally 块的回溯顺序一致，可以保证新增分支
            # 后，已经变成非叶节点的父节点不会残留在 _leaf_lru 中。
            for node in reversed(path):
                if node is not self.root:
                    node.last_prefill_node = prefill_node
                    node.last_insert_time = insert_ts
                if node.last_time_mark in self._leaf_lru:
                    self._leaf_lru.pop(node.last_time_mark, None)
                node.last_time_mark = self._gen_time_mark()
                if self._is_leaf(node):
                    self._leaf_lru[node.last_time_mark] = node

            # 驱逐前释放临时路径和最后一个 child 持有的节点引用，使随后从树中
            # 删除的节点可以立即回收，不必等到 insert_sampled 返回后再释放。
            path.clear()
            child = None
            self._evict_if_needed(added_nodes=added_nodes)

    def reserve_sampled(
        self,
        key: str,
        prefill_node: str,
        sample_stride: int,
        ttl_s: float,
    ) -> float:
        """Speculatively reserve a sampled prompt prefix for an in-flight prefill request.

        Uses a negative monotonic expiry sentinel ``reserve_ts = -(now + ttl_s)`` in
        ``last_insert_time`` (zero extra memory per trie node). Only populates nodes that
        are unassigned or hold an expired speculative reservation; never overwrites
        committed (``last_insert_time >= 0``), relay (``last_insert_time is None`` with
        ``last_prefill_node is not None``), or active speculative reservations.
        """
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        if prefill_node is None:
            raise ValueError("prefill_node must not be None")
        if ttl_s <= 0.0:
            raise ValueError(f"ttl_s must be > 0, got {ttl_s!r}")
        now = time.monotonic()
        reserve_ts = -(now + float(ttl_s))
        with self._lock:
            node = self.root
            path = [self.root]
            added_nodes = 0
            for ch in key:
                child = node.children.get(ch)
                if child is None:
                    child = _PromptCacheNode(
                        parent=node,
                        edge_char=ch,
                        last_prefill_node=prefill_node,
                        last_insert_time=reserve_ts,
                    )
                    child.last_time_mark = self._gen_time_mark()
                    node.children[ch] = child
                    self._node_count += 1
                    added_nodes += 1
                node = child
                path.append(node)

            for node in reversed(path):
                if node is not self.root:
                    ts = node.last_insert_time
                    is_unassigned = node.last_prefill_node is None
                    is_expired_speculative = ts is not None and ts < 0.0 and -ts < now
                    if is_unassigned or is_expired_speculative:
                        node.last_prefill_node = prefill_node
                        node.last_insert_time = reserve_ts
                if node.last_time_mark in self._leaf_lru:
                    self._leaf_lru.pop(node.last_time_mark, None)
                node.last_time_mark = self._gen_time_mark()
                if self._is_leaf(node):
                    self._leaf_lru[node.last_time_mark] = node

            path.clear()
            child = None
            self._evict_if_needed(added_nodes=added_nodes)
        return reserve_ts

    def cancel_inflight_sampled(
        self,
        key: str,
        prefill_node: str,
        sample_stride: int,
        reserve_ts: float,
    ) -> int:
        """Clear speculative nodes matching the exact ``(prefill_node, reserve_ts)`` token."""
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        if reserve_ts is None or reserve_ts >= 0.0:
            return 0
        cleared = 0
        with self._lock:
            node = self.root
            for ch in key:
                child = node.children.get(ch)
                if child is None:
                    break
                node = child
                if node.last_prefill_node == prefill_node and node.last_insert_time == reserve_ts:
                    node.last_prefill_node = None
                    node.last_insert_time = None
                    cleared += 1
        return cleared

    def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        """匹配已经按 sample_stride 抽稀的 prompt key。

        Args:
            key: 已按 sample_stride 抽稀的 prompt key。
            input_char_count: 原始 prompt 的字符数。
            sample_stride: 调用方生成 key 时使用的抽样步长，必须与树配置一致。

        返回说明：
          - matched_char_count：匹配到的原始 prompt 字符数；
          - input_char_count：原始 prompt 字符数；
          - prefill_node 为 None：匹配停在 root（无任何 key 字符命中）；
          - prefill_node 为非空 str：匹配停在非 root 节点，取该节点的 last_prefill_node；
          - last_insert_time：命中节点最近一次由 prompt 插入更新的单调时钟时间戳。
        """
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        now = time.monotonic()
        with self._lock:
            # 逐字符沿树向下查找，始终记录最深的有效节点（committed / relay / 未过期 speculative）。
            node = self.root
            matched = 0
            best_node = None
            best_matched = 0
            best_insert_time = None
            for ch in key:
                child = node.children.get(ch)
                if child is None:
                    break
                node = child
                matched += 1
                if node.last_prefill_node is not None:
                    ts = node.last_insert_time
                    if ts is None or ts >= 0.0:
                        best_node = node
                        best_matched = matched
                        best_insert_time = ts
                    elif -ts >= now:
                        # 活跃在途预占：暴露 prefill_node 用于同节点汇聚，但 last_insert_time=None
                        # 保持 has_fresh_high_cache_hit=False。
                        best_node = node
                        best_matched = matched
                        best_insert_time = None

            if best_node is None:
                return PromptCacheMatchResult(
                    prefill_node=None,
                    matched_char_count=0,
                    input_char_count=input_char_count,
                    last_insert_time=None,
                )
            matched_char_count = min((best_matched - 1) * sample_stride + 1, input_char_count)
            return PromptCacheMatchResult(
                prefill_node=best_node.last_prefill_node,
                matched_char_count=matched_char_count,
                input_char_count=input_char_count,
                last_insert_time=best_insert_time,
            )

    def evict_lru_nodes(self) -> int:
        """节点数超上限时，按 LRU 从叶节点批量删除。

        删除数量为 ``_node_count - max_node_count + evict_node_batch``，
        使节点数降到 max_node_count 以下并留出缓冲。

        Returns:
            实际删除的叶节点数量；未超上限时返回 0。
        """
        with self._lock:
            if self._node_count <= self.max_node_count:
                return 0
            need = self._node_count - self.max_node_count + self.evict_node_batch
            removed = 0
            while removed < need and self._leaf_lru:
                _, node = self._leaf_lru.peekitem(0)
                self._remove_leaf_node(node)
                removed += 1
            self._pending_evict_target = None
            return removed

    def _is_leaf(self, node: _PromptCacheNode) -> bool:
        return node is not self.root and not node.children

    def _gen_time_mark(self) -> int:
        with self._time_mark_lock:
            time_mark = getattr(self, "_time_mark", -1) + 1
            self._time_mark = time_mark
            return time_mark

    def _evict_if_needed(self, added_nodes: int = 0) -> None:
        if self._node_count > self.max_node_count:
            target = max(0, self.max_node_count - self.evict_node_batch)
            if self._pending_evict_target is None or target < self._pending_evict_target:
                self._pending_evict_target = target
        if self._pending_evict_target is None:
            return
        need = self._node_count - self._pending_evict_target
        if need <= 0:
            self._pending_evict_target = None
            return
        if self.max_evict_per_insert is not None and self.max_node_count > 0:
            # 每次至少驱逐 max(max_evict_per_insert, added_nodes) 个节点，既保证单次持锁时间有界，
            # 又保证节点总数单调下降直至完成整批驱逐目标。
            budget = max(self.max_evict_per_insert, added_nodes)
            need = min(need, budget)
        removed = 0
        while removed < need and self._leaf_lru:
            _, node = self._leaf_lru.peekitem(0)
            self._remove_leaf_node(node)
            removed += 1
        if self._node_count <= self._pending_evict_target or not self._leaf_lru:
            self._pending_evict_target = None

    def _remove_leaf_node(self, node: _PromptCacheNode) -> None:
        assert self._is_leaf(node)
        parent = node.parent
        assert parent is not None and node.edge_char is not None

        self._leaf_lru.pop(node.last_time_mark, None)
        parent.children.pop(node.edge_char, None)
        # 断开与父节点的双向引用，避免留下循环引用；即使关闭循环 GC 也能靠引用计数立即释放内存。
        node.parent = None
        node.children.clear()
        self._node_count -= 1
        if self._is_leaf(parent):
            self._leaf_lru[parent.last_time_mark] = parent
