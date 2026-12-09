from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import RLock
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
    # 多 owner 候选列表：满足 >=95% 最大匹配长度的 (prefill_node, matched_char_count, last_insert_time) 元组。
    # 单 owner 或未命中时为空元组 ()，保持与旧 4 字段比较及 RPyC 协议的完全兼容。
    candidate_matches: tuple = ()


_OWNER_IDX_BITS = 24
_OWNER_IDX_MASK = (1 << _OWNER_IDX_BITS) - 1
_OWNER_MASK_SHIFT = _OWNER_IDX_BITS
_MAX_OWNER_COUNT = _OWNER_IDX_MASK


class _PromptCacheNode:
    """单字符边的 trie 节点：parent --edge_char--> self。

    ``owner_state`` 将 ``owner_mask``（高位移 16 位）与 ``last_owner_idx + 1``（低 16 位）
    压缩到单个整数槽位中：
      - ``owner_state == 0``：未分配；
      - ``0 < owner_state < (1 << 16)``：仅在途预占/relay（``owner_mask == 0``）；
      - ``owner_state >= (1 << 16)``：已提交，高位移位后为全部已提交 P-node 位掩码。
    """

    __slots__ = (
        "children",
        "parent",
        "edge_char",
        "owner_state",
        "last_insert_time",
        "last_time_mark",
    )

    def __init__(
        self,
        parent: Optional["_PromptCacheNode"] = None,
        edge_char: Optional[str] = None,
        owner_state: int = 0,
        last_insert_time: Optional[float] = None,
        last_time_mark: int = 0,
    ) -> None:
        self.children: Dict[str, "_PromptCacheNode"] = {}
        self.parent = parent
        self.edge_char = edge_char
        self.owner_state = owner_state
        self.last_insert_time = last_insert_time
        self.last_time_mark = last_time_mark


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
        # Hard admission ceiling when synchronous eviction is capped: guarantees strictly bounded
        # memory even if sustained write rates temporarily exceed background drain throughput.
        self._hard_node_cap: Optional[int] = (
            max_node_count + max(evict_node_batch, 4096)
            if (max_evict_per_insert is not None and max_node_count > 0)
            else None
        )
        self.root = _PromptCacheNode()
        self._node_count = 0
        self._pending_evict_target: Optional[int] = None
        self._leaf_lru: SortedDict[int, _PromptCacheNode] = SortedDict()
        self._lock = RLock()
        self._time_mark = 0
        # Compact P-node registry: 1 bit per prefill_node in node.owner_mask (zero per-node dict overhead).
        self._owner_to_bit: Dict[str, int] = {}
        self._bit_to_owner: list[str] = []

    def _get_or_alloc_owner_idx(self, prefill_node: str) -> int:
        idx = self._owner_to_bit.get(prefill_node)
        if idx is None:
            if len(self._bit_to_owner) >= _MAX_OWNER_COUNT:
                raise OverflowError(
                    f"PromptCacheTree exceeded maximum distinct prefill_node count ({_MAX_OWNER_COUNT}); "
                    "call clear() to reclaim owner slots"
                )
            idx = len(self._bit_to_owner)
            self._bit_to_owner.append(prefill_node)
            self._owner_to_bit[prefill_node] = idx
        return idx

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
            self._owner_to_bit.clear()
            self._bit_to_owner.clear()

    def insert_key(self, key: str, prefill_node: str, last_insert_time: Optional[float]) -> None:
        if not isinstance(key, str):
            raise TypeError(f"key must be str, got {type(key).__name__}")
        if prefill_node is None:
            raise ValueError("prefill_node must not be None")
        if self.max_node_count == 0:
            return
        insert_ts = time.monotonic() if last_insert_time is None else last_insert_time
        with self._lock:
            # Single-pass forward traversal: only pop from _leaf_lru when visiting an
            # existing leaf (which either transitions 0 -> 1 children on the next char
            # or remains the terminal leaf and is re-inserted once after the loop).
            # Non-leaf nodes never touch _leaf_lru, eliminating O(depth) SortedDict lookups.
            owner_idx = self._get_or_alloc_owner_idx(prefill_node)
            owner_bit_shifted = 1 << (owner_idx + _OWNER_MASK_SHIFT)
            owner_low = owner_idx + 1
            init_owner_state = owner_bit_shifted | owner_low
            node = self.root
            leaf_lru = self._leaf_lru
            tm = self._time_mark
            hard_cap = self._hard_node_cap
            added_nodes = 0
            child = None
            children = None
            node_cls = _PromptCacheNode
            key_len = len(key)
            for idx, ch in enumerate(key):
                children = node.children
                child = children.get(ch)
                if child is None:
                    rem = key_len - idx
                    if hard_cap is not None:
                        rem = min(rem, hard_cap - self._node_count)
                    if rem > 0:
                        tail = key[idx : idx + rem]
                        for tail_ch in tail:
                            tm += 1
                            child = node_cls(node, tail_ch, init_owner_state, insert_ts, tm)
                            node.children[tail_ch] = child
                            node = child
                        self._node_count += rem
                        added_nodes += rem
                    break
                if not child.children:
                    leaf_lru.pop(child.last_time_mark, None)
                tm += 1
                # Accumulate committed owners in upper bits without losing prior P-nodes.
                child.owner_state = ((child.owner_state & ~_OWNER_IDX_MASK) | owner_bit_shifted) | owner_low
                child.last_insert_time = insert_ts
                child.last_time_mark = tm
                node = child

            self._time_mark = tm
            if node is not self.root and not node.children:
                leaf_lru[node.last_time_mark] = node

            # Release local references before eviction so deleted nodes reclaim immediately
            # via reference counting even when cyclic GC is disabled.
            node = None
            child = None
            children = None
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
        committed (``owner_mask != 0``), relay (``last_insert_time is None`` with
        ``last_owner_idx >= 0``), or active speculative reservations.
        """
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        if not isinstance(key, str):
            raise TypeError(f"key must be str, got {type(key).__name__}")
        if prefill_node is None:
            raise ValueError("prefill_node must not be None")
        if ttl_s <= 0.0:
            raise ValueError(f"ttl_s must be > 0, got {ttl_s!r}")
        now = time.monotonic()
        reserve_ts = -(now + float(ttl_s))
        if self.max_node_count == 0:
            return reserve_ts
        with self._lock:
            owner_idx = self._get_or_alloc_owner_idx(prefill_node)
            spec_owner_state = owner_idx + 1
            node = self.root
            leaf_lru = self._leaf_lru
            tm = self._time_mark
            hard_cap = self._hard_node_cap
            added_nodes = 0
            child = None
            children = None
            node_cls = _PromptCacheNode
            key_len = len(key)
            for idx, ch in enumerate(key):
                children = node.children
                child = children.get(ch)
                if child is None:
                    rem = key_len - idx
                    if hard_cap is not None:
                        rem = min(rem, hard_cap - self._node_count)
                    if rem > 0:
                        tail = key[idx : idx + rem]
                        for tail_ch in tail:
                            tm += 1
                            child = node_cls(node, tail_ch, spec_owner_state, reserve_ts, tm)
                            node.children[tail_ch] = child
                            node = child
                        self._node_count += rem
                        added_nodes += rem
                    break
                if not child.children:
                    leaf_lru.pop(child.last_time_mark, None)
                if child.owner_state <= _OWNER_IDX_MASK:
                    ts = child.last_insert_time
                    if child.owner_state == 0 or (ts is not None and ts < 0.0 and -ts < now):
                        child.owner_state = spec_owner_state
                        child.last_insert_time = reserve_ts
                tm += 1
                child.last_time_mark = tm
                node = child

            self._time_mark = tm
            if node is not self.root and not node.children:
                leaf_lru[node.last_time_mark] = node

            node = None
            child = None
            children = None
            self._evict_if_needed(added_nodes=added_nodes)
        return reserve_ts

    def cancel_inflight_sampled(
        self,
        key: str,
        prefill_node: str,
        sample_stride: int,
        reserve_ts: float,
        *,
        prune_empty_leaves: bool = False,
    ) -> int:
        """Clear speculative nodes matching the exact ``(prefill_node, reserve_ts)`` token."""
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        if not isinstance(key, str):
            raise TypeError(f"key must be str, got {type(key).__name__}")
        if reserve_ts is None or reserve_ts >= 0.0:
            return 0
        cleared = 0
        with self._lock:
            owner_idx = self._owner_to_bit.get(prefill_node, -1)
            if owner_idx < 0:
                return 0
            spec_owner_state = owner_idx + 1
            node = self.root
            for ch in key:
                child = node.children.get(ch)
                if child is None:
                    break
                node = child
                if node.owner_state == spec_owner_state and node.last_insert_time == reserve_ts:
                    node.owner_state = 0
                    node.last_insert_time = None
                    cleared += 1
            if prune_empty_leaves:
                while node is not self.root and not node.children and node.owner_state == 0:
                    parent = node.parent
                    self._remove_leaf_node(node)
                    if parent is None:
                        break
                    node = parent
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
          - prefill_node 为非空 str：匹配停在非 root 节点，取该节点的最近写入 owner；
          - last_insert_time：命中节点最近一次由 prompt 插入更新的单调时钟时间戳；
          - candidate_matches：多 owner 时满足 >=95% 最大匹配长度的候选元组列表。
        """
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        if not isinstance(key, str):
            raise TypeError(f"key must be str, got {type(key).__name__}")
        now = time.monotonic()
        with self._lock:
            # 逐字符沿树向下查找，始终记录最深的有效节点（committed / relay / 未过期 speculative），
            # 仅在 owner_mask 变化时记录段尾，零 per-char 额外分配。
            node = self.root
            matched = 0
            best_node = None
            best_matched = 0
            best_insert_time = None
            best_owner_idx = -1
            prev_mask = 0
            prev_matched = 0
            prev_ts = None
            prev_owner_idx = -1
            segments = []
            for ch in key:
                child = node.children.get(ch)
                if child is None:
                    break
                node = child
                matched += 1
                state = node.owner_state
                eff_mask = state >> _OWNER_MASK_SHIFT
                if eff_mask != 0:
                    eff_ts = node.last_insert_time
                    owner_idx = (state & _OWNER_IDX_MASK) - 1
                    best_node = node
                    best_matched = matched
                    best_insert_time = eff_ts
                    best_owner_idx = owner_idx
                    if eff_mask != prev_mask:
                        if prev_mask != 0:
                            segments.append((prev_matched, prev_mask, prev_ts, prev_owner_idx))
                        prev_mask = eff_mask
                    prev_matched = matched
                    prev_ts = eff_ts
                    prev_owner_idx = owner_idx
                elif state != 0:
                    owner_idx = (state & _OWNER_IDX_MASK) - 1
                    ts = node.last_insert_time
                    if ts is None or ts >= 0.0:
                        eff_mask = 1 << owner_idx
                        best_node = node
                        best_matched = matched
                        best_insert_time = ts
                        best_owner_idx = owner_idx
                        if eff_mask != prev_mask:
                            if prev_mask != 0:
                                segments.append((prev_matched, prev_mask, prev_ts, prev_owner_idx))
                            prev_mask = eff_mask
                        prev_matched = matched
                        prev_ts = ts
                        prev_owner_idx = owner_idx
                    elif -ts >= now:
                        # 活跃在途预占：暴露 prefill_node 用于同节点汇聚，但 last_insert_time=None
                        # 保持 has_fresh_high_cache_hit=False。
                        eff_mask = 1 << owner_idx
                        best_node = node
                        best_matched = matched
                        best_insert_time = None
                        best_owner_idx = owner_idx
                        if eff_mask != prev_mask:
                            if prev_mask != 0:
                                segments.append((prev_matched, prev_mask, prev_ts, prev_owner_idx))
                            prev_mask = eff_mask
                        prev_matched = matched
                        prev_ts = None
                        prev_owner_idx = owner_idx

            if best_node is None or best_owner_idx < 0:
                return PromptCacheMatchResult(
                    prefill_node=None,
                    matched_char_count=0,
                    input_char_count=input_char_count,
                    last_insert_time=None,
                )
            if prev_mask != 0:
                segments.append((prev_matched, prev_mask, prev_ts, prev_owner_idx))

            bit_to_owner = self._bit_to_owner
            matched_char_count = min((best_matched - 1) * sample_stride + 1, input_char_count)
            primary_node = bit_to_owner[best_owner_idx]

            # Collect all owners achieving >= 95% of max matched_char_count.
            # Only the owner that wrote the node's timestamp inherits seg_ts; co-owners receive
            # None so one P-node's fresh insert never fabricates freshness for another P-node.
            min_qualifying_chars = matched_char_count * 0.95
            seen_mask = 0
            candidates = []
            for seg_matched, seg_mask, seg_ts, seg_owner_idx in reversed(segments):
                seg_chars = min((seg_matched - 1) * sample_stride + 1, input_char_count)
                if seg_chars < min_qualifying_chars:
                    break
                new_bits = seg_mask & ~seen_mask
                while new_bits:
                    lsb = new_bits & -new_bits
                    bit_idx = lsb.bit_length() - 1
                    owner_ts = seg_ts if bit_idx == seg_owner_idx else None
                    candidates.append((bit_to_owner[bit_idx], seg_chars, owner_ts))
                    new_bits ^= lsb
                seen_mask |= seg_mask

            candidate_matches = tuple(candidates) if len(candidates) > 1 else ()
            return PromptCacheMatchResult(
                prefill_node=primary_node,
                matched_char_count=matched_char_count,
                input_char_count=input_char_count,
                last_insert_time=best_insert_time,
                candidate_matches=candidate_matches,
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

    def has_pending_eviction(self) -> bool:
        return self._pending_evict_target is not None or self._node_count > self.max_node_count

    def drain_eviction(self, max_nodes: int = 64) -> int:
        """Evict up to ``max_nodes`` LRU leaves under ``self._lock`` toward the pending target.

        Called periodically by a background drain worker so excess eviction deferred
        from ``insert_key`` / ``reserve_sampled`` never causes long lock-hold spikes.
        """
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {max_nodes}")
        with self._lock:
            if self._node_count > self.max_node_count:
                target = max(0, self.max_node_count - self.evict_node_batch)
                if self._pending_evict_target is None or target < self._pending_evict_target:
                    self._pending_evict_target = target
            if self._pending_evict_target is None:
                return 0
            need = self._node_count - self._pending_evict_target
            if need <= 0:
                self._pending_evict_target = None
                return 0
            budget = min(need, max_nodes)
            removed = 0
            while removed < budget and self._leaf_lru:
                _, node = self._leaf_lru.peekitem(0)
                self._remove_leaf_node(node)
                removed += 1
            if self._node_count <= self._pending_evict_target or not self._leaf_lru:
                self._pending_evict_target = None
            return removed

    def _is_leaf(self, node: _PromptCacheNode) -> bool:
        return node is not self.root and not node.children

    def _gen_time_mark(self) -> int:
        self._time_mark += 1
        return self._time_mark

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
            # Strictly cap synchronous eviction per write so large prompts (e.g. klen=4000)
            # never stall concurrent reads; excess eviction is drained asynchronously.
            need = min(need, self.max_evict_per_insert)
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
