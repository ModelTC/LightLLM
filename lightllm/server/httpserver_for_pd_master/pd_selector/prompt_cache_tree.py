from __future__ import annotations

import hashlib
import math
import struct
import time
from dataclasses import dataclass
from threading import RLock
from typing import Dict, Optional, Sequence, Tuple, Union

from sortedcontainers import SortedDict

try:
    import xxhash as _xxhash

    _xxh3_64_digest = _xxhash.xxh3_64_digest
except ImportError:
    _xxh3_64_digest = None

_BLOCK_HASH_BYTES = 8
_BLOCK_UNPACK_FMT_PREFIX = "<"


def sample_prompt_key(prompt: str, sample_stride: int) -> bytes:
    """Hash each ``sample_stride``-character block of ``prompt`` into an 8-byte digest.

    Uses ``xxhash.xxh3_64_digest`` when installed (~4x faster on 512K-char prompts),
    falling back to 64-bit BLAKE2b. Returns packed 8-byte digests so fixed template headers
    or sparse periodic characters can never false-match distinct prompts.
    """
    if sample_stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be str, got {type(prompt).__name__}")
    if not prompt:
        return b""
    xxh3 = _xxh3_64_digest
    if xxh3 is not None:
        if prompt.isascii():
            raw = memoryview(prompt.encode("ascii"))
            return b"".join(xxh3(raw[i : i + sample_stride]) for i in range(0, len(raw), sample_stride))
        return b"".join(
            xxh3(prompt[i : i + sample_stride].encode("utf-8", "surrogatepass"))
            for i in range(0, len(prompt), sample_stride)
        )
    blake2b = hashlib.blake2b
    if prompt.isascii():
        raw = memoryview(prompt.encode("ascii"))
        return b"".join(
            blake2b(raw[i : i + sample_stride], digest_size=_BLOCK_HASH_BYTES).digest()
            for i in range(0, len(raw), sample_stride)
        )
    return b"".join(
        blake2b(
            prompt[i : i + sample_stride].encode("utf-8", "surrogatepass"),
            digest_size=_BLOCK_HASH_BYTES,
        ).digest()
        for i in range(0, len(prompt), sample_stride)
    )


def _unpack_sampled_key(key: Union[str, bytes]) -> Tuple[Sequence[Union[str, int]], bool]:
    """Normalize a sampled key into edge tokens and whether it uses full-block hashing.

    - ``bytes``: packed 64-bit little-endian block hashes from ``sample_prompt_key`` -> ``(tuple[int, ...], True)``.
    - ``str``: legacy character-sampled key (preserved for direct tree unit tests) -> ``(str, False)``.
    """
    if isinstance(key, bytes):
        key_bytes_len = len(key)
        if key_bytes_len % _BLOCK_HASH_BYTES != 0:
            raise ValueError(
                f"bytes key length must be a multiple of {_BLOCK_HASH_BYTES}, got {key_bytes_len}"
            )
        block_count = key_bytes_len // _BLOCK_HASH_BYTES
        if block_count == 0:
            return (), True
        return struct.unpack(f"<{block_count}Q", key), True
    if isinstance(key, str):
        return key, False
    raise TypeError(f"key must be str or bytes, got {type(key).__name__}")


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
    """单边 trie 节点：parent --edge_char--> self（edge_char 为 64-bit 块哈希 int 或兼容旧测试的单字符 str）。

    ``owner_state`` 将 ``owner_mask``（高位移 24 位）与 ``last_owner_idx + 1``（低 24 位）
    压缩到单个整数槽位中：
      - ``owner_state == 0``：未分配；
      - ``0 < owner_state <= _OWNER_IDX_MASK``：仅在途预占/relay（``owner_mask == 0``）；
      - ``owner_state > _OWNER_IDX_MASK``：已提交，高位移位后为全部已提交 P-node 位掩码。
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
        edge_char: Optional[Union[str, int]] = None,
        owner_state: int = 0,
        last_insert_time: Optional[float] = None,
        last_time_mark: int = 0,
    ) -> None:
        self.children: Dict[Union[str, int], "_PromptCacheNode"] = {}
        self.parent = parent
        self.edge_char = edge_char
        self.owner_state = owner_state
        self.last_insert_time = last_insert_time
        self.last_time_mark = last_time_mark


class PromptCacheTree:
    """
    用于 cache-aware 选点的 prompt 前缀缓存树。

    调用方先按 sample_stride 对 prompt 做分块哈希（``sample_prompt_key``），树再逐块建树/匹配。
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
            sample_stride: 每隔多少个字符分块做一次前缀树 key。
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
            max_node_count + max(evict_node_batch, min(4096, max_node_count))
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
        # Epoch bitmask of disconnected/restarted P-node owner bits masked out in O(1).
        self._stale_owner_mask: int = 0
        # Side table tracking active per-request speculative reservations (S1 refcounting)
        # only on nodes that are currently speculatively reserved (zero memory overhead on committed nodes).
        self._node_inflight: Dict[_PromptCacheNode, Dict[float, int]] = {}
        self._active_reserve_tokens: set[float] = set()
        # O(1)-detached obsolete trie roots and old index containers reclaimed incrementally
        # in drain_eviction() so disconnecting the last owner never blocks the lock.
        self._detached_dispose_stack: list[_PromptCacheNode] = []
        self._detached_containers: list = []

    def _get_or_alloc_owner_idx(self, prefill_node: str) -> int:
        idx = self._owner_to_bit.get(prefill_node)
        if idx is None:
            if len(self._bit_to_owner) >= _MAX_OWNER_COUNT:
                if self._stale_owner_mask:
                    self._compact_stale_owners_locked()
            if len(self._bit_to_owner) >= _MAX_OWNER_COUNT:
                raise OverflowError(
                    f"PromptCacheTree exceeded maximum distinct prefill_node count ({_MAX_OWNER_COUNT}); "
                    "call clear() to reclaim owner slots"
                )
            idx = len(self._bit_to_owner)
            self._bit_to_owner.append(prefill_node)
            self._owner_to_bit[prefill_node] = idx
        return idx

    def invalidate_owner(self, prefill_node: str) -> bool:
        """O(1) epoch-invalidate all cached/speculative owner bits for a disconnected or restarted P-node."""
        if not prefill_node:
            return False
        with self._lock:
            old_idx = self._owner_to_bit.pop(prefill_node, None)
            if old_idx is None:
                return False
            self._stale_owner_mask |= 1 << old_idx
            # If no live owners remain, detach the root in O(1) and reclaim nodes incrementally
            # via drain_eviction() so disconnect never blocks the tree lock on a full walk.
            if not self._owner_to_bit and self._node_count > 0:
                old_root = self.root
                old_lru = self._leaf_lru
                old_inflight = self._node_inflight
                self.root = _PromptCacheNode()
                self._node_count = 0
                self._pending_evict_target = None
                self._leaf_lru = SortedDict()
                self._owner_to_bit = {}
                self._bit_to_owner = []
                self._stale_owner_mask = 0
                self._node_inflight = {}
                self._active_reserve_tokens = set()
                if old_lru:
                    self._detached_containers.append(old_lru)
                if old_inflight:
                    self._detached_containers.append(old_inflight)
                self._detached_dispose_stack.append(old_root)
                return True
            return True

    def _compact_stale_owners_locked(self) -> None:
        """Compact live owner bit indices to reclaim stale bit positions after many P-node reconnects."""
        stale_mask = self._stale_owner_mask
        if not stale_mask:
            return
        old_to_new: Dict[int, int] = {}
        new_bit_to_owner: list[str] = []
        new_owner_to_bit: Dict[str, int] = {}
        for owner_key, old_idx in self._owner_to_bit.items():
            new_idx = len(new_bit_to_owner)
            new_bit_to_owner.append(owner_key)
            new_owner_to_bit[owner_key] = new_idx
            old_to_new[old_idx] = new_idx

        stack = list(self.root.children.values())
        while stack:
            cur = stack.pop()
            if cur.children:
                stack.extend(cur.children.values())
            state = cur.owner_state
            if state == 0:
                continue
            raw_mask = (state >> _OWNER_MASK_SHIFT) & ~stale_mask
            old_low_idx = (state & _OWNER_IDX_MASK) - 1
            if raw_mask != 0:
                new_mask = 0
                bits = raw_mask
                while bits:
                    lsb = bits & -bits
                    old_bit = lsb.bit_length() - 1
                    mapped = old_to_new.get(old_bit)
                    if mapped is not None:
                        new_mask |= 1 << mapped
                    bits ^= lsb
                if new_mask == 0:
                    cur.owner_state = 0
                    cur.last_insert_time = None
                else:
                    new_low = old_to_new.get(old_low_idx)
                    if new_low is None:
                        new_low = (new_mask & -new_mask).bit_length() - 1
                        cur.last_insert_time = None
                    cur.owner_state = (new_mask << _OWNER_MASK_SHIFT) | (new_low + 1)
            else:
                new_low = old_to_new.get(old_low_idx)
                if new_low is None:
                    cur.owner_state = 0
                    cur.last_insert_time = None
                else:
                    cur.owner_state = new_low + 1

        if self._node_inflight:
            dead_nodes = []
            for n, inflight in self._node_inflight.items():
                remapped = {tok: old_to_new[oid] for tok, oid in inflight.items() if oid in old_to_new}
                if remapped:
                    self._node_inflight[n] = remapped
                else:
                    dead_nodes.append(n)
            for n in dead_nodes:
                self._node_inflight.pop(n, None)

        self._bit_to_owner = new_bit_to_owner
        self._owner_to_bit = new_owner_to_bit
        self._stale_owner_mask = 0

    def insert_sampled(self, key: Union[str, bytes], prefill_node: str, sample_stride: int) -> None:
        """将抽样/分块哈希后的 prompt key 写入树，并关联到 prefill_node。"""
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
            self._stale_owner_mask = 0
            self._node_inflight.clear()
            self._active_reserve_tokens.clear()
            self._drain_detached_roots_locked(max_nodes=None)

    def insert_key(self, key: Union[str, bytes], prefill_node: str, last_insert_time: Optional[float]) -> None:
        tokens, _ = _unpack_sampled_key(key)
        if prefill_node is None:
            raise ValueError("prefill_node must not be None")
        if self.max_node_count == 0:
            return
        insert_ts = time.monotonic() if last_insert_time is None else last_insert_time
        with self._lock:
            # Single-pass forward traversal: only pop from _leaf_lru when visiting an
            # existing leaf (which either transitions 0 -> 1 children on the next token
            # or remains the terminal leaf and is re-inserted once after the loop).
            owner_idx = self._get_or_alloc_owner_idx(prefill_node)
            owner_bit_shifted = 1 << (owner_idx + _OWNER_MASK_SHIFT)
            owner_low = owner_idx + 1
            init_owner_state = owner_bit_shifted | owner_low
            stale_mask = self._stale_owner_mask
            node = self.root
            leaf_lru = self._leaf_lru
            node_inflight = self._node_inflight
            tm = self._time_mark
            hard_cap = self._hard_node_cap
            added_nodes = 0
            child = None
            children = None
            node_cls = _PromptCacheNode
            key_len = len(tokens)
            for idx, edge in enumerate(tokens):
                children = node.children
                child = children.get(edge)
                if child is None:
                    rem = key_len - idx
                    if hard_cap is not None:
                        rem = min(rem, hard_cap - self._node_count)
                    if rem > 0:
                        tail = tokens[idx : idx + rem]
                        for tail_edge in tail:
                            tm += 1
                            child = node_cls(node, tail_edge, init_owner_state, insert_ts, tm)
                            node.children[tail_edge] = child
                            node = child
                        self._node_count += rem
                        added_nodes += rem
                    break
                if not child.children:
                    leaf_lru.pop(child.last_time_mark, None)
                if node_inflight:
                    node_inflight.pop(child, None)
                tm += 1
                # Accumulate live committed owners in upper bits while stripping invalidated bits.
                if stale_mask == 0:
                    child.owner_state = ((child.owner_state & ~_OWNER_IDX_MASK) | owner_bit_shifted) | owner_low
                else:
                    live_mask = (child.owner_state >> _OWNER_MASK_SHIFT) & ~stale_mask
                    child.owner_state = ((live_mask << _OWNER_MASK_SHIFT) | owner_bit_shifted) | owner_low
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

    def _alloc_unique_reserve_ts_locked(self, now: float, ttl_s: float) -> float:
        if len(self._active_reserve_tokens) > 4096:
            self._active_reserve_tokens = {tok for tok in self._active_reserve_tokens if -tok >= now}
        reserve_ts = -(now + float(ttl_s))
        while reserve_ts in self._active_reserve_tokens:
            reserve_ts = math.nextafter(reserve_ts, -math.inf)
        self._active_reserve_tokens.add(reserve_ts)
        return reserve_ts

    def reserve_sampled(
        self,
        key: Union[str, bytes],
        prefill_node: str,
        sample_stride: int,
        ttl_s: float,
    ) -> float:
        """Speculatively reserve a sampled prompt prefix for an in-flight prefill request.

        Tracks concurrent per-request reservations via ``_node_inflight`` so cancelling one
        request never erases another in-flight request's active reservation on a shared prefix.
        """
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        tokens, _ = _unpack_sampled_key(key)
        if prefill_node is None:
            raise ValueError("prefill_node must not be None")
        if ttl_s <= 0.0:
            raise ValueError(f"ttl_s must be > 0, got {ttl_s!r}")
        now = time.monotonic()
        if self.max_node_count == 0:
            return -(now + float(ttl_s))
        with self._lock:
            reserve_ts = self._alloc_unique_reserve_ts_locked(now, ttl_s)
            owner_idx = self._get_or_alloc_owner_idx(prefill_node)
            spec_owner_state = owner_idx + 1
            stale_mask = self._stale_owner_mask
            node = self.root
            leaf_lru = self._leaf_lru
            node_inflight = self._node_inflight
            tm = self._time_mark
            hard_cap = self._hard_node_cap
            added_nodes = 0
            child = None
            children = None
            node_cls = _PromptCacheNode
            key_len = len(tokens)
            for idx, edge in enumerate(tokens):
                children = node.children
                child = children.get(edge)
                if child is None:
                    rem = key_len - idx
                    if hard_cap is not None:
                        rem = min(rem, hard_cap - self._node_count)
                    if rem > 0:
                        tail = tokens[idx : idx + rem]
                        for tail_edge in tail:
                            tm += 1
                            child = node_cls(node, tail_edge, spec_owner_state, reserve_ts, tm)
                            node.children[tail_edge] = child
                            node_inflight[child] = {reserve_ts: owner_idx}
                            node = child
                        self._node_count += rem
                        added_nodes += rem
                    break
                if not child.children:
                    leaf_lru.pop(child.last_time_mark, None)
                live_committed_mask = (child.owner_state >> _OWNER_MASK_SHIFT) & ~stale_mask
                if live_committed_mask == 0:
                    ts = child.last_insert_time
                    low_idx = (child.owner_state & _OWNER_IDX_MASK) - 1
                    is_stale_low = low_idx >= 0 and bool((1 << low_idx) & stale_mask)
                    is_relay = (
                        child.owner_state != 0
                        and child.owner_state <= _OWNER_IDX_MASK
                        and not is_stale_low
                        and (ts is None or ts >= 0.0)
                    )
                    if not is_relay:
                        inflight = node_inflight.get(child)
                        if inflight is None:
                            inflight = {}
                            # Preserve any existing active non-stale speculative reservation on this node.
                            if (
                                child.owner_state != 0
                                and child.owner_state <= _OWNER_IDX_MASK
                                and not is_stale_low
                                and ts is not None
                                and ts < 0.0
                                and -ts >= now
                            ):
                                inflight[ts] = low_idx
                            node_inflight[child] = inflight
                        else:
                            expired_or_stale = [
                                tok
                                for tok, oid in inflight.items()
                                if -tok < now or bool((1 << oid) & stale_mask)
                            ]
                            for tok in expired_or_stale:
                                inflight.pop(tok, None)
                        inflight[reserve_ts] = owner_idx
                        if (
                            child.owner_state == 0
                            or child.owner_state > _OWNER_IDX_MASK
                            or is_stale_low
                            or ts is None
                            or (ts < 0.0 and -ts < now)
                        ):
                            child.owner_state = spec_owner_state
                            child.last_insert_time = reserve_ts
                        elif ts < 0.0 and reserve_ts < ts:
                            # Extend speculative expiry so shared prefix stays alive for the longest in-flight req.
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
        key: Union[str, bytes],
        prefill_node: str,
        sample_stride: int,
        reserve_ts: float,
        *,
        prune_empty_leaves: bool = False,
    ) -> int:
        """Release one request's speculative reservation without erasing concurrent reservations."""
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        tokens, _ = _unpack_sampled_key(key)
        if reserve_ts is None or reserve_ts >= 0.0:
            return 0
        now = time.monotonic()
        cleared = 0
        with self._lock:
            self._active_reserve_tokens.discard(reserve_ts)
            owner_idx = self._owner_to_bit.get(prefill_node, -1)
            stale_mask = self._stale_owner_mask
            spec_owner_state = (owner_idx + 1) if owner_idx >= 0 else -1
            node_inflight = self._node_inflight
            node = self.root
            for edge in tokens:
                child = node.children.get(edge)
                if child is None:
                    break
                node = child
                live_committed_mask = (node.owner_state >> _OWNER_MASK_SHIFT) & ~stale_mask
                if live_committed_mask != 0:
                    node_inflight.pop(node, None)
                    continue
                inflight = node_inflight.get(node)
                if inflight is not None:
                    removed_tok = inflight.pop(reserve_ts, None)
                    expired_or_stale = [
                        tok for tok, oid in inflight.items() if -tok < now or bool((1 << oid) & stale_mask)
                    ]
                    for tok in expired_or_stale:
                        inflight.pop(tok, None)
                    if inflight:
                        # Another concurrent request still reserves this node; promote its active reservation.
                        best_tok = min(inflight)
                        best_oid = inflight[best_tok]
                        node.owner_state = best_oid + 1
                        node.last_insert_time = best_tok
                        continue
                    node_inflight.pop(node, None)
                    if removed_tok is not None and (
                        node.owner_state <= _OWNER_IDX_MASK
                        and node.last_insert_time is not None
                        and node.last_insert_time < 0.0
                    ):
                        node.owner_state = 0
                        node.last_insert_time = None
                        cleared += 1
                elif spec_owner_state > 0 and node.owner_state == spec_owner_state and node.last_insert_time == reserve_ts:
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

    def prefix_match_sampled(
        self, key: Union[str, bytes], input_char_count: int, sample_stride: int
    ) -> PromptCacheMatchResult:
        """匹配已经按 sample_stride 分块哈希（或兼容单字符抽样）的 prompt key。"""
        assert (
            sample_stride == self.sample_stride
        ), f"sample_stride mismatch: tree={self.sample_stride}, input={sample_stride}"
        tokens, is_block_hashed = _unpack_sampled_key(key)
        now = time.monotonic()
        with self._lock:
            stale_mask = self._stale_owner_mask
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
            if stale_mask == 0:
                # Zero-overhead steady-state hot loop: cache mask constants locally and defer
                # last_insert_time / owner_idx extraction until an owner-mask transition or exit.
                owner_mask_shift = _OWNER_MASK_SHIFT
                owner_idx_mask = _OWNER_IDX_MASK
                prev_node = None
                prev_is_spec = False
                prev_committed_state = -1
                fast_run = False
                for edge in tokens:
                    try:
                        node = node.children[edge]
                    except KeyError:
                        break
                    matched += 1
                    state = node.owner_state
                    if state == prev_committed_state:
                        continue
                    if fast_run:
                        prev_node = node.parent
                        prev_matched = matched - 1
                        fast_run = False
                        prev_committed_state = -1
                    eff_mask = state >> owner_mask_shift
                    if eff_mask != 0:
                        if eff_mask != prev_mask:
                            if prev_mask != 0:
                                segments.append(
                                    (
                                        prev_matched,
                                        prev_mask,
                                        None if prev_is_spec else prev_node.last_insert_time,
                                        (prev_node.owner_state & owner_idx_mask) - 1,
                                    )
                                )
                            prev_mask = eff_mask
                        prev_node = node
                        prev_matched = matched
                        prev_is_spec = False
                        prev_committed_state = state
                        fast_run = True
                    elif state != 0:
                        ts = node.last_insert_time
                        if ts is None or ts >= 0.0:
                            eff_mask = 1 << ((state & owner_idx_mask) - 1)
                            if eff_mask != prev_mask:
                                if prev_mask != 0:
                                    segments.append(
                                        (
                                            prev_matched,
                                            prev_mask,
                                            None if prev_is_spec else prev_node.last_insert_time,
                                            (prev_node.owner_state & owner_idx_mask) - 1,
                                        )
                                    )
                                prev_mask = eff_mask
                            prev_node = node
                            prev_matched = matched
                            prev_is_spec = False
                        elif -ts >= now:
                            eff_mask = 1 << ((state & owner_idx_mask) - 1)
                            if eff_mask != prev_mask:
                                if prev_mask != 0:
                                    segments.append(
                                        (
                                            prev_matched,
                                            prev_mask,
                                            None if prev_is_spec else prev_node.last_insert_time,
                                            (prev_node.owner_state & owner_idx_mask) - 1,
                                        )
                                    )
                                prev_mask = eff_mask
                            prev_node = node
                            prev_matched = matched
                            prev_is_spec = True
                if fast_run:
                    prev_node = node
                    prev_matched = matched
                if prev_node is not None:
                    best_node = prev_node
                    best_matched = prev_matched
                    best_owner_idx = (prev_node.owner_state & owner_idx_mask) - 1
                    best_insert_time = None if prev_is_spec else prev_node.last_insert_time
                    prev_ts = best_insert_time
                    prev_owner_idx = best_owner_idx
            else:
                live_mask_inv = ~stale_mask
                for edge in tokens:
                    child = node.children.get(edge)
                    if child is None:
                        break
                    node = child
                    matched += 1
                    state = node.owner_state
                    eff_mask = (state >> _OWNER_MASK_SHIFT) & live_mask_inv
                    if eff_mask != 0:
                        raw_owner_idx = (state & _OWNER_IDX_MASK) - 1
                        if raw_owner_idx >= 0 and ((1 << raw_owner_idx) & eff_mask) != 0:
                            owner_idx = raw_owner_idx
                            eff_ts = node.last_insert_time
                        else:
                            owner_idx = (eff_mask & -eff_mask).bit_length() - 1
                            eff_ts = None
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
                    elif state != 0 and state <= _OWNER_IDX_MASK:
                        owner_idx = (state & _OWNER_IDX_MASK) - 1
                        if owner_idx < 0 or ((1 << owner_idx) & stale_mask) != 0:
                            continue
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
            if is_block_hashed:
                matched_char_count = min(best_matched * sample_stride, input_char_count)
            else:
                matched_char_count = min((best_matched - 1) * sample_stride + 1, input_char_count)
            primary_node = bit_to_owner[best_owner_idx]

            # Collect all owners achieving >= 95% of max matched_char_count.
            min_qualifying_chars = matched_char_count * 0.95
            seen_mask = 0
            candidates = []
            for seg_matched, seg_mask, seg_ts, seg_owner_idx in reversed(segments):
                if is_block_hashed:
                    seg_chars = min(seg_matched * sample_stride, input_char_count)
                else:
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
        """节点数超上限时，按 LRU 从叶节点批量删除。"""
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

    def _drain_detached_roots_locked(self, max_nodes: Optional[int]) -> int:
        """Incrementally dispose detached index containers and break cycles with strict O(max_nodes) work."""
        disposed = 0
        containers = self._detached_containers
        while containers and (max_nodes is None or disposed < max_nodes):
            cont = containers[-1]
            if cont:
                cont.popitem()
                disposed += 1
            else:
                containers.pop()
        stack = self._detached_dispose_stack
        while stack and (max_nodes is None or disposed < max_nodes):
            cur = stack[-1]
            children = cur.children
            if children:
                _, child = children.popitem()
                child.parent = None
                if child.children:
                    stack.append(child)
                disposed += 1
            else:
                stack.pop()
                cur.parent = None
                disposed += 1
        return disposed

    def has_pending_eviction(self) -> bool:
        return (
            self._pending_evict_target is not None
            or self._node_count > self.max_node_count
            or bool(self._detached_dispose_stack)
            or bool(self._detached_containers)
        )

    def drain_eviction(self, max_nodes: int = 64) -> int:
        """Evict up to ``max_nodes`` LRU leaves (or detached nodes) under ``self._lock``."""
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {max_nodes}")
        with self._lock:
            removed = self._drain_detached_roots_locked(max_nodes=max_nodes)
            remaining_budget = max_nodes - removed
            if remaining_budget <= 0:
                return removed
            if self._node_count > self.max_node_count:
                target = max(0, self.max_node_count - self.evict_node_batch)
                if self._pending_evict_target is None or target < self._pending_evict_target:
                    self._pending_evict_target = target
            if self._pending_evict_target is None:
                return removed
            need = self._node_count - self._pending_evict_target
            if need <= 0:
                self._pending_evict_target = None
                return removed
            budget = min(need, remaining_budget)
            while removed < max_nodes and budget > 0 and self._leaf_lru:
                _, node = self._leaf_lru.peekitem(0)
                self._remove_leaf_node(node)
                removed += 1
                budget -= 1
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
        self._node_inflight.pop(node, None)
        parent.children.pop(node.edge_char, None)
        # 断开与父节点的双向引用，避免留下循环引用；即使关闭循环 GC 也能靠引用计数立即释放内存。
        node.parent = None
        node.children.clear()
        self._node_count -= 1
        if self._is_leaf(parent):
            self._leaf_lru[parent.last_time_mark] = parent
