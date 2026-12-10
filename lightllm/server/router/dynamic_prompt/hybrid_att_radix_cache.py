import os
from collections import OrderedDict, deque
import threading
import torch
import numpy as np
from typing import Tuple, Dict, Set, List, Optional, Sequence
from sortedcontainers import SortedSet, SortedDict
from lightllm.utils.multimodal_chunk_utils import clamp_mm_cache_len
from .shared_arr import SharedArray
from .radix_cache import time_gen


def _resolve_hot_pin_config(
    hot_pin_min_hits: Optional[int], hot_pin_max_fraction: Optional[float]
) -> Tuple[int, float]:
    if hot_pin_min_hits is None:
        raw_hits = os.getenv("LIGHTLLM_RADIX_HOT_PIN_MIN_HITS", "3").strip()
        hot_pin_min_hits = int(raw_hits) if raw_hits else 3
    if hot_pin_max_fraction is None:
        raw_frac = os.getenv("LIGHTLLM_RADIX_HOT_PIN_MAX_FRACTION", "0.20").strip()
        hot_pin_max_fraction = float(raw_frac) if raw_frac else 0.20
    if hot_pin_min_hits < 0:
        raise ValueError(f"LIGHTLLM_RADIX_HOT_PIN_MIN_HITS must be >= 0, got {hot_pin_min_hits}")
    if not (0.0 <= hot_pin_max_fraction <= 1.0):
        raise ValueError(f"LIGHTLLM_RADIX_HOT_PIN_MAX_FRACTION must be in [0.0, 1.0], got {hot_pin_max_fraction}")
    return hot_pin_min_hits, hot_pin_max_fraction


class HybridAttPagedTreeNode:
    def __init__(self, hash_page_size: int, big_page_num: int):
        self.hash_page_size = hash_page_size
        self.big_page_num = big_page_num

        # children are keyed by the last ``block_hash`` of each child
        self.children: Dict[int, "HybridAttPagedTreeNode"] = {}
        self.parent: "HybridAttPagedTreeNode" = None

        # Hash of the last page in this node (None for the empty root).
        self.page_num = None  # 页面数量，只能是 1 或者 big_page_num
        self.page_hash: Optional[int] = None

        # token-level data for this node; length == num_pages * hash_page_size
        self.token_id_key: torch.Tensor = None
        self.token_mem_index_value: torch.Tensor = None

        self.ref_counter = 0
        self.time_id = time_gen.generate_time_id()

        self.node_value_len = 0
        self.node_prefix_total_len = 0

        # Kept for parity with ``TreeNode`` (used by hybrid attention models).
        self.small_page_buffer_idx = None  # 这个是对应小页的buffer_id, 可能存在可能不存在
        self.big_page_buffer_idx = None  # 当初始化后，如果该页面是大页，则该buffer_id 必然存在不是None

        # Unified-pool Hot-Pin LRU tracking (reset on evict) & small-page checkpoint lease pinning.
        self.hit_count: int = 0
        self.is_hot_pinned: bool = False
        self._small_page_lease_tokens: Set[int] = set()
        self._l2_pending: bool = False
        self._l2_eligible: bool = False

    @property
    def small_page_lease_count(self) -> int:
        return len(self._small_page_lease_tokens)

    def is_big_page_node(self):
        assert self.node_prefix_total_len % self.hash_page_size == 0
        return self.node_prefix_total_len % (self.hash_page_size * self.big_page_num) == 0

    def get_compare_key(self):
        assert len(self.children) == 0
        if self.is_big_page_node():
            keya = 1
        else:
            if self.small_page_buffer_idx is None:
                keya = 0
            else:
                keya = 1
        # 对于叶节点，非大页节点，如果不存在buffer_idx 的时候，说明无法被复用了，所以应该提前被回收掉，放在evict_tree_set的前面。
        # 单一统一池内的热前缀二级保护：hit_count >= min_hits 且在 <=20% HBM 配额内的节点排在普通 LRU 之后，
        # 仍早于 ref_counter > 0，无分区容量浪费。
        return (0 if self.ref_counter == 0 else 1, keya, 1 if self.is_hot_pinned else 0, self.time_id)

    def get_compare_key_for_buffer_idx(self):
        assert self.is_big_page_node() is False
        # 对于有 buffer_id 的节点的回收处理比较器
        assert self.small_page_buffer_idx is not None
        return (self.time_id,)

    def add_and_return_new_child(
        self,
        token_id_key: torch.Tensor,
        token_mem_index_value: torch.Tensor,
        block_hash: int,
        small_page_buffer_idx: Optional[int],
    ) -> "HybridAttPagedTreeNode":
        assert len(token_id_key) == self.hash_page_size == len(token_mem_index_value)
        # Always own an independent CPU copy of token_id_key so zero-copy SHM views passed
        # to insert() can never alias reused prompt_ids shared memory after request teardown.
        token_id_key = token_id_key.clone()
        if (
            token_mem_index_value.untyped_storage().nbytes()
            > token_mem_index_value.numel() * token_mem_index_value.element_size()
        ):
            token_mem_index_value = token_mem_index_value.clone()
        child = HybridAttPagedTreeNode(hash_page_size=self.hash_page_size, big_page_num=self.big_page_num)
        child.page_hash = block_hash
        child.small_page_buffer_idx = small_page_buffer_idx
        child.token_id_key = token_id_key
        child.token_mem_index_value = token_mem_index_value
        child.page_num = 1
        assert child.page_hash not in self.children, "duplicate last block hash in children"
        self.children[child.page_hash] = child
        child.parent = self

        new_len = len(child.token_mem_index_value)
        child.node_value_len = new_len
        child.node_prefix_total_len = child.parent.node_prefix_total_len + new_len
        return child

    def add_and_return_new_big_page_child(
        self, token_id_key: torch.Tensor, token_mem_index_value: torch.Tensor, block_hash: int, big_page_buffer_idx: int
    ) -> "HybridAttPagedTreeNode":
        assert len(token_id_key) == self.hash_page_size * self.big_page_num == len(token_mem_index_value)
        # Always own an independent CPU copy of token_id_key so zero-copy SHM views passed
        # to insert() can never alias reused prompt_ids shared memory after request teardown.
        token_id_key = token_id_key.clone()
        if (
            token_mem_index_value.untyped_storage().nbytes()
            > token_mem_index_value.numel() * token_mem_index_value.element_size()
        ):
            token_mem_index_value = token_mem_index_value.clone()
        child = HybridAttPagedTreeNode(hash_page_size=self.hash_page_size, big_page_num=self.big_page_num)
        child.page_hash = block_hash
        child.token_id_key = token_id_key
        child.token_mem_index_value = token_mem_index_value
        child.page_num = self.big_page_num
        child.big_page_buffer_idx = big_page_buffer_idx
        assert child.big_page_buffer_idx is not None
        assert child.page_hash not in self.children, "duplicate last block hash in children"
        child.parent = self
        self.children[child.page_hash] = child
        new_len = len(child.token_mem_index_value)
        child.node_value_len = new_len
        child.node_prefix_total_len = child.parent.node_prefix_total_len + new_len
        return child

    def remove_child(self, child_node: "HybridAttPagedTreeNode"):
        del self.children[child_node.page_hash]
        child_node.parent = None

    def update_time(self):
        self.time_id = time_gen.generate_time_id()

    def is_leaf(self):
        return len(self.children) == 0


class HybridAttPagedRadixCache:
    def __init__(
        self,
        total_token_num: int,
        rank_in_node: int,
        hash_page_size: int,
        big_page_num: int,
        att_state_manager,
        hot_pin_min_hits: Optional[int] = None,
        hot_pin_max_fraction: Optional[float] = None,
    ):
        assert hash_page_size >= 1, "hash_page_size must be >= 1"
        assert big_page_num >= 1, "big_page_num must be >= 1"

        self.hash_page_size = hash_page_size
        self.big_page_num = big_page_num
        self.big_page_tokens = hash_page_size * big_page_num
        self.total_token_num = total_token_num
        self.hot_pin_min_hits, self.hot_pin_max_fraction = _resolve_hot_pin_config(
            hot_pin_min_hits, hot_pin_max_fraction
        )
        self._hot_pin_max_tokens: int = (
            int(self.total_token_num * self.hot_pin_max_fraction)
            if (self.hot_pin_min_hits > 0 and self.hot_pin_max_fraction > 0.0)
            else 0
        )
        self._hot_pin_enabled: bool = self.hot_pin_min_hits > 0 and self._hot_pin_max_tokens > 0
        self._hot_pinned_lru: OrderedDict[HybridAttPagedTreeNode, None] = OrderedDict()
        self._hot_pinned_tokens: int = 0
        self._next_lease_token: int = 1
        # Stage 2 Host-DRAM L2 hooks: bounded FIFO of eligible big-page spill candidates
        # and flush callbacks so external host L2 invalidates immediately on flush_cache().
        self._l2_spill_candidates: deque[HybridAttPagedTreeNode] = deque(maxlen=4096)
        self._l2_flush_lock = threading.RLock()
        self._flush_callbacks: List = []

        self.att_state_manager = att_state_manager
        self._key_dtype = torch.int64
        self._value_dtype = torch.int64

        self.root_node = HybridAttPagedTreeNode(hash_page_size=hash_page_size, big_page_num=big_page_num)
        self.root_node.token_id_key = torch.zeros((0,), device="cpu", dtype=self._key_dtype)
        self.root_node.token_mem_index_value = torch.zeros((0,), device="cpu", dtype=self._value_dtype)
        self.root_node.ref_counter = 1
        self.root_node.page_num = self.big_page_num

        self._evict_tree_set: Set[HybridAttPagedTreeNode] = SortedSet(key=lambda x: x.get_compare_key())
        self._evict_tree_set_for_state_cache: Set[HybridAttPagedTreeNode] = SortedSet(
            key=lambda x: x.get_compare_key_for_buffer_idx()
        )

        self.refed_tokens_num = SharedArray(f"refed_tokens_num_{rank_in_node}", (1,), dtype=np.int64)
        self.refed_tokens_num.arr[0] = 0
        self.tree_total_tokens_num = SharedArray(f"tree_total_tokens_num_{rank_in_node}", (1,), dtype=np.int64)
        self.tree_total_tokens_num.arr[0] = 0

    def register_flush_callback(self, callback) -> None:
        if callback not in self._flush_callbacks:
            self._flush_callbacks.append(callback)

    def unregister_flush_callback(self, callback) -> None:
        if callback in self._flush_callbacks:
            self._flush_callbacks.remove(callback)

    def enqueue_l2_spill_candidate(self, node: HybridAttPagedTreeNode) -> None:
        with self._l2_flush_lock:
            node._l2_eligible = True
            if node._l2_pending:
                return
            if (
                self._l2_spill_candidates.maxlen is not None
                and len(self._l2_spill_candidates) >= self._l2_spill_candidates.maxlen
            ):
                dropped = self._l2_spill_candidates.popleft()
                dropped._l2_pending = False
            node._l2_pending = True
            self._l2_spill_candidates.append(node)

    def insert_single_big_page_child(
        self,
        parent_node: HybridAttPagedTreeNode,
        token_id_key: torch.Tensor,
        token_mem_index_value: torch.Tensor,
        page_hash: int,
        big_page_buffer_idx: int,
    ) -> Tuple[bool, HybridAttPagedTreeNode]:
        """Atomically attach one big-page child under ``parent_node`` for Host L2 commit.

        Returns ``(is_duplicate, child_node)``. When ``is_duplicate`` is True, the caller
        retains ownership of ``token_mem_index_value`` and ``big_page_buffer_idx`` and must
        free them; when False, the radix tree now owns both.
        """
        assert parent_node.is_big_page_node()
        assert len(token_id_key) == self.big_page_tokens == len(token_mem_index_value)
        self._discard_node(parent_node)
        parent_node.update_time()
        try:
            existing = parent_node.children.get(page_hash)
            if existing is not None:
                assert existing.is_big_page_node()
                self._discard_node(existing)
                existing.update_time()
                self._add_node(existing)
                return True, existing
            new_child = parent_node.add_and_return_new_big_page_child(
                token_id_key,
                token_mem_index_value,
                page_hash,
                big_page_buffer_idx,
            )
            # Restored big pages came from L2-eligible prefixes; keep them eligible for future
            # victim re-spill if they stay hot in HBM after being evicted from L2.
            new_child._l2_eligible = True
            try:
                self.tree_total_tokens_num.arr[0] += self.big_page_tokens
                self._add_node(new_child)
            except Exception:
                # Roll back tree link and token accounting so caller cleanly owns & frees detached KV/slot.
                self._discard_node(new_child)
                if parent_node.children.get(page_hash) is new_child:
                    parent_node.remove_child(new_child)
                    self.tree_total_tokens_num.arr[0] -= self.big_page_tokens
                raise
            return False, new_child
        finally:
            self._add_node(parent_node)

    def _release_pages(self, page_kind, page_slot_ids):
        resources = self.att_state_manager
        allocator = (
            resources.bounded_att_big_page_allocator
            if page_kind == "big"
            else resources.bounded_att_small_page_allocator
        )
        allocator.free(page_slot_ids)

    def _discard_node(self, node: HybridAttPagedTreeNode):
        if node.is_leaf():
            self._evict_tree_set.discard(node)
        if node.small_page_buffer_idx is not None:
            self._evict_tree_set_for_state_cache.discard(node)
        return

    def _add_node(self, node: HybridAttPagedTreeNode):
        # root 永远不参与回收：当树为空时 root 自身也满足 is_leaf()，若加入 _evict_tree_set，
        # 会与 _evict 中 "node is not self.root_node" 的断言相矛盾（当前仅靠 root 的 ref_counter>=1
        # 和回收水位 guard 掩盖）。这里显式排除，使数据结构与回收逻辑的意图一致。
        if node.is_leaf() and node is not self.root_node:
            self._evict_tree_set.add(node)
        if node.small_page_buffer_idx is not None and node.small_page_lease_count == 0:
            self._evict_tree_set_for_state_cache.add(node)
        return

    def pin_small_page_lease(self, node: Optional[HybridAttPagedTreeNode]) -> Optional[int]:
        """Pin a terminal small-page checkpoint and its ancestor path, returning a unique lease token.

        Each caller receives a distinct token so double-unpinning by one holder is a safe no-op
        and can never release another holder's active lease.
        """
        if (
            node is None
            or node is self.root_node
            or node.parent is None
            or node.is_big_page_node()
            or node.small_page_buffer_idx is None
        ):
            return None
        token = self._next_lease_token
        self._next_lease_token += 1
        # Acquire path refcount first so refed_tokens_num / get_can_alloc_token_num() reflect
        # the full protected prefix path, then register the lease token to block state-only eviction.
        self.add_node_ref_counter(node)
        self._discard_node(node)
        node._small_page_lease_tokens.add(token)
        self._add_node(node)
        return token

    def unpin_small_page_lease(
        self, node: Optional[HybridAttPagedTreeNode], lease_token: Optional[int] = None
    ) -> bool:
        """Release a terminal small-page checkpoint lease and its matching ancestor path refcount.

        When ``lease_token`` is provided, double-releasing the same token is a no-op returning False.
        """
        if node is None or not node._small_page_lease_tokens:
            return False
        if lease_token is not None:
            if lease_token not in node._small_page_lease_tokens:
                return False
            self._discard_node(node)
            node._small_page_lease_tokens.remove(lease_token)
        else:
            self._discard_node(node)
            node._small_page_lease_tokens.pop()
        if node.parent is not None:
            self._add_node(node)
        self.dec_node_ref_counter(node)
        return True

    def _demote_hot_pin_node(self, node: HybridAttPagedTreeNode) -> None:
        if not node.is_hot_pinned:
            return
        self._hot_pinned_lru.pop(node, None)
        self._hot_pinned_tokens = max(0, self._hot_pinned_tokens - node.node_value_len)
        self._discard_node(node)
        node.is_hot_pinned = False
        if node.parent is not None:
            self._add_node(node)

    def _record_hot_hits(self, nodes: List[HybridAttPagedTreeNode]) -> None:
        for node in nodes:
            if node is self.root_node:
                continue
            node.hit_count += 1
            if not self._hot_pin_enabled:
                continue
            if node.is_hot_pinned:
                self._hot_pinned_lru.move_to_end(node)
            elif node.hit_count >= self.hot_pin_min_hits and node.node_value_len <= self._hot_pin_max_tokens:
                self._discard_node(node)
                node.is_hot_pinned = True
                self._add_node(node)
                self._hot_pinned_lru[node] = None
                self._hot_pinned_tokens += node.node_value_len

        if self._hot_pin_enabled and self._hot_pinned_tokens > self._hot_pin_max_tokens:
            while self._hot_pinned_tokens > self._hot_pin_max_tokens and self._hot_pinned_lru:
                old_node, _ = self._hot_pinned_lru.popitem(last=False)
                self._discard_node(old_node)
                old_node.is_hot_pinned = False
                if old_node.parent is not None:
                    self._add_node(old_node)
                self._hot_pinned_tokens = max(0, self._hot_pinned_tokens - old_node.node_value_len)

    def insert(
        self,
        key: torch.Tensor,
        value: Optional[torch.Tensor] = None,
        block_hashs: Optional[List[int]] = None,
        block_state_idxs: Optional[List[int]] = None,
        len_to_big_page_id: Optional[SortedDict] = None,
        l2_eligible: bool = False,
        l2_max_prefix_len: Optional[int] = None,
    ) -> Tuple[int, Optional[HybridAttPagedTreeNode]]:
        assert key is not None
        if value is None:
            value = key
        assert len(key) == len(value)
        if block_hashs is None:
            block_hashs = []
        if block_state_idxs is None:
            block_state_idxs = []
        if len_to_big_page_id is None:
            len_to_big_page_id = SortedDict()

        assert (len(block_hashs) // self.big_page_num) >= len(len_to_big_page_id)

        assert (
            len(key) == len(block_hashs) * self.hash_page_size
        ), f"key length {len(key)} does not match block_hashs length {len(block_hashs)} * {self.hash_page_size}"
        assert len(block_hashs) == len(
            block_state_idxs
        ), f"block_hashs length {len(block_hashs)} does not match block_state_idxs length {len(block_state_idxs)}"

        if len(block_hashs) == 0:
            return 0, None

        if len(block_hashs) % self.big_page_num == 0:
            assert all(
                e is None for e in block_state_idxs
            ), "all block_state_idxs must be None when block_hashs length is a multiple of big_page_num"
        else:
            # TODO, test stable then to delete this assertion
            assert all(
                e is None for e in block_state_idxs[:-1]
            ), "only the last block_state_idx can be non-None, for compatibility with non-paged radix cache"
            assert (
                block_state_idxs[-1] is not None
            ), "the last block_state_idx must not be None, for compatibility with non-paged radix cache"

        ans = self._insert_helper(
            self.root_node,
            key,
            value,
            block_hashs,
            block_state_idxs,
            len_to_big_page_id,
            l2_eligible=l2_eligible,
            l2_max_prefix_len=l2_max_prefix_len,
        )
        assert len(len_to_big_page_id) == 0
        return ans

    def _insert_helper(
        self,
        node: HybridAttPagedTreeNode,
        key: torch.Tensor,
        value: torch.Tensor,
        block_hashs: List[int],
        block_state_idxs: List[int],
        len_to_big_page_id: SortedDict,
        l2_eligible: bool = False,
        l2_max_prefix_len: Optional[int] = None,
    ) -> Tuple[int, Optional[HybridAttPagedTreeNode]]:
        self._discard_node(node)
        node.update_time()

        try:
            if len(block_hashs) == 0:
                return 0, node
            # 先看是不是能插入一个大页节点
            if len(block_hashs) >= self.big_page_num:
                # 插入大叶节点
                big_page_block_hash = block_hashs[self.big_page_num - 1]
                big_page_token_id_key = key[: self.big_page_tokens]
                big_page_token_mem_index_value = value[: self.big_page_tokens]
                if big_page_block_hash in node.children:
                    assert node.is_big_page_node()
                    child = node.children[big_page_block_hash]
                    assert child.is_big_page_node()

                    # 提前释放 len_to_big_page_id 对应的buffer资源
                    new_big_page_buffer_id = len_to_big_page_id.pop(child.node_prefix_total_len, None)
                    if new_big_page_buffer_id is not None:
                        # 因为节点已经存在，所以无法插入，但是要释放对应的buffer_id 节点
                        self._release_pages("big", [new_big_page_buffer_id])

                    if l2_eligible and (l2_max_prefix_len is None or child.node_prefix_total_len <= l2_max_prefix_len):
                        self.enqueue_l2_spill_candidate(child)

                    # 已经存在了
                    sub_prefix_len, ans_node = self._insert_helper(
                        child,
                        key[self.big_page_tokens :],
                        value[self.big_page_tokens :],
                        block_hashs[self.big_page_num :],
                        block_state_idxs[self.big_page_num :],
                        len_to_big_page_id,
                        l2_eligible=l2_eligible,
                        l2_max_prefix_len=l2_max_prefix_len,
                    )
                    return self.big_page_tokens + sub_prefix_len, ans_node
                else:
                    # 不存在，则新建一个大页节点
                    assert node.is_big_page_node()
                    new_big_page_buffer_id = len_to_big_page_id.pop(
                        node.node_prefix_total_len + self.big_page_tokens, None
                    )
                    assert new_big_page_buffer_id is not None

                    new_child = node.add_and_return_new_big_page_child(
                        big_page_token_id_key,
                        big_page_token_mem_index_value,
                        big_page_block_hash,
                        new_big_page_buffer_id,
                    )
                    self.tree_total_tokens_num.arr[0] += self.big_page_tokens
                    if l2_eligible and (
                        l2_max_prefix_len is None or new_child.node_prefix_total_len <= l2_max_prefix_len
                    ):
                        self.enqueue_l2_spill_candidate(new_child)
                    assert new_child.is_big_page_node()
                    assert new_child.page_num == self.big_page_num
                    _, ans_node = self._insert_helper(
                        new_child,
                        key[self.big_page_tokens :],
                        value[self.big_page_tokens :],
                        block_hashs[self.big_page_num :],
                        block_state_idxs[self.big_page_num :],
                        len_to_big_page_id,
                        l2_eligible=l2_eligible,
                        l2_max_prefix_len=l2_max_prefix_len,
                    )
                    return 0, ans_node
            else:
                # 插入小页节点的情况
                assert len(block_hashs) < self.big_page_num

                # 是否已经存在了。
                if block_hashs[0] in node.children:
                    child = node.children[block_hashs[0]]

                    if block_state_idxs[0] is not None:
                        assert len(block_hashs) == 1 == len(block_state_idxs)
                        if child.small_page_buffer_idx is None:
                            # 将这个buffer id 移交给这个存在的节点。
                            self._discard_node(child)
                            child.small_page_buffer_idx = block_state_idxs[0]
                            self._add_node(child)
                        else:
                            # 节点已有 checkpoint，释放本次重复申请的槽位。
                            self._release_pages("small", page_slot_ids=[block_state_idxs[0]])

                    sub_prefix_len, ans_node = self._insert_helper(
                        child,
                        key[self.hash_page_size :],
                        value[self.hash_page_size :],
                        block_hashs[1:],
                        block_state_idxs[1:],
                        len_to_big_page_id,
                    )
                    return self.hash_page_size + sub_prefix_len, ans_node
                else:
                    new_node = node.add_and_return_new_child(
                        key[: self.hash_page_size],
                        value[: self.hash_page_size],
                        block_hashs[0],
                        block_state_idxs[0],
                    )
                    assert not new_node.is_big_page_node()
                    assert new_node.page_num == 1
                    self.tree_total_tokens_num.arr[0] += self.hash_page_size
                    _, ans_node = self._insert_helper(
                        new_node,
                        key[self.hash_page_size :],
                        value[self.hash_page_size :],
                        block_hashs[1:],
                        block_state_idxs[1:],
                        len_to_big_page_id,
                    )
                    return 0, ans_node

        finally:
            self._add_node(node)

    def match_prefix(
        self,
        key: torch.Tensor,
        block_hashs: Optional[List[int]] = None,
        update_refs: bool = False,
        return_mem_indexes: bool = True,
        mm_input_spans: Sequence[Tuple[int, int]] = (),
    ):
        assert key is not None, "key must not be None"
        if block_hashs is None:
            block_hashs = []

        assert (
            len(key) == len(block_hashs) * self.hash_page_size
        ), f"key length {len(key)} does not match block_hashs length {len(block_hashs)} * {self.hash_page_size}"

        if len(block_hashs) == 0 or len(key) == 0:
            return None, 0, None

        ans_node_list: List[HybridAttPagedTreeNode] = []
        self._match_prefix_helper(
            self.root_node,
            key=key,
            block_hashs=block_hashs,
            ans_node_list=ans_node_list,
            update_refs=update_refs,
        )
        if len(ans_node_list) == 0:
            if update_refs and self.root_node.ref_counter > 1:
                self.dec_node_ref_counter(self.root_node)
            return None, 0, None

        # 判定真正可以用的匹配节点。
        ans_node_list = self._trim_unusable_match_tail(
            ans_node_list,
            mm_input_spans=mm_input_spans,
            update_refs=update_refs,
        )
        if len(ans_node_list) == 0:
            if update_refs and self.root_node.ref_counter > 1:
                self.dec_node_ref_counter(self.root_node)
            return None, 0, None

        ans_node = ans_node_list[-1]
        try:
            if update_refs:
                self._record_hot_hits(ans_node_list)

            if not return_mem_indexes:
                return ans_node, ans_node.node_prefix_total_len, None
            mem_value = torch.concat([e.token_mem_index_value for e in ans_node_list])
            assert len(mem_value) == ans_node.node_prefix_total_len
        except BaseException:
            if update_refs:
                self.dec_node_ref_counter(ans_node)
            raise

        return ans_node, len(mem_value), mem_value

    def probe_prefix_len_by_hashes(
        self,
        block_hashs: Optional[Sequence[int]],
        mm_input_spans: Sequence[Tuple[int, int]] = (),
        big_page_is_disable: bool = False,
        can_alloc_token_num: Optional[int] = None,
    ) -> int:
        """Purely read-only radix prefix probe without key tensors, refcount, or LRU mutations.

        Matches `_hybrid_match_radix_cache` usable-length semantics including multimodal span
        clamping and small-page capacity fallback (subtracting unreferenced tokens along the
        retained match path that materialization would pin before checking `> need_tokens`).
        """
        if not block_hashs:
            return 0
        node = self.root_node
        idx = 0
        n_hashes = len(block_hashs)
        ans_node_list: List[HybridAttPagedTreeNode] = []
        while idx < n_hashes:
            if node.is_big_page_node() and (n_hashes - idx) >= self.big_page_num:
                big_hash = block_hashs[idx + self.big_page_num - 1]
                child = node.children.get(big_hash)
                if child is not None:
                    assert child.is_big_page_node()
                    ans_node_list.append(child)
                    node = child
                    idx += self.big_page_num
                    continue
            child = node.children.get(block_hashs[idx])
            if child is None:
                break
            ans_node_list.append(child)
            node = child
            idx += 1

        if not ans_node_list:
            return 0

        ans_node_list = self._trim_unusable_match_tail(
            ans_node_list,
            mm_input_spans=mm_input_spans,
            update_refs=False,
        )
        if not ans_node_list:
            return 0

        ans_node = ans_node_list[-1]
        if ans_node.is_big_page_node() or big_page_is_disable:
            return int(ans_node.node_prefix_total_len)

        if can_alloc_token_num is not None:
            shared_kv_len = ans_node.node_prefix_total_len
            cur_big_page_tokens = (shared_kv_len // self.big_page_tokens) * self.big_page_tokens
            need_tokens = shared_kv_len - cur_big_page_tokens
            newly_pinned_tokens = sum(
                len(n.token_mem_index_value) for n in ans_node_list if n.ref_counter == 0
            )
            effective_can_alloc = int(can_alloc_token_num) - newly_pinned_tokens
            if effective_can_alloc <= need_tokens:
                iter_node = ans_node
                while iter_node is not self.root_node:
                    node_end = iter_node.node_prefix_total_len
                    outside_mm = clamp_mm_cache_len(node_end, mm_input_spans) == node_end
                    if iter_node.is_big_page_node() and outside_mm:
                        return int(node_end)
                    iter_node = iter_node.parent
                return 0
        return int(ans_node.node_prefix_total_len)

    def _match_prefix_helper(
        self,
        node: HybridAttPagedTreeNode,
        key: torch.Tensor,
        block_hashs: Optional[List[int]],
        ans_node_list: list,
        update_refs: bool = False,
    ):
        self._discard_node(node)
        node.update_time()

        try:
            if update_refs:
                node.ref_counter += 1
                # from 0 to 1 need update refs token num
                if node.ref_counter == 1:
                    self.refed_tokens_num.arr[0] += len(node.token_mem_index_value)

            if len(block_hashs) == 0:
                return

            if len(block_hashs) >= self.big_page_num:
                # 大页的匹配
                big_page_block_hash = block_hashs[self.big_page_num - 1]
                if big_page_block_hash in node.children:
                    child = node.children[big_page_block_hash]
                    assert child.is_big_page_node()
                    ans_node_list.append(child)
                    self._match_prefix_helper(
                        child,
                        key[self.big_page_tokens :],
                        block_hashs[self.big_page_num :],
                        ans_node_list,
                        update_refs,
                    )
                    return

            # 小页匹配的情况
            if block_hashs[0] in node.children:
                child = node.children[block_hashs[0]]
                ans_node_list.append(child)
                self._match_prefix_helper(
                    child,
                    key[(self.hash_page_size) :],
                    block_hashs[1:],
                    ans_node_list,
                    update_refs,
                )
                return
            else:
                return

        finally:
            self._add_node(node)

    def _trim_unusable_match_tail(
        self,
        nodes: List[HybridAttPagedTreeNode],
        mm_input_spans: Sequence[Tuple[int, int]] = (),
        update_refs: bool = True,
    ) -> List[HybridAttPagedTreeNode]:
        """沿已命中的路径回退到有 state 且位于图片外的节点，不再搜索旁支小页。

        只撤销尾部节点的引用，保留此次匹配的访问时间。
        """
        removed_list = []
        for node in reversed(nodes):
            has_state = node.is_big_page_node() or node.small_page_buffer_idx is not None
            outside_mm = clamp_mm_cache_len(node.node_prefix_total_len, mm_input_spans) == node.node_prefix_total_len
            if has_state and outside_mm:
                break
            removed_list.append(node)

        if update_refs:
            for node in removed_list:
                self._discard_node(node)
                # dec ref
                node.ref_counter -= 1
                if node.ref_counter == 0:
                    self.refed_tokens_num.arr[0] -= len(node.token_mem_index_value)

                self._add_node(node)

        if len(removed_list) == 0:
            return nodes
        else:
            return nodes[: -len(removed_list)]

    def _try_merge(self, child_node: HybridAttPagedTreeNode) -> Optional[HybridAttPagedTreeNode]:
        raise NotImplementedError()

    def merge_unreferenced_nodes(self):
        raise NotImplementedError()

    def clear_tree_nodes(self):
        """Only used in tests."""
        self.free_radix_cache_to_get_enough_token(need_token_num=self.total_token_num)
        return

    def flush_cache(self):
        with self._l2_flush_lock:
            while self._l2_spill_candidates:
                queued = self._l2_spill_candidates.popleft()
                queued._l2_pending = False
            for cb in list(self._flush_callbacks):
                cb()
            self.free_radix_cache_to_get_enough_token(need_token_num=self.total_token_num)
        return

    def deref_to_first_big_page_node(
        self, node: HybridAttPagedTreeNode, mm_input_spans: Sequence[Tuple[int, int]] = ()
    ) -> Optional[HybridAttPagedTreeNode]:
        """回退到最近的大页；用于恢复 state 时，传入图片区间以跳过图内边界。"""
        assert not node.is_big_page_node()
        iter_node = node
        while iter_node is not self.root_node:
            node_end = iter_node.node_prefix_total_len
            outside_mm = clamp_mm_cache_len(node_end, mm_input_spans) == node_end
            if iter_node.is_big_page_node() and outside_mm:
                break

            self._discard_node(iter_node)

            if iter_node.ref_counter == 1:
                self.refed_tokens_num.arr[0] -= len(iter_node.token_mem_index_value)
            iter_node.ref_counter -= 1

            self._add_node(iter_node)

            iter_node = iter_node.parent

        if iter_node is self.root_node:
            if self.root_node.ref_counter > 1:
                self.dec_node_ref_counter(self.root_node)
            return None
        else:
            return iter_node

    def dec_node_ref_counter(self, node: HybridAttPagedTreeNode):
        if node is None:
            return
        old_node = node
        self._discard_node(old_node)

        while node is not None:
            if node.ref_counter == 1:
                self.refed_tokens_num.arr[0] -= len(node.token_mem_index_value)
            node.ref_counter -= 1
            node = node.parent

        self._add_node(old_node)
        return

    def add_node_ref_counter(self, node: HybridAttPagedTreeNode):
        if node is None:
            return
        old_node = node
        self._discard_node(old_node)

        while node is not None:
            if node.ref_counter == 0:
                self.refed_tokens_num.arr[0] += len(node.token_mem_index_value)
            node.ref_counter += 1
            node = node.parent

        self._add_node(old_node)
        return

    def get_mem_index_value_by_node(self, node: HybridAttPagedTreeNode) -> Optional[torch.Tensor]:
        if node is None:
            return None

        ans_list = []
        while node is not None:
            ans_list.append(node.token_mem_index_value)
            node = node.parent

        ans_list.reverse()
        return torch.concat(ans_list, dim=0)

    def get_big_page_ids_by_node(self, node: HybridAttPagedTreeNode) -> List[int]:
        if node is None:
            return []
        if node is self.root_node:
            return []

        ans_list = []
        while node is not self.root_node:
            if node.is_big_page_node():
                ans_list.append(node.big_page_buffer_idx)
            node = node.parent

        ans_list.reverse()
        return ans_list

    def get_refed_tokens_num(self):
        return self.refed_tokens_num.arr[0]

    def get_tree_total_tokens_num(self):
        return self.tree_total_tokens_num.arr[0]

    def print_self(self, indent=0):
        self._print_helper(self.root_node, indent)

    def _print_helper(self, node: HybridAttPagedTreeNode, indent):
        print(
            " " * indent,
            f"hash_info: {node.page_hash} "
            f"k: {node.token_id_key[0:10] if node.token_id_key is not None else None} "
            f"v: {node.token_mem_index_value[0:10] if node.token_mem_index_value is not None else None} "
            f"refs: {node.ref_counter} time_id: {node.time_id} "
            f"prefix_total_len: {node.node_prefix_total_len} "
            f"node_value_len: {node.node_value_len} buffer_idx: {node.small_page_buffer_idx}",
        )
        for _, child in node.children.items():
            self._print_helper(child, indent=indent + 2)
        return

    def free_radix_cache_to_get_enough_token(self, need_token_num):
        if need_token_num > self.att_state_manager.full_att_allocator.can_use_mem_size:
            need_evict_token_num = need_token_num - self.att_state_manager.full_att_allocator.can_use_mem_size
            release_mems = []
            small_page_buffer_ids = []

            def release_mem(mem_index, small_page_buffer_id):
                release_mems.append(mem_index)
                small_page_buffer_ids.append(small_page_buffer_id)
                return

            self._evict(need_evict_token_num, release_mem)
            mem_index = torch.concat(release_mems)
            self.att_state_manager.full_att_allocator.free(mem_index)
            small_page_buffer_ids = [idx for idx in small_page_buffer_ids if idx is not None]
            if len(small_page_buffer_ids) > 0:
                self._release_pages("small", small_page_buffer_ids)
        return

    def free_radix_cache_for_big_pages(self, need_big_pages: int) -> int:
        """Evict unreferenced radix leaves until at least ``need_big_pages`` big-page slots are free."""
        allocator = self.att_state_manager.bounded_att_big_page_allocator
        if allocator is None or need_big_pages <= allocator.free_count:
            return allocator.free_count if allocator is not None else 0

        release_mems = []
        small_page_buffer_ids = []
        evicted_tokens = 0
        while allocator.free_count < need_big_pages and self._evict_tree_set:
            candidate: HybridAttPagedTreeNode = self._evict_tree_set[0]
            if candidate.ref_counter > 0 or candidate.small_page_lease_count > 0 or candidate is self.root_node:
                break
            node: HybridAttPagedTreeNode = self._evict_tree_set.pop(0)
            self._discard_node(node)
            assert len(node.children) == 0, "error evict tree node state"
            evicted_tokens += len(node.token_mem_index_value)
            if node.is_hot_pinned:
                self._hot_pinned_lru.pop(node, None)
                self._hot_pinned_tokens = max(0, self._hot_pinned_tokens - node.node_value_len)
                node.is_hot_pinned = False
            node.hit_count = 0
            node._l2_pending = False
            node._l2_eligible = False
            if node.is_big_page_node():
                assert node.big_page_buffer_idx is not None
                self._release_pages("big", [node.big_page_buffer_idx])
            release_mems.append(node.token_mem_index_value)
            if node.small_page_buffer_idx is not None:
                small_page_buffer_ids.append(node.small_page_buffer_idx)
            self.tree_total_tokens_num.arr[0] -= len(node.token_mem_index_value)
            parent_node: HybridAttPagedTreeNode = node.parent
            parent_node.remove_child(node)
            self._add_node(parent_node)

        if release_mems:
            self.att_state_manager.full_att_allocator.free(torch.concat(release_mems))
        if small_page_buffer_ids:
            self._release_pages("small", small_page_buffer_ids)
        if evicted_tokens:
            self.evicted_tokens_total = getattr(self, "evicted_tokens_total", 0) + evicted_tokens
        return allocator.free_count

    def free_one_small_page_buffer(self):
        allocator = self.att_state_manager.bounded_att_small_page_allocator
        if allocator is None:
            return
        if allocator.free_count > 0:
            return
        if len(self._evict_tree_set_for_state_cache) == 0:
            return

        node: HybridAttPagedTreeNode = self._evict_tree_set_for_state_cache.pop(0)
        assert node.small_page_lease_count == 0, "cannot evict leased small_page_buffer_idx"
        self._discard_node(node)

        assert node.small_page_buffer_idx is not None
        self._release_pages("small", page_slot_ids=[node.small_page_buffer_idx])
        node.small_page_buffer_idx = None
        if node.is_hot_pinned:
            self._hot_pinned_lru.pop(node, None)
            self._hot_pinned_tokens = max(0, self._hot_pinned_tokens - node.node_value_len)
            node.is_hot_pinned = False
        node.hit_count = 0

        self._add_node(node)
        return

    def _evict(self, need_remove_tokens, evict_callback):
        if self.tree_total_tokens_num.arr[0] - self.refed_tokens_num.arr[0] < need_remove_tokens:
            assert False, f"""can not free tree tokens {need_remove_tokens},
                              tree_total_tokens_num {self.tree_total_tokens_num.arr[0]},
                              refed_tokens_num {self.refed_tokens_num.arr[0]}"""
        num_evicted = 0
        while num_evicted < need_remove_tokens:
            node: HybridAttPagedTreeNode = self._evict_tree_set.pop(0)
            self._discard_node(node)

            assert (
                node.ref_counter == 0
                and node.small_page_lease_count == 0
                and len(node.children) == 0
                and node is not self.root_node
            ), "error evict tree node state"
            num_evicted += len(node.token_mem_index_value)

            if node.is_hot_pinned:
                self._hot_pinned_lru.pop(node, None)
                self._hot_pinned_tokens = max(0, self._hot_pinned_tokens - node.node_value_len)
                node.is_hot_pinned = False
            node.hit_count = 0
            node._l2_pending = False
            node._l2_eligible = False

            if node.is_big_page_node():
                assert node.big_page_buffer_idx is not None
                self._release_pages("big", [node.big_page_buffer_idx])

            evict_callback(node.token_mem_index_value, node.small_page_buffer_idx)
            self.tree_total_tokens_num.arr[0] -= len(node.token_mem_index_value)
            parent_node: HybridAttPagedTreeNode = node.parent
            parent_node.remove_child(node)

            self._add_node(parent_node)

        self.evicted_tokens_total = getattr(self, "evicted_tokens_total", 0) + num_evicted
        return
