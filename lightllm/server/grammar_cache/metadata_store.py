"""Minimal thread-safe metadata LRU managing POSIX SHM creation, write timeouts, and eviction."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import errno
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import ServiceSharedMemory, get_service_shm_name

from .types import check_shm_capacity, shm_name_for_artifact

logger = init_logger(__name__)

DEFAULT_MAX_ITEMS = 512
DEFAULT_MAX_CACHE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_ENTRY_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_TOTAL_SHM_BYTES = 512 * 1024 * 1024
DEFAULT_SHM_RESERVE_BYTES = 256 * 1024 * 1024
DEFAULT_WRITE_TIMEOUT_S = 60.0

MetaKey = Tuple[str, str, str]  # (serialization_version, kind, value)


class GrammarMetadataStore:
    """In-memory LRU metadata store that creates/evicts POSIX SHM while clients copy payloads locally."""

    def __init__(
        self,
        *,
        max_items: int = DEFAULT_MAX_ITEMS,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
        max_total_shm_bytes: int = DEFAULT_MAX_TOTAL_SHM_BYTES,
        shm_reserve_bytes: int = DEFAULT_SHM_RESERVE_BYTES,
        write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
        validate_only: bool = False,
    ):
        self.validate_only = bool(validate_only)
        self._max_items = max(1, int(max_items))
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._max_total_shm_bytes = max(0, int(max_total_shm_bytes))
        self._max_entry_bytes = (
            min(max(0, int(max_entry_bytes)), self._max_cache_bytes, self._max_total_shm_bytes)
            if self._max_cache_bytes > 0
            else 0
        )
        self._shm_reserve_bytes = max(0, int(shm_reserve_bytes))
        self.write_timeout_s = max(0.001, float(write_timeout_s))

        self._lock = threading.RLock()
        self._entries: Dict[int, _Entry] = {}
        self._resident: OrderedDict[MetaKey, int] = OrderedDict()
        self._writing: Dict[MetaKey, int] = {}
        self._validated_keys: OrderedDict[MetaKey, None] = OrderedDict()
        self._next_entry_id = 0

        self._resident_bytes = 0
        self._writing_bytes = 0
        self._hits = 0
        self._misses = 0
        self._write_timeouts = 0
        self._write_aborts = 0
        self._shm_rejects = 0

    def lookup(self, key: MetaKey) -> Tuple[str, Optional[tuple]]:
        """Return ``("ready", (entry_id, payload_len))``, ``("writing", (remaining_s,))``, or ``("miss", None)``."""
        with self._lock:
            expired = self._sweep_expired_writes_locked()
            entry_id = self._resident.get(key)
            if entry_id is not None:
                self._resident.move_to_end(key)
                self._hits += 1
                result: Tuple[str, Optional[tuple]] = ("ready", (entry_id, self._entries[entry_id].payload_len))
            elif key in self._writing:
                remaining = max(0.0, self._entries[self._writing[key]].write_deadline - time.monotonic())
                result = ("writing", (remaining,))
            else:
                self._misses += 1
                result = ("miss", None)
        self._unlink_entries(expired)
        return result

    def register_write(self, worker_id: str, key: MetaKey, payload_len: int) -> Tuple[str, Optional[tuple]]:
        """Create a POSIX SHM segment for ``key`` and grant a timed write lease token."""
        if self.validate_only:
            raise ValueError("Cannot register serialized grammar write in validate_only mode")
        payload_len = int(payload_len)
        if payload_len <= 0:
            raise ValueError(f"Grammar payload_len must be positive, got {payload_len}")
        if self._max_cache_bytes <= 0 or payload_len > self._max_entry_bytes:
            return ("skip", None)

        with self._lock:
            to_unlink = self._sweep_expired_writes_locked()
            existing_id = self._resident.get(key)
            if existing_id is not None:
                self._resident.move_to_end(key)
                self._unlink_entries(to_unlink)
                return ("ready", (existing_id, self._entries[existing_id].payload_len))
            if key in self._writing:
                remaining = max(0.0, self._entries[self._writing[key]].write_deadline - time.monotonic())
                self._unlink_entries(to_unlink)
                return ("writing", (remaining,))

            if self._writing_bytes + payload_len > self._max_total_shm_bytes:
                self._shm_rejects += 1
                self._unlink_entries(to_unlink)
                raise ServerBusyError(
                    f"Grammar SHM cache pool full: need {payload_len} bytes, "
                    f"used {self._resident_bytes + self._writing_bytes}/{self._max_total_shm_bytes}",
                    status_code=503,
                )

            to_unlink.extend(self._evict_for_resident_locked(payload_len))
            if self._resident_bytes + self._writing_bytes + payload_len > self._max_total_shm_bytes:
                to_unlink.extend(self._evict_resident_until_locked(self._max_total_shm_bytes - payload_len))
            self._unlink_entries(to_unlink)

            self._next_entry_id += 1
            entry_id = self._next_entry_id
            shm_name = get_service_shm_name(shm_name_for_artifact(entry_id))
            self._create_shm_with_retry_locked(shm_name=shm_name, size=payload_len)

            write_token = uuid.uuid4().hex
            entry = _Entry(
                entry_id=entry_id,
                key=key,
                payload_len=payload_len,
                shm_name=shm_name,
                state="writing",
                write_owner=worker_id,
                write_token=write_token,
                write_deadline=time.monotonic() + self.write_timeout_s,
            )
            self._entries[entry_id] = entry
            self._writing[key] = entry_id
            self._writing_bytes += payload_len
            return ("write", (entry_id, write_token))

    def commit_write(self, worker_id: str, entry_id: int, write_token: str) -> Tuple[str, Optional[tuple]]:
        """Mark an SHM write ready and insert it into the LRU."""
        entry_id = int(entry_id)
        with self._lock:
            to_unlink = self._sweep_expired_writes_locked()
            entry = self._entries.get(entry_id)
            if (
                entry is None
                or entry.state != "writing"
                or entry.write_token != write_token
                or entry.write_owner != worker_id
            ):
                result: Tuple[str, Optional[tuple]] = ("expired", None)
            else:
                if self._writing.get(entry.key) == entry_id:
                    del self._writing[entry.key]
                self._writing_bytes -= entry.payload_len
                entry.state = "ready"
                entry.write_owner = None
                entry.write_token = None
                entry.write_deadline = 0.0

                old_id = self._resident.pop(entry.key, None)
                if old_id is not None:
                    old = self._entries.pop(old_id, None)
                    if old is not None:
                        self._resident_bytes -= old.payload_len
                        to_unlink.append(old)
                to_unlink.extend(self._evict_for_resident_locked(entry.payload_len))
                self._resident[entry.key] = entry_id
                self._resident.move_to_end(entry.key)
                self._resident_bytes += entry.payload_len
                result = ("ready", (entry_id, entry.payload_len))
        self._unlink_entries(to_unlink)
        return result

    def abort_write(self, worker_id: str, entry_id: int, write_token: str) -> bool:
        """Cancel an in-progress SHM write and immediately unlink its segment."""
        entry_id = int(entry_id)
        aborted = False
        with self._lock:
            to_unlink = self._sweep_expired_writes_locked()
            entry = self._entries.get(entry_id)
            if (
                entry is not None
                and entry.state == "writing"
                and entry.write_token == write_token
                and entry.write_owner == worker_id
            ):
                del self._entries[entry_id]
                if self._writing.get(entry.key) == entry_id:
                    del self._writing[entry.key]
                self._writing_bytes -= entry.payload_len
                self._write_aborts += 1
                to_unlink.append(entry)
                aborted = True
        self._unlink_entries(to_unlink)
        return aborted

    def lookup_validated(self, key: MetaKey) -> bool:
        with self._lock:
            if key in self._resident:
                self._resident.move_to_end(key)
                self._hits += 1
                return True
            if key in self._validated_keys:
                self._validated_keys.move_to_end(key)
                self._hits += 1
                return True
            self._misses += 1
            return False

    def record_validated(self, key: MetaKey) -> None:
        with self._lock:
            self._validated_keys[key] = None
            self._validated_keys.move_to_end(key)
            while len(self._validated_keys) > self._max_items:
                self._validated_keys.popitem(last=False)

    def sweep_expired_writes(self) -> int:
        with self._lock:
            expired = self._sweep_expired_writes_locked()
        self._unlink_entries(expired)
        return len(expired)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            expired = self._sweep_expired_writes_locked()
            snapshot = {
                "hits": self._hits,
                "misses": self._misses,
                "resident_items": len(self._resident),
                "resident_bytes": self._resident_bytes,
                "writing_items": len(self._writing),
                "writing_bytes": self._writing_bytes,
                "write_timeouts": self._write_timeouts,
                "write_aborts": self._write_aborts,
                "shm_rejects": self._shm_rejects,
                "validated_keys": len(self._validated_keys),
            }
        self._unlink_entries(expired)
        return snapshot

    def shutdown(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._resident.clear()
            self._writing.clear()
            self._validated_keys.clear()
            self._resident_bytes = 0
            self._writing_bytes = 0
        self._unlink_entries(entries)

    def _sweep_expired_writes_locked(self) -> List[_Entry]:
        if not self._writing:
            return []
        now = time.monotonic()
        expired: List[_Entry] = []
        for key, entry_id in list(self._writing.items()):
            entry = self._entries.get(entry_id)
            if entry is not None and now >= entry.write_deadline:
                del self._writing[key]
                del self._entries[entry_id]
                self._writing_bytes -= entry.payload_len
                self._write_timeouts += 1
                expired.append(entry)
                logger.warning(
                    "Grammar SHM write timed out after %.1fs; reclaiming entry_id=%d bytes=%d owner=%s",
                    self.write_timeout_s,
                    entry_id,
                    entry.payload_len,
                    entry.write_owner,
                )
        return expired

    def _create_shm_with_retry_locked(self, *, shm_name: str, size: int) -> None:
        for attempt in range(2):
            try:
                shm = ServiceSharedMemory(name=shm_name, create=True, size=size)
                check_shm_capacity(shm, reserve_bytes=self._shm_reserve_bytes)
            except OSError as exc:
                if exc.errno == errno.ENOSPC and attempt == 0:
                    evicted = self._evict_resident_until_locked(0)
                    self._unlink_entries(evicted)
                    if evicted:
                        continue
                self._shm_rejects += 1
                raise ServerBusyError(str(exc), status_code=503) from exc
            shm.close()
            return

    def _evict_for_resident_locked(self, incoming_bytes: int) -> List[_Entry]:
        evicted: List[_Entry] = []
        while self._resident and (
            len(self._resident) + 1 > self._max_items or self._resident_bytes + incoming_bytes > self._max_cache_bytes
        ):
            _, entry_id = self._resident.popitem(last=False)
            entry = self._entries.pop(entry_id, None)
            if entry is not None:
                self._resident_bytes -= entry.payload_len
                evicted.append(entry)
        return evicted

    def _evict_resident_until_locked(self, target_total_bytes: int) -> List[_Entry]:
        evicted: List[_Entry] = []
        while self._resident and self._resident_bytes + self._writing_bytes > target_total_bytes:
            _, entry_id = self._resident.popitem(last=False)
            entry = self._entries.pop(entry_id, None)
            if entry is not None:
                self._resident_bytes -= entry.payload_len
                evicted.append(entry)
        return evicted

    @staticmethod
    def _unlink_entries(entries: List[_Entry]) -> None:
        for entry in entries:
            if entry.unlinked:
                continue
            entry.unlinked = True
            try:
                shm = ServiceSharedMemory(name=entry.shm_name, create=False)
                try:
                    shm.unlink()
                finally:
                    shm.close()
            except FileNotFoundError:
                pass
            except Exception:
                logger.exception("Failed to unlink grammar artifact SHM %s", entry.shm_name)


def create_grammar_metadata_store(args: Any) -> GrammarMetadataStore:
    """Construct the node-wide ``GrammarMetadataStore`` from startup args and env limits."""
    from lightllm.utils.envs_utils import (
        get_grammar_cache_max_bytes,
        get_grammar_cache_max_entry_bytes,
        get_grammar_cache_max_items,
        get_grammar_cache_max_total_shm_bytes,
        get_grammar_cache_write_timeout_s,
        get_grammar_shm_reserve_bytes,
    )

    return GrammarMetadataStore(
        max_items=get_grammar_cache_max_items(),
        max_cache_bytes=get_grammar_cache_max_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        shm_reserve_bytes=get_grammar_shm_reserve_bytes(),
        write_timeout_s=get_grammar_cache_write_timeout_s(),
        validate_only=getattr(args, "run_mode", None) == "pd_master",
    )


@dataclass
class _Entry:
    # 单调递增的缓存条目 ID，同时用于派生唯一的 POSIX SHM 逻辑名，由 GrammarMetadataStore 维护
    entry_id: int
    # 缓存逻辑键 (serialization_version, kind, value)，用于在 resident/writing 索引间映射
    key: MetaKey
    # 序列化 JSON UTF-8 字节长度，单位为字节，用于容量预算记账与读取长度校验
    payload_len: int
    # 带服务前缀的完整 POSIX SHM 名称，用于 create/unlink 对应共享内存段
    shm_name: str
    # 条目生命周期状态："writing"（写入租约中）或 "ready"（已提交可读取）
    state: str
    # 当前持有写入租约的 worker 标识；commit/abort 时用于归属校验，ready 后置为 None
    write_owner: Optional[str] = None
    # 写入租约一次性令牌；防止超时回收后的迟到 commit/abort 误操作新条目，ready 后置为 None
    write_token: Optional[str] = None
    # 写入超时截止 monotonic 时间戳（秒）；超过后由惰性扫描或后台 reaper 回收并 unlink
    write_deadline: float = 0.0
    # 幂等标记：该条目对应的 POSIX SHM 是否已执行 unlink，防止重复删除
    unlinked: bool = False
