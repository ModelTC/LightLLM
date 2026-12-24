"""基于远端 RPyC 服务与 4 KiB 分页 POSIX SHM 池的同步语法缓存客户端。"""

from __future__ import annotations

from dataclasses import dataclass
import os
import pickle
import threading
from typing import Any, Optional, Tuple

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address

from .server import MetaKey
from .shm_pool import GrammarShmPool

logger = init_logger(__name__)

# 节点内 RPyC 处于信任域内，保持单条长连接并配置较长超时，出错时直接 fail-fast 退出进程
RPC_TIMEOUT_SECONDS = 150


@dataclass
class GrammarCacheEntry:
    # 是否命中缓存条目（False 时其余字段为空或 0）
    exists: bool
    # 缓存逻辑键 (kind, value_sha256)，读后复核 alloc_mark_id 时使用
    key: Optional[MetaKey] = None
    # 该条目在 4 KiB 预分配 SHM 池中占用的页号元组，按数据顺序排列
    page_indexes: Tuple[int, ...] = ()
    # 序列化语法数据的实际总字节数（单位：字节）
    total_bytes: int = 0
    # 条目单调递增分配标记 ID（永不复用），读完后向 server 复核以防止并发驱逐覆写
    alloc_mark_id: int = 0


class GrammarMetadataClient:
    """连接远端 RPyC 元数据服务并挂载共享 SHM 池，仅提供同步 ``query`` / ``read`` / ``write`` 接口。"""

    def __init__(
        self,
        socket_address: Optional[bytes] = None,
        *,
        rpc_timeout_s: float = RPC_TIMEOUT_SECONDS,
    ):
        self.socket_address = socket_address if socket_address is not None else get_grammar_cache_unix_socket_address()
        self.rpc_timeout_s = float(rpc_timeout_s)
        self._lock = threading.Lock()
        self._connection = unix_connect(
            self.socket_address,
            config={"allow_pickle": False, "sync_request_timeout": self.rpc_timeout_s},
        )
        self.pool_shm_name, self.page_size = self._call("pool_info")
        self._pool = GrammarShmPool.link(self.pool_shm_name, page_size=self.page_size)

    def query(self, key: MetaKey) -> GrammarCacheEntry:
        """查询远端元数据 LRU，返回页号元组及单调递增分配标记 ID。"""
        kind, value_sha256 = key
        exists, packed_pages, total_bytes, alloc_mark_id = self._call("query", kind, value_sha256)
        if not exists:
            return GrammarCacheEntry(exists=False)
        return GrammarCacheEntry(
            exists=True,
            key=key,
            page_indexes=pickle.loads(packed_pages),
            total_bytes=int(total_bytes),
            alloc_mark_id=int(alloc_mark_id),
        )

    def read(self, entry: GrammarCacheEntry) -> bytes:
        """从本地 SHM 读取 ``entry`` 并向远端复核 ``alloc_mark_id`` 未变；不一致时抛出 ``ValueError``。"""
        if not entry.exists or entry.key is None:
            raise ValueError("Cannot read non-existent grammar cache entry")
        kind, value_sha256 = entry.key
        payload = self._pool.read(entry.page_indexes, entry.total_bytes)
        if not self._call("verify_alloc_mark_id", kind, value_sha256, entry.alloc_mark_id):
            raise ValueError(
                f"Grammar cache entry alloc_mark_id changed during read "
                f"(kind={kind}, alloc_mark_id={entry.alloc_mark_id})"
            )
        return payload

    def write(self, key: MetaKey, payload: bytes) -> bool:
        """向远端申请页面、本地写入 SHM 并发布进 LRU（尽力而为，池满或超限时跳过写入）。"""
        total_bytes = len(payload)
        if total_bytes <= 0:
            return False
        page_count = (total_bytes + self._pool.page_size - 1) // self._pool.page_size
        kind, value_sha256 = key
        try:
            status, packed_pages, alloc_mark_id = self._call("alloc_pages", page_count)
            if status != "ok":
                return False
            self._pool.write(pickle.loads(packed_pages), payload)
            return bool(self._call("publish", kind, value_sha256, packed_pages, total_bytes, alloc_mark_id))
        except (ValueError, RuntimeError) as exc:
            logger.warning("Skipping shared grammar cache write: %s", exc)
            return False

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                try:
                    self._connection.close()
                except Exception:
                    pass
                self._connection = None

    def _call(self, method: str, *args) -> Any:
        with self._lock:
            try:
                return obtain(getattr(self._connection.root, method)(*args))
            except BaseException as exc:
                logger.exception(
                    "grammar cache rpyc call failed, method=%s, address=%r: %s",
                    method,
                    self.socket_address,
                    exc,
                )
                os._exit(1)
