"""Shared RPyC metadata LRU over a 4 KiB-paged POSIX SHM pool with generation verification."""

from .client import GrammarCache, GrammarCacheEntry, GrammarMetadataClient, LocalGrammarCacheClient
from .metadata_store import GrammarMetadataStore
from .page_manager import ShmPageManager
from .server import GrammarMetadataServer, GrammarMetadataService, start_grammar_cache_server
from .shm_pool import GrammarShmPool, check_shm_capacity

__all__ = [
    "GrammarCache",
    "GrammarCacheEntry",
    "GrammarMetadataClient",
    "GrammarMetadataServer",
    "GrammarMetadataService",
    "GrammarMetadataStore",
    "GrammarShmPool",
    "LocalGrammarCacheClient",
    "ShmPageManager",
    "check_shm_capacity",
    "start_grammar_cache_server",
]
