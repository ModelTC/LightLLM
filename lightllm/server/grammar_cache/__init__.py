"""Shared RPyC metadata LRU over a 4 KiB-paged POSIX SHM pool with generation verification."""

from .client import GrammarCache, GrammarCacheEntry, GrammarMetadataClient, LocalGrammarCacheClient
from .metadata_store import GrammarMetadataStore
from .page_manager import PageRuns, ShmPageManager, compress_page_runs, iter_pages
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
    "PageRuns",
    "ShmPageManager",
    "check_shm_capacity",
    "compress_page_runs",
    "iter_pages",
    "start_grammar_cache_server",
]
