"""Shared RPyC metadata LRU over a pre-allocated 4 KiB-paged POSIX SHM arena with MD5 verification."""

from .client import GrammarCache, GrammarCacheEntry, GrammarMetadataClient, LocalGrammarCacheClient
from .metadata_store import GrammarMetadataStore, create_grammar_metadata_store
from .server import GrammarMetadataServer, GrammarMetadataService, start_grammar_cache_server
from .shm_io import check_shm_capacity, create_pool_shm, read_pages_with_md5, write_pages_with_md5

__all__ = [
    "GrammarCache",
    "GrammarCacheEntry",
    "GrammarMetadataClient",
    "GrammarMetadataServer",
    "GrammarMetadataService",
    "GrammarMetadataStore",
    "LocalGrammarCacheClient",
    "check_shm_capacity",
    "create_grammar_metadata_store",
    "create_pool_shm",
    "read_pages_with_md5",
    "start_grammar_cache_server",
    "write_pages_with_md5",
]
