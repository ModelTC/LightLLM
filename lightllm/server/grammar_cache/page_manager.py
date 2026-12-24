"""Pure 4 KiB page allocator with per-allocation monotonic generation tracking (no SHM I/O)."""

from typing import Dict, Iterable, Iterator, List, Set, Tuple

PageRuns = Tuple[Tuple[int, int], ...]


def compress_page_runs(page_indexes: Iterable[int]) -> PageRuns:
    """Sort and coalesce 4 KiB page IDs into compact ``(start_page, count)`` runs."""
    sorted_pages = sorted({int(p) for p in page_indexes})
    if not sorted_pages:
        return ()
    runs = []
    start = prev = sorted_pages[0]
    for page_idx in sorted_pages[1:]:
        if page_idx == prev + 1:
            prev = page_idx
        else:
            runs.append((start, prev - start + 1))
            start = prev = page_idx
    runs.append((start, prev - start + 1))
    return tuple(runs)


def iter_pages(page_runs: PageRuns) -> Iterator[int]:
    """Yield individual 4 KiB page IDs from ``(start_page, count)`` runs."""
    for start_page, count in page_runs:
        yield from range(start_page, start_page + count)


class ShmPageManager:
    """Tracks free 4 KiB pages, uncommitted allocations, and monotonic per-allocation generations.

    This class performs no SHM mapping or payload I/O; callers hold their own lock when combining
    page operations with an LRU metadata table.
    """

    def __init__(self, num_pages: int):
        assert num_pages >= 0, f"num_pages must be non-negative, got {num_pages}"
        self.num_pages = int(num_pages)
        # Store free page IDs descending so pop() allocates ascending pages in O(1).
        self._free_pages: List[int] = list(range(self.num_pages - 1, -1, -1))
        self._uncommitted: Dict[int, PageRuns] = {}
        self._uncommitted_pages: Set[int] = set()
        self._next_generation = 1

    @property
    def free_count(self) -> int:
        return len(self._free_pages)

    @property
    def uncommitted_count(self) -> int:
        return len(self._uncommitted_pages)

    def alloc(self, page_count: int) -> Tuple[PageRuns, int]:
        """Allocate ``page_count`` pages and return ``(page_runs, monotonic_generation)``."""
        page_count = int(page_count)
        if page_count <= 0:
            raise ValueError(f"page_count must be positive, got {page_count}")
        if len(self._free_pages) < page_count:
            return ((), 0)
        pages = [self._free_pages.pop() for _ in range(page_count)]
        page_runs = compress_page_runs(pages)
        generation = self._next_generation
        self._next_generation += 1
        self._uncommitted[generation] = page_runs
        self._uncommitted_pages.update(pages)
        return (page_runs, generation)

    def publish(self, page_runs: PageRuns, generation: int) -> bool:
        """Commit an uncommitted allocation whose ``(page_runs, generation)`` matches ``alloc``."""
        runs = tuple((int(start), int(count)) for start, count in page_runs)
        gen = int(generation)
        expected_runs = self._uncommitted.get(gen)
        if expected_runs is None or expected_runs != runs:
            return False
        del self._uncommitted[gen]
        self._uncommitted_pages.difference_update(iter_pages(runs))
        return True

    def release(self, page_runs: PageRuns) -> None:
        """Return ``page_runs`` to the free list (no generation required; handles failure, disconnect, or eviction)."""
        runs = tuple((int(start), int(count)) for start, count in page_runs)
        if not runs:
            return
        if not all(start >= 0 and count > 0 and start + count <= self.num_pages for start, count in runs):
            raise ValueError(f"Invalid page_runs for num_pages={self.num_pages}: {runs}")
        released_set = set(iter_pages(runs))
        unique_runs = compress_page_runs(released_set)
        if self._uncommitted_pages and not self._uncommitted_pages.isdisjoint(released_set):
            self._uncommitted_pages.difference_update(released_set)
            for gen, u_runs in list(self._uncommitted.items()):
                remaining = [p for p in iter_pages(u_runs) if p not in released_set]
                if not remaining:
                    del self._uncommitted[gen]
                elif len(remaining) != sum(count for _, count in u_runs):
                    self._uncommitted[gen] = compress_page_runs(remaining)
        for start_page, count in reversed(unique_runs):
            for page in range(start_page + count - 1, start_page - 1, -1):
                self._free_pages.append(page)

    def clear(self) -> None:
        self.num_pages = 0
        self._free_pages.clear()
        self._uncommitted.clear()
        self._uncommitted_pages.clear()
