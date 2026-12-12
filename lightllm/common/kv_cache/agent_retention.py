"""Node-wide soft retention for the union of live agent branches."""
from collections import Counter, OrderedDict
import threading
import time


class AgentRetention:
    def __init__(self, index, ttl=600, limit=8192):
        self.index = index
        self.ttl = ttl
        self.limit = limit
        self.branches = OrderedDict()
        self.refs = Counter()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._maintain, name="l2-leases", daemon=True)

    def _drop(self, branch, changes):
        for key in self.branches.pop(branch)[2]:
            self.refs[key] -= 1
            if not self.refs[key]:
                del self.refs[key]
                changes[key] = -1

    def observe(self, branch, epoch, keys, now=None):
        # A compacted history replaces just this branch. An empty history ends it.
        # Keep a tombstone so a delayed event cannot resurrect an ended branch.
        now = time.monotonic() if now is None else now
        with self.lock:
            changes = {}
            if branch in self.branches:
                if epoch <= self.branches[branch][0]:
                    return
                self._drop(branch, changes)
            elif len(self.branches) >= self.limit:
                self._drop(next(iter(self.branches)), changes)
            self.branches[branch] = (epoch, now + self.ttl, tuple(keys))
            self.refs.update(keys)
            changes.update(dict.fromkeys(keys, 1))
            self.index.update_retention(changes)

    def refresh(self, now):
        with self.lock:
            changes = {}
            while self.branches:
                branch = next(iter(self.branches))
                if self.branches[branch][1] > now:
                    break
                self._drop(branch, changes)
            if changes:
                self.index.update_retention(changes)
            # Spill may occur long after the request arrived. Look up new resident keys only.
            live = set(self.refs)
        for chunk in self.index.resident_key_chunks():
            with self.lock:
                updates = {k: 1 for k in chunk if k in live and k in self.refs}
                if updates:
                    self.index.update_retention(updates)

    def _maintain(self):
        while not self.stop.wait(2):
            if self.branches:
                self.refresh(time.monotonic())

    def close(self):
        self.stop.set()
        self.worker.join()
