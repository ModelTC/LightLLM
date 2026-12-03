"""Verify the HTTP/2 handler imported by the image's serving interpreter."""

import hashlib
from pathlib import Path

from hypercorn.protocol import h2

# src/hypercorn/protocol/h2.py at upstream PR 391, commit 52f4134.
expected = "b34be8aa7bc9e4c448e438a6caf904704c1f3d45df374bd45642eb1ef1ba1a0b"
path = Path(h2.__file__)
actual = hashlib.sha256(path.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f"Unexpected Hypercorn HTTP/2 handler at {path}: {actual} (expected {expected})")
print(f"Hypercorn HTTP/2 handler {path} sha256={actual}")
