"""Check the Hypercorn HTTP/2 handler before enabling PD master early responses."""

import hashlib
from pathlib import Path


# src/hypercorn/protocol/h2.py at upstream PR 391, commit 52f4134.
EXPECTED_SHA256 = "b34be8aa7bc9e4c448e438a6caf904704c1f3d45df374bd45642eb1ef1ba1a0b"


def verify_hypercorn():
    from hypercorn.protocol import h2

    path = Path(h2.__file__)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            f"Unexpected Hypercorn HTTP/2 handler at {path}: {actual} (expected {EXPECTED_SHA256}). "
            "From the LightLLM checkout run "
            "python -m pip install --force-reinstall --no-deps -r docker/requirements.hypercorn.txt"
        )
    return path


if __name__ == "__main__":
    print(f"Hypercorn HTTP/2 handler {verify_hypercorn()} sha256={EXPECTED_SHA256}")
