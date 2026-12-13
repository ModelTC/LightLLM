"""Common lightweight types shared across model inference and backend layers."""

import enum


class GraphMode(enum.Enum):
    """How a step runs: eagerly, captured into a CUDA graph, or replaying one."""

    EAGER = "eager"
    CAPTURE = "capture"
    REPLAY = "replay"
