"""Pluggable hardware backends for RoPE execution and table preparation."""

from abc import ABC, abstractmethod
import importlib
import os
from typing import Callable, Dict, Optional, Tuple, Union

import torch

from ..spec import RopeSpec


class RopeBackend(ABC):
    """Hardware backend responsible for preparing cached tables and applying RoPE in place.

    To add support for a new accelerator (e.g., Ascend NPU, Cambricon MLU, Moore Threads MUSA):
    1. Subclass ``RopeBackend`` in a module under ``lightllm/common/rope/backends/``.
    2. Override ``prepare_tables`` if the accelerator requires a non-default layout/dtype.
    3. Implement ``apply_rope`` and ``apply_mrope``.
    4. Register the backend lazily with ``register_backend("name", factory)``.
    """

    name: str
    default_device: str = "cuda"

    def prepare_tables(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
        spec: RopeSpec,
        dtype: torch.dtype,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Moves CPU float32 ``cos``/``sin`` tables to the backend device and dtype."""
        target = self.default_device if device is None else device
        return cos.to(device=target, dtype=dtype), sin.to(device=target, dtype=dtype)

    @abstractmethod
    def apply_rope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        is_neox_style: bool = True,
    ) -> None:
        """Rotates the first ``rotary_dim`` channels of ``q`` (and optional ``k``) in place."""

    @abstractmethod
    def apply_mrope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        mrope_section: Tuple[int, ...],
        is_interleaved: bool,
    ) -> None:
        """Rotates ``q`` (and optional ``k``) using 3-axis MRoPE positions ``[3, T]``."""


_BACKENDS: Dict[str, Callable[[], RopeBackend]] = {}
_INSTANCES: Dict[str, RopeBackend] = {}


def register_backend(name: str, factory: Callable[[], RopeBackend]) -> None:
    """Registers a lazy factory for a RoPE hardware backend."""
    key = name.lower()
    if key in _BACKENDS:
        raise ValueError(f"RoPE backend {name!r} is already registered")
    _BACKENDS[key] = factory


def registered_backends() -> Tuple[str, ...]:
    """Returns the names of all registered RoPE backends."""
    return tuple(sorted(_BACKENDS))


def _default_backend_name(device: Optional[Union[str, torch.device]] = None) -> str:
    env_backend = os.getenv("LIGHTLLM_ROPE_BACKEND")
    if env_backend:
        return env_backend.strip().lower()
    if device is not None and torch.device(device).type == "cpu":
        return "torch"
    if torch.cuda.is_available():
        return "triton"
    return "torch"


def get_backend(
    backend: Optional[Union[str, RopeBackend]] = None,
    *,
    device: Optional[Union[str, torch.device]] = None,
) -> RopeBackend:
    """Resolves a ``RopeBackend`` by instance, explicit name, ``LIGHTLLM_ROPE_BACKEND``, or device."""
    if isinstance(backend, RopeBackend):
        return backend
    name = _default_backend_name(device=device) if backend is None else backend.strip().lower()
    if name not in _INSTANCES:
        factory = _BACKENDS.get(name)
        if factory is None:
            raise ValueError(f"unknown RoPE backend {name!r}; registered: {registered_backends()}")
        _INSTANCES[name] = factory()
    return _INSTANCES[name]


def _lazy_loader(module_path: str, class_name: str) -> Callable[[], RopeBackend]:
    def _load() -> RopeBackend:
        module = importlib.import_module(module_path, package=__name__)
        return getattr(module, class_name)()

    return _load


register_backend("torch", _lazy_loader(".torch_backend", "TorchRopeBackend"))
register_backend("triton", _lazy_loader(".triton_backend", "TritonRopeBackend"))

__all__ = [
    "RopeBackend",
    "get_backend",
    "register_backend",
    "registered_backends",
]
