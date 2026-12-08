"""Pluggable hardware backends for RoPE execution and table preparation."""

from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple, Union

import torch

from lightllm.common.backend_registry import BackendRegistry, default_device_type, lazy_loader

from ..spec import RopeSpec


class RopeBackend(ABC):
    """Hardware backend responsible for preparing cached tables and applying RoPE in place.

    To add support for a new accelerator (e.g., Ascend NPU, Cambricon MLU, Moore Threads MUSA):
    1. Subclass ``RopeBackend`` in a module under ``lightllm/common/rope/backends/``.
    2. Implement ``apply_rope`` (required). Optionally override ``prepare_tables`` for custom
       table packing and ``apply_mrope`` for native multimodal RoPE (defaults to ``torch`` fallback).
    3. Register lazily via ``register_backend("name", lazy_loader(...), device_types=(...), priority=10)``.
    """

    name: str
    default_device: Optional[str] = None

    def prepare_tables(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
        spec: RopeSpec,
        dtype: torch.dtype,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Moves CPU float32 ``cos``/``sin`` tables to the backend device and dtype."""
        target = (self.default_device or default_device_type()) if device is None else device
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
        get_backend("torch").apply_mrope(q, k, cos, sin, positions, rotary_dim, mrope_section, is_interleaved)


ROPE_BACKENDS: BackendRegistry[RopeBackend] = BackendRegistry("RoPE", env_var="LIGHTLLM_ROPE_BACKEND")


def register_backend(
    name: str,
    factory: Callable[[], RopeBackend],
    *,
    device_types: Tuple[str, ...] = ("any",),
    priority: int = 0,
) -> None:
    """Registers a lazy factory for a RoPE hardware backend."""
    ROPE_BACKENDS.register(name, factory, device_types=device_types, priority=priority)


def registered_backends() -> Tuple[str, ...]:
    """Returns the names of all registered RoPE backends."""
    return ROPE_BACKENDS.names()


def get_backend(
    backend: Optional[Union[str, RopeBackend]] = None,
    *,
    device: Optional[Union[str, torch.device]] = None,
) -> RopeBackend:
    """Resolves a ``RopeBackend`` by instance, explicit name, ``LIGHTLLM_ROPE_BACKEND``, or device."""
    return ROPE_BACKENDS.get(backend, device=device)


register_backend("torch", lazy_loader(__name__, ".torch_backend", "TorchRopeBackend"), device_types=("any",), priority=0)
register_backend("triton", lazy_loader(__name__, ".triton_backend", "TritonRopeBackend"), device_types=("cuda",), priority=10)

__all__ = [
    "ROPE_BACKENDS",
    "RopeBackend",
    "get_backend",
    "register_backend",
    "registered_backends",
]
