"""Reusable lazy hardware-backend registry for LightLLM standard layers."""

from dataclasses import dataclass
import importlib
import os
from typing import Callable, Dict, Generic, Optional, Tuple, TypeVar, Union

import torch

T = TypeVar("T")

_ACCELERATOR_TYPES = ("cuda", "npu", "mlu", "musa")


def default_device_type() -> str:
    """Detects the active accelerator type, falling back to ``'cpu'``."""
    for device_type in _ACCELERATOR_TYPES:
        backend = getattr(torch, device_type, None)
        if backend is not None and backend.is_available():
            return device_type
    return "cpu"


def lazy_loader(package: str, module_path: str, class_name: str) -> Callable[[], T]:
    """Returns a zero-arg factory that imports ``module_path`` relative to ``package`` on first use."""

    def _load() -> T:
        module = importlib.import_module(module_path, package=package)
        return getattr(module, class_name)()

    return _load


@dataclass(frozen=True)
class _BackendEntry(Generic[T]):
    factory: Callable[[], T]
    device_types: Tuple[str, ...]
    priority: int


def _device_type(device: Optional[Union[str, torch.device]]) -> str:
    if device is None:
        return default_device_type()
    if isinstance(device, torch.device):
        return device.type
    return device.split(":", 1)[0].strip().lower()


class BackendRegistry(Generic[T]):
    """Lazy registry that selects a hardware backend by explicit name, env var, or device type."""

    def __init__(self, layer_name: str, env_var: Optional[str] = None):
        self.layer_name = layer_name
        self.env_var = env_var
        self._entries: Dict[str, _BackendEntry[T]] = {}
        self._instances: Dict[str, T] = {}

    def register(
        self,
        name: str,
        factory: Callable[[], T],
        *,
        device_types: Tuple[str, ...] = ("any",),
        priority: int = 0,
    ) -> None:
        key = name.strip().lower()
        if key in self._entries:
            raise ValueError(f"{self.layer_name} backend {name!r} is already registered")
        self._entries[key] = _BackendEntry(
            factory=factory,
            device_types=tuple(dt.lower() for dt in device_types),
            priority=priority,
        )

    def names(self) -> Tuple[str, ...]:
        return tuple(sorted(self._entries))

    def _select_name(self, device: Optional[Union[str, torch.device]] = None) -> str:
        if self.env_var:
            env_name = os.getenv(self.env_var)
            if env_name:
                return env_name.strip().lower()
        target_type = _device_type(device)
        candidates = [
            (entry.priority, 1 if target_type in entry.device_types else 0, name)
            for name, entry in self._entries.items()
            if target_type in entry.device_types or "any" in entry.device_types
        ]
        if not candidates:
            raise ValueError(f"no {self.layer_name} backend matches device={target_type!r}; registered: {self.names()}")
        return max(candidates)[2]

    def get(
        self,
        backend: Optional[Union[str, T]] = None,
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> T:
        if backend is not None and not isinstance(backend, str):
            return backend
        name = self._select_name(device=device) if backend is None else backend.strip().lower()
        if name not in self._instances:
            entry = self._entries.get(name)
            if entry is None:
                raise ValueError(f"unknown {self.layer_name} backend {name!r}; registered: {self.names()}")
            self._instances[name] = entry.factory()
        return self._instances[name]
