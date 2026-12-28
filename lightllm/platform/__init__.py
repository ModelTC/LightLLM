from __future__ import annotations

from functools import lru_cache

import lightllm.platform.backends  # noqa: F401
from lightllm.platform.base.backend import HardwareBackend
from lightllm.platform.base.registry import get_platform_spec
from lightllm.platform.plugin import configure_plugins
from lightllm.utils.envs_utils import get_env_start_args


@lru_cache(maxsize=1)
def get_hardware_backend() -> HardwareBackend:
    platform_name = get_env_start_args().hardware_platform
    spec = get_platform_spec(platform_name)

    backend_cls = spec.load_backend_cls()

    configure_plugins()

    backend = backend_cls()

    if not backend.runtime.is_available():
        raise RuntimeError(f"Hardware backend {backend_cls.__name__} is not available.")

    return backend


__all__ = ["get_hardware_backend"]
