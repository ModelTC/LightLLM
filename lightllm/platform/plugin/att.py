from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from lightllm.platform.plugin.loader import is_plugin_registering
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

AttKey = tuple[str, str, str, str]
ATT_IMPLS: dict[AttKey, _AttImpl] = {}


def register_att_backend(
    name: str,
    *,
    category: str,
    kv_type: str = "None",
    platforms: tuple[str, ...] = ("cuda",),
) -> Callable[[type], type]:
    if not platforms:
        raise ValueError(f"platforms must be non-empty when registering att backend {name!r}.")

    def decorator(backend_cls: type) -> type:
        plugin = is_plugin_registering()
        staged: dict[AttKey, _AttImpl] = {}
        for platform in platforms:
            key = (platform, name, category, kv_type)
            current = staged.get(key, ATT_IMPLS.get(key))
            if current is None:
                staged[key] = _AttImpl(backend_cls=backend_cls, plugin=plugin)
                continue
            if plugin and not current.plugin:
                logger.info(
                    "Att backend %s category %s kv type %s on platform %s: plugin replaced builtin implementation.",
                    name,
                    category,
                    kv_type,
                    platform,
                )
                staged[key] = _AttImpl(backend_cls=backend_cls, plugin=True)
                continue
            raise ValueError(f"The att backend {name} is already registered for platform {platform!r}.")
        ATT_IMPLS.update(staged)
        return backend_cls

    return decorator


def get_att_backend_class(
    name: str,
    category: str,
    kv_type: str,
    platform: str,
) -> type:
    key = (platform, name, category, kv_type)
    entry = ATT_IMPLS.get(key)
    if entry is None:
        raise ValueError(
            f"The att backend {name} is not registered for category {category}, "
            f"kv type {kv_type}, and platform {platform}."
        )
    return entry.backend_cls


@dataclass(frozen=True)
class _AttImpl:
    # 已注册的 attention backend 类，由 get_att_backend_class 按 (platform, name, category, kv_type) 检索
    backend_cls: type
    # 是否来自 pip 扩展插件（True 表示插件实现，允许覆盖 False 的内置实现，但禁止重复覆盖）
    plugin: bool
