"""基于 Python entry points 的平台与扩展插件发现与加载器。

设计初衷：将插件按职责拆分为两组清晰的 entry point，避免启动参数碎片化，也避免未启用硬件的包被导入：
1. ``lightllm.platform_plugins``：外部硬件平台包（如 ``lightllm-ascend``、``lightllm-rocm``），
   仅在 ``--hardware_platform`` 命中且不在内置平台表中时按需加载；
2. ``lightllm.extra_plugins``：用户在任意平台上通过 ``--extra_plugins`` 显式开启的扩展优化插件
   （自定义融合算子、额外 Attention 后端等），严格按 CLI 指定顺序加载并先完成全局冲突校验。
"""

from __future__ import annotations

import importlib
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Iterable, Mapping, Optional

from lightllm.platform.registry import PlatformRegistry, get_platform_registry


# --- 插件发现与加载入口 ---
def discover_platform_plugins() -> dict[str, list[EntryPoint]]:
    """仅读取 ``lightllm.platform_plugins`` entry point 元数据，不提前导入任何插件模块。"""
    return _select_entry_points(group="lightllm.platform_plugins")


def load_platform_plugin(
    *,
    platform_name: str,
    registry: Optional[PlatformRegistry] = None,
) -> None:
    """按需加载指定外部硬件平台插件并校验其完成平台注册。

    插件入口函数可采用声明式（返回包含可选 ``"backend"`` / ``"modules"`` 的 Mapping）
    或命令式（函数内部自行注册后返回 ``None``）两种风格。
    """
    target_registry: PlatformRegistry = get_platform_registry() if registry is None else registry
    discovered: dict[str, list[EntryPoint]] = discover_platform_plugins()
    matches: Optional[list[EntryPoint]] = discovered.get(platform_name)
    if not matches:
        builtin: tuple[str, ...] = target_registry.list_names()
        available_plugins: tuple[str, ...] = tuple(sorted(discovered))
        raise RuntimeError(
            f"Platform {platform_name!r} is not registered. "
            f"Builtin platforms: {builtin}; installed platform plugins: {available_plugins}."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Duplicate platform plugin entry point for {platform_name!r} in group 'lightllm.platform_plugins'."
        )

    register_fn = matches[0].load()
    raw_config = register_fn()
    if raw_config is not None:
        if not isinstance(raw_config, Mapping):
            raise TypeError(f"Platform plugin {platform_name!r} must return a mapping or None, got {type(raw_config)}.")
        backend_path = raw_config.get("backend")
        if backend_path is not None and not target_registry.has(name=platform_name):
            target_registry.register(name=platform_name, backend=backend_path)
        for module_name in _dedupe_str_tuple(value=raw_config.get("modules")):
            importlib.import_module(module_name)

    if not target_registry.has(name=platform_name):
        raise RuntimeError(f"Platform plugin {platform_name!r} did not register platform {platform_name!r}.")


def load_extra_plugins(*, raw_names: str | Iterable[str] | None) -> None:
    """按 CLI ``--extra_plugins`` 指定顺序加载额外扩展插件。

    先对全部插件名做存在性与重名校验以防止半初始化副作用；插件入口可返回 ``{"modules": [...]}``
    或直接完成注册后返回 ``None``。
    """
    plugin_names: tuple[str, ...] = _dedupe_str_tuple(value=raw_names)
    if not plugin_names:
        return

    group = "lightllm.extra_plugins"
    entry_points_by_name: dict[str, list[EntryPoint]] = _select_entry_points(group=group)

    missing: list[str] = [name for name in plugin_names if name not in entry_points_by_name]
    if missing:
        available: tuple[str, ...] = tuple(sorted(entry_points_by_name))
        message = f"Extra plugin(s) not found in entry point group {group!r}: {sorted(missing)}"
        if available:
            message += f". Installed plugins: {available}"
        else:
            message += f". No extra plugins installed; register entry points in group {group!r}."
        raise RuntimeError(message)

    duplicates: list[str] = [name for name in plugin_names if len(entry_points_by_name[name]) > 1]
    if duplicates:
        raise RuntimeError(f"Duplicate extra plugin entry point(s) in group {group!r}: {duplicates}")

    modules: list[str] = []
    seen_modules: set[str] = set()
    for name in plugin_names:
        register_fn = entry_points_by_name[name][0].load()
        raw_config = register_fn()
        if raw_config is None:
            continue
        if not isinstance(raw_config, Mapping):
            raise TypeError(f"Extra plugin {name!r} config must be a mapping or None, got {type(raw_config)}.")
        for module_name in _dedupe_str_tuple(value=raw_config.get("modules")):
            if module_name not in seen_modules:
                seen_modules.add(module_name)
                modules.append(module_name)

    for module_name in modules:
        importlib.import_module(module_name)


# --- 私有辅助函数 ---
def _select_entry_points(*, group: str) -> dict[str, list[EntryPoint]]:
    """按 entry point 组名收集并按插件名分组，仅读元数据不导入模块。"""
    grouped: dict[str, list[EntryPoint]] = {}
    for entry_point in entry_points().select(group=group):
        grouped.setdefault(entry_point.name, []).append(entry_point)
    return grouped


def _dedupe_str_tuple(*, value: Any) -> tuple[str, ...]:
    """将逗号分隔字符串或字符串序列规范化为保序去重元组，忽略空白项。"""
    if value is None:
        return ()
    parts: Iterable[str] = value.split(",") if isinstance(value, str) else value
    return tuple(dict.fromkeys(item.strip() for item in parts if item and item.strip()))
