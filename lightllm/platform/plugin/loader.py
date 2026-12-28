from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import importlib
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Iterable, Iterator, Mapping

_registering_plugin: ContextVar[bool] = ContextVar("_registering_plugin", default=False)


def load_plugins(
    *,
    plugin_kind: str,
    entry_point_group: str,
    raw_names: str | Iterable[str] | None,
) -> None:
    """按 CLI 指定顺序加载 pip 安装的扩展插件。

    Args:
        plugin_kind: 插件类别名（例如 ``"ops"``、``"att"``），用于错误提示。
        entry_point_group: ``importlib.metadata`` 的 entry point 组名，例如：

            pyproject.toml:
                [project.entry-points."lightllm.ops_plugin"]
                example_ops = "lightllm_example_plugin.register:register_ops_plugin"

                [project.entry-points."lightllm.att_plugin"]
                example_att = "lightllm_example_plugin.register:register_att_plugin"

        raw_names: CLI 传入的逗号分隔插件名或字符串序列（``--extra_ops`` / ``--extra_att``）。
            被加载模块调用 ``register_ops`` 或 ``register_att_backend``；若同 key 已有内置实现，则由插件替换。
    """
    plugin_names = tuple(dict.fromkeys(_to_str_tuple(raw_names)))
    if not plugin_names:
        return

    available_entry_points = list(entry_points().select(group=entry_point_group))
    entry_points_by_name: dict[str, list[EntryPoint]] = {}
    for entry_point in available_entry_points:
        entry_points_by_name.setdefault(entry_point.name, []).append(entry_point)

    # 先校验全部插件存在且无同名冲突，再执行任意插件的加载与模块导入，避免半初始化副作用。
    missing = [name for name in plugin_names if name not in entry_points_by_name]
    if missing:
        available = tuple(sorted(entry_points_by_name))
        message = f"{plugin_kind} plugin(s) not found in entry point group " f"{entry_point_group!r}: {sorted(missing)}"
        if available:
            message += f". Installed plugins: {available}"
        else:
            message += (
                f". No {plugin_kind} plugins installed; register entry points in group "
                f"{entry_point_group!r} and pip install -e your plugin package."
            )
        raise RuntimeError(message)

    duplicates = [name for name in plugin_names if len(entry_points_by_name[name]) > 1]
    if duplicates:
        raise RuntimeError(
            f"Duplicate {plugin_kind} plugin entry point(s) in group {entry_point_group!r}: {duplicates}"
        )

    modules: list[str] = []
    seen_modules: set[str] = set()
    for name in plugin_names:
        entry_point = entry_points_by_name[name][0]
        register_fn = entry_point.load()
        raw_config = register_fn()
        if not isinstance(raw_config, Mapping):
            raise TypeError(f"{plugin_kind} plugin config must be a mapping, got {type(raw_config)}")
        for module_name in _to_str_tuple(raw_config.get("modules")):
            if module_name not in seen_modules:
                seen_modules.add(module_name)
                modules.append(module_name)

    for module_name in modules:
        importlib.import_module(module_name)


@contextmanager
def plugin_registration() -> Iterator[None]:
    token = _registering_plugin.set(True)
    try:
        yield
    finally:
        _registering_plugin.reset(token)


def is_plugin_registering() -> bool:
    return _registering_plugin.get()


def _to_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()

    if isinstance(value, str):
        parts: Iterable[str] = value.split(",")
    else:
        parts = value
    return tuple(item.strip() for item in parts if item and item.strip())
