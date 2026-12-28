"""基于 Python entry points 的统一插件加载器（``lightllm.plugins``）。

设计初衷：外部硬件平台包（如 ``lightllm-ascend``）与额外扩展优化包（通过 ``--extra_plugins`` 开启）
共用同一组 entry point ``lightllm.plugins``，入口约定为普通无参 Python 函数 ``register() -> None``。
本模块仅负责按需发现、先验校验与有序触发入口函数，不定义额外配置字典协议，也不耦合注册表或算子层。
"""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import Iterable


def load_plugins(*, names: str | Iterable[str] | None) -> None:
    """按指定顺序从 ``lightllm.plugins`` 加载并执行插件注册入口。

    外部插件包在 ``pyproject.toml`` 中统一声明：

        [project.entry-points."lightllm.plugins"]
        ascend = "lightllm_ascend:register"

    入口函数 ``register() -> None`` 内直接完成所需导入与注册（如 ``PlatformRegistry.get_default().register``、
    ``@op.register``、``register_attention_backend``）。加载前先对全部插件名做存在性与重名校验，避免半初始化副作用。
    """
    plugin_names: tuple[str, ...] = _dedupe_str_tuple(value=names)
    if not plugin_names:
        return

    group = "lightllm.plugins"
    entry_points_by_name: dict[str, list[EntryPoint]] = {}
    for entry_point in entry_points().select(group=group):
        entry_points_by_name.setdefault(entry_point.name, []).append(entry_point)

    missing: list[str] = [name for name in plugin_names if name not in entry_points_by_name]
    if missing:
        available: tuple[str, ...] = tuple(sorted(entry_points_by_name))
        message = f"Plugin(s) not found in entry point group {group!r}: {sorted(missing)}"
        if available:
            message += f". Installed plugins: {available}"
        else:
            message += f". No plugins installed; register entry points in group {group!r}."
        raise RuntimeError(message)

    duplicates: list[str] = [name for name in plugin_names if len(entry_points_by_name[name]) > 1]
    if duplicates:
        raise RuntimeError(f"Duplicate plugin entry point(s) in group {group!r}: {duplicates}")

    for name in plugin_names:
        register_fn = entry_points_by_name[name][0].load()
        register_fn()


# --- 私有辅助函数 ---
def _dedupe_str_tuple(*, value: str | Iterable[str] | None) -> tuple[str, ...]:
    """将逗号分隔字符串或字符串序列规范化为保序去重元组，忽略空白项。"""
    if value is None:
        return ()
    parts: Iterable[str] = value.split(",") if isinstance(value, str) else value
    return tuple(dict.fromkeys(item.strip() for item in parts if item and item.strip()))
