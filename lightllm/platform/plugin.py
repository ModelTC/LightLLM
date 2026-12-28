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
from typing import Any, Iterable, Mapping, Optional, TypedDict

from lightllm.platform.ops import OpRegistry, get_op_registry
from lightllm.platform.registry import PlatformRegistry, get_platform_registry


# --- 插件发现与加载入口 ---
def discover_platform_plugins() -> dict[str, list[EntryPoint]]:
    """仅读取 ``lightllm.platform_plugins`` entry point 元数据，不提前导入任何插件模块。

    设计初衷：让错误提示、CLI 诊断和按需加载都能感知已安装的外部硬件包，同时保证未选中的硬件插件
    零 import 开销、零驱动依赖风险。
    """
    discovered: dict[str, list[EntryPoint]] = {}
    for entry_point in entry_points().select(group="lightllm.platform_plugins"):
        discovered.setdefault(entry_point.name, []).append(entry_point)
    return discovered


def load_platform_plugin(
    *,
    platform_name: str,
    registry: Optional[PlatformRegistry] = None,
) -> None:
    """按需加载指定外部硬件平台插件并校验其完成平台注册。

    设计初衷：允许第三方硬件适配以独立 pip 包形式演进，无需改动 LightLLM 核心代码即可同时注册
    ``HardwareBackend``、算子覆盖（``@override_op``）与 Attention 后端（``register_attention_backend``）。

    外部硬件插件包通过 ``pyproject.toml`` 注册：

        [project.entry-points."lightllm.platform_plugins"]
        ascend = "lightllm_ascend:register_platform_plugin"

    ``register_platform_plugin()`` 可采用声明式或命令式两种风格：
    - 声明式：返回包含 ``"backend"``（可选，未提前调 ``register_platform`` 时自动注册）
      与 ``"modules"``（可选，依次导入以注册算子覆盖与 Attention Backend）的 Mapping；
    - 命令式：函数内部自行调用 ``register_platform`` / ``override_op`` / ``register_attention_backend`` 后返回 ``None``。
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


def load_extra_plugins(
    *,
    raw_names: str | Iterable[str] | None,
    op_registry: Optional[OpRegistry] = None,
) -> None:
    """按 CLI ``--extra_plugins`` 指定顺序加载额外扩展插件（算子加速 / 额外 Attention 后端等）。

    设计初衷：用单一入口替代早期拆分的 ``--extra_ops`` 与 ``--extra_att``；加载前先对全部插件名做
    存在性与重名校验以防止半初始化副作用，并在 ``op_registry.extra_plugin_scope()`` 内执行加载，
    确保扩展插件中的算子覆盖拥有高于平台插件层的优先级。

    外部优化插件通过 ``pyproject.toml`` 注册：

        [project.entry-points."lightllm.extra_plugins"]
        fast_ops = "lightllm_fast_ops:register_plugin"

    ``register_plugin()`` 可返回 ``{"modules": [...]}`` 或直接注册后返回 ``None``。
    """
    plugin_names: tuple[str, ...] = _dedupe_str_tuple(value=raw_names)
    if not plugin_names:
        return

    group = "lightllm.extra_plugins"
    entry_points_by_name: dict[str, list[EntryPoint]] = {}
    for entry_point in entry_points().select(group=group):
        entry_points_by_name.setdefault(entry_point.name, []).append(entry_point)

    # 先校验所有插件均存在且无同名冲突，再执行加载，避免半初始化副作用。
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

    target_op_registry: OpRegistry = get_op_registry() if op_registry is None else op_registry
    with target_op_registry.extra_plugin_scope():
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


# --- 插件返回配置契约 ---
class PlatformPluginConfig(TypedDict, total=False):
    """声明式外部硬件平台插件入口（``lightllm.platform_plugins``）的返回配置契约。"""

    # 硬件后端延迟加载路径（格式 "module.path:ClassName"），未提前调用 register_platform 时由加载器自动注册
    backend: str
    # 需要按顺序导入以注册算子覆盖与 Attention Backend 的模块路径列表或逗号分隔字符串
    modules: str | Iterable[str]


class ExtraPluginConfig(TypedDict, total=False):
    """声明式扩展优化插件入口（``lightllm.extra_plugins``）的返回配置契约。"""

    # 需要按顺序导入以注册扩展算子或 Attention Backend 的模块路径列表或逗号分隔字符串
    modules: str | Iterable[str]


# --- 私有辅助函数 ---
def _dedupe_str_tuple(value: Any) -> tuple[str, ...]:
    """将逗号分隔字符串或字符串序列规范化为保序去重元组，忽略空白项。"""
    if value is None:
        return ()
    if isinstance(value, str):
        parts: Iterable[str] = value.split(",")
    else:
        parts = value
    return tuple(dict.fromkeys(item.strip() for item in parts if item and item.strip()))
