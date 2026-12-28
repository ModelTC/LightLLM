"""LightLLM 多硬件平台与插件体系对外统一入口。

设计初衷：将后端抽象（``backend``）、平台注册表（``registry``）、原地算子分发（``ops``）与
插件加载（``plugin``）聚合在本包顶层导出，并通过 ``get_hardware_backend()`` 统一编排启动期初始化。
"""

from __future__ import annotations

from functools import lru_cache

from lightllm.platform.backend import (
    DeviceCapabilities,
    DeviceEvent,
    DeviceGraph,
    DeviceLike,
    DeviceProperties,
    DeviceStream,
    HardwareBackend,
    HardwareBackendGraph,
    HardwareBackendRuntime,
)
from lightllm.platform.ops import (
    OpDispatcher,
    OpRegistry,
    activate_platform_ops,
    get_op_dispatcher,
    get_op_registry,
    override_op,
    platform_op,
)
from lightllm.platform.plugin import (
    ExtraPluginConfig,
    PlatformPluginConfig,
    discover_platform_plugins,
    load_extra_plugins,
    load_platform_plugin,
)
from lightllm.platform.registry import (
    PlatformRegistry,
    PlatformSpec,
    get_platform_registry,
    get_platform_spec,
    has_platform,
    list_platforms,
    register_platform,
)
from lightllm.utils.envs_utils import get_env_start_args


@lru_cache(maxsize=1)
def get_hardware_backend() -> HardwareBackend:
    """获取当前进程唯一激活的 ``HardwareBackend`` 实例（启动期初始化一次并缓存）。

    设计初衷：
    - 使用 ``@lru_cache(maxsize=1)`` 保证进程内单例且避免维护模块级可变全局状态，
      同时在初始化异常（例如硬件不可用）时不缓存失败结果；
    - 初始化严格按四步执行：按需加载外部平台插件 -> 构造后端并先校验设备可用性（不可用时快速失败，
      不触发扩展插件加载） -> 按 CLI 顺序加载 ``--extra_plugins`` -> 一次性激活算子分派绑定。
    """
    start_args = get_env_start_args()
    platform_name: str = start_args.hardware_platform
    platform_registry: PlatformRegistry = get_platform_registry()
    op_registry: OpRegistry = get_op_registry()

    # 1. 若不在内置平台表中，按需发现并加载外部硬件平台插件（lightllm.platform_plugins）
    if not platform_registry.has(name=platform_name):
        load_platform_plugin(platform_name=platform_name, registry=platform_registry)

    spec: PlatformSpec = platform_registry.get(name=platform_name)
    backend_cls: type[HardwareBackend] = spec.load_backend_cls()

    # 2. 构造后端并校验设备可用性（硬件不可用时快速失败，不加载额外扩展插件）
    backend: HardwareBackend = backend_cls()
    if not backend.runtime.is_available():
        raise RuntimeError(f"Hardware backend {backend_cls.__name__} is not available.")

    # 3. 按 CLI --extra_plugins 顺序加载额外扩展插件
    load_extra_plugins(raw_names=start_args.extra_plugins, op_registry=op_registry)

    # 4. 一次性激活当前平台的算子分发绑定（热路径直调无字典查找）
    op_registry.activate(platform=backend.name)
    return backend


__all__ = [
    "DeviceCapabilities",
    "DeviceEvent",
    "DeviceGraph",
    "DeviceLike",
    "DeviceProperties",
    "DeviceStream",
    "ExtraPluginConfig",
    "HardwareBackend",
    "HardwareBackendGraph",
    "HardwareBackendRuntime",
    "OpDispatcher",
    "OpRegistry",
    "PlatformPluginConfig",
    "PlatformRegistry",
    "PlatformSpec",
    "activate_platform_ops",
    "discover_platform_plugins",
    "get_hardware_backend",
    "get_op_dispatcher",
    "get_op_registry",
    "get_platform_registry",
    "get_platform_spec",
    "has_platform",
    "list_platforms",
    "override_op",
    "platform_op",
    "register_platform",
]
