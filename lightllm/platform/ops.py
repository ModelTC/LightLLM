"""算子原地所有权与启动期绑定分发机制（类似 ``functools.singledispatch`` 的硬件分发）。

设计初衷：
1. 算子独立成模块而非塞进 ``HardwareBackend``，避免后端门面对象膨胀；
2. 零魔法字符串：原算子文件用 ``@platform_op(...)`` 包装默认实现，外部插件直接导入该算子对象并调用
   ``@my_op.register(platforms=("ascend",))`` 覆写，IDE 可直接跳转并校验参数与返回值签名一致性；
3. 推理热路径零查表开销：启动期 ``OpRegistry.activate(platform)`` 一次性把每个 ``OpDispatcher._active``
   绑定到最终实现函数，推理前向直接转发调用。
"""

from __future__ import annotations

import functools
from functools import lru_cache
from typing import Any, Callable, Generic, NoReturn, Optional, ParamSpec, TypeVar

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")


# --- 核心算子注册表与分派器 ---
class OpRegistry:
    """内聚管理所有已声明的 ``OpDispatcher`` 与当前激活硬件平台。"""

    def __init__(self) -> None:
        self._dispatchers: list[OpDispatcher[..., Any]] = []
        self._active_platform: Optional[str] = None

    @staticmethod
    @lru_cache(maxsize=1)
    def get_default() -> OpRegistry:
        """获取进程级默认 ``OpRegistry`` 单例，供 ``@platform_op`` 与启动初始化共用。"""
        return OpRegistry()

    def platform_op(
        self,
        *,
        default_platforms: Optional[tuple[str, ...]] = None,
    ) -> Callable[[Callable[_P, _R]], OpDispatcher[_P, _R]]:
        """在算子原文件就地声明可被硬件或优化插件覆写的算子入口。

        Args:
            default_platforms: 默认实现可运行的平台元组；``None`` 表示默认实现跨平台可用（如纯 PyTorch），
                否则在未命中覆写的其他平台上激活时绑定为抛 ``NotImplementedError`` 的占位函数。
        """
        if default_platforms is not None and not default_platforms:
            raise ValueError("default_platforms must be None or non-empty.")

        def decorator(default_fn: Callable[_P, _R]) -> OpDispatcher[_P, _R]:
            dispatcher: OpDispatcher[_P, _R] = OpDispatcher(
                default_fn=default_fn,
                default_platforms=default_platforms,
            )
            # 兼容延迟导入：若 activate 已先执行，导入时立刻完成绑定
            if self._active_platform is not None:
                dispatcher.activate(platform=self._active_platform)
            self._dispatchers.append(dispatcher)
            return dispatcher

        return decorator

    def activate(self, platform: Optional[str]) -> None:
        """按选定硬件平台一次性绑定全部已声明算子分派器，消除推理热路径查表开销。"""
        self._active_platform = platform
        for dispatcher in self._dispatchers:
            dispatcher.activate(platform=platform)


class OpDispatcher(Generic[_P, _R]):
    """原地算子分派器，直接承载本算子的按平台覆写注册与热路径转发。

    设计初衷：通过 ``Generic[_P, _R]`` 完整保留原函数签名，并在 ``register(...)`` 处直接约束覆写函数
    与默认实现签名一致（同时兼容 Triton ``Autotuner`` 这类缺少 ``__name__`` 的可调用对象）。
    """

    def __init__(
        self,
        *,
        default_fn: Callable[_P, _R],
        default_platforms: Optional[tuple[str, ...]] = None,
    ) -> None:
        self.default_fn = default_fn
        self.default_platforms = default_platforms
        module_name: str = getattr(default_fn, "__module__", "")
        qualname: str = getattr(default_fn, "__qualname__", getattr(default_fn, "__name__", type(default_fn).__name__))
        self.label: str = f"{module_name}.{qualname}" if module_name else qualname
        self._overrides: dict[str, Callable[_P, _R]] = {}
        self._active_platform: Optional[str] = None
        self._active: Callable[_P, _R] = default_fn
        assigned = tuple(attr for attr in functools.WRAPPER_ASSIGNMENTS if hasattr(default_fn, attr))
        functools.update_wrapper(self, default_fn, assigned=assigned)

    def register(
        self,
        *,
        platforms: tuple[str, ...],
        replace: bool = False,
    ) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
        """为当前算子注册指定硬件平台的覆写实现。

        默认拒绝重复注册同一平台且具备多平台原子回滚语义；扩展插件有意替换已有平台覆写时，
        显式传入 ``replace=True``（与 ``BackendSelector.register_attention_backend`` 口径一致）。
        """
        if not platforms:
            raise ValueError(f"platforms must be non-empty when registering override for {self.label!r}.")

        def decorator(impl_fn: Callable[_P, _R]) -> Callable[_P, _R]:
            staged: dict[str, Callable[_P, _R]] = {}
            for platform in platforms:
                if platform in staged or (platform in self._overrides and not replace):
                    raise ValueError(
                        f"Override for {self.label!r} is already registered for platform {platform!r}; "
                        "pass replace=True to override it."
                    )
                if platform in self._overrides:
                    logger.info("Op %s on platform %s: replacing existing platform override.", self.label, platform)
                staged[platform] = impl_fn

            self._overrides.update(staged)
            if self._active_platform is not None and self._active_platform in platforms:
                self.activate(platform=self._active_platform)
            return impl_fn

        return decorator

    def activate(self, platform: Optional[str]) -> None:
        """按选定平台重绑定热路径执行目标：优先命中覆写 -> 平台默认实现 -> 不支持占位函数。"""
        self._active_platform = platform
        if platform is None:
            self._active = self.default_fn
            return
        override: Optional[Callable[_P, _R]] = self._overrides.get(platform)
        if override is not None:
            self._active = override
            return
        if self.default_platforms is not None and platform not in self.default_platforms:
            self._active = _unsupported_op(platform=platform, label=self.label)
            return
        self._active = self.default_fn

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self._active(*args, **kwargs)


# --- 高频装饰器便捷入口 ---
def platform_op(
    *,
    default_platforms: Optional[tuple[str, ...]] = None,
) -> Callable[[Callable[_P, _R]], OpDispatcher[_P, _R]]:
    """使用进程级默认 ``OpRegistry`` 原地声明可覆写算子。"""
    return OpRegistry.get_default().platform_op(default_platforms=default_platforms)


# --- 私有占位实现 ---
def _unsupported_op(*, platform: str, label: str) -> Callable[..., NoReturn]:
    """为未实现该算子的平台生成延迟抛 ``NotImplementedError`` 的占位函数，避免导入期误杀未使用算子。"""

    def op(*args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(f"Op {label!r} is not implemented for platform {platform!r}.")

    op.__name__ = label.rsplit(".", 1)[-1]
    return op
