"""算子原地所有权与启动期绑定分发机制。

设计初衷：
1. 消除集中式 ``PlatformOps`` 镜像层：每个算子的默认实现与签名留在原模块中作为唯一真源，
   只需用 ``@platform_op("...")`` 原地声明可覆写点，使 ``lightllm/platform/`` 彻底不再反向导入模型代码；
2. 推理热路径零查表开销：在启动期调用 ``activate_platform_ops(platform)`` 时一次性把每个
   ``OpDispatcher._active`` 指向最终实现函数，推理前向直接转发调用；
3. 导入顺序无关：无论模型算子在 ``activate`` 之前还是之后才被延迟导入，也无论 ``@override_op``
   何时注册，分派器都会保持与当前激活平台一致的最终绑定。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
from functools import lru_cache
from typing import Any, Callable, Generic, Iterator, NoReturn, Optional, ParamSpec, TypeVar, overload

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")
_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])


# --- 核心算子注册表与分派器 ---
class OpRegistry:
    """内聚管理原地算子分派器、平台覆盖表、当前激活平台与扩展插件作用域。

    设计初衷：将所有算子分派与覆盖状态收拢到独立可实例化的对象内，彻底消除模块级全局字典与全局标志；
    同时持有独立 ``ContextVar`` 区分“硬件平台插件覆盖”与“``--extra_plugins`` 扩展插件覆盖”两层优先级。
    """

    def __init__(self) -> None:
        self._dispatchers: dict[str, OpDispatcher[..., Any]] = {}
        self._overrides: dict[tuple[str, str], _OpOverride] = {}
        self._active_platform: Optional[str] = None
        self._extra_plugin_registering: ContextVar[bool] = ContextVar(
            f"extra_plugin_registering_{id(self)}",
            default=False,
        )

    @property
    def active_platform(self) -> Optional[str]:
        """返回当前已激活的硬件平台名；未调用 ``activate`` 前为 ``None``。"""
        return self._active_platform

    def platform_op(
        self,
        name: str,
        *,
        default_platforms: Optional[tuple[str, ...]] = None,
    ) -> Callable[[Callable[_P, _R]], OpDispatcher[_P, _R]]:
        """在算子原文件就地声明可被硬件插件覆写的算子入口。

        Args:
            name: 算子全局唯一名（例如 ``"norm.rms_norm"``、``"rotary.rotary_emb"``）。
            default_platforms: 默认实现可运行的平台元组；``None`` 表示默认实现跨平台可用（如纯 PyTorch），
                否则在未命中覆盖的其他平台上激活时绑定为抛 ``NotImplementedError`` 的占位函数。
        """
        if not name or not name.strip():
            raise ValueError("Op name must be a non-empty string.")
        if default_platforms is not None and not default_platforms:
            raise ValueError(f"default_platforms must be None or non-empty for op {name!r}.")

        def decorator(default_fn: Callable[_P, _R]) -> OpDispatcher[_P, _R]:
            if name in self._dispatchers:
                raise ValueError(f"Platform op {name!r} is already defined.")
            dispatcher: OpDispatcher[_P, _R] = OpDispatcher(
                name=name,
                default_fn=default_fn,
                default_platforms=default_platforms,
            )
            # 兼容延迟导入：若 activate 已先执行，导入时立刻完成绑定
            if self._active_platform is not None:
                self._bind_dispatcher(dispatcher=dispatcher, platform=self._active_platform)
            self._dispatchers[name] = dispatcher
            return dispatcher

        return decorator

    @overload
    def override_op(
        self,
        name: str,
        *,
        platforms: tuple[str, ...],
        fn: None = None,
    ) -> Callable[[_FuncT], _FuncT]:
        ...

    @overload
    def override_op(
        self,
        name: str,
        *,
        platforms: tuple[str, ...],
        fn: _FuncT,
    ) -> _FuncT:
        ...

    def override_op(
        self,
        name: str,
        *,
        platforms: tuple[str, ...],
        fn: Optional[_FuncT] = None,
    ) -> Callable[..., Any]:
        """为指定硬件平台注册算子覆盖实现（支持装饰器与直接调用两种用法）。

        优先级：默认实现（``@platform_op``）< 平台插件覆盖 < ``--extra_plugins`` 扩展插件覆盖。
        同一层级重复注册同一 ``(platform, name)`` 将抛出 ``ValueError``，且多平台注册具备原子回滚语义。
        """
        if not name or not name.strip():
            raise ValueError("Op name must be a non-empty string.")
        if not platforms:
            raise ValueError(f"platforms must be non-empty when overriding op {name!r}.")

        def _register(impl_fn: _FuncT) -> _FuncT:
            extra_plugin: bool = self.is_extra_plugin_registering()
            staged: dict[tuple[str, str], _OpOverride] = {}
            for platform in platforms:
                key: tuple[str, str] = (platform, name)
                current: Optional[_OpOverride] = staged.get(key, self._overrides.get(key))
                if current is None:
                    staged[key] = _OpOverride(fn=impl_fn, extra_plugin=extra_plugin)
                    continue
                if extra_plugin and not current.extra_plugin:
                    logger.info("Op %s on platform %s: extra plugin replaced platform override.", name, platform)
                    staged[key] = _OpOverride(fn=impl_fn, extra_plugin=True)
                    continue
                raise ValueError(f"Op {name!r} override is already registered for platform {platform!r}.")

            self._overrides.update(staged)
            # 若当前平台已激活且命中，同步刷新对应分派器绑定
            if self._active_platform is not None and self._active_platform in platforms:
                dispatcher: Optional[OpDispatcher[..., Any]] = self._dispatchers.get(name)
                if dispatcher is not None:
                    self._bind_dispatcher(dispatcher=dispatcher, platform=self._active_platform)
            return impl_fn

        if fn is not None:
            return _register(fn)
        return _register

    def activate(self, platform: Optional[str]) -> None:
        """按选定硬件平台一次性绑定全部已声明算子分派器，消除推理热路径查表开销。"""
        self._active_platform = platform
        for dispatcher in self._dispatchers.values():
            self._bind_dispatcher(dispatcher=dispatcher, platform=platform)

    def get_dispatcher(self, name: str) -> OpDispatcher[..., Any]:
        """按算子唯一名查询已声明的 ``OpDispatcher``，未声明时抛出 ``KeyError``。"""
        dispatcher: Optional[OpDispatcher[..., Any]] = self._dispatchers.get(name)
        if dispatcher is None:
            raise KeyError(f"Platform op {name!r} is not defined.")
        return dispatcher

    def has_override(self, *, platform: str, name: str) -> bool:
        """判断指定平台上的指定算子是否已登记覆盖实现。"""
        return (platform, name) in self._overrides

    def is_extra_plugin_override(self, *, platform: str, name: str) -> bool:
        """判断指定平台上的算子覆盖是否来自 ``--extra_plugins`` 扩展插件层。"""
        override: Optional[_OpOverride] = self._overrides.get((platform, name))
        return override is not None and override.extra_plugin

    @contextmanager
    def extra_plugin_scope(self) -> Iterator[None]:
        """标记当前上下文处于 ``--extra_plugins`` 插件加载期，使其中 ``override_op`` 获得更高覆盖优先级。"""
        token = self._extra_plugin_registering.set(True)
        try:
            yield
        finally:
            self._extra_plugin_registering.reset(token)

    def is_extra_plugin_registering(self) -> bool:
        """查询当前执行上下文是否处于 ``extra_plugin_scope`` 之内。"""
        return self._extra_plugin_registering.get()

    def _bind_dispatcher(self, *, dispatcher: OpDispatcher[..., Any], platform: Optional[str]) -> None:
        """按“覆盖实现 -> 平台默认实现 -> 不支持占位函数”顺序解析并绑定单个分派器。"""
        if platform is None:
            dispatcher.bind(impl=dispatcher.default_fn)
            return
        override: Optional[_OpOverride] = self._overrides.get((platform, dispatcher.name))
        if override is not None:
            dispatcher.bind(impl=override.fn)
            return
        if dispatcher.default_platforms is not None and platform not in dispatcher.default_platforms:
            dispatcher.bind(impl=_unsupported_op(platform=platform, name=dispatcher.name))
            return
        dispatcher.bind(impl=dispatcher.default_fn)


class OpDispatcher(Generic[_P, _R]):
    """原地算子分派器。

    设计初衷：在算子原文件原地替换原函数句柄，通过 ``Generic[_P, _R]`` 完整保留原函数的参数与返回值
    类型签名（同时兼容 Triton ``Autotuner`` 这类缺少 ``__name__`` 的可调用对象）。默认直接转发到原模块实现，
    启动期由 ``OpRegistry`` 一次性重绑定 ``_active``，使推理热路径无需查字典。
    """

    def __init__(
        self,
        *,
        name: str,
        default_fn: Callable[_P, _R],
        default_platforms: Optional[tuple[str, ...]] = None,
    ) -> None:
        self.name = name
        self.default_fn = default_fn
        self.default_platforms = default_platforms
        self._active: Callable[_P, _R] = default_fn
        assigned = tuple(attr for attr in functools.WRAPPER_ASSIGNMENTS if hasattr(default_fn, attr))
        functools.update_wrapper(self, default_fn, assigned=assigned)

    @property
    def active_impl(self) -> Callable[_P, _R]:
        """返回当前已绑定的实际执行函数（主要用于启动诊断与单测校验）。"""
        return self._active

    def bind(self, impl: Callable[_P, _R]) -> None:
        """更新当前分派器绑定的目标实现，由所属 ``OpRegistry`` 在激活或热注册时调用。"""
        self._active = impl

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self._active(*args, **kwargs)


# --- 进程级默认注册表与便捷入口 ---
@lru_cache(maxsize=1)
def get_op_registry() -> OpRegistry:
    """获取进程级默认 ``OpRegistry`` 单例，供模块级装饰器与启动初始化共用。"""
    return OpRegistry()


def platform_op(
    name: str,
    *,
    default_platforms: Optional[tuple[str, ...]] = None,
) -> Callable[[Callable[_P, _R]], OpDispatcher[_P, _R]]:
    """使用进程级默认 ``OpRegistry`` 原地声明可覆写算子（``get_op_registry().platform_op`` 的便捷入口）。"""
    return get_op_registry().platform_op(name=name, default_platforms=default_platforms)


@overload
def override_op(
    name: str,
    *,
    platforms: tuple[str, ...],
    fn: None = None,
) -> Callable[[_FuncT], _FuncT]:
    ...


@overload
def override_op(
    name: str,
    *,
    platforms: tuple[str, ...],
    fn: _FuncT,
) -> _FuncT:
    ...


def override_op(
    name: str,
    *,
    platforms: tuple[str, ...],
    fn: Optional[_FuncT] = None,
) -> Callable[..., Any]:
    """向进程级默认 ``OpRegistry`` 注册平台算子覆盖（``get_op_registry().override_op`` 的便捷入口）。"""
    return get_op_registry().override_op(name=name, platforms=platforms, fn=fn)


def activate_platform_ops(platform: Optional[str]) -> None:
    """激活进程级默认 ``OpRegistry`` 的目标硬件平台并一次性绑定所有算子。"""
    get_op_registry().activate(platform=platform)


def get_op_dispatcher(name: str) -> OpDispatcher[..., Any]:
    """从进程级默认 ``OpRegistry`` 中按名称获取算子分派器。"""
    return get_op_registry().get_dispatcher(name=name)


# --- 私有辅助结构与占位实现 ---
@dataclass(frozen=True)
class _OpOverride:
    # 登记的算子覆盖实现函数，由 OpRegistry._bind_dispatcher 在激活平台时绑定
    fn: Callable[..., Any]
    # 是否由 --extra_plugins 扩展插件登记（True 允许覆盖平台插件登记的 False 实现，但禁止同级重复）
    extra_plugin: bool


def _unsupported_op(platform: str, name: str) -> Callable[..., NoReturn]:
    """为未实现该算子的平台生成延迟抛 ``NotImplementedError`` 的占位函数，避免导入期误杀未使用算子。"""

    def op(*args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(f"Op {name!r} is not implemented for platform {platform!r}.")

    op.__name__ = name.rsplit(".", 1)[-1]
    return op
