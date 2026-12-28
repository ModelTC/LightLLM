"""算子原地所有权与启动期绑定分发机制。

设计初衷：
1. 消除集中式 ``PlatformOps`` 镜像层：每个算子的默认实现与签名留在原模块中作为唯一真源，
   只需用 ``@platform_op("...")`` 原地声明可覆写点，使 ``lightllm/platform/`` 彻底不再反向导入模型代码；
2. 推理热路径零查表开销：在启动期调用 ``OpRegistry.activate(platform)`` 时一次性将每个
   ``OpDispatcher._active`` 绑定为最终实现函数，推理前向直接转发调用；
3. 导入顺序无关：无论模型算子在 ``activate`` 之前还是之后才被延迟导入，也无论 ``@override_op``
   何时注册，分派器都会保持与当前激活平台一致的最终绑定。
"""

from __future__ import annotations

import functools
from functools import lru_cache
from typing import Any, Callable, Generic, NoReturn, Optional, ParamSpec, TypeVar

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")
_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])


# --- 核心算子注册表与分派器 ---
class OpRegistry:
    """内聚管理原地算子分派器、平台覆盖表与当前激活平台。"""

    def __init__(self) -> None:
        self._dispatchers: dict[str, OpDispatcher[..., Any]] = {}
        self._overrides: dict[tuple[str, str], Callable[..., Any]] = {}
        self._active_platform: Optional[str] = None

    @staticmethod
    @lru_cache(maxsize=1)
    def get_default() -> OpRegistry:
        """获取进程级默认 ``OpRegistry`` 单例，供模块级装饰器与启动初始化共用。"""
        return OpRegistry()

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

    def override_op(
        self,
        name: str,
        *,
        platforms: tuple[str, ...],
        replace: bool = False,
    ) -> Callable[[_FuncT], _FuncT]:
        """为指定硬件平台注册算子覆盖实现。

        默认拒绝重复注册同一 ``(platform, name)`` 且具备多平台原子回滚语义；
        扩展优化插件有意替换已有平台覆盖实现时，显式传入 ``replace=True``（与
        ``BackendSelector.register_attention_backend`` 口径一致）。
        """
        if not name or not name.strip():
            raise ValueError("Op name must be a non-empty string.")
        if not platforms:
            raise ValueError(f"platforms must be non-empty when overriding op {name!r}.")

        def decorator(impl_fn: _FuncT) -> _FuncT:
            staged: dict[tuple[str, str], Callable[..., Any]] = {}
            for platform in platforms:
                key: tuple[str, str] = (platform, name)
                if key in staged or (key in self._overrides and not replace):
                    raise ValueError(
                        f"Op {name!r} override is already registered for platform {platform!r}; "
                        "pass replace=True to override it."
                    )
                if key in self._overrides:
                    logger.info("Op %s on platform %s: replacing existing platform override.", name, platform)
                staged[key] = impl_fn

            self._overrides.update(staged)
            # 若当前平台已激活且命中，同步刷新对应分派器绑定
            if self._active_platform is not None and self._active_platform in platforms:
                dispatcher: Optional[OpDispatcher[..., Any]] = self._dispatchers.get(name)
                if dispatcher is not None:
                    self._bind_dispatcher(dispatcher=dispatcher, platform=self._active_platform)
            return impl_fn

        return decorator

    def activate(self, platform: Optional[str]) -> None:
        """按选定硬件平台一次性绑定全部已声明算子分派器，消除推理热路径查表开销。"""
        self._active_platform = platform
        for dispatcher in self._dispatchers.values():
            self._bind_dispatcher(dispatcher=dispatcher, platform=platform)

    def _bind_dispatcher(self, *, dispatcher: OpDispatcher[..., Any], platform: Optional[str]) -> None:
        """按“覆盖实现 -> 平台默认实现 -> 不支持占位函数”顺序解析并绑定单个分派器。"""
        if platform is None:
            dispatcher.bind(impl=dispatcher.default_fn)
            return
        override: Optional[Callable[..., Any]] = self._overrides.get((platform, dispatcher.name))
        if override is not None:
            dispatcher.bind(impl=override)
            return
        if dispatcher.default_platforms is not None and platform not in dispatcher.default_platforms:
            dispatcher.bind(impl=_unsupported_op(platform=platform, name=dispatcher.name))
            return
        dispatcher.bind(impl=dispatcher.default_fn)


class OpDispatcher(Generic[_P, _R]):
    """原地算子分派器。

    设计初衷：通过 ``Generic[_P, _R]`` 完整保留原函数的参数与返回值类型签名（同时兼容
    Triton ``Autotuner`` 这类缺少 ``__name__`` 的可调用对象），启动期一次性重绑定 ``_active``。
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

    def bind(self, impl: Callable[_P, _R]) -> None:
        """更新当前分派器绑定的目标实现，由所属 ``OpRegistry`` 在激活或热注册时调用。"""
        self._active = impl

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self._active(*args, **kwargs)


# --- 高频装饰器便捷入口 ---
def platform_op(
    name: str,
    *,
    default_platforms: Optional[tuple[str, ...]] = None,
) -> Callable[[Callable[_P, _R]], OpDispatcher[_P, _R]]:
    """使用进程级默认 ``OpRegistry`` 原地声明可覆写算子。"""
    return OpRegistry.get_default().platform_op(name=name, default_platforms=default_platforms)


def override_op(
    name: str,
    *,
    platforms: tuple[str, ...],
    replace: bool = False,
) -> Callable[[_FuncT], _FuncT]:
    """向进程级默认 ``OpRegistry`` 注册平台算子覆盖。"""
    return OpRegistry.get_default().override_op(name=name, platforms=platforms, replace=replace)


# --- 私有占位实现 ---
def _unsupported_op(platform: str, name: str) -> Callable[..., NoReturn]:
    """为未实现该算子的平台生成延迟抛 ``NotImplementedError`` 的占位函数，避免导入期误杀未使用算子。"""

    def op(*args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(f"Op {name!r} is not implemented for platform {platform!r}.")

    op.__name__ = name.rsplit(".", 1)[-1]
    return op
