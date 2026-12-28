"""多硬件算子分发机制与公共算子统一声明包（``lightllm/platform/ops/``）。

设计初衷：
1. 本包同时承载算子分发核心（本文件）与按算子类型划分的公共算子声明（后续按需渐进新增
   ``norm.py``、``activation.py``、``embedding.py``、``sampling.py``、``moe/`` 等，遵循 S-09 不提前堆砌空壳），
   作为全仓跨硬件算子契约与签名的唯一真源；
2. 本包内所有算子声明文件顶层严禁直接导入 ``triton``、``flash_attn``、``sgl_kernel`` 等硬件专属库，
   统一以普通 ``def`` 函数声明并加无参 ``@platform_op``，外部插件或各后端直接导入该算子对象并通过
   ``@my_op.register(platforms=(...))`` 注册覆写，IDE 可直接跳转并校验签名；
3. 所有覆写均在启动期 ``OpRegistry.activate(platform)`` 前完成，激活后一次性绑定 ``OpDispatcher._active``
   并禁止运行期再篡改注册，推理热路径直接转发调用、零查表开销。
"""

from __future__ import annotations

import functools
from functools import lru_cache
from typing import Any, Callable, Generic, ParamSpec, TypeVar

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")


# --- 核心算子注册表与分派器 ---
class OpRegistry:
    """内聚管理所有已声明的 ``OpDispatcher``，负责在启动期一次性按平台激活绑定。"""

    def __init__(self) -> None:
        self._dispatchers: list[OpDispatcher[..., Any]] = []

    @staticmethod
    @lru_cache(maxsize=1)
    def get_default() -> OpRegistry:
        """获取进程级默认 ``OpRegistry`` 单例，供 ``@platform_op`` 与启动初始化共用。"""
        return OpRegistry()

    def platform_op(self, default_fn: Callable[_P, _R]) -> OpDispatcher[_P, _R]:
        """在算子声明文件就地包装默认实现并登记到本注册表。"""
        dispatcher: OpDispatcher[_P, _R] = OpDispatcher(default_fn=default_fn)
        self._dispatchers.append(dispatcher)
        return dispatcher

    def activate(self, platform: str) -> None:
        """按选定硬件平台一次性绑定全部已声明算子分派器，消除推理热路径查表开销。"""
        for dispatcher in self._dispatchers:
            dispatcher.activate(platform=platform)


class OpDispatcher(Generic[_P, _R]):
    """原地算子分派器，承载本算子的按平台覆写注册与热路径直接转发。"""

    def __init__(self, *, default_fn: Callable[_P, _R]) -> None:
        self.default_fn = default_fn
        self._overrides: dict[str, Callable[_P, _R]] = {}
        self._active: Callable[_P, _R] = default_fn
        self._activated: bool = False
        functools.update_wrapper(self, default_fn)

    def register(
        self,
        *,
        platforms: tuple[str, ...],
        replace: bool = False,
    ) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
        """为当前算子注册指定硬件平台的覆写实现（须在启动期 ``activate`` 之前调用）。

        默认拒绝重复注册同一平台且具备多平台原子回滚语义；扩展插件有意替换已有平台覆写时，
        显式传入 ``replace=True``（与 ``BackendSelector.register_attention_backend`` 口径一致）。
        """
        if self._activated:
            raise RuntimeError(f"Cannot register override for {self.__qualname__!r} after activation.")
        if not platforms:
            raise ValueError(f"platforms must be non-empty when registering override for {self.__qualname__!r}.")

        def decorator(impl_fn: Callable[_P, _R]) -> Callable[_P, _R]:
            staged: dict[str, Callable[_P, _R]] = {}
            for platform in platforms:
                if platform in staged or (platform in self._overrides and not replace):
                    raise ValueError(
                        f"Override for {self.__qualname__!r} is already registered for platform {platform!r}; "
                        "pass replace=True to override it."
                    )
                if platform in self._overrides:
                    logger.info(
                        "Op %s on platform %s: replacing existing platform override.",
                        self.__qualname__,
                        platform,
                    )
                staged[platform] = impl_fn

            self._overrides.update(staged)
            return impl_fn

        return decorator

    def activate(self, platform: str) -> None:
        """按选定平台一次性绑定热路径执行目标：命中覆写走覆写，否则回落到默认实现。"""
        self._active = self._overrides.get(platform, self.default_fn)
        self._activated = True

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self._active(*args, **kwargs)


# --- 高频装饰器便捷入口 ---
def platform_op(default_fn: Callable[_P, _R]) -> OpDispatcher[_P, _R]:
    """使用进程级默认 ``OpRegistry`` 原地声明可覆写算子。"""
    return OpRegistry.get_default().platform_op(default_fn=default_fn)
