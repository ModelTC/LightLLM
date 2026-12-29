"""多硬件算子分发机制与公共算子统一声明包（``lightllm/platform/ops/``）。

设计初衷：
1. 本包同时承载算子分发器（本文件）与按算子类型划分的公共算子声明（如 ``norm.py`` 及后续按需渐进
   新增的 ``activation.py``、``embedding.py``、``sampling.py``、``moe/`` 等，遵循 S-09 不提前堆砌空壳），
   作为全仓跨硬件算子契约与签名的唯一真源；
2. ``@platform_op()`` 默认装饰的原函数**仅作纯接口签名与文档声明，不可直接运行**（顶层严禁导入
   ``triton``、``flash_attn``、``sgl_kernel`` 等硬件专属库）；若声明函数本身就是纯 PyTorch 跨平台实现，
   可传 ``@platform_op(register_as_all=True)`` 一步注册为 ``"all"`` 通用回退实现；各硬件后端与加速插件
   模块统一通过 ``@my_op.register(platforms=(...))`` 注册实现，IDE 可直接跳转并校验签名；
3. ``OpDispatcher`` 在首次调用时按“当前平台定制实现 -> ``"all"`` 通用实现 -> 抛 ``NotImplementedError``”
   一次性绑定 ``_active``，后续推理热路径零查表直调。
"""

from __future__ import annotations

import functools
from typing import Callable, ClassVar, Generic, Optional, ParamSpec, TypeVar

from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")


class OpDispatcher(Generic[_P, _R]):
    """原地算子分派器，将纯接口声明按运行平台分发到定制实现或 ``"all"`` 通用回退实现。"""

    # 特殊平台标记：注册所有硬件均可尝试执行的通用回退实现（仅在无当前平台定制实现时生效）
    ALL_PLATFORMS: ClassVar[str] = "all"

    def __init__(self, *, decl_fn: Callable[_P, _R], register_as_all: bool = False) -> None:
        self._overrides: dict[str, Callable[_P, _R]] = {}
        if register_as_all:
            self._overrides[self.ALL_PLATFORMS] = decl_fn
        self._active: Callable[_P, _R] = self._bind_and_call
        functools.update_wrapper(self, decl_fn)

    def register(
        self,
        *,
        platforms: tuple[str, ...],
        replace: bool = False,
    ) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
        """为当前算子声明注册可执行实现。

        - ``platforms=("cuda", "musa")``：为指定硬件平台注册定制实现；
        - ``platforms=("all",)``：注册所有平台均可尝试执行的通用回退实现（须单独传入，不与具体平台混写）；
        - 默认拒绝重复注册且具备多平台原子回滚语义；有意替换已有实现时显式传 ``replace=True``。
        """
        if not platforms:
            raise ValueError(f"platforms must be non-empty when registering impl for {self.__qualname__!r}.")
        if self.ALL_PLATFORMS in platforms and len(platforms) > 1:
            raise ValueError(
                f"Use platforms=({self.ALL_PLATFORMS!r},) alone for universal fallback of {self.__qualname__!r}."
            )

        def decorator(impl_fn: Callable[_P, _R]) -> Callable[_P, _R]:
            staged: dict[str, Callable[_P, _R]] = {}
            for platform in platforms:
                if platform in staged or (platform in self._overrides and not replace):
                    raise ValueError(
                        f"Implementation for {self.__qualname__!r} is already registered for platform {platform!r}; "
                        "pass replace=True to override it."
                    )
                if platform in self._overrides:
                    logger.info(
                        "Op %s on platform %s: replacing existing implementation.",
                        self.__qualname__,
                        platform,
                    )
                staged[platform] = impl_fn

            self._overrides.update(staged)
            self._active = self._bind_and_call
            return impl_fn

        return decorator

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self._active(*args, **kwargs)

    def _bind_and_call(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        """首次调用时按“当前平台定制 -> ``"all"`` 通用回退”一次性绑定，后续热路径直调无查表。"""
        if not self._overrides:
            raise NotImplementedError(f"Op {self.__qualname__!r} has no implementation registered.")

        # 若仅注册了 "all" 通用实现，无需读取环境变量即可确定唯一目标
        if len(self._overrides) == 1 and self.ALL_PLATFORMS in self._overrides:
            impl: Callable[_P, _R] = self._overrides[self.ALL_PLATFORMS]
            self._active = impl
            return impl(*args, **kwargs)

        platform_name: str = get_env_start_args().hardware_platform
        resolved: Optional[Callable[_P, _R]] = self._overrides.get(platform_name)
        if resolved is None:
            resolved = self._overrides.get(self.ALL_PLATFORMS)
        if resolved is None:
            raise NotImplementedError(
                f"Op {self.__qualname__!r} has no implementation registered for platform "
                f"{platform_name!r} (or {self.ALL_PLATFORMS!r})."
            )
        self._active = resolved
        return resolved(*args, **kwargs)


# --- 高频装饰器便捷入口 ---
def platform_op(
    *,
    register_as_all: bool = False,
) -> Callable[[Callable[_P, _R]], OpDispatcher[_P, _R]]:
    """在算子声明文件原地声明算子契约入口。

    Args:
        register_as_all: 为 ``False``（默认）时仅作纯契约声明，不可直接运行；为 ``True`` 时同时将
            被装饰的跨平台实现函数注册为 ``"all"`` 通用回退实现。
    """

    def decorator(decl_fn: Callable[_P, _R]) -> OpDispatcher[_P, _R]:
        return OpDispatcher(decl_fn=decl_fn, register_as_all=register_as_all)

    return decorator
