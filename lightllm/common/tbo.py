"""在调用线程上通过两个微批 greenlet 直接互跳（g0 <-> g1）驱动 TBO 交错前向。

模型层保持普通同步写法，只有 DeepEP 在显式切换点调用 ``TboScheduler.yield_microbatch()`` 让出执行权。
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, TypeVar

try:
    import greenlet
except ImportError:
    greenlet = None

Item = TypeVar("Item")
Output = TypeVar("Output")


class TboScheduler:
    """单线程双微批（TBO）greenlet 调度器。"""

    @classmethod
    def is_active(cls) -> bool:
        """仅当当前执行位于 ``run()`` 创建的微批协程内时返回 True。"""
        return greenlet is not None and isinstance(greenlet.getcurrent(), cls._MicrobatchGreenlet)

    @classmethod
    def yield_microbatch(cls) -> None:
        """在 TBO 微批协程内直接切换到对端微批；非 TBO 或对端已结束时为空操作。"""
        if greenlet is None:
            return
        current = greenlet.getcurrent()
        if isinstance(current, cls._MicrobatchGreenlet) and current.peer is not None and not current.peer.dead:
            current.peer.switch()

    @classmethod
    def run(cls, fn: Callable[[Item], Output], items: Iterable[Item]) -> tuple[Output, ...]:
        """单微批直接内联执行（不依赖 greenlet）；双微批通过两个微批协程直接互跳交错推进。"""
        item_list = list(items)
        if len(item_list) <= 1:
            return tuple(fn(item) for item in item_list)
        assert len(item_list) == 2, f"TBO supports at most 2 microbatches, got {len(item_list)}"
        if greenlet is None:
            raise ModuleNotFoundError("Microbatch overlap requires greenlet (`pip install greenlet`).")

        item0, item1 = item_list
        outputs: list[Any] = [None, None]

        def run0() -> None:
            outputs[0] = fn(item0)

        def run1() -> None:
            outputs[1] = fn(item1)

        g0 = cls._MicrobatchGreenlet(run0)
        g1 = cls._MicrobatchGreenlet(run1)
        g0.peer = g1
        g1.peer = g0
        try:
            # 正常对称场景下，g0.switch() 会驱动 g0 <-> g1 交替跑完，直到一方先 return 回到主协程；
            # 随后补推另一方跑完剩余收尾逻辑；若两边暂停次数不等，循环会自动排空未完成的一方。
            while not (g0.dead and g1.dead):
                if not g0.dead:
                    g0.switch()
                if not g1.dead:
                    g1.switch()
            return outputs[0], outputs[1]
        finally:
            # 异常退出兜底清理：
            # 1. bool(runner) 为 True 仅表示协程“已启动且尚未结束”，跳过未启动或已结束的协程；
            # 2. 注入 GreenletExit（继承自 BaseException）沿调用栈展开 finally 清理并静默退出；
            # 3. 暂存首个清理异常，确保一方清理失败不阻断另一方退出及 peer 引用断开。
            cleanup_error: BaseException | None = None
            for runner in (g0, g1):
                if bool(runner):
                    try:
                        runner.throw(greenlet.GreenletExit)
                    except BaseException as exc:
                        if cleanup_error is None:
                            cleanup_error = exc
            g0.peer = g1.peer = None
            if cleanup_error is not None:
                raise cleanup_error

    class _MicrobatchGreenlet(greenlet.greenlet if greenlet is not None else object):
        """区分 TBO 微批协程与外部无关 greenlet，并在实例上记录对端协程。"""

        peer: TboScheduler._MicrobatchGreenlet | None = None
