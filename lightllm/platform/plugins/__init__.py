"""扩展插件仓内代理类基类与目录占位（``lightllm/platform/plugins/``）。

设计初衷：
与 ``lightllm/common/attention/backend/backends/`` 保持一致，所有通过 ``--extra_plugins`` 启用的
扩展优化插件均在本目录下提供显式代理类（继承 ``ExtraPlugin``），并在 ``lightllm/platform/__init__.py``
的 ``_resolve_extra_plugin`` 中显式分支按需导入：
- 第三方闭源或独立 pip 安装的底层算子库在代理类的 ``register()`` 内懒导入，既支持独立分发，
  又保证全仓 100% 静态可读、可跳转，彻底省去 ``importlib.metadata.entry_points`` 隐式发现机制；
- 每个插件代理类在 ``register()`` 中调用 ``@op.register(platforms=(...), replace=True)`` 或
  ``register_attention_backend(...)`` 完成覆写注册。
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ExtraPlugin(ABC):
    """扩展插件仓内代理抽象基类。"""

    @abstractmethod
    def register(self) -> None:
        """执行该插件的算子覆写或 Attention 后端注册（内部按需懒导入第三方算子库）。"""
