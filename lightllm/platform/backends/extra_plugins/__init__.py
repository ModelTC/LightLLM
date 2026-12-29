"""加速插件仓内模块目录占位（``lightllm/platform/backends/extra_plugins/``）。

设计初衷：
所有通过 ``--extra_plugins`` 启用的算子加速插件均在本目录下提供显式模块（例如 ``fast_ops.py``），
由 ``lightllm/platform/__init__.py`` 中的 ``_load_extra_plugins`` 通过 ``if / elif`` 显式按需导入；
模块在被导入时按需懒导入第三方底层加速库，并通过 ``@op.register(platforms=(...), replace=True)``
完成算子覆写注册（Attention Backend 保持静态分表管理，不在运行期动态篡改 ``selector._REGISTRY``）。
"""
