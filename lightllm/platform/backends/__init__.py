"""硬件平台后端与加速插件实现包。

设计初衷：
- 所有支持的硬件平台均在本包下提供显式后端目录与后端类（如 ``cuda_like/``、``ascend/``），
  由 ``lightllm.platform.get_hardware_backend`` 按 ``--hardware_platform`` 显式按需导入；
- 可选的算子/注意力加速插件集中放在 ``extra_plugins/`` 下，由 ``--extra_plugins`` 显式按需导入，
  避免未选用硬件或加速库的底层依赖被提前加载。
"""
