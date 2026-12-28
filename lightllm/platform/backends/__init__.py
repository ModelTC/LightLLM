"""硬件平台后端实现包。

设计初衷：所有支持的硬件平台均在本包下提供显式后端目录与代理类（如 ``cuda_like/``、``ascend/``），
由 ``lightllm.platform.get_hardware_backend`` 按 ``--hardware_platform`` 显式按需导入，避免未选用
硬件的底层依赖被提前加载。
"""
