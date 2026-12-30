"""NVIDIA CUDA 硬件后端算子实现目录占位（``lightllm/platform/backends/cuda/ops/``）。

设计初衷：
与 ``lightllm/platform/ops/`` 中的公共算子契约一一对应，后续按算子类别（如 ``norm.py``、
``activation.py``、``embedding.py``、``rotary.py``、``sampling.py`` 等）渐进存放 CUDA 平台
具体算子实现，并通过 ``@my_op.register(platforms=("cuda",))`` 向对应算子分派器注册。
"""
