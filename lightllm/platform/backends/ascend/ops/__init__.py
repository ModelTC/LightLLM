"""昇腾 Ascend NPU 硬件后端算子实现目录占位（``lightllm/platform/backends/ascend/ops/``）。

设计初衷：
与 ``lightllm/platform/ops/`` 中的公共算子契约一一对应，后续按算子类别（如 ``norm.py``、
``activation.py``、``embedding.py``、``rotary.py``、``sampling.py`` 等）渐进存放 Ascend NPU
独立解耦的算子实现（遵循 S-10 不依赖 CUDA 后端），并通过 ``@my_op.register(platforms=("ascend",))``
向对应算子分派器注册。
"""
