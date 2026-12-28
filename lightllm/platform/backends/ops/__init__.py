"""多硬件公共算子统一声明目录（占位入口）。

设计初衷：
将所有需要跨硬件适配的公共基础算子集中按算子类型分文件/子目录声明在此目录下，作为全仓算子契约与
调用签名的唯一真源，避免算子散落在各模型目录中难以发现或重复定义。

推荐的分类组织方式（按需渐进新增，遵循 S-09 不提前堆砌未使用的空壳接口）：
- ``norm.py``：RMSNorm、LayerNorm、GatedRMSNorm 等归一化算子；
- ``activation.py``：SiLU-and-Mul、GeLU-and-Mul 等激活融合算子；
- ``embedding.py``：词表 Embedding 等查表算子；
- ``sampling.py``：Top-K / Top-P / Softmax 等采样算子；
- ``moe/``：算子数量较多的大类（如 MoE 路由、量化、重排）可按子目录继续细分。

接入约定：
1. 本目录下各算子文件顶层严禁直接导入 ``triton``、``flash_attn``、``sgl_kernel`` 等硬件专属库，
   保证无 CUDA/Triton 的异构硬件插件（如 Ascend NPU）可以安全 ``import`` 并调用 ``@op.register(...)``；
2. 每个算子使用 ``@platform_op`` 原地声明统一签名与默认实现，各后端（如 ``backends/cuda_like/ops/``、
   ``backends/ascend/ops/`` 或外部 ``lightllm.plugins`` 插件包）直接导入该算子对象并通过
   ``@my_op.register(platforms=(...))`` 注册平台覆写实现。
"""
