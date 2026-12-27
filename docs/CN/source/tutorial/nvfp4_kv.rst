NVFP4 KV 缓存
==============

``--llm_kv_type nvfp4kv`` 使用 vLLM/FlashInfer 的 NVFP4 量化配方：
K/V 使用 E2M1，每 token、每 KV head、每 16 个特征值共享一个动态 E4M3 scale。
全局 K/V scale 固定为 1，对齐 checkpoint 未提供全局校准 scale 时的行为。
此模式不需要校准导出，也不接受 ``--kv_quant_calibration_config_path``。

.. code-block:: bash

    python -m lightllm.server.api_server \
      --model_dir /path/to/model --tp 2 --dp 1 \
      --data_type bfloat16 --llm_kv_type nvfp4kv

Q 保持 BF16/FP16，prefill 与 decode 均读取量化后的 K/V。
需要 NVIDIA 计算能力 8.9 或更新的 GPU，以及 ``requirements.txt`` 中的依赖。
Triton 支持预填充和解码，在计算时逐块解码。自动选择时，预填充优先尝试可用的加速后端。
可以用 ``--att_backend gqa.prefill=triton gqa.decode=triton`` 显式选择 Triton。

包含 scale 后，KV 存储为 BF16 的 9/32，相同 KV 内存可容纳约 3.56 倍 token；
此比例不包含 attention 临时空间和其他模型内存。

当前支持 head_dim 为 16、32、64、128、256 的 Llama/Qwen GQA/MHA/MQA，
以及 Qwen 混合模型的 full-attention 层。支持 CUDA Graph、前缀缓存、滑动窗口
和 MTP block decode。此 GQA 路径不支持 ALiBi、attention sink、双向图像区间和非默认 attention scale。

在兼容的 Hopper GPU 上，预填充优先使用 FA3。滑窗只解码本步可见的历史后缀。临时 K/V 超过 256 MiB 或单批请求超过 65,535 时自动回退到 Triton。

自动预填充依次尝试 FA3、FlashInfer、Triton。开启 EP MoE 后，自动选择会跳过 FlashInfer。
FlashInfer 可直接读取 head_dim 为 128 或 256 的量化页和块 scale。在受支持的设备上，单行因果解码优先使用 FlashInfer。MTP、非因果或滑窗解码使用 Triton。
