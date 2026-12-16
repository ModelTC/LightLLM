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
需要 NVIDIA 计算能力 8.9 或更新的 GPU，以及 ``requirements.txt`` 中的依赖。在 H200 上，``auto`` 优先选择
FA3 prefill 和 FlashInfer decode；原生 FlashInfer 路径支持 head_dim 128/256。
其他 head_dim、MTP block decode、非因果 decode 和滑窗 decode 使用 Triton。
FA3 prefill 暂时解码所需 KV，工作区超过 256 MiB 时使用 Triton 分块解码。
可以用 ``--att_backend gqa.prefill=triton gqa.decode=triton`` 显式选择 Triton。

包含 scale 后，KV 存储为 BF16 的 9/32，相同 KV 内存可容纳约 3.56 倍 token；
此比例不包含 attention 临时空间和其他模型内存。

当前支持 head_dim 为 16、32、64、128、256 的 Llama/Qwen GQA/MHA/MQA，
以及 Qwen 混合模型的 full-attention 层。支持 CUDA Graph、前缀缓存、滑动窗口
和 MTP block decode。此入口用于普通 GQA 层。

普通 DeepSeek/GLM MLA 和 GLM-5.3 Flash 稀疏 MLA 也支持 NVFP4。详见 :doc:`fp8_kv_quantization`。
