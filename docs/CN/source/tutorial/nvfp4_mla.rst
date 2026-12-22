NVFP4 MLA KV
============

普通 DeepSeek/GLM MLA 可以使用 ``--llm_kv_type nvfp4kv``。
latent 按 16 个元素动态量化为 E2M1，每组保存一个 E4M3 scale，无需离线校准。
Q 保持计算精度。带 RoPE 的 MLA 保留 RoPE 原始精度。普通 MLA 使用 ``triton`` 后端，
在计算 tile 内解码历史 KV。预填充直接使用当前块的原精度 KV，解码读取量化缓存。需要计算能力 8.9 或更高的 NVIDIA GPU，计算类型为 BF16 或 FP16。
NVFP4 不接受 ``--kv_quant_calibration_config_path``。P/D 两端须使用相同的 KV 编码和 RoPE 数据类型。
DeepSeek-V3.2 的稀疏 MLA 不支持此模式。

GLM-5.3 Flash NVFP4 KV
----------------------

GLM-5.3 Flash 使用 BF16 计算，并保留现有 K-pool 索引格式和线性注意力状态：

.. code-block:: console

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/GLM-5.3-Flash --disable_vision --tp 4 \
        --data_type bfloat16 --llm_kv_type nvfp4kv --page_size 16 \
        --chunked_prefill_size 4096

GLM 的 NVFP4 注意力路径需要 Hopper GPU 及兼容的 FlashMLA 和 FA3，安装方式见安装指南。
KV 按压缩格式保存，计算时按需使用临时 BF16 workspace。
实际可加载 token 容量取决于权重、运行态和显存预算。
GLM 的 KV 页须为 4 的倍数。默认 ``--page_size 1`` 启动时自动调整为 4，
也可以显式指定 16 等更大的页。CPU/P-D 页同样须按 4 对齐。
GLM 的原生 MTP 与主模型使用相同的 NVFP4 编码。
仅写缓存的 EAGLE 和单步 Vanilla 草稿以 eager 模式预填充，按当前请求边界写入 K-pool。主模型和解码图不受影响。
