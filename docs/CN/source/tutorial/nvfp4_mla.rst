NVFP4 MLA KV
============

普通 DeepSeek/GLM MLA 可以使用 ``--llm_kv_type nvfp4kv``。
latent 按 16 个元素动态量化为 E2M1，每组保存一个 E4M3 scale，无需离线校准。
Q 保持计算精度。带 RoPE 的 MLA 保留 RoPE 原始精度。普通 MLA 使用 ``triton`` 后端，
在计算 tile 内解码历史 KV。预填充直接使用当前块的原精度 KV，解码读取量化缓存。需要计算能力 8.9 或更高的 NVIDIA GPU，计算类型为 BF16 或 FP16。
NVFP4 不接受 ``--kv_quant_calibration_config_path``。P/D 两端须使用相同的 KV 编码和 RoPE 数据类型。
DeepSeek-V3.2 的稀疏 MLA 不支持此模式。
