NVFP4 MLA KV
============

Use ``--llm_kv_type nvfp4kv`` for standard DeepSeek/GLM MLA.
Latents are dynamically quantized to E2M1 with one E4M3 scale per 16 elements;
no calibration file is required. Q retains the computation precision, and MLA with
RoPE retains its original RoPE precision. Prefill uses the original precision for the current
chunk and reads quantized history. Decode reads the quantized cache. Standard MLA uses the ``triton`` backend
and requires an NVIDIA GPU with compute capability 8.9 or higher and BF16 or FP16 computation.
Omit ``--kv_quant_calibration_config_path`` for NVFP4. Prefill and Decode nodes must use the
same KV encoding and RoPE dtype. DeepSeek-V3.2 sparse MLA does not support this mode.
