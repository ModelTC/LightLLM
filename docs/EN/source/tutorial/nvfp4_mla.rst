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

GLM-5.3 Flash NVFP4 KV
----------------------

GLM-5.3 Flash uses BF16 computation and retains its K-pool indexing and linear attention state:

.. code-block:: console

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/GLM-5.3-Flash --disable_vision --tp 4 \
        --data_type bfloat16 --llm_kv_type nvfp4kv --page_size 16 \
        --chunked_prefill_size 4096

The GLM NVFP4 attention path requires a Hopper GPU and compatible FlashMLA and FA3
installations. follow the installation guide. KV remains compressed in storage;
attention uses temporary BF16 workspace as needed. Actual token capacity depends on
weights, runtime allocations, and the GPU memory budget.

GLM KV pages must be a multiple of four tokens. The default ``--page_size 1`` is
automatically adjusted to four. you can explicitly select a larger value such as 16.
CPU cache and P/D transfer pages must also be aligned to four tokens.
GLM native MTP uses the same NVFP4 encoding as the main model.
Cache-only EAGLE and single-step Vanilla drafts use eager prefill to respect current request boundaries when writing K-pools. Main-model and decode graphs are unaffected.
