NVFP4 KV Cache
==============

Select ``--llm_kv_type nvfp4kv`` on NVIDIA GPUs with compute capability 8.9 or higher.
Install the dependencies in ``requirements.txt``. Do not pass
``--kv_quant_calibration_config_path``. Each group of 16 E2M1 values in a K or V head
shares a dynamic E4M3 scale per token. Global K and V scales are fixed at 1.

.. code-block:: bash

    python -m lightllm.server.api_server \
      --model_dir /path/to/model --tp 2 --dp 1 \
      --data_type bfloat16 --llm_kv_type nvfp4kv

Q retains its BF16 or FP16 dtype. Both prefill and decode read quantized K/V.
Automatic prefill selection tries available accelerated backends first.
Triton supports both phases and decodes blocks inside the attention kernels. To select Triton explicitly, add
``--att_backend gqa.prefill=triton gqa.decode=triton``.

Including scales, K/V storage is 9/32 of BF16. The same KV memory holds about
3.56 times as many tokens. This ratio excludes attention workspace and other
model memory.

Supported configurations include Llama/Qwen GQA, MHA and MQA with head
dimensions 16, 32, 64, 128 and 256, plus the full-attention layers of hybrid
Qwen models. CUDA Graph, prefix caching, sliding windows and MTP block decode
are supported. ALiBi, attention sinks, bidirectional image spans and non-default
attention scales are unsupported on this GQA path.

On compatible Hopper GPUs, prefill prefers FA3. Sliding windows only decode the visible suffix.
Prefill falls back to Triton above 256 MiB of temporary K/V or 65,535 requests.

Automatic prefill selection tries FA3, FlashInfer and Triton in order. With EP MoE,
automatic selection skips FlashInfer for both phases.
FlashInfer reads quantized pages and block scales directly for head dimensions 128 and 256.
Compatible single-row causal decode prefers FlashInfer. MTP, noncausal and windowed decode use Triton.
