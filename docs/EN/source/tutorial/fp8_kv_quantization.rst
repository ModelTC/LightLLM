.. _tutorial/fp8_kv_quantization_en:

FP8 KV Quantization Guide
=========================

Select an FP8 KV cache quantization mode with ``--llm_kv_type``.
Prepare the environment using the :doc:`installation guide <../getting_started/installation>`.

Choose a Mode
-------------

.. list-table::
   :header-rows: 1

   * - Mode
     - Use case
     - Calibration file
   * - ``fp8kv_sph``
     - Static per-head quantization; requires a Hopper GPU
     - ``per_head``, including Q calibration data
   * - ``fp8kv_spt``
     - Static per-tensor quantization; requires FlashInfer
     - ``per_tensor``
   * - ``fp8kv_dsa``
     - DeepSeek-V3.2 and GLM-5.3 Flash
     - Not required

Static FP8 KV
-------------

Prepare a ``kv_cache_calib.json`` compatible with your model and quantization mode,
then pass its path at startup. Export one with
`LightCompress <https://github.com/ModelTC/LightCompress>`_ or use an existing compatible file.

Per-head quantization:

.. code-block:: console

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/model \
        --llm_kv_type fp8kv_sph \
        --kv_quant_calibration_config_path /path/to/per_head/kv_cache_calib.json

Per-tensor quantization:

.. code-block:: console

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/model \
        --llm_kv_type fp8kv_spt \
        --kv_quant_calibration_config_path /path/to/per_tensor/kv_cache_calib.json

Both modes select the attention backend automatically.
For multiple GPUs, add ``--tp <gpu_count>`` and provide one complete calibration file.

Dynamic FP8 KV
--------------

For DeepSeek-V3.2 and GLM-5.3 Flash, use ``--llm_kv_type fp8kv_dsa`` without a calibration file.
A compatible FlashMLA installation is required. You can build an image from this repository's
Dockerfile as described in the installation guide. When installing from source, install
FlashMLA separately; ``requirements.txt`` alone is insufficient.

The following example uses GLM-5.3 Flash, which requires ``bfloat16`` and supports only
``fp8kv_dsa`` for FP8 KV quantization:

.. code-block:: console

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/GLM-5.3-Flash --tp 4 \
        --data_type bfloat16 --llm_kv_type fp8kv_dsa

Disaggregated P/D Deployment
----------------------------

For dynamic FP8 KV in a disaggregated deployment, set ``--llm_kv_type fp8kv_dsa``
on both Prefill and Decode services.
For GLM-5.3 Flash on a single host with 8 GPUs, the following script uses 4 GPUs per service:

.. code-block:: console

    $ LLM_KV_TYPE=fp8kv_dsa bash test/start_scripts/glm53/glm53_pd_1p1d.sh \
        8088 <node_ip> /path/to/GLM-5.3-Flash

Replace ``<node_ip>`` with a reachable IP address of the host. The script configures the
quantization mode and transfer page size for both services. When starting services manually,
use the same quantization mode and ``--pd_kv_page_size`` on both sides.

Troubleshooting
---------------

- **Missing calibration file or calibration type mismatch:** Static modes require
  ``--kv_quant_calibration_config_path`` with a file matching the model and mode.
  Files for ``fp8kv_sph`` must also include Q calibration data.
- **Missing dependencies:** Follow the current installation guide. Dynamic mode also
  requires a compatible FlashMLA installation.
- **Insufficient P/D transfer page capacity:** Increase ``--pd_kv_page_size`` on both
  services and keep it a multiple of ``--page_size``.

DeepSeek-V4 NVFP4 KV
-------------------

DeepSeek-V4 supports ``--llm_kv_type nvfp4kv`` with BF16 computation, a Hopper GPU,
and a compatible FA3 installation. See the installation guide for dependencies; the repository
Dockerfile pins a compatible FlashMLA revision. This example uses FP8 weights; weight and KV
quantization are configured separately:

.. code-block:: bash

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/DeepSeek-V4-Flash-FP8 --tp 8 --dp 8 \
        --enable_ep_moe --expert_dtype fp8 --data_type bfloat16 \
        --llm_kv_type nvfp4kv --chunked_prefill_size 4096

The sliding window and C4/C128 compressed history encode non-RoPE features using block16
E2M1/E4M3 and retain BF16 RoPE. Indexer FP8 keys/FP32 scales, compressor continuation state,
and attention-sink semantics are preserved. Attention decodes selected KV into bounded scratch
space without retaining a BF16 copy of the full history. Native MTP and DSpark KV states use
the same encoding entry point.

The default ``--page_size 1`` is automatically adjusted to 256. Explicit KV, CPU cache, and P/D
transfer pages must be multiples of 256 tokens. Both P/D nodes must use the same KV encoding.
V4 capacity gains depend on compression ratios, BF16 RoPE, indexer storage, and sliding windows;
the ordinary GQA capacity ratio does not apply. Accuracy results from other models do not
replace a V4 task-accuracy evaluation.
