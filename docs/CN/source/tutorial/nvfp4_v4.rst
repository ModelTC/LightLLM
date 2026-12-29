DeepSeek-V4 NVFP4 KV
====================

DeepSeek-V4 可以使用 ``--llm_kv_type nvfp4kv``，需要 BF16 计算、Hopper GPU
及兼容的 FA3（``requirements.txt`` 固定了支持 ``only_qv`` 的 ``sglang-kernel==0.4.5``）。
依赖安装方式见安装指南。仓库 Dockerfile 固定了兼容的 FlashMLA 版本。
以下示例使用 FP8 权重。权重量化与 KV 量化分别配置：

.. code-block:: console

    $ python -m lightllm.server.api_server \
        --model_dir /path/to/DeepSeek-V4-Flash-FP8 --tp 8 --dp 8 \
        --enable_ep_moe --expert_dtype fp8 --data_type bfloat16 \
        --llm_kv_type nvfp4kv --chunked_prefill_size 4096

滑窗和 C4/C128 压缩历史的非 RoPE 特征按 block16 E2M1/E4M3 编码，RoPE 保留 BF16。
indexer 的 FP8 key/FP32 scale 及压缩器续算状态保持原有格式，并保留 attention sink 语义。
原生 MTP 和 DSpark 的 KV 状态使用同一编码入口。

Prefill 使用固定容量的反量化工作区（默认 64 MiB）。多行查询命中同一物理页时，
可在当前层共享该页的 BF16 KV，每行仍只访问自己选中的位置。页表过大时按查询行分块，
命中页无法全部放入工作区时回退到逐行分块反量化。Decode 继续使用逐行分块路径。

默认 ``--page_size 1`` 自动调整为 256。显式设置的 KV 页、CPU 缓存页和 P/D 传输页
须为 256 的倍数。P/D 两端须使用相同的 KV 编码。
V4 的总容量收益取决于层的压缩比例、BF16 RoPE、indexer 和滑窗，不能直接套用普通
GQA 的容量比例。其他模型的精度测试结果也不能替代 V4 的任务精度评估。
