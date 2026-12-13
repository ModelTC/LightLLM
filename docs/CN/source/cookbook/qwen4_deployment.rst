Qwen4-35B-A3B 部署
==================

从仓库根目录运行以下命令。

单机 TP2
--------

.. code-block:: bash

    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=0,1 python -m lightllm.server.api_server \
        --model_dir /path/to/Qwen4-35B-A3B \
        --tp 2 \
        --data_type bfloat16 \
        --trust_remote_code \
        --page_size 4 \
        --batch_max_tokens 8192 \
        --offload_ngram_embedding \
        --mtp_mode eagle_with_att \
        --mtp_step 3 \
        --ssm_state_mode replay \
        --port 8000

单机 PD 分离
------------

每个 Prefill 和 Decode worker 使用 TP2，并开启 MTP 和 SSM replay。
可通过 ``CUDA_VISIBLE_DEVICES`` 指定 GPU，脚本按列出的顺序每两张卡分成一组。

.. code-block:: bash

    # 1P1D，4 张卡
    bash test/start_scripts/qwen4/qwen4_pd_1p1d.sh 8000 /path/to/Qwen4-35B-A3B

    # 2P2D，8 张卡
    bash test/start_scripts/qwen4/qwen4_pd_2p2d.sh 8000 /path/to/Qwen4-35B-A3B

健康检查
--------

.. code-block:: bash

    curl -fsS http://127.0.0.1:8000/health
