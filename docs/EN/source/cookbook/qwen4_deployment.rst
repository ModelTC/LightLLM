Deploy Qwen4-35B-A3B
====================

Run the commands below from the repository root.

Single-node TP2
---------------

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

Single-node PD disaggregation
-----------------------------

Each prefill and decode worker uses TP2 with MTP and SSM replay enabled.
Set ``CUDA_VISIBLE_DEVICES`` to assign GPU pairs in the listed order.

.. code-block:: bash

    # 1P1D on 4 GPUs
    bash test/start_scripts/qwen4/qwen4_pd_1p1d.sh 8000 /path/to/Qwen4-35B-A3B

    # 2P2D on 8 GPUs
    bash test/start_scripts/qwen4/qwen4_pd_2p2d.sh 8000 /path/to/Qwen4-35B-A3B

Health check
------------

.. code-block:: bash

    curl -fsS http://127.0.0.1:8000/health
