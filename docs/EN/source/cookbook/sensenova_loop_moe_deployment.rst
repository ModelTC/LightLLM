.. _sensenova_loop_moe_deployment:

SenseNova Loop MoE Deployment Guide
====================================

Use ``sensenova_loop_moe`` for two-pass ``loop_spec`` checkpoints without Engram.
The loader also accepts the original ``qwen4_moe_stateloop`` and ``qwen4_moe_loopop`` model types.
Keep the original configuration and tokenizer files. These BF16 text examples run without an
n-gram table, embedding offload or MTP.

Single-node deployment
----------------------

.. code-block:: bash

    MODEL_DIR=/path/to/sensenova_loop_moe
    CUDA_VISIBLE_DEVICES=0,1 python -m lightllm.server.api_server \
        --model_dir "$MODEL_DIR" --model_name sensenova_loop_moe --trust_remote_code --disable_vision \
        --tp 2 --data_type bfloat16 --page_size 4 --ssm_state_mode replay \
        --batch_max_tokens 8192 --max_req_total_len 32768 --port 8000

Try Qwen4 speculative decoding
-------------------------------

Speculative decoding is off by default. Append one of the following sets of options to the command above.
Both drafts share the target embedding and output head. Keep the checkpoints separate.
For four GPUs, set ``CUDA_VISIBLE_DEVICES=0,1,2,3`` and use ``--tp 4``.
Each pair of adjacent TP ranks shares one of the two DFlash2 KV heads. For eight concurrent
requests, use ``--graph_max_batch_size 8 --running_max_req_size 8``. A full batch verifies 32 rows
with three MTP steps and 64 rows with seven DFlash2 steps.

The official Qwen4 MTP head takes all four final HC residual streams. Use the full Qwen4 checkpoint
containing the ``mtp.*`` tensors. Increasing ``--mtp_step`` runs the same predictor repeatedly.

.. code-block:: bash

    --mtp_mode eagle_with_att --mtp_draft_model_dir /path/to/Qwen4-35B-A3B --mtp_step 3

DFlash2 uses a separate draft checkpoint. The example below proposes seven tokens in parallel.
Set ``--mtp_step 3`` for DFlash2 to match the four-token verification window of three-step MTP,
including the anchor token.

.. code-block:: bash

    --mtp_mode dflash2 --mtp_draft_model_dir /path/to/Qwen4-35B-A3B-Dflash2 --mtp_step 7

The DFlash2 configuration uses the original 40-layer numbering. Source layers 19, 23, 27, 31 and 35
map to zero-based layers 35, 39, 43, 47 and 51 after unrolling. Each feature comes from the mixed
attention input of the following layer. Verification commits both recurrent states at the end of
the accepted prefix.

Both experimental drafts were trained for a different checkpoint. Compare acceptance, throughput and
greedy outputs on your workload. Verification batch sizes and the default GDN replay computation
mode change with speculative decoding. Outputs may differ from single-token decoding.

Tuning short requests on four GPUs
---------------------------------

For eight concurrent requests with 512 input tokens each, set ``CUDA_VISIBLE_DEVICES=0,1,2,3`` in the
single-node command. Replace the parallelism, batch and length options with the following settings.
Append the options for one draft. Try three steps for each draft when comparing time to first token.

.. code-block:: bash

    --tp 4 --max_req_total_len 4096 --batch_max_tokens 4096 --max_total_token_num 12288 \
    --running_max_req_size 8 --linear_att_cache_size 16 --graph_max_batch_size 8 \
    --enable_prefill_cudagraph --prefill_cudagraph_max_handle_token 4096

Capturing prefill graphs adds startup time and consumes GPU memory. Size the token capacity for the
actual request lengths and concurrency. H200 deployments with Triton 3.6.0 automatically load tuned
configurations for matching BF16 expert shards and GDN replay windows. Measure time to first token,
batch throughput and per-request decode speed, and compare generated tokens.

PD disaggregation
-----------------

.. code-block:: bash

    # Choose one topology. List prefill GPUs first, followed by decode GPUs.
    CUDA_VISIBLE_DEVICES=0,1,2,3 bash test/start_scripts/sensenova_loop_moe/sensenova_loop_moe_pd.sh 1p1d 8000 "$MODEL_DIR" --disable_vision
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash test/start_scripts/sensenova_loop_moe/sensenova_loop_moe_pd.sh 2p2d 8000 "$MODEL_DIR" --disable_vision

Set ``MODEL_NAME`` to override the default name ``sensenova_loop_moe``.
The launcher defaults to TP2 per worker and NCCL transfers. For 1P1D, set ``TP=1`` for two GPUs
or ``TP=4`` for eight GPUs. Set ``PD_TRANS_MODE=nixl`` on a host configured for NIXL. Use ``MAX_REQ_TOTAL_LEN`` to set the
same request length limit on the master and all workers. Add ``--pd_prefill_first`` after the model
path to let the master reserve decode resources when prefill schedules its last chunk.
Other extra arguments apply to all workers. Append the MTP or DFlash2 options above to the launch script
to use the same draft and verification width on both workers.

Each logical layer has separate attention caches. PD also transfers the FP32 carries ``S1`` and ``M``
for each request, totaling 16 KiB at state dimension 2048. Standard TP shares core weights when
``tensor_sha256.json`` and the weight index identify matching non-router tensors. Routers remain independent.

Check the service
-----------------

.. code-block:: bash

    curl -fsS http://127.0.0.1:8000/health
    curl -fsS http://127.0.0.1:8000/v1/models
