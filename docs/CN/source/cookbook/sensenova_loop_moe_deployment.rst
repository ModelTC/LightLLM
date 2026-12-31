.. _sensenova_loop_moe_deployment:

SenseNova Loop MoE 部署指南
====================================

带有两轮 ``loop_spec`` 的无 Engram 模型使用 ``sensenova_loop_moe``。
旧检查点中的 ``qwen4_moe_stateloop`` 和 ``qwen4_moe_loopop`` 类型可直接加载。
保留原始配置和分词器文件。以下示例运行 BF16 文本推理，无需 n-gram 表、Embedding 卸载或 MTP。

单机部署
--------

.. code-block:: bash

    MODEL_DIR=/path/to/sensenova_loop_moe
    CUDA_VISIBLE_DEVICES=0,1 python -m lightllm.server.api_server \
        --model_dir "$MODEL_DIR" --model_name sensenova_loop_moe --trust_remote_code --disable_vision \
        --tp 2 --data_type bfloat16 --page_size 4 --ssm_state_mode replay \
        --batch_max_tokens 8192 --max_req_total_len 32768 --port 8000

试用 Qwen4 投机解码
--------------------

默认关闭投机解码。在上述启动命令后追加一组参数，即可测试外接草稿。
两种方式都复用主模型的词嵌入和输出头，无需合并权重。
在四张卡上运行时，将可见设备设置为 ``CUDA_VISIBLE_DEVICES=0,1,2,3``，并使用 ``--tp 4``。
DFlash2 的两个 KV 头各由相邻的两个 TP rank 共享。四卡下对比 8 路并发时，可设置
``--graph_max_batch_size 8 --running_max_req_size 8``。批量大小按请求数计算，
三步 MTP 和七步 DFlash2 在满批时分别验证 32 和 64 行。

官方 Qwen4 的 MTP 使用最终层的四路 HC 残差。将草稿目录指向包含 ``mtp.*``
张量的完整 Qwen4 检查点。增加 ``--mtp_step`` 会重复调用同一个预测头。

.. code-block:: bash

    --mtp_mode eagle_with_att --mtp_draft_model_dir /path/to/Qwen4-35B-A3B --mtp_step 3

DFlash2 使用独立的草稿目录。下面的配置一次并行生成 7 个候选。
与三步 MTP 对比时，也可将 DFlash2 设为 ``--mtp_step 3``，两边每轮都验证 4 个 token（含锚点）。

.. code-block:: bash

    --mtp_mode dflash2 --mtp_draft_model_dir /path/to/Qwen4-35B-A3B-Dflash2 --mtp_step 7

DFlash2 草稿配置使用原始 40 层的编号。
源层 19、23、27、31、35 对应展开后的第 35、39、43、47、51 层（从 0 开始），
特征取自下一层混合后的注意力输入。每次验证只提交已接受前缀末尾的两份递推状态。

这两种草稿都针对其他检查点训练。启用前请用实际输入对比接受率、吞吐和贪心输出。
验证批大小和 GDN Replay 的默认计算方式会随投机配置改变，输出可能与逐 token 解码不同。

四卡短请求调优
--------------

以下参数适合对比四卡、8 路并发、每条输入 512 tokens 的首 token 延迟。
先将单机命令中的可见设备改为 ``CUDA_VISIBLE_DEVICES=0,1,2,3``，再用以下参数替换并行度、
批量和长度设置。追加一组草稿参数时，两种草稿都可先试三步。

.. code-block:: bash

    --tp 4 --max_req_total_len 4096 --batch_max_tokens 4096 --max_total_token_num 12288 \
    --running_max_req_size 8 --linear_att_cache_size 16 --graph_max_batch_size 8 \
    --enable_prefill_cudagraph --prefill_cudagraph_max_handle_token 4096

预填充图在启动时捕获，增加启动时间和显存占用。实际服务需要按请求长度和并发重设
token 容量。H200 搭配 Triton 3.6.0 时，匹配的 BF16 专家分片和 GDN Replay 窗口
会自动读取调优配置。压测时应同时记录首 token 延迟、全批吞吐、逐请求解码速度及输出差异。

PD 分离
-------

.. code-block:: bash

    # 任选一种 PD 拓扑，先分配 Prefill 卡，再分配 Decode 卡
    CUDA_VISIBLE_DEVICES=0,1,2,3 bash test/start_scripts/sensenova_loop_moe/sensenova_loop_moe_pd.sh 1p1d 8000 "$MODEL_DIR" --disable_vision
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash test/start_scripts/sensenova_loop_moe/sensenova_loop_moe_pd.sh 2p2d 8000 "$MODEL_DIR" --disable_vision

脚本默认以 ``sensenova_loop_moe`` 对外提供服务，可用 ``MODEL_NAME`` 覆盖。
默认每个 worker 使用 TP2，传输方式为 NCCL。1P1D 可设置 ``TP=1`` 使用两张卡，
或设置 ``TP=4`` 使用八张卡。设置 ``PD_TRANS_MODE=nixl`` 使用已配置的 NIXL。用 ``MAX_REQ_TOTAL_LEN`` 同时调整
master 和各 worker 的请求长度上限。模型路径后可加 ``--pd_prefill_first``，让 master
等 Prefill 调度最后一段输入时再申请 Decode 资源。其他额外参数会传给所有 worker。
在脚本末尾追加上面的 MTP 或 DFlash2 参数即可让两端使用同样的草稿及验证宽度。

两轮的注意力缓存按展开后的逻辑层分别保存。PD 分离还会按请求传输两份 FP32 状态
``S1`` 和 ``M``，状态维度为 2048 时共占 16 KiB。普通 TP 在导出目录的
``tensor_sha256.json`` 与权重索引确认非路由张量相同时共享对应核心层权重，保留各轮独立的路由器。

检查服务
--------

.. code-block:: bash

    curl -fsS http://127.0.0.1:8000/health
    curl -fsS http://127.0.0.1:8000/v1/models
