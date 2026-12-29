支持的模型列表
================

lightllm 支持大多数的主流的开源大语言模型以及多模态模型，并且会不断扩充支持的模型列表。在后面的版本中，lightllm将会支持更多类型的模型（例如reward模型）。

.. note::

    由于lightllm 的轻量级设计，lightllm具有非常高的可扩展性，这意味着添加新的模型支持非常简单，具体方法请参考 **添加新模型** 一节`


-----

大语言模型
^^^^^^^^^^^^^^^^^^^^^^


.. list-table::
  :widths: 25 25 
  :header-rows: 1

  * - 模型
    - 备注
  * - `LLaMA <https://github.com/facebookresearch/llama>`_
    -  
  * - `LLaMA V2 <https://huggingface.co/meta-llama>`_
    -   
  * - `Qwen-7b <https://github.com/QwenLM/Qwen-7B>`_
    - :code:`--eos_id 151643 --trust_remote_code`
  * - `ChatGLM2-6b <https://github.com/THUDM/ChatGLM2-6B>`_
    - :code:`--trust_remote_code`
  * - `InternLM-7b <https://github.com/InternLM/InternLM>`_
    - :code:`--trust_remote_code`
  * - `Yi-34b <https://huggingface.co/01-ai/Yi-34B>`_
    -   
  * - `Mixtral <https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1>`_
    -   
  * - `Phi-3 <https://huggingface.co/collections/microsoft/phi-3-6626e15e9585a200d2d761e3>`_
    -  only supports Mini and Small.
  * - `CohereForAI <https://huggingface.co/CohereForAI/c4ai-command-r-plus>`_
    - :code:`--data_type bfloat16`
  * - `DeepSeek-V2-Lite <https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite>`_ 
    - :code:`--data_type bfloat16`
  * - `DeepSeek-V2 <https://huggingface.co/deepseek-ai/DeepSeek-V2>`_ 
    - :code:`--data_type bfloat16`
  * - `DeepSeek-V3 <https://huggingface.co/deepseek-ai/DeepSeek-V2>`_ 
    - 
  * - `Qwen3 <https://github.com/QwenLM/Qwen3>`_ 
    - 
  * - `Qwen3-Moe <https://github.com/QwenLM/Qwen3>`_ 
    - 


多模态模型
^^^^^^^^^^^^^^^^^

.. list-table::
  :widths: 25 25 
  :header-rows: 1

  * - 模型
    - 备注
  * - `Mistral 5 Nano (NemoChonk Preview) <https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>`_
    - 实验性文本和图像输入。使用 ``transformers==5.20.2`` 和 ``mistral-common==1.13.0``。执行 ``python -m lightllm.models.mistral5.prepare SOURCE TARGET`` 在新目录生成配置并链接原始权重。指定 ``--model_dir TARGET --tp 1 --data_type bf16 --disable_cudagraph --disable_dynamic_prompt_cache``，关闭预填充图和 MTP。逐请求计算，使用 BF16 KV 和按需解包的 MXFP4 专家，建议先测短请求和小批次。
  * - `Qwen-VL <https://huggingface.co/Qwen/Qwen-VL>`_
    -  :code:`--trust_remote_code `
  * - `Qwen-VL-Chat <https://huggingface.co/Qwen/Qwen-VL-Chat>`_
    -  :code:`--trust_remote_code `
  * - `Qwen2-VL <https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct>`_
    - 
  * - `Google Gemma3 <https://huggingface.co/google/gemma-3-12b-it>`_
    -


Reward模型
^^^^^^^^^^^^^^^^^

.. list-table::
  :widths: 25 25 
  :header-rows: 1

  * - 模型
    - 备注
  * - `internLM-reward <https://huggingface.co/internlm/internlm2-1_8b-reward>`_
    -  :code:`--use_reward_model`
  * - `Qwen2-Reward <https://huggingface.co/Qwen/Qwen2-Reward>`_
    -  :code:`--use_reward_model`