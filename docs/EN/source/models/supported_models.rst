Supported Models List
=====================

Lightllm supports most mainstream open-source large language models and multimodal models, and will continue to expand the list of supported models. In future versions, lightllm will support more types of models (such as reward models).

.. note::

    Due to its lightweight design, Lightllm is highly extensible, which means that adding new model support is very simple. For more information, please refer to the **Adding New Models** section.

-----

Large Language Models
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
  :widths: 25 25 
  :header-rows: 1

  * - Model
    - Notes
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
    -  Only supports Mini and Small.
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
  * - `DeepSeek-V3.2 `_
    - 

Multimodal Models
^^^^^^^^^^^^^^^^^

.. list-table::
  :widths: 25 25 
  :header-rows: 1

  * - Model
    - Notes
  * - `Qwen-VL <https://huggingface.co/Qwen/Qwen-VL>`_
    -  :code:`--trust_remote_code`
  * - `Qwen-VL-Chat <https://huggingface.co/Qwen/Qwen-VL-Chat>`_
    -  :code:`--trust_remote_code`
  * - `Ling-3.3-flash <https://huggingface.co/inclusionAI/Ling-3.3-flash>`_
    - Experimental text and image inference. Use ``--data_type bfloat16 --disable_cudagraph`` with unquantized KV. Enable ``--enable_ep_moe`` for TP8 because a 1,280-channel expert contains ten FP8 blocks. Expert parallelism requires DP1 and no redundant experts. Each rank computes its local experts and sums routed outputs with all-reduce. CSA uses eager PyTorch and caches raw pooling features. Budget 16,128 bytes of full-attention storage per token per TP rank plus KDA state. Video, MTP, mixed TP/SP and long-context performance remain unverified.
  * - `Qwen2-VL <https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct>`_
    - 
  * - `Google Gemma3 <https://huggingface.co/google/gemma-3-12b-it>`_
    - 
  * - `Qwen3-Vl `_
    -

Reward Models
^^^^^^^^^^^^^

.. list-table::
  :widths: 25 25 
  :header-rows: 1

  * - Model
    - Notes
  * - `internLM-reward <https://huggingface.co/internlm/internlm2-1_8b-reward>`_
    -  :code:`--use_reward_model`
  * - `Qwen2-Reward <https://huggingface.co/Qwen/Qwen2-Reward>`_
    -  :code:`--use_reward_model`

