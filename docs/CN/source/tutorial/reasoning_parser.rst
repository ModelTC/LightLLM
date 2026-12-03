.. _reasoning_parser:

思考解析（Reasoning Parser）
=============================

LightLLM 支持推理模型的思考过程解析，将模型内部推理与最终答案分离，提高 AI 系统透明度。

支持的模型
----------

DeepSeek-R1
~~~~~~~~~~~

**解析器**: ``deepseek-r1``

**格式**:

.. code-block:: text

    <think>
    推理过程...
    </think>
    最终答案

**特点**: 强制推理模式，部分变体可能省略 ``<think>`` 起始标签

**启动**:

.. code-block:: bash

    python -m lightllm.server.api_server \
        --model_dir /path/to/DeepSeek-R1 \
        --reasoning_parser deepseek-r1 \
        --tp 8

DeepSeek-V3
~~~~~~~~~~~

**解析器**: ``deepseek-v3``

**格式**: 与 Qwen3 相同

**启动**:

.. code-block:: bash

    python -m lightllm.server.api_server \
        --model_dir /path/to/DeepSeek-V3 \
        --reasoning_parser deepseek-v3 \
        --tp 8

**请求配置**:

.. code-block:: python

    data = {
        "chat_template_kwargs": {"thinking": True}  # 启用推理
    }

Qwen3
~~~~~

**解析器**: ``qwen3``

**格式**: ``<think>推理内容</think>回答``

**特点**: 可选推理模式，支持动态切换

.. code-block:: python

    # 启用推理
    data = {"chat_template_kwargs": {"enable_thinking": True}}

GPT-OSS
~~~~~~~

**解析器**: ``gpt-oss``

**格式**:

.. code-block:: xml

    <|start|><|channel|>analysis<|message|>
    推理分析...
    <|end|>
    <|channel|>final<|message|>
    最终回答
    <|return|>

**特点**: 复杂状态机解析，支持多通道（analysis, commentary, final）

基本使用
--------

非流式
~~~~~~

.. code-block:: python

    import requests
    import json

    url = "http://localhost:8088/v1/chat/completions"
    data = {
        "model": "deepseek-r1",
        "messages": [
            {"role": "user", "content": "单词 'strawberry' 中有多少个字母 'r'?"}
        ],
        "max_tokens": 2000,
        "separate_reasoning": True,  # 分离推理内容
        "chat_template_kwargs": {"enable_thinking": True}
    }

    response = requests.post(url, json=data).json()
    message = response["choices"][0]["message"]

    print("推理:", message.get("reasoning_content"))
    print("答案:", message.get("content"))

流式
~~~~

.. code-block:: python

    data = {
        "model": "deepseek-r1",
        "messages": [{"role": "user", "content": "解释量子纠缠"}],
        "stream": True,
        "separate_reasoning": True,
        "stream_reasoning": True  # 实时流式传输推理内容
    }

    response = requests.post(url, json=data, stream=True)

    for line in response.iter_lines():
        if line and line.startswith(b"data: "):
            data_str = line[6:].decode('utf-8')
            if data_str == '[DONE]':
                break

            chunk = json.loads(data_str)
            delta = chunk["choices"][0]["delta"]

            # 推理内容
            if "reasoning_content" in delta:
                print(delta["reasoning_content"], end="", flush=True)

            # 答案内容
            if "content" in delta:
                print(delta["content"], end="", flush=True)

响应格式
--------

**非流式**:

.. code-block:: json

    {
        "choices": [{
            "message": {
                "content": "最终答案",
                "reasoning_content": "推理过程"
            }
        }]
    }

**流式**:

.. code-block:: json

    // 推理块
    {"choices": [{"delta": {"reasoning_content": "推理片段"}}]}

    // 答案块
    {"choices": [{"delta": {"content": "答案片段"}}]}

启用 ``--reasoning_parser`` 后，Chat Completions 的 usage 会返回生成的推理
token 数量（不包含推理分隔符）：

.. code-block:: json

    {
        "usage": {
            "completion_tokens": 128,
            "completion_tokens_details": {"reasoning_tokens": 96}
        }
    }

Responses API 会在 ``usage.output_tokens_details.reasoning_tokens`` 中返回相同计数。

高级功能
--------

动态切换推理模式
~~~~~~~~~~~~~~~~

.. code-block:: python

    # 启用推理
    data = {
        "chat_template_kwargs": {"enable_thinking": True},
        "separate_reasoning": True
    }

    # 禁用推理
    data = {
        "chat_template_kwargs": {"enable_thinking": False}
    }

控制推理显示
~~~~~~~~~~~~

.. code-block:: python

    # 隐藏推理流式传输
    data = {
        "separate_reasoning": True,
        "stream_reasoning": False  # reasoning_content 字段仍存在
    }

    # 合并推理和答案
    data = {
        "separate_reasoning": False  # 推理和答案合并在 content 中
    }

与工具调用集成
~~~~~~~~~~~~~~

.. code-block:: python

    data = {
        "model": "deepseek-r1",
        "tools": tools,
        "tool_choice": "auto",
        "separate_reasoning": True,
        "chat_template_kwargs": {"enable_thinking": True}
    }

    response = requests.post(url, json=data).json()
    message = response["choices"][0]["message"]

    # 同时获得推理、工具调用和答案
    print("推理:", message.get("reasoning_content"))
    print("工具:", message.get("tool_calls"))
    print("答案:", message.get("content"))

多轮推理对话
~~~~~~~~~~~~

.. code-block:: python

    messages = [{"role": "user", "content": "什么是质数？"}]

    # 第一轮
    response1 = requests.post(url, json={
        "messages": messages,
        "separate_reasoning": True
    }).json()

    message1 = response1["choices"][0]["message"]
    messages.append({
        "role": "assistant",
        "content": message1["content"],
        "reasoning_content": message1.get("reasoning_content")
    })

    # 第二轮
    messages.append({"role": "user", "content": "17 是质数吗？"})
    response2 = requests.post(url, json={
        "messages": messages,
        "separate_reasoning": True
    }).json()

配置参数
--------

**separate_reasoning** (布尔, 默认 True)
  是否分离推理内容到 ``reasoning_content`` 字段

**stream_reasoning** (布尔, 默认 False)
  是否实时流式传输推理内容

**reasoning_effort** (字符串, 可选)
  接受的推理强度：``none``、``minimal``、``low``、``medium``、``high``、``xhigh`` 或 ``max``；
  非 ``none`` 级别的实际支持情况取决于模型的聊天模板。
  对于兼容的聊天模板，``none`` 会自动关闭思考模式；``chat_template_kwargs`` 中显式设置的
  ``thinking`` 或 ``enable_thinking`` 优先级更高。
  DeepSeek V4.1 将 ``minimal`` 映射为 ``low``，将 ``medium`` 和 ``xhigh`` 映射为
  ``high``，也接受 1 到 100 之间的整数。

**thinking** (对象, 可选)
  对于支持切换思考模式的模型，``/v1/chat/completions`` 接受 ``{"type": "enabled"}``
  和 ``{"type": "disabled"}``。通过 OpenAI SDK 关闭思考时，传入
  ``extra_body={"thinking": {"type": "disabled"}}``。如果同时在 ``chat_template_kwargs``
  里设置思考开关，两处的值必须一致。

**chat_template_kwargs** (对象)
  - ``enable_thinking``: 启用推理（Qwen3, GLM45）
  - ``thinking``: 启用推理（DeepSeek-V3）

**thinking_token_budget** (整数, 可选)
  服务默认支持该参数，使用有限预算时需要配置 reasoning parser（支持自动识别）。
  可通过 ``--disable_thinking_budget`` 显式关闭。
  思考结束序列由 parser 和当前模型的 tokenizer 确定。
  ``gpt-oss`` parser 不支持有限预算：传入任何非负值（包括 ``0``），Chat 和原生生成接口
  均返回 HTTP 400，P/D 转发也会校验。GPT-OSS 请不传该参数或设为 ``-1``。
  其 final 消息头后缀不能用于强制生成完整的 Harmony 消息转场。
  开关关闭时传入有限预算会返回 HTTP 400；P/D 部署需确保 Master、P、D 均未关闭此功能。
  限制本次生成的思考 token 数，耗尽后强制输出 parser 的正文切换序列
  （Qwen3/Qwen3.5 为 ``</think>``）。不传或设为 ``-1`` 表示不限，``0`` 表示立即
  切换正文；显式关闭 thinking 时预算不生效。需要配置 reasoning parser。
  OpenAI SDK 示例：``extra_body={"thinking_token_budget": 1024}``。
  支持流式输出、MTP，以及 JSON Schema/grammar 约束；切换后才启用正文约束。
  ``max_completion_tokens`` 仍限制思考、切换序列和正文的总输出长度。
  有限预算不能与 ``--target_vocab_topk_sampling`` 同时使用。
  使用 ``/generate`` 时，在 ``parameters`` 中同时传入预算和
  ``guided_reasoning_end`` token ID 序列，并配置 reasoning parser。
  自定义标记在 PD 分段续跑时的使用约束见 :doc:`known_constraints`。

**--reasoning_parser** (启动参数)
  指定解析器类型：``deepseek-r1``, ``qwen3``, ``glm45``, ``gpt-oss`` 等

常见问题
--------

**推理内容未分离**
  检查 ``--reasoning_parser``, ``separate_reasoning: true``, ``chat_template_kwargs``

**模型不生成推理**
  确认模型支持推理模式，检查是否启用了推理参数

**流式模式不完整**
  处理所有 chunks，等待 ``[DONE]`` 信号

**与工具调用冲突**
  使用最新版本（包含 PR #1158），正确配置参数

性能考虑
--------

**Token 消耗**: 推理模式可能增加 3-5 倍 token 消耗

**延迟影响**: TTFB 可能从 200ms 增加到 800ms

**优化建议**:
- 使用 ``stream_reasoning: true`` 降低感知延迟
- 非关键任务禁用推理模式

技术细节
--------

**核心文件**:
- ``lightllm/server/reasoning_parser.py`` - 解析器实现
- ``lightllm/server/api_openai.py`` - API 集成
- ``test/test_api/test_openai_api.py`` - 测试示例

**相关 PR**:
- PR #1154: 添加推理解析器
- PR #1158: 推理内容中的函数调用支持

参考资料
--------

- DeepSeek-R1 技术报告
- LightLLM GitHub: https://github.com/ModelTC/lightllm
